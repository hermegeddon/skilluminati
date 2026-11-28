"""Regression tests for skilluminati-6xi.2:
Persist verdict failures atomically before popup updates, exclude raw exceptions/secrets/paths,
surface preflight rejections without phantom folders, and keep status semantics consistent
across command, tool, Desktop API/page, and stale recovery.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
PLUGIN_DIR = REPO / "plugin"
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from tests import test_run as R  # noqa: E402
from skilluminati import commands, copy as sb_copy, paths, report, run, tools  # noqa: E402

API_PATH = PLUGIN_DIR / "dashboard" / "plugin_api.py"
SECRET_SENTINEL = "sk-SENTINEL_TOP_SECRET_9988776655"
PROMPT_SENTINEL = "PRIVATE_USER_CHAT_SNIPPET_DO_NOT_LEAK"
WIN_PATH_SENTINEL = r"C:\Users\secretperson\AppData\Local\hermes\skills\private\SKILL.md"
POSIX_PATH_SENTINEL = "/Users/secretperson/.hermes/skills/private/SKILL.md"


def _load_api():
    spec = importlib.util.spec_from_file_location("skilluminati_plugin_api_failures", API_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _db(path: Path, skill: str, n: int = 6) -> None:
    from tests.test_mine import MESSAGES_DDL, PROMPTS_DDL, SESSIONS_DDL, _Builder

    exists = path.is_file()
    conn = sqlite3.connect(path)
    try:
        if not exists:
            conn.executescript(SESSIONS_DDL + ";" + MESSAGES_DDL + ";" + PROMPTS_DDL + ";")
        for i in range(n):
            b = _Builder(conn, f"{skill}-s{i}", system_prompt="You are a helpful agent.")
            tag = hashlib.sha256(f"{skill}-{i}".encode()).hexdigest()
            b.user(f"Task {tag}").call("skill_view", name=skill).assistant("Done.")
        conn.commit()
    finally:
        conn.close()


class PluginLlmTrustError(RuntimeError):
    """Host trust gate refusal class name."""


class FailurePersistenceTests(R.HomeCase):
    def setUp(self):
        super().setUp()
        d = self.home / "skills" / "notes" / R.SKILL
        d.mkdir(parents=True)
        self.skill_md = d / "SKILL.md"
        self.skill_md.write_text(R.SKILL_MD, encoding="utf-8")
        _db(self.home / "state.db", R.SKILL, 6)

    def tearDown(self):
        run.wait_active(10)
        super().tearDown()

    def _runs_dir(self) -> Path:
        return self.home / "plugin-data" / "skilluminati" / "runs"

    def _assert_no_sentinels_anywhere(self, *extra_texts: str) -> None:
        data = self.home / "plugin-data" / "skilluminati"
        blobs = list(extra_texts)
        if data.exists():
            for p in data.rglob("*"):
                if p.is_file():
                    blobs.append(p.read_text(encoding="utf-8", errors="replace"))
        for text in blobs:
            for bad in (SECRET_SENTINEL, PROMPT_SENTINEL, WIN_PATH_SENTINEL, POSIX_PATH_SENTINEL, "secretperson"):
                self.assertNotIn(bad, text)

    def test_zero_call_failure_after_folder_creation_saves_failure_record_not_result_json(self):
        orig_new_run_dir = paths.new_run_dir

        def break_skill_after_dir(*args, **kwargs):
            out = orig_new_run_dir(*args, **kwargs)
            self.skill_md.unlink()
            return out

        llm = R.JudgeAlwaysWith()
        with mock.patch.object(paths, "new_run_dir", side_effect=break_skill_after_dir):
            out = self.h(R.FakeCtx(llm, surface="cli", home=self.home), R.SKILL)

        self.assertEqual(llm.calls, [])
        folders = list(self._runs_dir().iterdir())
        self.assertEqual(len(folders), 1)
        run_dir = folders[0]
        self.assertFalse((run_dir / "result.json").exists(), "must never fabricate result.json on failure")
        self.assertTrue((run_dir / "failure.json").is_file(), "must persist distinct failure.json")
        failure = json.loads((run_dir / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["attempted_calls"], 0)
        self.assertEqual(failure["stage"], "setup")
        self.assertTrue(failure["error_code"])
        self.assertTrue(failure["reason"])
        self.assertIn("failed", out.lower())

    def test_failure_after_one_fake_attempt_records_call_count_and_excludes_secrets(self):
        class FailOnSecondCall(R.JudgeAlwaysWith):
            def complete(self, messages, **kw):
                if len(self.calls) == 1:
                    raise PluginLlmTrustError(
                        f"denied {SECRET_SENTINEL} prompt={PROMPT_SENTINEL} at {WIN_PATH_SENTINEL} {POSIX_PATH_SENTINEL}"
                    )
                return super().complete(messages, **kw)

        llm = FailOnSecondCall()
        out = self.h(R.FakeCtx(llm, surface="cli", home=self.home), R.SKILL)
        self.assertEqual(len(llm.calls), 1)
        folders = list(self._runs_dir().iterdir())
        self.assertEqual(len(folders), 1)
        run_dir = folders[0]
        self.assertFalse((run_dir / "result.json").exists(), "must not fabricate result.json")
        self.assertTrue((run_dir / "failure.json").is_file())
        failure = json.loads((run_dir / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["attempted_calls"], 2)  # 1 completed + 1 attempted before failure
        self.assertIn(failure["stage"], ("replay", "judge"))
        self.assertEqual(failure["error_code"], "llm_trust_denied")

        last_out = run.last_command([R.SKILL])
        tool_out = tools.result({"skill": R.SKILL})
        api = _load_api()
        page_out = json.dumps(api.read_page(self.home))
        verdicts_out = json.dumps(api.read_verdicts(self.home))
        self._assert_no_sentinels_anywhere(out, last_out, tool_out, page_out, verdicts_out)

    def test_background_failure_persists_before_popup_edit_and_survives_popup_failure(self):
        observed_before_edit = []

        class BrokenEditCtx(R.FakeCtx):
            def __init__(self, *a, runs_dir: Path, **kw):
                super().__init__(*a, **kw)
                self.runs_dir = runs_dir

            def post_message(self, text):
                self.posted.append(text)

                def bad_edit(new_text):
                    self.posted.append(new_text)
                    if "failed" in new_text.lower():
                        files = list(self.runs_dir.glob("*/failure.json"))
                        observed_before_edit.append(len(files) == 1)
                        raise RuntimeError(f"popup transport broke {SECRET_SENTINEL}")

                return SimpleNamespace(ok=True, error=None, edit=bad_edit)

        class CrashAfterOne(R.JudgeAlwaysWith):
            def complete(self, messages, **kw):
                if len(self.calls) == 1:
                    raise PluginLlmTrustError(f"blocked {SECRET_SENTINEL} {WIN_PATH_SENTINEL}")
                return super().complete(messages, **kw)

        ctx = BrokenEditCtx(CrashAfterOne(), surface="desktop", home=self.home, runs_dir=self._runs_dir())
        with mock.patch.object(run, "announce", return_value=True):
            reply = self.h(ctx, R.SKILL)
            self.assertTrue(run.wait_active(15))

        self.assertTrue(reply.startswith(f"Bringing {R.SKILL} before the Owl"))
        self.assertEqual(observed_before_edit, [True], "failure.json must exist on disk BEFORE popup edit runs")
        self.assertIsNone(run.active_status())
        self.assertFalse((self.home / "plugin-data" / "skilluminati" / run.LIVE_FILE).exists())
        folders = list(self._runs_dir().iterdir())
        self.assertEqual(len(folders), 1)
        self.assertTrue((folders[0] / "failure.json").is_file())
        self.assertFalse((folders[0] / "result.json").exists())
        self._assert_no_sentinels_anywhere(*ctx.posted)

    def test_desktop_preflight_rejection_leaves_no_phantom_verdict_folder(self):
        self.skill_md.unlink()  # history exists in state.db, but installed SKILL.md is gone
        posted = []

        class DesktopCtx(R.FakeCtx):
            def post_message(self, text):
                posted.append(text)
                return SimpleNamespace(ok=True, error=None, edit=lambda t: posted.append(t))

        ctx = DesktopCtx(R.JudgeAlwaysWith(), surface="desktop", home=self.home)
        with mock.patch.object(run, "announce", return_value=True):
            self.h(ctx, R.SKILL)
            self.assertTrue(run.wait_active(15))

        self.assertEqual(list(self._runs_dir().iterdir()) if self._runs_dir().exists() else [], [])
        self.assertTrue(any("not found" in p.lower() or "nothing was run" in p.lower() for p in posted), posted)


class ConsistentStatusSemanticsTests(R.HomeCase):
    def test_completed_failed_and_abandoned_controls_stay_distinct_across_surfaces(self):
        # 1. Produce a real completed run for R.SKILL.
        d_skill = self.home / "skills" / "notes" / R.SKILL
        d_skill.mkdir(parents=True)
        (d_skill / "SKILL.md").write_text(R.SKILL_MD, encoding="utf-8")
        _db(self.home / "state.db", R.SKILL, 6)
        self.h(R.FakeCtx(R.JudgeAlwaysWith(), surface="cli", home=self.home), R.SKILL)

        # 2. Produce a real failed run for a second skill ("broken-skill").
        broken_dir = self.home / "skills" / "notes" / "broken-skill"
        broken_dir.mkdir(parents=True)
        broken_md = broken_dir / "SKILL.md"
        broken_md.write_text("---\nname: broken-skill\ndescription: Use when testing failure.\n---\nBody.\n", encoding="utf-8")
        _db(self.home / "state.db", "broken-skill", 6)

        orig_new_run_dir = paths.new_run_dir

        def vanish_broken(*args, **kwargs):
            out = orig_new_run_dir(*args, **kwargs)
            broken_md.unlink()
            return out

        with mock.patch.object(paths, "new_run_dir", side_effect=vanish_broken):
            self.h(R.FakeCtx(R.JudgeAlwaysWith(), surface="cli", home=self.home), "broken-skill")

        runs = self.home / "plugin-data" / "skilluminati" / "runs"
        completed_dir = next(d for d in runs.iterdir() if d.name.endswith(f"-verdict-{R.SKILL}"))
        failed_dir = next(d for d in runs.iterdir() if d.name.endswith("-verdict-broken-skill"))

        # 3. Create an abandoned stale run folder (no result.json, no failure.json, no [stop]).
        abandoned_dir = runs / "20261128-010000-verdict-abandoned-skill"
        abandoned_dir.mkdir(parents=True)
        (abandoned_dir / "progress.log").write_text("[plan] abandoned-skill: 6 tasks\n", encoding="utf-8")
        (abandoned_dir / "calls.jsonl").write_text("", encoding="utf-8")

        old = time.time() - 3600
        for folder in (completed_dir, failed_dir, abandoned_dir):
            for f in folder.iterdir():
                os.utime(f, (old, old))

        # Stale recovery: ONLY abandoned_dir is marked interrupted; failed_dir keeps its failure state!
        marked = report.mark_interrupted(runs)
        self.assertEqual(marked, [abandoned_dir])
        self.assertFalse((failed_dir / "NOTE.txt").exists(), "failed run must NEVER be relabeled as Hermes stop")
        self.assertNotIn(sb_copy.INTERRUPTED_STOP, (failed_dir / "progress.log").read_text(encoding="utf-8"))
        self.assertTrue((abandoned_dir / "NOTE.txt").is_file())

        # Status helper agrees across all three.
        self.assertEqual(report.run_status(completed_dir), "completed")
        self.assertEqual(report.run_status(failed_dir), "failed")
        self.assertEqual(report.run_status(abandoned_dir), "interrupted")
        self.assertIsNone(report.running(runs))

        # Command & tool surface:
        self.assertIn("Enlightened", run.last_command([R.SKILL]))
        last_failed = run.last_command(["broken-skill"])
        self.assertIn("failed", last_failed.lower())
        self.assertNotIn("No finished Skilluminati run", last_failed)

        tool_completed = json.loads(tools.result({"skill": R.SKILL}))
        self.assertEqual(tool_completed.get("status"), "completed")
        tool_failed = json.loads(tools.result({"skill": "broken-skill"}))
        self.assertTrue(tool_failed["found"])
        self.assertEqual(tool_failed.get("status"), "failed")
        self.assertIn("failed", tool_failed["report"].lower())

        # Desktop API surface:
        api = _load_api()
        page = api.read_page(self.home)
        by_res = {r["skill"]: r for r in page["results"]}
        self.assertEqual(by_res[R.SKILL]["status"], "completed")
        by_fail = {f["skill"]: f for f in page.get("failures", [])}
        self.assertIn("broken-skill", by_fail)
        self.assertEqual(by_fail["broken-skill"]["status"], "failed")
        self.assertEqual(by_fail["broken-skill"]["attempted_calls"], 0)


if __name__ == "__main__":
    unittest.main()
