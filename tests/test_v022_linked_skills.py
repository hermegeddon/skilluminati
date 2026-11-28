"""Regression tests for skilluminati-6xi.1:
Resolve the exact linked Hermes skill, preflight verdict runs before task writes/calls,
audit verdict-path skill readers, and keep fallback walking safe against cycles and subtrees.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
PLUGIN_DIR = REPO / "plugin"
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from tests import test_run as R  # noqa: E402
from skilluminati import commands, cost, evidence, mine, packs, paths, realrun, report, run, tools  # noqa: E402

API_PATH = PLUGIN_DIR / "dashboard" / "plugin_api.py"


def _load_api():
    spec = importlib.util.spec_from_file_location("skilluminati_plugin_api_linked", API_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_dir_link(link_path: Path, target_dir: Path, *, junction: bool = False) -> str:
    """Create a directory symlink (or NTFS junction on Windows when requested). Never skips on Windows."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if junction and os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
        return "junction"
    os.symlink(str(target_dir), str(link_path), target_is_directory=True)
    return "symlink"


def _write_skill(skill_dir: Path, name: str, description: str = "Use when testing linked skills.", body: str = "Always list owners first.") -> Path:
    skill_dir.mkdir(parents=True, exist_ok=True)
    md = skill_dir / "SKILL.md"
    md.write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}\n", encoding="utf-8")
    return md


def _history_db(path: Path, skill: str, n: int, *, leak_body: str | None = None) -> None:
    from tests.test_mine_frozen import MESSAGES_DDL, PROMPTS_DDL, SESSIONS_DDL, _Builder

    exists = path.is_file()
    conn = sqlite3.connect(path)
    try:
        if not exists:
            conn.executescript(SESSIONS_DDL + ";" + MESSAGES_DDL + ";" + PROMPTS_DDL + ";")
        for i in range(n):
            b = _Builder(conn, f"{skill}-s{i}", system_prompt="You are a helpful agent.")
            tag = hashlib.sha256(f"{skill}-{i}".encode()).hexdigest()
            b.user(f"Handle request {tag}")
            if leak_body and i == 0:
                b.call("read_file", leak_body, path="x.md")
            b.call("skill_view", "loaded", name=skill)
            b.assistant("Done.")
        conn.commit()
    finally:
        conn.close()


class LinkedSkillVerdictTests(R.HomeCase):
    def setUp(self):
        super().setUp()
        self.shared_root = Path(tempfile.mkdtemp(prefix="skilluminati-shared-lib-"))
        evidence.clear_cache()

    def tearDown(self):
        run.wait_active(10)
        shutil.rmtree(self.shared_root, ignore_errors=True)
        super().tearDown()

    def test_symlinked_skill_runs_verdict_end_to_end_and_tracks_changes(self):
        target = self.shared_root / "hermes-agent"
        md = _write_skill(
            target,
            "hermes-agent",
            description="Use when configuring or extending Hermes Agent.",
            body="Always list owners first.",
        )
        link = self.home / "skills" / "autonomous-ai-agents" / "hermes-agent"
        _make_dir_link(link, target)
        self.assertTrue(link.is_symlink())

        _history_db(self.home / "state.db", "hermes-agent", 6)
        llm = R.JudgeAlwaysWith()
        out = self.h(R.FakeCtx(llm, surface="cli", home=self.home), "hermes-agent")
        self.assertIn("hermes-agent: Enlightened (Probable).", out)
        self.assertEqual(len(llm.calls), 40)
        self.assertTrue(any("Always list owners first." in json.dumps(m) for m, _ in llm.calls))
        # Relative skill path only: neither HERMES_HOME nor external shared_root leaks into prompts.
        for messages, _ in llm.calls:
            blob = json.dumps(messages)
            self.assertNotIn(str(self.home), blob)
            self.assertNotIn(str(self.shared_root), blob)

        # Show-time Skill changed flag must also see edits through the linked skill directory.
        md.write_bytes(md.read_bytes() + b"\nExtra rule.\n")
        evidence.clear_cache()
        self.assertIn(R.commands.sb_copy.FLAG_SKILL_CHANGED, run.last_command(["hermes-agent"]))
        api = _load_api()
        page_row = api.read_page(self.home)["results"][0]
        self.assertTrue(page_row["skill_changed"])

    @unittest.skipUnless(os.name == "nt", "NTFS junctions are Windows-specific")
    def test_windows_junction_skill_resolves_and_runs_verdict(self):
        target = self.shared_root / "junction-skill"
        _write_skill(target, "junction-skill", body="Always list owners first.")
        link = self.home / "skills" / "ops" / "junction-skill"
        _make_dir_link(link, target, junction=True)
        self.assertTrue(link.is_junction())

        _history_db(self.home / "state.db", "junction-skill", 6)
        llm = R.JudgeAlwaysWith()
        out = self.h(R.FakeCtx(llm, surface="cli", home=self.home), "junction-skill")
        self.assertIn("junction-skill: Enlightened", out)

    def test_other_verdict_readers_see_linked_skills_consistently(self):
        target = self.shared_root / "linked-heavy"
        unique_body = "UNIQUE_LINKED_SKILL_BODY_LINE_FOR_LEAK_CHECK\n" + ("word " * 300)
        _write_skill(target, "linked-heavy", description="Use when checking heavy and leak.", body=unique_body)
        _write_skill(self.home / "skills" / "plain-small-a", "plain-small-a", body="short")
        _write_skill(self.home / "skills" / "plain-small-b", "plain-small-b", body="short")
        _make_dir_link(self.home / "skills" / "cat" / "linked-heavy", target)

        est = {s["name"]: s for s in cost.estimate(skills_dir=self.home / "skills", disabled=[])["skills"]}
        self.assertIn("linked-heavy", est)
        self.assertIn("plain-small-a", est)
        flags = cost.heavy_flags({name: row["load_tokens"] for name, row in est.items()})
        self.assertTrue(flags["linked-heavy"]["flag"])

        api = _load_api()
        api._skills_cache.clear()
        listed = [s["name"] for s in api.installed_skills(self.home)]
        self.assertIn("linked-heavy", listed)

        # mine.py must recognize the linked skill as known and drop a turn that leaked its body.
        _history_db(self.home / "state.db", "linked-heavy", 3, leak_body=unique_body)
        picked, counts = mine.find_tasks_for_run("linked-heavy", self.home / "state.db", self.home / "skills")
        self.assertEqual(counts["uses"], 3)
        self.assertEqual(counts["eligible"], 2, "turn 0 leaked the linked skill body and must be dropped")
        self.assertTrue(all(t["skill_known"] for t in picked))


class FallbackWalkerSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="skilluminati-walk-"))
        self.skills = self.tmp / "skills"
        self.skills.mkdir()
        self.ext = self.tmp / "external"
        self.ext.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_broken_link_cycle_and_unrelated_subtree_are_not_recursively_scanned(self):
        _write_skill(self.skills / "cat" / "ordinary", "ordinary-skill", body="ordinary body")
        # Direct linked skill directory: exposed.
        direct_target = self.ext / "direct-linked"
        _write_skill(direct_target, "direct-linked", body="direct linked body")
        _make_dir_link(self.skills / "cat" / "direct-linked", direct_target)
        # Broken symlink: ignored without raising.
        os.symlink(str(self.tmp / "does-not-exist"), str(self.skills / "broken-link"), target_is_directory=True)
        # Directory cycle back to skills root: must not recurse infinitely.
        _make_dir_link(self.skills / "cat" / "cycle-root", self.skills)
        # Unrelated linked subtree with nested SKILL.md (no direct SKILL.md at link root): must NOT be exposed.
        unrelated = self.ext / "unrelated-workspace"
        _write_skill(unrelated / "nested" / "secret-skill", "secret-nested-skill", body="should never be exposed")
        _make_dir_link(self.skills / "unrelated-link", unrelated)
        if os.name == "nt":
            # On Windows Python 3.14, Path.rglob recurses into NTFS junctions; verify junction cycle & subtree safety too.
            _make_dir_link(self.skills / "cat" / "junction-cycle", self.skills, junction=True)
            _make_dir_link(self.skills / "unrelated-junction", unrelated, junction=True)

        self.assertIsNotNone(realrun.find_skill_file(self.skills, "ordinary-skill"))
        self.assertIsNotNone(realrun.find_skill_file(self.skills, "direct-linked"))
        self.assertIsNone(realrun.find_skill_file(self.skills, "secret-nested-skill"))
        scanned_names = {s["name"] for s in cost.scan_skills(self.skills)}
        self.assertEqual(scanned_names, {"ordinary-skill", "direct-linked"})

    def test_exact_name_and_duplicate_precedence_are_deterministic(self):
        root1 = self.tmp / "root1"
        root2 = self.tmp / "root2"
        # Folder name differs from frontmatter name: folder name must not match a different skill.
        _write_skill(root1 / "wrong-name", "declared-only", body="declared")
        self.assertIsNone(realrun.find_skill_file(root1, "wrong-name"))
        self.assertIsNotNone(realrun.find_skill_file(root1, "declared-only"))

        # Duplicate across roots: earlier root in configured precedence wins.
        p1 = _write_skill(root1 / "cat" / "dup", "dup-skill", body="from root1")
        _write_skill(root2 / "dup", "dup-skill", body="from root2")
        fake = types.ModuleType("agent.skill_utils")
        fake.get_all_skills_dirs = lambda: [root1, root2]
        with mock.patch.dict(sys.modules, {"agent": types.ModuleType("agent"), "agent.skill_utils": fake}):
            self.assertEqual(realrun.skill_home("dup-skill"), root1)
            self.assertEqual(realrun.find_skill_file(realrun.skill_home("dup-skill"), "dup-skill"), p1)


class HostResolverAuthorityTests(R.HomeCase):
    def _fake_host_modules(self, *, locate_fn, roots=None, path_err=None, refusal=None):
        roots = roots if roots is not None else [(1, self.home / "skills")]
        st = types.ModuleType("tools.skills_tool")
        st.skill_lookup_path_error = lambda name: path_err
        st.skill_search_dirs = lambda: (roots, self.home / "skills")
        st.locate_skill = locate_fn
        tools_pkg = types.ModuleType("tools")
        tools_pkg.skills_tool = st
        htp = types.ModuleType("tools.hosted_tool_policy")
        htp.host_feature_refusal = lambda feat, fn: refusal
        tools_pkg.hosted_tool_policy = htp
        return {"tools": tools_pkg, "tools.skills_tool": st, "tools.hosted_tool_policy": htp}

    def test_never_falls_back_after_authoritative_miss_ambiguity_or_denial(self):
        # Put a valid skill on disk under HERMES_HOME/skills so a forbidden fallback would find it!
        _write_skill(self.home / "skills" / R.SKILL, R.SKILL, body="Always list owners first.")
        _history_db(self.home / "state.db", R.SKILL, 6)

        cases = [
            ("miss", lambda n, lc, r: (json.dumps({"success": False, "error": f"Skill '{n}' not found."}), None, None), None, None),
            ("ambiguous", lambda n, lc, r: (json.dumps({"success": False, "error": f"Ambiguous skill name '{n}': 2 matches"}), None, None), None, None),
            ("quarantined", lambda n, lc, r: (json.dumps({"success": False, "error": f"Project skill '{n}' is quarantined: dangerous"}), None, None), None, None),
            ("path_denied", lambda n, lc, r: (None, None, None), "Skill name cannot contain '..' path traversal components.", None),
            ("feature_denied", lambda n, lc, r: (None, None, None), None, "Skills are disabled in this hosted environment."),
        ]
        for label, locate_fn, path_err, refusal in cases:
            with self.subTest(label):
                llm = R.JudgeAlwaysWith()
                mods = self._fake_host_modules(locate_fn=locate_fn, path_err=path_err, refusal=refusal)
                with mock.patch.dict(sys.modules, mods):
                    out = self.h(R.FakeCtx(llm, surface="cli", home=self.home), R.SKILL)
                self.assertEqual(llm.calls, [], f"{label}: must make zero model calls")
                runs_dir = self.home / "plugin-data" / "skilluminati" / "runs"
                self.assertEqual(list(runs_dir.iterdir()) if runs_dir.exists() else [], [], f"{label}: no run folder")
                self.assertIn("Nothing was run", out)

    def test_uses_host_resolver_precedence_and_profile_scope(self):
        proj_root = Path(tempfile.mkdtemp(prefix="skilluminati-proj-"))
        self.addCleanup(lambda: shutil.rmtree(proj_root, ignore_errors=True))
        proj_md = _write_skill(
            proj_root / R.SKILL,
            R.SKILL,
            description="Use when testing project override.",
            body="PROJECT_TIER_MARKER_TEXT Always list owners first.",
        )
        _write_skill(
            self.home / "skills" / R.SKILL,
            R.SKILL,
            description="Use when testing local copy.",
            body="LOCAL_TIER_MARKER_TEXT",
        )
        _history_db(self.home / "state.db", R.SKILL, 6)
        llm = R.JudgeAlwaysWith()
        mods = self._fake_host_modules(
            locate_fn=lambda n, lc, r: (None, proj_md.parent, proj_md),
            roots=[(0, proj_root), (1, self.home / "skills")],
        )
        with mock.patch.dict(sys.modules, mods):
            out = self.h(R.FakeCtx(llm, surface="cli", home=self.home), R.SKILL)
        self.assertIn("Enlightened", out)
        sent = json.dumps([m for m, _ in llm.calls])
        self.assertIn("PROJECT_TIER_MARKER_TEXT", sent)
        self.assertNotIn("LOCAL_TIER_MARKER_TEXT", sent)


class PreflightAndPackIsolationTests(R.HomeCase):
    def test_missing_non_pack_skill_preflights_before_history_mining_and_writes_no_files(self):
        _history_db(self.home / "state.db", "vanished-skill", 8)
        llm = R.JudgeAlwaysWith()
        with mock.patch.object(run, "find_tasks", wraps=run.find_tasks) as spy_find:
            out = self.h(R.FakeCtx(llm, surface="cli", home=self.home), "vanished-skill")
        self.assertEqual(spy_find.call_count, 0, "installed-only skill must preflight before mining state.db")
        self.assertEqual(llm.calls, [])
        runs_dir = self.home / "plugin-data" / "skilluminati" / "runs"
        self.assertEqual(list(runs_dir.iterdir()) if runs_dir.exists() else [], [])
        self.assertIn("Nothing was run", out)

    def test_missing_pack_eligible_skill_with_full_history_writes_no_task_files_or_calls(self):
        # Exact 2026-11-28 shape: hermes-agent has >= 6 history uses (so source='history'), but installed skill is missing.
        _history_db(self.home / "state.db", "hermes-agent", 8)
        llm = R.JudgeAlwaysWith()
        out = self.h(R.FakeCtx(llm, surface="cli", home=self.home), "hermes-agent")
        self.assertEqual(llm.calls, [])
        runs_dir = self.home / "plugin-data" / "skilluminati" / "runs"
        self.assertEqual(list(runs_dir.iterdir()) if runs_dir.exists() else [], [], "must not write tasks.jsonl before failing")
        self.assertIn("Nothing was run", out)

    def test_pack_and_installed_use_their_own_distinct_skill_bytes(self):
        # Install systematic-debugging locally with distinct custom marker text.
        installed_md = _write_skill(
            self.home / "skills" / "systematic-debugging",
            "systematic-debugging",
            description="Use when debugging systematically.",
            body="INSTALLED_CUSTOM_DEBUG_MARKER Always list owners first.",
        )
        pack_text = packs.skill_text("systematic-debugging")
        self.assertNotIn("INSTALLED_CUSTOM_DEBUG_MARKER", pack_text)

        # With 0 history uses, auto falls back to pack and MUST evaluate the packaged SKILL.md, not installed_md.
        llm_pack = R.JudgeAlwaysWith()
        self.h(R.FakeCtx(llm_pack, surface="cli", home=self.home), "systematic-debugging")
        sent_pack = json.dumps([m for m, _ in llm_pack.calls])
        self.assertNotIn("INSTALLED_CUSTOM_DEBUG_MARKER", sent_pack)

        # With 6 history uses, auto uses history and MUST evaluate installed_md, not the pack copy.
        _history_db(self.home / "state.db", "systematic-debugging", 6)
        llm_hist = R.JudgeAlwaysWith()
        self.h(R.FakeCtx(llm_hist, surface="cli", home=self.home), "systematic-debugging")
        sent_hist = json.dumps([m for m, _ in llm_hist.calls])
        self.assertIn("INSTALLED_CUSTOM_DEBUG_MARKER", sent_hist)
        result_dir = report.find_run(skill="systematic-debugging", runs_dir=self.home / "plugin-data" / "skilluminati" / "runs")
        res = json.loads((result_dir / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(
            res["per_skill"]["systematic-debugging"]["skill_sha256"],
            hashlib.sha256(installed_md.read_bytes()).hexdigest(),
        )

    def test_unreadable_selected_file_fails_rather_than_silently_reselecting_another_copy(self):
        root1 = self.home / "skills"
        root2 = Path(tempfile.mkdtemp(prefix="skilluminati-fallback-root-"))
        self.addCleanup(lambda: shutil.rmtree(root2, ignore_errors=True))
        selected = _write_skill(root1 / R.SKILL, R.SKILL, body="SELECTED_PRIMARY_COPY Always list owners first.")
        _write_skill(root2 / R.SKILL, R.SKILL, body="SILENT_FALLBACK_COPY Always list owners first.")
        _history_db(self.home / "state.db", R.SKILL, 6)

        fake = types.ModuleType("agent.skill_utils")
        fake.get_all_skills_dirs = lambda: [root1, root2]
        orig_new_run_dir = paths.new_run_dir

        def vanish_after_folder(*args, **kwargs):
            out = orig_new_run_dir(*args, **kwargs)
            selected.unlink()  # becomes unreadable after preflight selected it
            return out

        llm = R.JudgeAlwaysWith()
        with mock.patch.dict(sys.modules, {"agent": types.ModuleType("agent"), "agent.skill_utils": fake}), \
                mock.patch.object(paths, "new_run_dir", side_effect=vanish_after_folder):
            out = self.h(R.FakeCtx(llm, surface="cli", home=self.home), R.SKILL)
        self.assertEqual(llm.calls, [], "must not silently reselect SILENT_FALLBACK_COPY")
        self.assertNotIn("Enlightened", out)


if __name__ == "__main__":
    unittest.main()
