"""Regression tests for skilluminati-iix:
1. Propagate Python contextvars across RealRunner's ThreadPoolExecutor workers (workers=1 and workers>1).
2. Fail fast into failure.json (never 0/0/0 Unproven) on systemic Hermes host/scope/auth errors across
   both in-process and plugins.isolation=host wire shapes, while preserving UsageLimit on 429s and
   per-call CallRecord(ok=False) on transient transport errors.
3. Prevent multi-worker StopRequested from shadowing RunFailure and cancel queued worker tasks.
4. Propagate RunFailure and unexpected product errors out of SelfTest into sanitized failure.json.
5. Guard verdict and selftest runs against saving 0/0/0 Unproven results when all provider/judge calls
   throw exceptions, while preserving EmptyAnswer (Tool-driven) and RunStop partial results.
6. Isolate evidence.live_skill_sha256 cache entries per HERMES_HOME under multiplexing.
"""

from __future__ import annotations

import contextvars
import dataclasses
import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
PLUGIN_DIR = REPO / "plugin"
if str(PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(PLUGIN_DIR))

from tests import test_realrun as TR  # noqa: E402
from tests import test_run as R  # noqa: E402
from skilluminati import copy as sb_copy, evidence, llm as sb_llm, realrun, report, run, tools  # noqa: E402

API_PATH = PLUGIN_DIR / "dashboard" / "plugin_api.py"
SECRET_SENTINEL = "sk-MULTIPLEX_SECRET_SENTINEL_11223344"
PROMPT_SENTINEL = "PRIVATE_MULTIPLEX_PROMPT_DO_NOT_ECHO"
WIN_PATH_SENTINEL = r"C:\Users\secretmux\AppData\Local\hermes\profiles\work\.env"

_PROFILE_SECRET_SCOPE: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "test_hermes_profile_secret_scope", default=None
)


def _load_api():
    spec = importlib.util.spec_from_file_location("skilluminati_plugin_api_multiplex", API_PATH)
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
            b = _Builder(conn, f"{skill}-mux-{i}", system_prompt="You are a helpful agent.")
            tag = hashlib.sha256(f"{skill}-mux-{i}".encode()).hexdigest()
            b.user(f"Task {tag}").call("skill_view", name=skill).assistant("Done.")
        conn.commit()
    finally:
        conn.close()


class UnscopedSecretError(RuntimeError):
    """Matches agent.secret_scope.UnscopedSecretError."""


class AuthError(RuntimeError):
    """Matches hermes_cli.auth_constants.AuthError."""

    def __init__(self, message: str, *, code: str = "relogin_required", relogin_required: bool = True) -> None:
        super().__init__(message)
        self.code = code
        self.relogin_required = relogin_required


class PluginHostError(RuntimeError):
    """Matches hermes_cli.plugin_host_wire.PluginHostError."""

    def __init__(self, type_name: str, message: str) -> None:
        super().__init__(f"{type_name}: {message}" if type_name else message)
        self.type_name = type_name
        self.remote_message = message


class PluginHostUnavailable(RuntimeError):
    """Matches hermes_cli.plugin_host_wire.PluginHostUnavailable."""


class ScopedJudgeAlwaysWith(R.JudgeAlwaysWith):
    """Fails closed with UnscopedSecretError when multiplex_active is True and no ContextVar scope is bound."""

    def __init__(self, *, multiplex_active: bool = True, required_key: str = "OPENAI_API_KEY") -> None:
        super().__init__()
        self.multiplex_active = multiplex_active
        self.required_key = required_key
        self.attempts = 0

    def complete(self, messages, **kw):
        self.attempts += 1
        if self.multiplex_active:
            scope = _PROFILE_SECRET_SCOPE.get()
            if scope is None or not scope.get(self.required_key):
                raise UnscopedSecretError(
                    f"Hermes could not read {self.required_key}: {SECRET_SENTINEL} {PROMPT_SENTINEL} {WIN_PATH_SENTINEL}"
                )
        return super().complete(messages, **kw)


class _BaseMultiplexCase(R.HomeCase):
    def setUp(self):
        super().setUp()
        d = self.home / "skills" / "notes" / R.SKILL
        d.mkdir(parents=True)
        self.skill_md = d / "SKILL.md"
        self.skill_md.write_text(R.SKILL_MD, encoding="utf-8")
        _db(self.home / "state.db", R.SKILL, 6)

    def tearDown(self):
        run.wait_active(10)
        evidence.clear_cache()
        super().tearDown()

    def _runs_dir(self) -> Path:
        return self.home / "plugin-data" / "skilluminati" / "runs"

    def _assert_no_sentinels(self, *extra: str) -> None:
        data = self.home / "plugin-data" / "skilluminati"
        blobs = list(extra)
        if data.exists():
            for p in data.rglob("*"):
                if p.is_file():
                    blobs.append(p.read_text(encoding="utf-8", errors="replace"))
        for text in blobs:
            for bad in (SECRET_SENTINEL, PROMPT_SENTINEL, WIN_PATH_SENTINEL, "secretmux"):
                self.assertNotIn(bad, text)


class MultiplexScopeTests(_BaseMultiplexCase):
    def test_verdict_background_and_multiworker_propagate_contextvars_to_llm(self):
        llm = ScopedJudgeAlwaysWith(multiplex_active=True)
        posted: list[str] = []

        class DesktopCtx(R.FakeCtx):
            def post_message(self, text):
                posted.append(text)
                return SimpleNamespace(ok=True, error=None, edit=lambda t: posted.append(t))

        ctx = DesktopCtx(llm, surface="desktop", home=self.home)
        token = _PROFILE_SECRET_SCOPE.set({"OPENAI_API_KEY": "scoped-profile-token"})
        try:
            with mock.patch.object(run, "announce", return_value=True):
                reply = self.h(ctx, R.SKILL)
        finally:
            # Simulate gateway/session_commands.py exiting `with _profile_runtime_scope(home):`
            # immediately after the background slash command returns its start line!
            _PROFILE_SECRET_SCOPE.reset(token)

        self.assertTrue(reply.startswith(f"Bringing {R.SKILL} before the Owl"))
        self.assertTrue(run.wait_active(15))
        folders = list(self._runs_dir().iterdir())
        self.assertEqual(len(folders), 1)
        run_dir = folders[0]
        self.assertFalse((run_dir / "failure.json").exists())
        self.assertTrue((run_dir / "result.json").is_file())
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        summary = result["per_skill"][R.SKILL]
        self.assertEqual(summary["n_errors"], 0)
        self.assertGreater(summary["combined"]["wins"], 0)
        self.assertEqual(result["totals"]["ok"], len(llm.calls))


class MultiWorkerContextVarTests(unittest.TestCase):
    setUp = TR.EndToEnd.setUp
    tearDown = TR.EndToEnd.tearDown

    def test_multiworker_realrunner_clones_contextvars_without_reentry_collision(self):
        class ScopedFakeLlm(TR.FakeLlm):
            def complete(self, messages, **kw):
                scope = _PROFILE_SECRET_SCOPE.get()
                if not scope or scope.get("KEY") != "ok":
                    raise UnscopedSecretError("worker lost ContextVar")
                return super().complete(messages, **kw)

        cfg = dataclasses.replace(self.cfg, workers=3)
        token = _PROFILE_SECRET_SCOPE.set({"KEY": "ok"})
        try:
            res = realrun.RealRunner(ScopedFakeLlm(), cfg, log=lambda s: None).run()
        finally:
            _PROFILE_SECRET_SCOPE.reset(token)

        self.assertEqual(res["per_skill"][TR.SKILL_A]["n_errors"], 0)
        self.assertGreater(res["totals"]["ok"], 0)

    def test_multiworker_run_failure_is_not_shadowed_by_stop_requested_and_cancels_queue(self):
        first_call_entered = threading.Event()
        second_worker_failed = threading.Event()

        class RacingFailLlm(TR.FakeLlm):
            def __init__(self):
                super().__init__()
                self._lock = threading.Lock()
                self.n = 0

            def complete(self, messages, **kw):
                with self._lock:
                    self.n += 1
                    idx = self.n
                if idx == 1:
                    first_call_entered.set()
                    second_worker_failed.wait(timeout=3.0)
                    return super().complete(messages, **kw)
                if idx == 2:
                    first_call_entered.wait(timeout=3.0)
                    try:
                        raise UnscopedSecretError(f"unscoped {SECRET_SENTINEL}")
                    finally:
                        second_worker_failed.set()
                return super().complete(messages, **kw)

        guard = sb_llm.CommandGuard(RacingFailLlm(), cap=100)
        cfg = dataclasses.replace(self.cfg, workers=2)
        rr = realrun.RealRunner(guard, cfg, log=lambda s: None)
        with self.assertRaises(sb_llm.RunFailure) as cm:
            rr.run()
        self.assertEqual(cm.exception.error_code, "llm_scope_error")
        # Only the 2 concurrent in-flight calls ran; worker 1's second arm hit guard.fatal (not StopRequested)
        # and queued tasks were cancelled without incrementing guard.used!
        self.assertEqual(guard.used, 2)


class HostAuthAndWireFailureTests(_BaseMultiplexCase):
    def test_unscoped_secret_error_fails_fast_into_failure_json_without_unproven_verdict(self):
        llm = ScopedJudgeAlwaysWith(multiplex_active=True)  # NO scope bound!
        out = self.h(R.FakeCtx(llm, surface="cli", home=self.home), R.SKILL)

        self.assertEqual(llm.attempts, 1, "must halt on call 1 instead of running all 32 doomed calls")
        folders = list(self._runs_dir().iterdir())
        self.assertEqual(len(folders), 1)
        run_dir = folders[0]
        self.assertFalse((run_dir / "result.json").exists())
        self.assertFalse(paths_verdicts := (self.home / "plugin-data" / "skilluminati" / "verdicts.json").exists())
        self.assertFalse(paths_verdicts)
        failure = json.loads((run_dir / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(failure["status"], "failed")
        self.assertEqual(failure["error_code"], "llm_scope_error")
        self.assertEqual(failure["error_type"], "UnscopedSecretError")
        self.assertEqual(failure["stage"], "replay")
        self.assertEqual(failure["attempted_calls"], 1)

        api = _load_api()
        page = api.read_page(self.home)
        self.assertEqual(page["results"], [])
        self.assertEqual(len(page["failures"]), 1)
        self.assertEqual(page["failures"][0]["error_code"], "llm_scope_error")
        self._assert_no_sentinels(
            out,
            run.last_command([R.SKILL]),
            tools.result({"skill": R.SKILL}),
            json.dumps(page),
            json.dumps(api.read_verdicts(self.home)),
        )

    def test_host_isolated_wire_exceptions_and_rate_limit_precedence(self):
        # 1. plugins.isolation=host wire shapes that MUST fail fast via RunFailure:
        wire_cases = [
            (PermissionError(f"PluginLlmTrustError: denied {SECRET_SENTINEL}"), "llm_trust_denied", "PluginLlmTrustError"),
            (PluginHostError("UnscopedSecretError", f"no scope {SECRET_SENTINEL}"), "llm_scope_error", "UnscopedSecretError"),
            (PluginHostUnavailable(f"pipe closed {WIN_PATH_SENTINEL}"), "llm_scope_error", "PluginHostUnavailable"),
            (PluginHostError("AuxiliaryClientUnavailable", f"no provider key {SECRET_SENTINEL}"), "llm_auth_failed", "AuxiliaryClientUnavailable"),
            (AuthError(f"oauth expired {SECRET_SENTINEL}", code="relogin_required", relogin_required=True), "llm_auth_failed", "AuthError"),
        ]
        for exc, expected_code, expected_type in wire_cases:
            with self.subTest(exc=repr(exc)):
                inner = mock.Mock()
                inner.complete.side_effect = exc
                g = sb_llm.CommandGuard(inner, cap=10)
                with self.assertRaises(sb_llm.RunFailure) as cm:
                    sb_llm.complete(g, [{"role": "user", "content": "hi"}])
                self.assertEqual(cm.exception.error_code, expected_code)
                self.assertIs(g.fatal, cm.exception)
                code, safe_type, _reason = run.classify_failure(cm.exception, skill=R.SKILL, stage="replay")
                self.assertEqual(code, expected_code)
                _, direct_type, _ = run.classify_failure(exc, skill=R.SKILL, stage="replay")
                self.assertEqual(direct_type, expected_type)

        # 2. Rate-limit AuthError / AuxiliaryClientUnavailable MUST stay UsageLimit (RunStop), NOT RunFailure:
        for rl_exc in (
            AuthError("Codex pool cooling down", code="codex_rate_limited", relogin_required=False),
            PluginHostError("AuxiliaryClientUnavailable", "All credentials in 429 rate limit cooldown"),
        ):
            with self.subTest(rate_limit=repr(rl_exc)):
                inner = mock.Mock()
                inner.complete.side_effect = rl_exc
                g = sb_llm.CommandGuard(inner, cap=10)
                with self.assertRaises(sb_llm.UsageLimit):
                    sb_llm.complete(g, [{"role": "user", "content": "hi"}])
                self.assertIsNone(g.fatal)
                self.assertTrue(g.stop.is_set())

        # 3. Transient PluginHostError (e.g. APIConnectionError) MUST remain a per-call CallRecord(ok=False):
        inner = mock.Mock()
        inner.complete.side_effect = [
            PluginHostError("APIConnectionError", "connection reset"),
            SimpleNamespace(text="ok", model="m", provider="p", usage=SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2, cache_read_tokens=0)),
        ]
        g = sb_llm.CommandGuard(inner, cap=10)
        r1 = sb_llm.complete(g, [{"role": "user", "content": "1"}])
        r2 = sb_llm.complete(g, [{"role": "user", "content": "2"}])
        self.assertFalse(r1.ok)
        self.assertTrue(r2.ok)
        self.assertFalse(g.stop.is_set())

    def test_selftest_propagates_run_failure_to_failure_json_without_raw_exception_leak(self):
        from skilluminati import selftest as st

        for label, patch_target, exc, expected_code in (
            ("llm_scope", None, UnscopedSecretError(f"selftest secret {SECRET_SENTINEL}"), "llm_scope_error"),
            ("disk_io", "_hashes", OSError(f"selftest disk {WIN_PATH_SENTINEL}"), "io_error"),
        ):
            with self.subTest(case=label):
                for d in list(self._runs_dir().iterdir()) if self._runs_dir().exists() else []:
                    for f in d.rglob("*"):
                        if f.is_file():
                            f.unlink()
                    d.rmdir()
                inner = R.JudgeAlwaysWith()
                if patch_target is None:
                    inner.complete = mock.Mock(side_effect=exc)
                    out = run.run_selftest(R.FakeCtx(inner, surface="cli", home=self.home), [])
                else:
                    with mock.patch.object(st.SelfTest, patch_target, side_effect=exc):
                        out = run.run_selftest(R.FakeCtx(inner, surface="cli", home=self.home), [])
                self.assertIn("failed", out.lower())
                folders = list(self._runs_dir().iterdir())
                self.assertEqual(len(folders), 1)
                self.assertFalse((folders[0] / "result.json").exists())
                failure = json.loads((folders[0] / "failure.json").read_text(encoding="utf-8"))
                self.assertEqual(failure["status"], "failed")
                self.assertEqual(failure["error_code"], expected_code)
                self._assert_no_sentinels(out)

    def test_total_provider_call_failure_saves_failure_json_while_preserving_empty_answers(self):
        # Case A: 100% transient TimeoutError across all subject calls -> failure.json, NOT 0/0/0 Unproven.
        class AllTimeoutLlm(R.JudgeAlwaysWith):
            def complete(self, messages, **kw):
                raise TimeoutError(f"gateway timeout {SECRET_SENTINEL} {WIN_PATH_SENTINEL}")

        out_a = self.h(R.FakeCtx(AllTimeoutLlm(), surface="cli", home=self.home), R.SKILL)
        self.assertIn("failed", out_a.lower())
        (dir_a,) = list(self._runs_dir().iterdir())
        self.assertFalse((dir_a / "result.json").exists())
        self.assertFalse((self.home / "plugin-data" / "skilluminati" / "verdicts.json").exists())
        fail_a = json.loads((dir_a / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(fail_a["error_code"], "provider_error")
        self.assertEqual(fail_a["stage"], "replay")
        self._assert_no_sentinels(out_a)

        # Clean run dir for Case B.
        for f in dir_a.iterdir():
            f.unlink()
        dir_a.rmdir()

        # Case B: Subject calls succeed, 100% of judge calls fail with ConnectionError -> failure.json.
        class JudgeConnectionErrorLlm(R.JudgeAlwaysWith):
            def complete(self, messages, **kw):
                user_msg = str(messages[-1].get("content") or "") if messages else ""
                if "ANSWER 1:\n" in user_msg:
                    raise ConnectionError(f"judge unreachable {SECRET_SENTINEL}")
                return super().complete(messages, **kw)

        out_b = self.h(R.FakeCtx(JudgeConnectionErrorLlm(), surface="cli", home=self.home), R.SKILL)
        self.assertIn("failed", out_b.lower())
        (dir_b,) = list(self._runs_dir().iterdir())
        self.assertFalse((dir_b / "result.json").exists())
        self.assertFalse((self.home / "plugin-data" / "skilluminati" / "verdicts.json").exists())
        fail_b = json.loads((dir_b / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(fail_b["error_code"], "provider_error")
        self._assert_no_sentinels(out_b)

        # Clean run dir for Case C (positive control).
        for f in dir_b.iterdir():
            f.unlink()
        dir_b.rmdir()

        # Case C (positive control): 100% HTTP-200 empty text replies (EmptyAnswer) -> still saves
        # completed result.json + verdicts.json with Tool-driven caveat, NOT failure.json!
        class AllEmptyReplyLlm(R.JudgeAlwaysWith):
            def complete(self, messages, **kw):
                return SimpleNamespace(
                    text="",
                    model="fake-empty-model",
                    provider="fake",
                    usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15, cache_read_tokens=0),
                )

        out_c = self.h(R.FakeCtx(AllEmptyReplyLlm(), surface="cli", home=self.home), R.SKILL)
        (dir_c,) = list(self._runs_dir().iterdir())
        self.assertFalse((dir_c / "failure.json").exists())
        self.assertTrue((dir_c / "result.json").is_file())
        self.assertTrue((self.home / "plugin-data" / "skilluminati" / "verdicts.json").is_file())
        self.assertIn(sb_copy.FLAG_TOOL_DRIVEN.split(".")[0], out_c)

    def test_evidence_live_cache_isolates_profiles_by_hermes_home(self):
        home_a = self.home / "profile_a"
        home_b = self.home / "profile_b"
        md_a = home_a / "skills" / "shared-skill" / "SKILL.md"
        md_b = home_b / "skills" / "shared-skill" / "SKILL.md"
        md_a.parent.mkdir(parents=True)
        md_b.parent.mkdir(parents=True)
        bytes_a = b"---\nname: shared-skill\ndescription: Use when A.\n---\nProfile A body.\n"
        bytes_b = b"---\nname: shared-skill\ndescription: Use when B.\n---\nProfile B body.\n"
        md_a.write_bytes(bytes_a)
        md_b.write_bytes(bytes_b)

        evidence.clear_cache()
        with mock.patch.dict(os.environ, {"HERMES_HOME": str(home_a)}):
            sha_a = evidence.live_skill_sha256("shared-skill", "history")
        with mock.patch.dict(os.environ, {"HERMES_HOME": str(home_b)}):
            sha_b = evidence.live_skill_sha256("shared-skill", "history")

        self.assertEqual(sha_a, hashlib.sha256(bytes_a).hexdigest())
        self.assertEqual(sha_b, hashlib.sha256(bytes_b).hexdigest())
        self.assertNotEqual(sha_a, sha_b)


if __name__ == "__main__":
    unittest.main()
