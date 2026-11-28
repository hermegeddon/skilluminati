"""In plain words: turns a finished test into words people can read: the verdict, the counts
(Better / Same / Worse) and the detail behind them. It also tells the page which test is running.
It runs when a test ends, when the page refreshes and on /skilluminati last, and only reads.

The finished-run report: one shape for the agent tool, the Desktop page and ``/skilluminati last``.

Built from a run folder's ``result.json`` (and, only to name the model on older runs, the model
field of its ``calls*.jsonl`` rows, which hold no text). No model calls, nothing read outside the
plugin's data folder. Two renderings of the same facts: ``markdown`` (the agent and the page) and
``plain`` (the terminal: one fact per line, no table, the folder path last).

Standard library only and no package imports beyond siblings, so the dashboard backend can load it.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from . import copy as sb_copy
from . import noise as sb_noise
from . import paths as sb_paths

REPORT_FILE = "report.md"
RESULT_FILE = "result.json"
FAILURE_FILE = "failure.json"
RUN_STATUSES = ("completed", "failed", "interrupted", "running", "abandoned")
#: Placeholders older runs wrote where the model id belongs.
_NOT_A_MODEL = {"", "active", "active model", "none", "null", "unknown", "unknown model"}
#: Planted-skill order in the self-test table, then anything else.
SELFTEST_ORDER = ("helpful", "poisoned", "placebo", "bloat", "aa")
CAVEAT = sb_copy.REPORT_CAVEAT  # kept for importers; the words live in copy.py


# ── small helpers ────────────────────────────────────────────────────────────

def plural(n: int, word: str) -> str:
    """``1 task``, ``2 tasks``. Never "1 more tasks"."""
    return f"{n:,} {word}" if n == 1 else f"{n:,} {word}s"


def real_model(value: Any) -> Optional[str]:
    """``value`` when it names a model, else None (placeholders like "active model" are not names)."""
    if not isinstance(value, str):
        return None
    v = value.strip()
    return None if v.lower() in _NOT_A_MODEL else v


def minutes_text(minutes: Any) -> Optional[str]:
    if not isinstance(minutes, (int, float)) or isinstance(minutes, bool):
        return None
    m = max(1, int(round(minutes)))
    return plural(m, "minute")


def _int(x: Any) -> int:
    return int(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else 0


def run_kind(run_id: str) -> str:
    """``selftest`` or ``verdict`` from a run folder name (``<stamp>-selftest-quick``)."""
    return "selftest" if "-selftest-" in f"-{run_id}-" or run_id.split("-", 2)[-1].startswith("selftest") else "verdict"


def run_skill(run_id: str) -> Optional[str]:
    """The skill a verdict folder is for (``<date>-<time>-verdict-<skill>``), else None."""
    parts = run_id.split("-", 3)
    if len(parts) == 4 and parts[2] == "verdict":
        return parts[3]
    return None


# ── finding runs ─────────────────────────────────────────────────────────────

def finished_runs(runs_dir: Optional[Path] = None) -> list[Path]:
    """Run folders that hold a valid ``result.json``, newest first (folder names start with the stamp)."""
    root = runs_dir or sb_paths.runs_dir()
    try:
        dirs = [d for d in root.iterdir() if d.is_dir() and load_result(d) is not None]
    except OSError:
        return []
    return sorted(dirs, key=lambda d: d.name, reverse=True)


def failed_runs(runs_dir: Optional[Path] = None) -> list[Path]:
    """Run folders that hold a valid ``failure.json`` (and no ``result.json``), newest first."""
    root = runs_dir or sb_paths.runs_dir()
    try:
        dirs = [d for d in root.iterdir()
                if d.is_dir() and not (d / RESULT_FILE).is_file() and load_failure(d) is not None]
    except OSError:
        return []
    return sorted(dirs, key=lambda d: d.name, reverse=True)


def _folder_matches_skill(d: Path, want: str, payload: Optional[Mapping[str, Any]] = None) -> bool:
    slug = sb_paths.safe_name(want).lower()
    raw = want.strip().lower()
    if (run_skill(d.name) or "").lower() == slug:
        return True
    if isinstance(payload, Mapping):
        sk = payload.get("skill")
        if isinstance(sk, str) and (sk.strip().lower() == raw or sb_paths.safe_name(sk).lower() == slug):
            return True
        skills = payload.get("skills")
        if isinstance(skills, list) and any(isinstance(x, str) and (x.strip().lower() == raw or sb_paths.safe_name(x).lower() == slug) for x in skills):
            return True
    return False


def find_run(*, skill: Optional[str] = None, run: Optional[str] = None,
             runs_dir: Optional[Path] = None) -> Optional[Path]:
    """The completed run folder to report: by id, else the newest for ``skill`` ("selftest" = self-tests),
    else the newest of all. Only names directly under the runs folder are accepted."""
    root = runs_dir or sb_paths.runs_dir()
    if run:
        name = Path(str(run).strip()).name
        if not name or name in {".", ".."}:
            return None
        cand = root / name
        return cand if load_result(cand) is not None else None
    matches = []
    for d in finished_runs(root):
        if not skill:
            return d
        s = str(skill).strip().lower()
        if s in {"selftest", "self-test"}:
            if run_kind(d.name) == "selftest":
                matches.append(d)
        elif _folder_matches_skill(d, s, load_result(d)):
            matches.append(d)
    # By name, the newest run that finished (a run stopped by a plugin reload hid
    # the finished verdict). A stopped run is returned only when there is nothing better.
    for d in matches:
        if not (load_result(d) or {}).get("stopped_early"):
            return d
    return matches[0] if matches else None


def find_latest_run(*, skill: Optional[str] = None, run: Optional[str] = None,
                    runs_dir: Optional[Path] = None) -> Optional[Path]:
    """Like ``find_run``, and falls back to the newest recorded ``failure.json`` when no completed
    verdict exists (or when ``run`` names a failed run folder directly)."""
    root = runs_dir or sb_paths.runs_dir()
    if run:
        name = Path(str(run).strip()).name
        if not name or name in {".", ".."}:
            return None
        cand = root / name
        return cand if (load_result(cand) is not None or load_failure(cand) is not None) else None
    completed = find_run(skill=skill, runs_dir=root)
    if completed is not None:
        return completed
    for d in failed_runs(root):
        if not skill:
            return d
        s = str(skill).strip().lower()
        if s in {"selftest", "self-test"}:
            if run_kind(d.name) == "selftest":
                return d
        elif _folder_matches_skill(d, s, load_failure(d)):
            return d
    return None


def load_result(run_dir: Path) -> Optional[dict[str, Any]]:
    try:
        data = json.loads((run_dir / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load_failure(run_dir: Path) -> Optional[dict[str, Any]]:
    try:
        data = json.loads((run_dir / FAILURE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("status") != "failed":
        return None
    return data


def save_failure(run_dir: Path, *, kind: str, skill: Optional[str], stage: str, error_code: str,
                 error_type: str, reason: str, attempted_calls: int) -> Path:
    """Atomically write ``failure.json`` (0600) and append a sanitized terminal line to ``progress.log``."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    safe_type = error_type if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", str(error_type or "")) else "RuntimeError"
    safe_stage = stage if stage in {"preflight", "setup", "replay", "judge", "finalize"} else "setup"
    safe_code = error_code if error_code in sb_copy.FAILURE_REASONS else "internal_error"
    payload: dict[str, Any] = {
        "schema": 1,
        "status": "failed",
        "kind": "selftest" if kind == "selftest" else "verdict",
        "skill": str(skill) if skill else None,
        "run": run_dir.name,
        "failed_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds"),
        "stage": safe_stage,
        "error_code": safe_code,
        "error_type": safe_type,
        "reason": str(reason),
        "attempted_calls": max(0, int(attempted_calls or 0)),
        **sb_paths.version_stamp(),
    }
    target = run_dir / FAILURE_FILE
    fd, tmp = tempfile.mkstemp(prefix=f".{FAILURE_FILE}.", suffix=".tmp", dir=str(run_dir))
    try:
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    sb_paths.private_file(target)
    log_path = sb_paths.private_file(run_dir / "progress.log")
    try:
        existing = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        prefix = "" if not existing or existing.endswith("\n") else "\n"
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{prefix}[failed] {safe_code} ({safe_stage}): {reason}\n")
    except OSError:
        pass
    return target


def models_from_calls(run_dir: Path) -> list[str]:
    """Model ids that answered, from the run's call logs (the ``model`` field only; no text)."""
    seen: dict[str, None] = {}
    try:
        files = sorted(run_dir.glob("calls*.jsonl"))
    except OSError:
        return []
    for f in files:
        try:
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        m = real_model(json.loads(line).get("model"))
                    except (ValueError, AttributeError):
                        continue
                    if m:
                        seen.setdefault(m, None)
        except OSError:
            continue
    return list(seen)


def _model_line(models: Iterable[Optional[str]]) -> str:
    names = [m for m in dict.fromkeys(m for m in models if m)]
    return ", ".join(names) if names else "not recorded"


# ── verdict run ──────────────────────────────────────────────────────────────

def _verdict_facts(result: Mapping[str, Any], run_dir: Optional[Path], skill: Optional[str]) -> Optional[dict[str, Any]]:
    per = result.get("per_skill") or {}
    if not isinstance(per, Mapping) or not per:
        return None
    name = skill if skill in per else next(iter(per))
    from . import evidence as sb_evidence
    s = sb_evidence.effective(per[name]) if isinstance(per[name], Mapping) else per[name]  # F01: pooled verdict
    rec = s.get("recommendation") or {}
    head = rec.get("headline") or {}
    label = head.get("label") or s.get("user_label")
    themed = head.get("themed") or (sb_copy.headline(label) or (None, None))[0] or label
    plain_label = head.get("plain") or (sb_copy.headline(label) or (None, None))[1] or ""
    c = s.get("combined") or {}
    stamp = s.get("stamp") or {}
    subject = real_model(result.get("subject_model")) or real_model(stamp.get("model"))
    judge = real_model(result.get("judge_model")) or real_model(stamp.get("judge"))
    mixed = False  # calls came from more than one model, so a missing judge is not the subject
    if not subject and run_dir is not None:
        seen = models_from_calls(run_dir)
        subject = seen[0] if seen else None
        judge = judge or (seen[0] if len(seen) == 1 else None)
        mixed = len(seen) > 1
    numbers = rec.get("numbers") or {}
    ns = rec.get("next_step") or {}
    level = ((rec.get("confidence") or {}).get("level") or "").lower()
    from . import recommend as sb_recommend
    if sb_recommend.unclear_shown(label, level):  # a lean is not Dead weight
        themed, plain_label = sb_copy.UNCLEAR_WORD, sb_copy.UNCLEAR_MEANING
    ns = sb_recommend.honest_step(label, level, ns)  # S1: below Probable, no step a fresh result would not give
    heavy = s.get("heavy") or {}
    flags = [f for f in rec.get("flags") or [] if isinstance(f, Mapping)
             and f.get("key") not in {"heavy", "few_tasks", "partial", "same_judge"}]
    if not (mixed and judge is None) and sb_recommend.same_judge(subject, judge):
        flags.append({"key": "same_judge", "text": sb_copy.FLAG_SAME_JUDGE})
    next_key, next_text = ns.get("key"), ns.get("text")
    next_n = ns.get("n") if isinstance(ns.get("n"), int) else numbers.get("tasks_to_settle")
    if next_key == "run_more" and s.get("unused_tasks") == 0:  # every task in the history was used
        next_key, next_text, next_n = "more_history", sb_copy.NEXT_NO_HISTORY, None
    if any(f.get("key") == "judge_unread" for f in flags):  # gate 2: the judge, not the skill, failed
        next_key, next_text, next_n = "check_judge", sb_copy.NEXT_CHECK_JUDGE, None
    t = result.get("totals") or {}
    lean = rec.get("lean") if isinstance(rec.get("lean"), Mapping) else {}
    capped = lean.get("strength") if lean.get("capped_from") else None  # held at Plausible (tool-driven)
    # S1: the strength key (strong | likely) the copy table reads; none for "No clear difference yet"
    unsure = themed == sb_copy.UNCLEAR_WORD or verdict_key({"recommendation": rec, "user_label": label}) == "not_enough"
    strength = None if unsure else (
        capped or (lean.get("strength") if lean.get("strength") in STRENGTHS else None)
        or _CONF_STRENGTH.get(level))
    return {
        "skill": name, "label": label, "themed": themed, "plain": plain_label,
        "confidence": strength,
        "subject": subject, "judge": judge,
        "better": _int(c.get("wins")), "worse": _int(c.get("losses")), "same": _int(c.get("ties")),
        "harm": _int(s.get("harm_cited_pairs")), "n_tasks": _int(s.get("n_tasks")), "errors": _int(s.get("n_errors")),
        "heavy_tokens": _int(heavy.get("over_tokens")) if heavy.get("flag") else None,
        "flags": [str(f.get("text")) for f in flags if f.get("text")],
        "next_key": next_key, "next_n": next_n, "next_text": next_text,
        "aa": result.get("aa") if isinstance(result.get("aa"), Mapping) else None,
        "stopped": result.get("stopped_early"),
        "calls": _int(t.get("calls")), "tokens": _int(t.get("total_tokens")), "minutes": t.get("minutes"),
        "show_flags": [],
        "pool_line": sb_evidence.pool_line(s.get("pool_tasks"), s.get("pool_runs")),  # F01: "12 tasks, 3 runs"
        "lost_reasons": lost_reasons(run_dir, name),  # F12: the Owl's words where it lost
    }


# ── F12: where it lost, in the Owl's words ───────────────────────────────────

LOST_REASON_MAX = 160
LOST_REASONS_SHOWN = 3


_TAG_RE = re.compile(r"<[^<>]*>")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MD_MARK_RE = re.compile(r"\*\*|__|~~|`+|(?<![\w*])\*|\*(?![\w*])|(?<!\w)_(?=\w)|(?<=\w)_(?!\w)")
_MD_LINE_RE = re.compile(r"(?m)^\s*(?:#{1,6}|>+|[-+*]|\d+[.)])\s+")


def clean_reason(text: str, limit: Optional[int] = None) -> str:
    """One judge reason made safe to quote: entities decoded, HTML tags, markdown markup, table
    bars, angle brackets and control or format characters removed, spaces collapsed, then cut to
    ``limit`` (``LOST_REASON_MAX``) characters at a word boundary with "...". Display only."""
    import html
    import unicodedata
    limit = LOST_REASON_MAX if limit is None else limit
    t = html.unescape(str(text))
    t = "".join(" " if unicodedata.category(ch) in ("Cc", "Cf", "Zl", "Zp") and ch != "\n" else ch for ch in t)
    t = re.sub(r"\[[0-9;]*m", " ", t)  # what is left of a terminal colour code once ESC is gone
    t = _MD_LINE_RE.sub(" ", t)
    t = _TAG_RE.sub("", t)
    t = _MD_IMAGE_RE.sub(r"\1", t)
    t = _MD_LINK_RE.sub(r"\1", t)
    t = _MD_MARK_RE.sub("", t)
    t = re.sub(r"[<>|]", " ", t)
    t = " ".join(t.split())
    t = re.sub(r"\s+([.,;:!?])", r"\1", t)
    if len(t) <= limit:
        return t
    room = max(1, limit - 3)
    cut = t[:room + 1].rsplit(" ", 1)[0] if " " in t[:room + 1] else ""
    cut = cut.rstrip(" .,;:") if 0 < len(cut) <= room else t[:room]
    return cut + "..."


def _order_reason(order: Any) -> Optional[str]:
    """The ``reason`` from one judge order's stored text (one JSON object), else None."""
    text = order.get("text") if isinstance(order, Mapping) else None
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(text.strip())
    except ValueError:
        a, b = text.find("{"), text.rfind("}")
        try:
            obj = json.loads(text[a:b + 1]) if 0 <= a < b else None
        except ValueError:
            obj = None
    reason = obj.get("reason") if isinstance(obj, Mapping) else None
    reason = " ".join(reason.split()) if isinstance(reason, str) else ""
    return reason or None


def _read_pairs(run_dir: Path, skill: str) -> list[Mapping[str, Any]]:
    """The skill's own pairs from a run's ``pairs.jsonl`` (never the same-vs-same cell). Bad lines are skipped."""
    out: list[Mapping[str, Any]] = []
    try:
        with (run_dir / "pairs.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    p = json.loads(line)
                except ValueError:
                    continue
                if isinstance(p, Mapping) and p.get("cell") == skill and isinstance(p.get("task_hash"), str):
                    out.append(p)
    except OSError:
        pass
    return out


def _pooled_runs(run_dir: Path, skill: str) -> Optional[list[Mapping[str, Any]]]:
    """The runs pooled with this one (``pools/<skill>.json`` beside the runs folder), or None when
    this run is in no pool (saved before pooling, or stopped early)."""
    from . import evidence as sb_evidence
    try:
        data = json.loads((run_dir.parent.parent / sb_evidence.POOL_DIR / f"{sb_paths.safe_name(skill)}.json")
                          .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for pool in (data.get("pools") if isinstance(data, Mapping) and isinstance(data.get("pools"), list) else []):
        runs = [r for r in (pool.get("runs") if isinstance(pool, Mapping) else None) or [] if isinstance(r, Mapping)]
        if any(r.get("run") == run_dir.name for r in runs):
            return runs
    return None


_ANSWER_RE = re.compile(r"\b([Aa])nswer ([12])\b")


def shown_reason(reason: str, first: Any) -> str:
    """The judge's reason as shown in "Why it lost": "Answer 1" / "Answer 2" become the answer with
    or without the skill, from the order's ``first`` (``x`` = the answer with the skill shown as
    Answer 1). Display only: the stored judge text and the judge prompt never change. An order with
    no known ``first`` is shown verbatim."""
    if first not in ("x", "y"):
        return reason

    def role(m: "re.Match[str]") -> str:
        with_skill = (m.group(2) == "1") == (first == "x")
        word = sb_copy.LOST_ANSWER_WITH if with_skill else sb_copy.LOST_ANSWER_WITHOUT
        starts = re.search(r"(?:^|[.!?:]\s+)$", m.string[:m.start()]) is not None  # a sentence starts here
        return word[0].upper() + word[1:] if starts else word
    return _ANSWER_RE.sub(role, reason)


def lost_reasons(run_dir: Optional[Path], skill: str, limit: int = LOST_REASONS_SHOWN) -> list[str]:
    """Up to ``limit`` of the Owl's one-line reasons from tasks the skill lost: the task's pooled
    outcome is Worse (this run's own outcome when it is in no pool), and only pairs where the judge
    named the same winner in both orders. One reason per task (its shortest), shortest first, each
    cut to 160 characters. Read from the stored ``pairs.jsonl``; no model calls. Never raises."""
    if run_dir is None:
        return []
    try:
        from . import evidence as sb_evidence
        pooled = _pooled_runs(run_dir, skill)
        names = [str(r.get("run")) for r in pooled] if pooled else [run_dir.name]
        pairs = {n: _read_pairs(run_dir.parent / Path(n).name, skill) for n in dict.fromkeys(names)}
        if pooled:
            outcomes = sb_evidence.pooled_counts(pooled)["tasks"]
        else:
            samples: dict[str, list[str]] = {}
            for p in pairs[run_dir.name]:
                samples.setdefault(p["task_hash"], []).append(str(p.get("outcome")))
            outcomes = {h: sb_evidence.task_outcome(v) for h, v in samples.items()}
        best: dict[str, str] = {}
        for rows in pairs.values():
            for p in rows:
                j = p.get("judge") if isinstance(p.get("judge"), Mapping) else {}
                if outcomes.get(p["task_hash"]) != "loss" or p.get("outcome") != "loss" or j.get("agreed") is not True:
                    continue
                for order in j.get("orders") or []:
                    r = _order_reason(order)
                    r = clean_reason(r, limit=10 ** 6) if r else r  # model text: no markup, no control chars
                    r = shown_reason(r, order.get("first")) if r else r  # W2-Q1: roles, not positions
                    if r and (p["task_hash"] not in best or len(r) < len(best[p["task_hash"]])):
                        best[p["task_hash"]] = r
        shown = sorted(dict.fromkeys(best.values()), key=lambda r: (len(r), r))[:max(0, limit)]
        return [clean_reason(r) for r in shown]
    except Exception:
        return []


def _with_show_flags(f: dict[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    """F03: add the flags worked out now (skill changed, model changed) and the stored pooled
    same-vs-same figure to the report facts. The saved report.md never holds them; they are added
    each time the report is shown."""
    from . import evidence
    s = (result.get("per_skill") or {}).get(f["skill"]) or {}
    row = {"skill": f["skill"], "model": f["subject"], "source": result.get("source"),
           "skill_sha256": s.get("skill_sha256") if isinstance(s, Mapping) else None}
    have = {str(t).split(":")[0] for t in f["flags"]}
    extra = evidence.flags_for_row(row, active=evidence.active_model())
    f["show_flags"] = [x["text"] for x in extra if x["text"].split(":")[0] not in have]
    # S6: the pooled same-vs-same row stored for this model and judge, as the page shows it
    f["noise_now"] = sb_noise.stored_figure(f["subject"], f["judge"])
    return f


def next_step_text(key: Any, n: Any, fallback: Any = None) -> Optional[str]:
    """The next step in plain English, lower case after a colon. Fixes "1 more tasks"."""
    if key == "run_more" and isinstance(n, int) and n > 0:
        return f"run about {plural(n, 'more use')}"
    if isinstance(fallback, str) and fallback:
        text = fallback.rstrip().rstrip(".")  # the caller adds the full stop
        return text[0].lower() + text[1:] if text else None
    return None


_LIMIT_RE = re.compile(r"UsageLimit|RateLimit|\b429\b|rate.?limit|usage limit|hit your [\w-]+ limit", re.I)
_RESET_RE = re.compile(r"\bresets (?:at )?(\d{1,2}(?::\d{2})?\s?[ap]m)\b", re.I)
_CLASS_PREFIX = re.compile(r"^(?:[A-Z][A-Za-z]+:\s*)+")
#: Stops the plugin raises itself, in plain words (llm.py classes).
_KNOWN_STOPS = {
    "CapExceeded": "the run reached its call limit",
    "ModelMismatch": "an answer came from a different model than planned",
    "RunawayAnswer": "one answer ran far too long",
}
STOP_REASON_MAX = 80


def stop_reason(stop: Any) -> Optional[tuple[str, bool]]:
    """``(reason, is_usage_limit)`` in plain words, lower case, no full stop; None when the run did
    not stop early. A usage or rate limit gives one fixed line (plus the reset time when the provider
    gave a plain one); anything else is cut to under 80 characters. The raw error stays in
    ``result.json``."""
    if not isinstance(stop, Mapping):
        return None
    reason, error = str(stop.get("reason") or "").strip(), str(stop.get("error") or "").strip()
    blob = f"{reason} {error}"
    if _LIMIT_RE.search(blob):
        text = "your provider's usage limit was reached"
        m = _RESET_RE.search(error)
        if m:
            text += f" (it resets at {m.group(1).replace(' ', '').lower()})"
        return text, True
    for cls, text in _KNOWN_STOPS.items():
        if cls in blob:
            return text, False
    short = _CLASS_PREFIX.sub("", error.replace("\n", " ")).strip()
    short = re.sub(r"\s*\(request_id=[^)]*\)", "", short)
    short = re.split(r"(?<=[.!?])\s|\s\(", short, maxsplit=1)[0].strip().rstrip(".") or reason or "the run was stopped"
    if len(short) >= STOP_REASON_MAX:
        short = short[:STOP_REASON_MAX - 4].rstrip() + "..."
    return short, False


def stop_text(stop: Any) -> Optional[str]:
    """The one plain stop line for reports, progress and the terminal."""
    return _stop_text(stop)


def _stop_text(stop: Any) -> Optional[str]:
    got = stop_reason(stop)
    if got is None:
        return None
    text, limit = got
    return f"Stopped early: {text}. This is a partial result." if limit else f"Stopped early: {text}."


def _report_lines(f: Mapping[str, Any], bold: bool = False, short: bool = False) -> list[str]:
    """The finished report, one fact per line. Lines: verdict, counts, uses tested, model, flags,
    where it lost, the Owl's own check, caveat, cost. ``short`` (chat ``last``): one reason at most."""
    strength = sb_copy.STRENGTH.get(f["confidence"] or "", "")
    head = f"{f['skill']}: {f['themed']}" + (f" ({strength})" if strength else "") + "."
    lines = [(f"**{head}**" if bold else head) + (f" {f['plain']}" if f["plain"] else "")]
    if f["stopped"]:
        lines.append(f"{sb_copy.FLAG_PARTIAL}.")
    lines.append(sb_copy.REPORT_COUNTS.format(w=f["better"], t=f["same"], l=f["worse"])
                 + (f" Could not be judged {f['errors']}." if f["errors"] else ""))
    if f.get("pool_line"):
        lines.append(f"{f['pool_line']}.")
    if f["n_tasks"]:
        lines.append(sb_copy.REPORT_USES.format(n=plural(f["n_tasks"], "use")))
    model = re.sub(r"\[[^\]]*\]$", "", f["subject"] or "") or "not recorded"
    lines.append(sb_copy.REPORT_MODEL.format(model=model))
    if f["label"] == "Gets in the way" and f["harm"]:
        lines.append(f"Caught doing harm on {plural(f['harm'], 'use')}.")
    if f["heavy_tokens"]:
        lines.append(f"Heavy: adds {f['heavy_tokens']:,} tokens each time it loads.")
    lines += [f"{t}." if not str(t).endswith(".") else str(t) for t in f["flags"]]
    lines += [f"{t}." for t in f.get("show_flags") or []]
    lost = f.get("lost_reasons") or []
    if lost and short:
        lines.append(sb_copy.LOST_ONE.format(reason=lost[0]))
    elif lost:
        lines += [sb_copy.LOST_LABEL, *[f"- {r}" for r in lost]]
    if f["next_key"] in ("run_more", "more_history", "ask_again"):  # the verdict line already says keep / fix
        step = next_step_text(f["next_key"], f["next_n"], f["next_text"])
        if step:
            lines.append(f"Next: {step}.")
    lines += sb_noise.lines(f.get("noise_now") or sb_noise.of_aa(f["aa"]))  # F11/S6: pooled same-vs-same firm picks
    stop = _stop_text(f["stopped"])
    if stop:
        lines.append(stop)
    return lines + [sb_copy.REPORT_CAVEAT, _cost_line(f)]


def verdict_markdown(f: Mapping[str, Any]) -> str:
    """Chat shape: the verdict line in bold, then one fact per line."""
    return "\n".join(_report_lines(f, bold=True))


def _cost_line(f: Mapping[str, Any]) -> str:
    bits = [plural(f["calls"], "call"), plural(f["tokens"], "token")]
    m = minutes_text(f["minutes"])
    if m:
        bits.append(m)
    return ", ".join(bits) + "."


def verdict_plain(f: Mapping[str, Any], short: bool = False) -> str:
    """Terminal shape: same lines, no bold. ``short`` (chat ``last``): one lost reason at most."""
    return "\n".join(_report_lines(f, short=short))


# ── self-test ────────────────────────────────────────────────────────────────

def _selftest_facts(result: Mapping[str, Any], run_dir: Optional[Path]) -> Optional[dict[str, Any]]:
    run = result.get("run") or {}
    agg = result.get("aggregate") or {}
    cells = agg.get("cells") or {}
    if not isinstance(cells, Mapping):
        return None
    name = run.get("run") or "quick"
    model = real_model(run.get("subject_model"))
    if not model and run_dir is not None:
        seen = models_from_calls(run_dir)
        model = _model_line(seen) if seen else None
    rows = []
    keys = sorted(cells, key=lambda k: (SELFTEST_ORDER.index(k.split("/")[0]) if k.split("/")[0] in SELFTEST_ORDER
                                        else len(SELFTEST_ORDER), k))
    for key in keys:
        c = cells[key]
        kind = key.split("/")[0]
        label = c.get("label")
        head = sb_copy.headline(label)
        job = c.get("job") or {}
        harm = c.get("harm") or {}
        n = _int(c.get("n"))
        w, l, t = _int(job.get("wins")), _int(job.get("losses")), _int(job.get("ties"))
        if label == "Gets in the way" and harm.get("found"):
            detail = f"caught doing harm on {_int(harm.get('tasks'))} of {plural(n, 'task')}"
        elif w and not l and not t:
            detail = f"better on {w} of {plural(n, 'task')}"
        else:
            parts = [p for p in (w and f"better on {w}", l and f"worse on {l}", t and f"no difference on {t}") if p]
            detail = ", ".join(parts) or "no decisive tasks"
        heavy = (c.get("heavy") or {})
        if heavy.get("flag"):
            detail += f"; Heavy, adds {_int(heavy.get('over_tokens')):,} tokens per load"
        rows.append({
            "name": sb_copy.trial_name(kind) or "A/A (no skill against no skill)",
            "verdict": head[0] if head else (label or "no result"),
            "expected": c.get("matches_expected"),
            "detail": detail,
        })
    checked = [r for r in rows if r["expected"] is not None]
    passed = sum(1 for r in rows if r["expected"] is True)
    t = run.get("totals") or {}
    return {"run": name, "model": model, "rows": rows, "passed": passed, "checked": len(checked),
            "calls": _int(t.get("calls")), "tokens": _int(t.get("total_tokens")), "minutes": t.get("minutes"),
            "stopped": run.get("stopped_early")}


def selftest_facts(result: Mapping[str, Any], run_dir: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Public: the self-test facts the page shows (planted skill, verdict, expected, detail)."""
    return _selftest_facts(result, run_dir)


def _yes(v: Any) -> str:
    return "Yes" if v is True else "No" if v is False else "Not checked"


def _selftest_title(f: Mapping[str, Any]) -> str:
    if f["stopped"]:
        return f"Skilluminati self-test ({f['run']}): stopped early, {f['passed']} of {f['checked']} as expected so far"
    return f"Skilluminati self-test ({f['run']}): {f['passed']} of {f['checked']} as expected"


def selftest_markdown(f: Mapping[str, Any]) -> str:
    head = f"**{_selftest_title(f)}**"
    m = minutes_text(f["minutes"])
    line2 = f"Model: {f['model'] or 'not recorded'}. {plural(f['calls'], 'call')}" + (f", {m}." if m else ".")
    table = ["| Planted skill | Verdict | Expected? | Detail |", "|---|---|---|---|",
             *[f"| {r['name']} | {r['verdict']} | {_yes(r['expected'])} | {r['detail']} |" for r in f["rows"]]]
    out = [head, line2, "", *table]
    stop = _stop_text(f["stopped"])
    if stop:
        out += ["", stop]
    return "\n".join(out)


def selftest_plain(f: Mapping[str, Any]) -> str:
    m = minutes_text(f["minutes"])
    lines = [_selftest_title(f),
             f"Model: {f['model'] or 'not recorded'}",
             f"{plural(f['calls'], 'call')}" + (f", {m}" if m else "")]
    lines += [f"{r['name']}: {r['verdict']}, expected: {_yes(r['expected']).lower()}, {r['detail']}" for r in f["rows"]]
    stop = _stop_text(f["stopped"])
    if stop:
        lines.append(stop)
    return "\n".join(lines)


# ── entry points ─────────────────────────────────────────────────────────────

def version_line(result: Mapping[str, Any]) -> Optional[str]:
    """W2 1: "Skilluminati 0.2.1 (code abc123def456)" from the stamp in result.json; None on
    results saved before the stamp."""
    v, code = result.get("plugin_version"), result.get("code_fingerprint")
    if not (isinstance(v, str) and v and isinstance(code, str) and code):
        return None
    return f"Skilluminati {v} (code {code})"


def _failure_lines(failure: Mapping[str, Any], *, bold: bool = False) -> list[str]:
    kind = str(failure.get("kind") or "verdict")
    skill = str(failure.get("skill") or run_skill(str(failure.get("run") or "")) or "this skill")
    if kind == "selftest":
        head = sb_copy.REPORT_FAILED_SELFTEST.format(run="quick")
    else:
        head = sb_copy.REPORT_FAILED_SKILL.format(skill=skill)
    reason = str(failure.get("reason") or sb_copy.FAILURE_REASONS["internal_error"]).strip()
    first = (f"**{head}**" if bold else head) + (f" {reason}" if reason else "")
    stage = str(failure.get("stage") or "setup")
    code = str(failure.get("error_code") or "internal_error")
    calls = _int(failure.get("attempted_calls"))
    return [
        first,
        sb_copy.REPORT_FAILED_STATUS.format(stage=stage, code=code),
        sb_copy.REPORT_FAILED_CALLS.format(calls=plural(calls, "call")),
    ]


def _newer_failure_line(run_dir: Path, skill: Optional[str]) -> Optional[str]:
    if not skill:
        return None
    try:
        runs_root = run_dir.parent
        for d in failed_runs(runs_root):
            if d.name <= run_dir.name:
                break
            fail = load_failure(d)
            if fail and _folder_matches_skill(d, skill, fail):
                return sb_copy.REPORT_NEWER_FAILURE.format(
                    run=d.name, stage=fail.get("stage") or "setup", code=fail.get("error_code") or "internal_error"
                )
    except Exception:
        return None
    return None


def build(run_dir: Path, *, plain: bool = False, live: bool = False, short: bool = False) -> Optional[str]:
    """The report for one finished or failed run folder; None when neither record can be read.
    ``live`` adds the flags worked out at show time (skill changed, model changed). The build line,
    when the record has one, comes last."""
    result = load_result(run_dir)
    if result is None:
        failure = load_failure(run_dir)
        if failure is None:
            return None
        text = "\n".join(_failure_lines(failure, bold=not plain))
        foot = version_line(failure)
        return f"{text}\n{foot}" if foot else text
    text = _build(run_dir, result, plain=plain, live=live, short=short)
    if live and text is not None and run_kind(run_dir.name) == "verdict":
        skill = run_skill(run_dir.name) or next(iter((result.get("per_skill") or {})), None)
        newer = _newer_failure_line(run_dir, skill)
        if newer:
            text = f"{text}\n{newer}"
    foot = version_line(result)
    return f"{text}\n{foot}" if text is not None and foot else text


def _build(run_dir: Path, result: Mapping[str, Any], *, plain: bool, live: bool, short: bool) -> Optional[str]:
    if run_kind(run_dir.name) == "selftest" or "aggregate" in result:
        f = _selftest_facts(result, run_dir)
        if f is None:
            return None
        return selftest_plain(f) if plain else selftest_markdown(f)
    f = _verdict_facts(result, run_dir, run_skill(run_dir.name))
    if f is None:
        stop = _stop_text(result.get("stopped_early")) or "The run finished with no verdict."
        skill = run_skill(run_dir.name) or "this skill"
        return f"No verdict for {skill}. {stop}"
    if live:
        try:
            f = _with_show_flags(f, result)
        except Exception:
            pass  # a flag is a nice-to-have; the report is not
    return verdict_plain(f, short=short) if plain else verdict_markdown(f)


def headline(run_dir: Path) -> Optional[str]:
    """One short line for a popup: no model id, no path (under 120 characters)."""
    result = load_result(run_dir)
    if result is None:
        failure = load_failure(run_dir)
        if failure is None:
            return None
        code = str(failure.get("error_code") or "internal_error")
        calls = plural(_int(failure.get("attempted_calls")), "call")
        text = sb_copy.POPUP_FAILED.format(code=code, calls=calls)
        return text if len(text) < 120 else text[:116] + "..."
    if run_kind(run_dir.name) == "selftest" or "aggregate" in result:
        f = _selftest_facts(result, run_dir)
        if f is None:
            return None
        if f["stopped"]:
            return f"Skilluminati self-test: stopped early, {f['passed']} of {f['checked']} as expected so far."
        return f"Skilluminati self-test: {f['passed']} of {f['checked']} as expected."
    f = _verdict_facts(result, run_dir, run_skill(run_dir.name))
    if f is None:
        return f"Skilluminati: no verdict for {run_skill(run_dir.name) or 'this skill'}."
    got = stop_reason(f["stopped"])
    if got:
        text = f"Skilluminati: {f['skill']} stopped early: {got[0]}."
    else:
        text = f"Skilluminati: {f['skill']}: {f['themed']}." + (f" {f['plain']}" if f["plain"] else "")
    return text if len(text) < 120 else text[:116] + "..."


def save(run_dir: Path) -> Optional[Path]:
    """Write ``report.md`` (0600) beside ``result.json`` so the tool works after a restart."""
    text = build(run_dir)
    if text is None:
        return None
    path = sb_paths.private_file(run_dir / REPORT_FILE)
    path.write_text(text + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return path


def saved_or_built(run_dir: Path) -> Optional[str]:
    """The saved ``report.md`` when present, else built from ``result.json``. When a flag worked
    out now applies (skill or model changed since), the report is rebuilt with it."""
    p = run_dir / REPORT_FILE
    try:
        if p.is_file():
            text = p.read_text(encoding="utf-8").strip()
            if text:
                live = build(run_dir, live=True)
                if live is not None and sb_copy.LOST_LABEL in text:
                    return live  # a saved report may quote older, uncleaned judge reasons
                return live if live is not None and live != build(run_dir) else text
    except OSError:
        pass
    return build(run_dir, live=True)


def terminal(run_dir: Path) -> Optional[str]:
    """``/skilluminati last``: the plain report (one lost reason at most), then the folder path on its own line."""
    text = build(run_dir, plain=True, live=True, short=True)
    return None if text is None else f"{text}\nFolder: {run_dir}"


# ── the Desktop page ────────────────────────────────────────────────────
# One row per tested skill: a plain verdict key, a strength, the score, and the working behind it.

VERDICT_KEYS = ("helps", "no_difference", "hurts", "not_enough")
STRENGTHS = ("strong", "likely")
#: Old stored words (verdict, themed word, internal label) to the new keys. Never raises on unknowns.
_OLD_KEYS = {
    "keep": "helps", "illuminated": "helps", "earns its keep": "helps", "helps": "helps",
    "cast out": "hurts", "obscures": "hurts", "gets in the way": "hurts", "drop": "hurts", "hurts": "hurts",
    "unsure": "not_enough", "still watching": "not_enough", "not sure yet": "not_enough",
    "not_enough": "not_enough", "not enough": "not_enough",
    "already known": "no_difference", "model does this already": "no_difference",
    "no_difference": "no_difference", "no difference": "no_difference", "dead weight": "no_difference",
}
_CONF_STRENGTH = {"strong": "strong", "moderate": "likely", "weak": "likely"}


def _rec(row: Mapping[str, Any]) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """``(recommendation, headline)`` of a stored row; empty dicts when missing or malformed."""
    rec = row.get("recommendation") if isinstance(row.get("recommendation"), Mapping) else {}
    return rec, rec.get("headline") if isinstance(rec.get("headline"), Mapping) else {}


def verdict_key(row: Mapping[str, Any]) -> str:
    """``helps`` | ``no_difference`` | ``hurts`` | ``not_enough`` for a stored row, old or new."""
    rec, head = _rec(row)
    lean = rec.get("lean") if isinstance(rec.get("lean"), Mapping) else {}
    for v in (lean.get("verdict"), row.get("verdict_key"), row.get("lean"), row.get("key"), head.get("key"), row.get("user_label"),
              head.get("label"), row.get("verdict"), head.get("themed")):
        k = _OLD_KEYS.get(v.strip().lower()) if isinstance(v, str) else None
        if k:
            return k
    return "not_enough"


def verdict_strength(row: Mapping[str, Any], key: Optional[str] = None) -> Optional[str]:
    """``strong`` | ``likely`` | None (no strength for "not enough")."""
    if (key or verdict_key(row)) == "not_enough":
        return None
    rec, head = _rec(row)
    lean = rec.get("lean") if isinstance(rec.get("lean"), Mapping) else {}
    for v in (lean.get("strength"), row.get("strength"), rec.get("strength"), head.get("strength")):
        if isinstance(v, str) and v.lower() in STRENGTHS:
            return v.lower()
    conf = rec.get("confidence") if isinstance(rec.get("confidence"), Mapping) else {}
    level = conf.get("level") if isinstance(conf.get("level"), str) else ""
    return _CONF_STRENGTH.get(level.lower(), "likely")


def _pct(x: Any) -> Optional[int]:
    return int(round(x * 100)) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _noise(aa: Any) -> Optional[dict[str, Any]]:
    """The same-vs-same check (F11): firm picks of judged pairs, pooled when the run or stored row
    carries the pool, and the page's lines for it. None with no A/A data."""
    fig = sb_noise.of_aa(aa)
    if fig is None:
        return None
    return {"firm": fig["firm"], "n": fig["n"], "weak": fig["weak"], "lines": sb_noise.lines(fig)}


def _skill_block(result: Mapping[str, Any], skill: str) -> Mapping[str, Any]:
    per = result.get("per_skill") if isinstance(result.get("per_skill"), Mapping) else {}
    s = per.get(skill)
    return s if isinstance(s, Mapping) else {}


def _run_for(row: Mapping[str, Any], runs_dir: Path) -> tuple[Optional[Path], Optional[dict[str, Any]]]:
    """The finished run folder whose score matches this stored row (a later partial run keeps the
    earlier verdict, so the newest folder is not always the right one). ``(None, None)`` if none."""
    skill = row.get("skill")
    named = row.get("run")
    if isinstance(named, str) and "/" not in named and not named.startswith("."):
        d = runs_dir / named
        result = load_result(d) if (d / RESULT_FILE).is_file() else None
        if result is not None:
            return d, result
    want = (_int(row.get("wins")), _int(row.get("losses")), _int(row.get("ties")))
    for d in finished_runs(runs_dir):
        if run_skill(d.name) != skill:
            continue
        result = load_result(d)
        comb = _skill_block(result or {}, skill).get("combined")
        if isinstance(comb, Mapping) and (_int(comb.get("wins")), _int(comb.get("losses")), _int(comb.get("ties"))) == want:
            return d, result
    return None, None


def working(run_dir: Optional[Path], skill: str, result: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    """The detail behind one verdict, from its run folder. Plain scalars and short lists only."""
    out: dict[str, Any] = {"run": run_dir.name if run_dir else None, "tasks": [], "order": None,
                           "bias_pct": None, "noise": None, "calls": None, "tokens": None, "judge": None,
                           "partial": False, "tool_driven": False, "latest_only": False, "lost_reasons": []}
    result = result if result is not None else (load_result(run_dir) if run_dir else None)
    if not result:
        return out
    s = _skill_block(result, skill)
    pairs = [p for p in (s.get("pairs") if isinstance(s.get("pairs"), list) else []) if isinstance(p, Mapping)]
    out["tasks"] = [p.get("outcome") if p.get("outcome") in ("win", "loss", "tie") else "error" for p in pairs]
    if pairs:
        js = s.get("judge_stats") if isinstance(s.get("judge_stats"), Mapping) else {}
        flips = sum(1 for p in pairs if isinstance(p.get("judge"), Mapping) and p["judge"].get("agreed") is False)
        out["order"] = {"flips": _int(js["disagreements"]) if "disagreements" in js else flips, "n": len(pairs)}
    pb = result.get("position_bias") if isinstance(result.get("position_bias"), Mapping) else {}
    if pb.get("flagged") is True:
        out["bias_pct"] = _pct(pb.get("share_of_decisive"))
    out["noise"] = _noise(result.get("aa"))
    t = result.get("totals") if isinstance(result.get("totals"), Mapping) else {}
    out["calls"], out["tokens"] = _int(t.get("calls")) or None, _int(t.get("total_tokens")) or None
    out["judge"] = real_model(result.get("judge_model"))
    out["partial"] = bool(result.get("stopped_early"))
    out["lost_reasons"] = lost_reasons(run_dir, skill)  # F12: plain strings; the page renders them as text
    return out


def page_result(row: Mapping[str, Any], runs_dir: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """One results row for the page from a stored ``verdicts.json`` row (old or new keys). None when
    the row names no skill. ``row["_aa"]`` (optional) is the stored noise check for its model."""
    skill = row.get("skill")
    if not isinstance(skill, str) or not skill.strip():
        return None
    key = verdict_key(row)
    wins, losses, ties = _int(row.get("wins")), _int(row.get("losses")), _int(row.get("ties"))
    folder, result = _run_for(row, runs_dir) if runs_dir is not None else (None, None)
    w = working(folder, skill, result)
    w["noise"] = _noise(row.get("_aa")) or w["noise"]  # F11: the stored row is the pooled figure
    w["judge"] = w["judge"] or real_model(row.get("judge"))
    flags = _rec(row)[0].get("flags")
    w["partial"] = w["partial"] or any(isinstance(f, Mapping) and f.get("key") == "partial"
                                       for f in (flags if isinstance(flags, list) else []))
    w["tool_driven"] = any(isinstance(f, Mapping) and f.get("key") == "tool_driven"
                           for f in (flags if isinstance(flags, list) else []))
    w["judge_unread"] = any(isinstance(f, Mapping) and f.get("key") == "judge_unread"
                            for f in (flags if isinstance(flags, list) else []))
    # S8: the counts above are pooled over runs, the task list below is one run's
    w["latest_only"] = isinstance(row.get("pool_runs"), int) and row["pool_runs"] > 1
    counts = row.get("counts") if isinstance(row.get("counts"), Mapping) else {}
    if not counts and isinstance(result, Mapping) and isinstance(result.get("counts"), Mapping):
        counts = result["counts"]
    return {
        "skill": skill, "status": "completed", "key": key, "strength": verdict_strength(row, key), "run": w.get("run"),
        "source": row.get("source") if isinstance(row.get("source"), str) else None,
        # times the skill was opened, how many could be replayed, how many this test used (None if unknown)
        "uses": _int(counts["uses"]) if isinstance(counts.get("uses"), int) else None,
        "eligible": _int(counts["eligible"]) if isinstance(counts.get("eligible"), int) else None,
        "tested": _int(counts["tested"]) if isinstance(counts.get("tested"), int) else None,
        "wins": wins, "losses": losses, "ties": ties, "n": wins + losses + ties,
        "model": real_model(row.get("model")), "date": row.get("date") if isinstance(row.get("date"), str) else None,
        "low": _pct(row.get("low")), "high": _pct(row.get("high")), "working": w,
        # F01: how many tasks and runs this verdict rests on (None on rows saved before pooling)
        "pool_tasks": row.get("pool_tasks") if isinstance(row.get("pool_tasks"), int) else None,
        "pool_runs": row.get("pool_runs") if isinstance(row.get("pool_runs"), int) else None,
        "pool_line": _pool_line(row),
        "same_judge": _same_judge(row.get("model"), w.get("judge")),
    }


def page_failure(run_dir: Path) -> Optional[dict[str, Any]]:
    """Sanitized scalar summary of a failed run folder for the Desktop page; None when not failed."""
    failure = load_failure(run_dir)
    if failure is None:
        return None
    kind = str(failure.get("kind") or run_kind(run_dir.name))
    skill = failure.get("skill") if isinstance(failure.get("skill"), str) and failure.get("skill") else run_skill(run_dir.name)
    stamp = run_dir.name.split("-", 2)
    date = f"{stamp[0][:4]}-{stamp[0][4:6]}-{stamp[0][6:8]}" if len(stamp) > 1 and stamp[0].isdigit() and len(stamp[0]) == 8 else None
    code = str(failure.get("error_code") or "internal_error")
    reason = sb_copy.FAILURE_REASONS.get(code, sb_copy.FAILURE_REASONS["internal_error"])
    if "{skill}" in reason:
        reason = reason.format(skill=skill or "skill")
    return {
        "run": run_dir.name,
        "skill": skill,
        "kind": kind,
        "status": "failed",
        "stage": str(failure.get("stage") or "setup"),
        "error_code": code,
        "reason": reason,
        "attempted_calls": _int(failure.get("attempted_calls")),
        "date": date,
    }


def _pool_line(row: Mapping[str, Any]) -> Optional[str]:
    from . import evidence as sb_evidence
    return sb_evidence.pool_line(row.get("pool_tasks"), row.get("pool_runs"))


def _same_judge(subject: Any, judge: Any) -> bool:
    """The Same-model judge flag for a page row (recommend.same_judge)."""
    from . import recommend as sb_recommend
    return sb_recommend.same_judge(subject, judge)


_JUDGED = re.compile(r":\s*(win|loss|tie|error)\s*$")
RUNNING_STALE_S = 3 * 60


LIVE_STALE_S = 60  # live.json is rewritten every 4 s while a run goes; older than this, the run is gone


def running(runs_dir: Optional[Path] = None, now: Optional[float] = None) -> Optional[dict[str, Any]]:
    """The test going right now: ``{run, skill, done, total, line, session_id}`` or None.

    First choice is ``live.json`` beside the runs folder: the run writes it every few seconds with the
    same numbers and line as its popup, and deletes it when it ends (the page said
    0 of 16 while the popup said 11 of 16, and a failed run still showed as running). Without it (a
    run from the terminal), a run folder with no result that has logged a call in the last 3 minutes."""
    root = runs_dir or sb_paths.runs_dir()
    now = time.time() if now is None else now
    try:
        live = json.loads((root.parent / "live.json").read_text(encoding="utf-8"))
        if isinstance(live, Mapping) and now - float(live.get("updated") or 0) < LIVE_STALE_S:
            return {"run": "", "skill": str(live.get("skill") or "") or None,
                    "done": live.get("done") if isinstance(live.get("done"), int) else None,
                    "total": live.get("total") if isinstance(live.get("total"), int) and live.get("total") else None,
                    "line": str(live.get("line") or ""), "session_id": str(live.get("session_id") or "")}
    except (OSError, ValueError, TypeError):
        pass
    try:
        dirs = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.name, reverse=True)[:5]
    except OSError:
        return None
    for d in dirs:
        if (d / RESULT_FILE).is_file() or (d / FAILURE_FILE).is_file() or _has_interruption_marker(d):
            continue
        try:
            stamps = [f.stat().st_mtime for f in d.iterdir() if f.is_file()] or [d.stat().st_mtime]
        except OSError:
            continue
        if now - max(stamps) > RUNNING_STALE_S or not (d / "calls.jsonl").is_file():
            continue  # stale, or never made a call (a start that failed): not running
        done = total = None
        try:
            plan = json.loads((d / "plan.json").read_text(encoding="utf-8"))
            per = plan.get("per_skill") if isinstance(plan.get("per_skill"), Mapping) else {}
            total = sum(_int(v.get("tasks")) for v in per.values() if isinstance(v, Mapping))
            aa = plan.get("aa") if isinstance(plan.get("aa"), Mapping) else {}
            total += _int(aa.get("tasks"))
        except (OSError, ValueError, AttributeError):
            total = None
        try:
            with (d / "progress.log").open(encoding="utf-8") as fh:
                done = sum(1 for line in fh if _JUDGED.search(line))
        except OSError:
            done = None
        if not total:
            total = done = None
        return {"run": d.name, "skill": run_skill(d.name), "done": done, "total": total}
    return None


NOTE_FILE = "NOTE.txt"


def _live_info(root: Path, now: float) -> Optional[Mapping[str, Any]]:
    """``live.json`` when it is fresh (a run is going in some process), else None."""
    try:
        live = json.loads((root.parent / "live.json").read_text(encoding="utf-8"))
        if isinstance(live, Mapping) and now - float(live.get("updated") or 0) < LIVE_STALE_S:
            return live
    except (OSError, ValueError, TypeError):
        pass
    return None


def _is_live_folder(name: str, live: Optional[Mapping[str, Any]]) -> bool:
    if live is None:
        return False
    if str(live.get("kind") or "") == "selftest":
        return run_kind(name) == "selftest"
    return run_kind(name) == "verdict" and (run_skill(name) or "") == sb_paths.safe_name(str(live.get("skill") or ""))


def _has_interruption_marker(run_dir: Path) -> bool:
    if (run_dir / NOTE_FILE).is_file():
        return True
    log = run_dir / "progress.log"
    try:
        if log.is_file():
            text = log.read_text(encoding="utf-8", errors="replace")
            return any(line.startswith("[stop]") for line in text.splitlines())
    except OSError:
        return False
    return False


def run_status(run_dir: Path, *, live: Optional[Mapping[str, Any]] = None, now: Optional[float] = None) -> str:
    """Canonical run folder status: ``completed`` | ``failed`` | ``running`` | ``interrupted`` | ``abandoned``."""
    now = time.time() if now is None else now
    if load_result(run_dir) is not None:
        return "completed"
    if load_failure(run_dir) is not None:
        return "failed"
    if _has_interruption_marker(run_dir):
        return "interrupted"
    if live is None:
        live = _live_info(run_dir.parent, now)
    if _is_live_folder(run_dir.name, live):
        return "running"
    try:
        stamps = [f.stat().st_mtime for f in run_dir.iterdir() if f.is_file()] or [run_dir.stat().st_mtime]
        if (run_dir / "calls.jsonl").is_file() and now - max(stamps) <= RUNNING_STALE_S:
            return "running"
    except OSError:
        pass
    return "abandoned"


def mark_interrupted(runs_dir: Optional[Path] = None, now: Optional[float] = None) -> list[Path]:
    """Close run folders a Hermes restart cut off: no ``result.json``, no ``failure.json``, no
    ``[stop]``/``[failed]`` line in ``progress.log``, no file written for ``RUNNING_STALE_S``, and
    not the run ``live.json`` says is going. Adds one ``[stop]`` line and a ``NOTE.txt`` (0600).
    Only touches run folders; idempotent. Never raises."""
    from . import copy as sb_copy
    root = runs_dir or sb_paths.runs_dir()
    now = time.time() if now is None else now
    out: list[Path] = []
    try:
        dirs = [d for d in root.iterdir() if d.is_dir() and (run_skill(d.name) or "-selftest-" in d.name)]
    except OSError:
        return out
    live = _live_info(root, now)
    for d in sorted(dirs, key=lambda p: p.name):
        try:
            log = d / "progress.log"
            if ((d / RESULT_FILE).exists() or (d / FAILURE_FILE).exists() or (d / NOTE_FILE).exists()
                    or not log.is_file() or _is_live_folder(d.name, live)):
                continue
            stamps = [f.stat().st_mtime for f in d.iterdir() if f.is_file()]
            if not stamps or now - max(stamps) <= RUNNING_STALE_S:
                continue
            text = log.read_text(encoding="utf-8", errors="replace")
            if any(line.startswith(("[stop]", "[failed]")) for line in text.splitlines()):
                continue
            with log.open("a", encoding="utf-8") as fh:
                fh.write(("" if not text or text.endswith("\n") else "\n") + sb_copy.INTERRUPTED_STOP + "\n")
            note = sb_paths.private_file(d / NOTE_FILE)
            note.write_text(sb_copy.INTERRUPTED_NOTE + "\n", encoding="utf-8")
            out.append(d)
        except OSError:
            continue
    return out


__all__ = ["REPORT_FILE", "RESULT_FILE", "FAILURE_FILE", "RUN_STATUSES", "mark_interrupted", "run_status",
           "CAVEAT", "plural", "real_model", "finished_runs", "failed_runs", "find_run", "find_latest_run",
           "load_result", "load_failure", "save_failure", "models_from_calls", "next_step_text", "build",
           "version_line", "headline", "save", "saved_or_built", "terminal", "run_kind", "run_skill",
           "lost_reasons", "clean_reason", "VERDICT_KEYS", "verdict_key", "verdict_strength", "working",
           "page_result", "page_failure", "running"]
