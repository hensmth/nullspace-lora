"""Fail-closed Lean 4.36.0 verifier, 13-gram/structural HoldoutIndex, and cryptographic provenance."""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nullspace_lora.config import (
    ensure_header_ends_with_by,
    extract_lean_proof_body,
    resolve_lean_project_dir,
)

ALLOWED_AXIOMS: frozenset[str] = frozenset({"propext", "Classical.choice", "Quot.sound"})
GENESIS_PROVENANCE_SHA256: str = "0" * 64
_HOLDOUT_TEXT_KEYS: tuple[str, ...] = (
    "formal_statement", "formal_statement_easy", "lean4_formalization",
    "statement", "declaration", "theorem_header", "prompt", "problem",
)

_DECL_NAME_RE = re.compile(r"\b(theorem|lemma|example)\s+(?:«[^»]+»|[A-Za-z_][A-Za-z0-9_'.]*)")
_LAST_DECL_NAME_RE = re.compile(
    r"(?m)^[ \t]*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|nonrec|unsafe|partial)\s+)*"
    r"(?:theorem|lemma)\s+(«[^»]+»|[A-Za-z_][A-Za-z0-9_'.]*)"
)
_AXIOMS_LINE_RE = re.compile(r"depends on axioms:\s*\[([^\]]*)\]")
_NO_AXIOMS_RE = re.compile(r"does not depend on any axioms")
_MAX_HEARTBEATS_RE = re.compile(
    r"(?m)^[ \t]*set_option[ \t]+maxHeartbeats\b[^\n]*?(?:\bin[ \t]+|(?=\n|$))"
)
_FORBIDDEN_PROOF_RE = re.compile(
    r"\blocal\s+instance\b|\b(?:debug\.)?skipKernelTC\b|\bimport\s+(?:System|IO|Lean|Init\.System)\b"
    r"|\b(?:sorry|admit|axiom|opaque|constant|unsafe|partial|implemented_by|extern|"
    r"native_decide|decide_cbv|sorryAx|admitAx|lcProof|set_option|macro|macro_rules|elab|elab_rules|"
    r"syntax|syntax_cat|declare_syntax_cat|run_meta|run_tac|run_cmd|run_elab|initialize|builtin_initialize|IO|dbg_trace|hint|"
    r"import|end|namespace|section|theorem|lemma|def|abbrev|inductive|structure|class|instance)\b"
    r"|\bopen\s+(?:scoped\s+)?(?:(?:(?!\bin\b)[A-Za-z0-9_.' \t])*\b)?(?:Lean|Elab|Meta|System|IO)\b"
    r"|\b(?:Lean\.(?:Elab|Meta|Core|Parser|Environment|Expr|Command|Syntax|Macro)|System\.[A-Za-z_]|IO\.)"
    r"|(?m:^[ \t]*#[A-Za-z_]\w*)|#(?:eval|print|check|exit|explode|guard(?:_msgs)?|reduce|synth|align|where)\b|[«»]"
    r"|\b(?:exact|apply|rw|rwa|erw|simp|simp_all|dsimp|try|grind|aesop|omega|linarith|norm_num|ring|decide)\?"
)
_FORBIDDEN_HEADER_RE = re.compile(
    r"\bopen\s+(?:scoped\s+)?(?:(?:(?!\bin\b)[A-Za-z0-9_.' \t])*\b)?(?:Lean|Elab|Meta|System|IO)\b"
    r"|\bimport\s+(?:System|IO|Lean|Init\.System)\b|\b(?:debug\.)?skipKernelTC\b|\bmaxHeartbeats\s+0+\b|\btrace\."
    r"|\b(?:Lean\.(?:Elab|Meta|Core|Parser|Environment|Expr|Command|Syntax|Macro)|System\.[A-Za-z_]|IO\.)"
    r"|(?m:^[ \t]*#[A-Za-z_]\w*)|#(?:eval|print|check|exit|explode|guard(?:_msgs)?|reduce|synth)\b"
    r"|\b(?:unsafe|partial|extern|implemented_by|axiom|sorry|admit|sorryAx|admitAx|lcProof|"
    r"native_decide|decide_cbv|dbg_trace|run_cmd|run_meta|run_tac|run_elab|macro|macro_rules|elab|elab_rules|"
    r"syntax|syntax_cat|declare_syntax_cat|initialize|builtin_initialize)\b"
)
_STANDALONE_PI_RE = re.compile(r"(?<![\w'₀-₉ₐ-ₜ])π(?![\w'₀-₉ₐ-ₜ])")
_PI_BINDER_RE = re.compile(
    r"(?:(?:^|[\s(\[{⦃,])(?:(?:fun|let)\b|[∀∃λ])\s*(?:[\(\{⦃\[]\s*)?(?:[^\W\d][\w']*\s+)*π(?![\w'₀-₉ₐ-ₜ])"
    r"|[\(\{⦃\[]\s*(?:[^\W\d][\w']*\s+)*π(?![\w'₀-₉ₐ-ₜ])\s*(?:[^\W\d][\w']*\s*)*:(?!=)|(?<![\w'₀-₉ₐ-ₜ])π\s*:(?!=))"
)
_FACTORIAL_RE = re.compile(r"[\w\)\]]\s*!(?!=)")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+|[∀∃λ→↔≤≥≠∧∨¬∑∏ℕℤℚℝℂ∈∉⊆⊂∪∩×·∘∣√π∞]+|[^\s]")


def strip_lean_comments(text: str) -> str:
    """Char-level Lean 4 lexer stripping `--`, nested `/- ... -/`, and masking strings/chars."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        pair = text[i : i + 2]
        if pair == "--":
            j = text.find("\n", i + 2)
            i = n if j == -1 else j
        elif pair == "/-":
            start, depth, i, buf = i, 1, i + 2, [" "]
            while i < n and depth > 0:
                p2 = text[i : i + 2]
                if p2 == "/-":
                    depth, i = depth + 1, i + 2
                elif p2 == "-/":
                    depth, i = depth - 1, i + 2
                else:
                    if text[i] == "\n":
                        buf.append("\n")
                    i += 1
            if depth > 0:
                out.append(text[start:])
                break
            out.extend(buf)
        elif text[i] == '"':
            start, closed, i = i, False, i + 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == '"':
                    closed, i = True, i + 1
                    break
                else:
                    i += 1
            out.append('""' if closed else text[start:])
        elif text[i] == "'" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] in "_'»")):
            step = (
                3 if (i + 2 < n and text[i + 1] not in "'\\\n" and text[i + 2] == "'")
                else 4 if (i + 3 < n and text[i + 1] == "\\" and text[i + 3] == "'")
                else 0
            )
            out.append("''" if step else "'")
            i += step or 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def normalize_statement_for_hash(statement: str) -> str:
    """Canonical structural normalization (strips imports, comments, declaration name, and proof)."""
    clean = strip_lean_comments(str(statement or "").replace("\r\n", "\n"))
    lines = [
        ln for ln in clean.splitlines()
        if not re.match(r"^\s*(?:import|open|set_option|namespace|end|section|/--)\b", ln)
    ]
    body = re.split(r":=\s*(?:by\b|sorry\b)", "\n".join(lines), maxsplit=1)[0]
    return re.sub(r"\s+", " ", _DECL_NAME_RE.sub(r"\1 _DECL_", body)).strip()


def statement_hash(statement: str) -> str:
    return hashlib.sha256(normalize_statement_for_hash(statement).encode("utf-8")).hexdigest()


def _shingles_13(text: str) -> set[str]:
    toks = _TOKEN_RE.findall(normalize_statement_for_hash(text))
    if len(toks) < 13:
        return set()
    return {
        hashlib.blake2b(" ".join(toks[i : i + 13]).encode("utf-8"), digest_size=8).hexdigest()
        for i in range(len(toks) - 12)
    }


def _extract_holdout_texts(row: Mapping[str, Any]) -> list[str]:
    return [v for k in _HOLDOUT_TEXT_KEYS if isinstance((v := row.get(k)), str) and len(v.strip()) >= 20]

class HoldoutIndex:
    """Fail-closed exact structural hash + 13-gram shingle decontamination index."""

    def __init__(self, stmt_hashes: set[str], shingles: set[str], suites_loaded: int, rows_indexed: int) -> None:
        self.stmt_hashes, self.shingles = frozenset(stmt_hashes), frozenset(shingles)
        self.suites_loaded, self.rows_indexed = suites_loaded, rows_indexed

    @classmethod
    def from_holdout_root(cls, holdout_root: Path, *, fail_if_empty: bool = True) -> HoldoutIndex:
        if not holdout_root.is_dir():
            if fail_if_empty:
                raise RuntimeError(f"Fail-closed HoldoutIndex missing directory: {holdout_root}")
            return cls(set(), set(), 0, 0)
        hashes: set[str] = set()
        shingles: set[str] = set()
        suites, rows_n = 0, 0
        for fp in sorted(holdout_root.rglob("*.jsonl")):
            if ".decontam_cache" in fp.parts:
                continue
            suites += 1
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not (s := line.strip()):
                    continue
                with suppress(json.JSONDecodeError):
                    if not isinstance((row := json.loads(s)), Mapping):
                        continue
                    rows_n += 1
                    for txt in _extract_holdout_texts(row):
                        if len(norm := normalize_statement_for_hash(txt)) >= 16:
                            hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
                            shingles.update(_shingles_13(txt))
        if fail_if_empty and (not hashes or suites == 0):
            raise RuntimeError(f"Fail-closed HoldoutIndex is empty under {holdout_root}")
        return cls(hashes, shingles, suites, rows_n)

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> HoldoutIndex:
        idx = (json.loads(manifest_path.read_text(encoding="utf-8")).get("holdout_index")) or {}
        if not (hashes := set(idx.get("stmt_hashes") or [])):
            raise RuntimeError(f"Fail-closed HoldoutIndex in {manifest_path} is empty!")
        return cls(hashes, set(idx.get("shingles_13") or []), int(idx.get("suites_loaded", 0)), int(idx.get("rows_indexed", 0)))

    def to_serializable(self) -> dict[str, Any]:
        return {"suites_loaded": self.suites_loaded, "rows_indexed": self.rows_indexed, "stmt_hashes": sorted(self.stmt_hashes), "shingles_13": sorted(self.shingles)}

    def is_contaminated(self, text: str) -> bool:
        if statement_hash(text) in self.stmt_hashes:
            return True
        cand = _shingles_13(text)
        return bool(cand and not cand.isdisjoint(self.shingles))


def static_check_proof_body(proof_body: str) -> tuple[bool, str | None]:
    """Static anti-cheat and unfrozen-`?` check on the stripped proof tactic body."""
    if not (body := str(proof_body or "").strip()):
        return False, "empty_proof_body"
    cleaned = strip_lean_comments(body)
    if "/-" in cleaned:
        return False, "unterminated_block_comment"
    if not cleaned.strip():
        return False, "comment_only_proof"
    m = _FORBIDDEN_PROOF_RE.search(cleaned)
    return (False, f"forbidden_token:{m.group(0)}") if m is not None else (True, None)


def static_check_header_safety(header: str) -> tuple[bool, str | None]:
    """Reject metaprogramming/unsound tokens in seed theorem headers."""
    if not (hdr := str(header or "").strip()):
        return False, "empty_header"
    cleaned = strip_lean_comments(hdr)
    if "/-" in cleaned:
        return False, "unterminated_block_comment"
    m = _FORBIDDEN_HEADER_RE.search(cleaned)
    return (False, f"forbidden_header_token:{m.group(0)}") if m is not None else (True, None)


def is_safe_lean_header(header: str) -> bool:
    """Return True iff comment-stripped Lean header contains no metaprogramming/unsound escapes."""
    return static_check_header_safety(header)[0]


def extract_declaration_name(theorem_header: str) -> str | None:
    matches = _LAST_DECL_NAME_RE.findall(strip_lean_comments(theorem_header))
    return matches[-1].strip() if matches else None


def assemble_lean_verification_unit(theorem_header: str, proof_body: str, *, include_import: bool = True) -> tuple[str, str]:
    """Assemble header-locked Lean 4 verification unit + `#print axioms` (`(src, decl_name)`)."""
    hdr = _MAX_HEARTBEATS_RE.sub("", ensure_header_ends_with_by(theorem_header)).strip()
    imports = [ln for ln in hdr.splitlines() if re.match(r"^\s*import\s+", ln)]
    hdr_body = "\n".join(ln for ln in hdr.splitlines() if not re.match(r"^\s*import\s+", ln)).strip()
    if include_import and not imports:
        imports = ["import Mathlib"]
    decl_name = extract_declaration_name(hdr_body)
    if not decl_name:
        decl_name = "_arena_core_target"
        hdr_body = re.sub(r"\bexample\b", f"theorem {decl_name}", hdr_body, count=1)
    indented = "\n".join("  " + ln if ln.strip() else "" for ln in proof_body.splitlines())
    prefix = ("\n".join(imports) + "\n") if include_import else ""
    hdr_nc, proof_nc = strip_lean_comments(hdr_body), strip_lean_comments(proof_body)
    scopes = (
        ("open scoped Real\n" if ((_STANDALONE_PI_RE.search(hdr_nc) or _STANDALONE_PI_RE.search(proof_nc)) and not re.search(r"\bopen\b[^\n]*(?<!\.)\bReal\b(?!\.)", hdr_nc) and not _PI_BINDER_RE.search(hdr_nc)) else "")
        + ("open scoped Nat\n" if ((_FACTORIAL_RE.search(hdr_nc) or _FACTORIAL_RE.search(proof_nc)) and not re.search(r"\bopen\b[^\n]*(?<!\.)\bNat\b(?!\.)", hdr_nc)) else "")
        + ("open scoped Topology\n" if (("𝓝" in hdr_nc or "𝓝" in proof_nc) and not re.search(r"\bopen\b[^\n]*(?<!\.)\bTopology\b(?!\.)", hdr_nc)) else "")
    )
    unit = (
        f"{prefix}set_option maxHeartbeats 200000\nset_option autoImplicit false\n"
        f"{scopes}{hdr_body}\n{indented}\n#print axioms {decl_name}\n"
    )
    return unit, decl_name


@dataclass(frozen=True)
class VerifyResult:
    passed: bool
    axioms: tuple[str, ...] = ()
    error: str | None = None
    infra_error: str | None = None
    elapsed_sec: float = 0.0
    proof_body: str = ""


def _parse_axioms_from_messages(messages: Sequence[str], decl_name: str | None = None) -> tuple[bool, tuple[str, ...], str | None]:
    """Validate `#print axioms` output strictly against `ALLOWED_AXIOMS`, anchored to `decl_name`."""
    saw, found = False, set()
    if decl_name:
        clean = decl_name.strip("«»")
        pat = f"(?:{re.escape(decl_name)}|{re.escape(clean)})" if clean != decl_name else re.escape(decl_name)
        anc = re.compile(rf"'{pat}'\s+(?:depends on axioms:\s*\[([^\]]*)\]|(does not depend on any axioms))")
        for msg in messages:
            for m in anc.finditer(msg):
                saw = True
                if m.group(1) is not None:
                    found.update(t for r in m.group(1).split(",") if (t := r.strip()))
    else:
        for msg in messages:
            saw = saw or bool(_NO_AXIOMS_RE.search(msg))
            for m in _AXIOMS_LINE_RE.finditer(msg):
                saw = True
                found.update(t for r in m.group(1).split(",") if (t := r.strip()))
    if not saw:
        return False, tuple(sorted(found)), "missing_axiom_report"
    if disallowed := sorted(found - ALLOWED_AXIOMS):
        return False, tuple(sorted(found)), f"disallowed_axioms:{','.join(disallowed)}"
    return True, tuple(sorted(found)), None


def _lean_env() -> dict[str, str]:
    env = dict(os.environ)
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = f"{elan_bin}{os.pathsep}{env['PATH']}" if env.get("PATH") else elan_bin
    return env


def _kill_process_group(proc: subprocess.Popen[Any]) -> None:
    """Kill the entire POSIX process group of `proc` (fallback to `proc.kill()`), preventing zombies."""
    with suppress(Exception):
        if os.name == "posix" and proc.pid > 0:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                proc.kill()
        else:
            proc.kill()
    with suppress(Exception):
        proc.wait(timeout=3.0)
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        with suppress(Exception):
            if stream is not None:
                stream.close()


def _proc_tree_rss_bytes(pid: int) -> int:
    """Return process-tree RSS bytes (`RssAnon` on Linux `/proc`, `ps` tree RSS on macOS)."""
    if os.name != "posix" or pid <= 0:
        return 0
    if sys.platform == "darwin":
        with suppress(Exception):
            out = subprocess.check_output(["ps", "-o", "pid=,ppid=,rss=", "-ax"], text=True, stderr=subprocess.DEVNULL, timeout=3.0)
            children: dict[int, list[int]] = {}
            rss_kb: dict[int, int] = {}
            for ln in out.splitlines():
                if len(pts := ln.split()) >= 3 and pts[0].isdigit() and pts[1].isdigit() and pts[2].isdigit():
                    p_i, pp_i = int(pts[0]), int(pts[1])
                    rss_kb[p_i] = int(pts[2])
                    children.setdefault(pp_i, []).append(p_i)
            seen, stack, total = set(), [pid], 0
            while stack and len(seen) < 64:
                if (cur := stack.pop()) in seen:
                    continue
                seen.add(cur)
                total += rss_kb.get(cur, 0) * 1024
                stack.extend(children.get(cur, ()))
            return total
        return 0
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        page_size = 4096
    seen, stack, total = set(), [pid], 0
    while stack and len(seen) < 64:
        if (cur := stack.pop()) in seen:
            continue
        seen.add(cur)
        with suppress(Exception):
            parts = (Path("/proc") / str(cur) / "statm").read_text(encoding="utf-8").split()
            total += (max(0, int(parts[1]) - int(parts[2])) if len(parts) >= 3 else (int(parts[1]) if len(parts) >= 2 else 0)) * page_size
        with suppress(Exception):
            for td in (Path("/proc") / str(cur) / "task").iterdir():
                if (ch := td / "children").is_file():
                    stack.extend(int(t) for t in ch.read_text(encoding="utf-8", errors="ignore").split() if t.isdigit())
    return total


def _available_ram_gb() -> float | None:
    if sys.platform == "darwin":
        with suppress(Exception):
            out = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL, timeout=3.0)
            m_pg = re.search(r"page size of (\d+) bytes", out)
            pg = int(m_pg.group(1)) if m_pg else 16384
            pages = sum(int(m.group(1)) for k in ("Pages free", "Pages inactive", "Pages speculative") if (m := re.search(rf"{k}:\s+(\d+)", out)))
            return (pages * pg) / (1024.0**3) if pages > 0 else None
        return None
    if (meminfo := Path("/proc/meminfo")).is_file():
        with suppress(Exception):
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:") and len(parts := line.split()) >= 2:
                    return float(parts[1]) / (1024.0 * 1024.0)
    return None


def get_lean_version(project_dir: Path | str | None = None) -> str:
    """Return pinned Lean toolchain string (`lean-toolchain` -> `lean --version` -> `'unknown'`)."""
    tc = resolve_lean_project_dir(project_dir) / "lean-toolchain"
    if tc.is_file() and (first := next((ln.strip() for ln in tc.read_text(encoding="utf-8").splitlines() if ln.strip()), "")):
        return first
    with suppress(Exception):
        out = subprocess.check_output(
            ["lean", "--version"], env=_lean_env(), text=True, stderr=subprocess.DEVNULL, timeout=5.0
        )
        if first := next((ln.strip() for ln in out.splitlines() if ln.strip()), ""):
            return first
    return "unknown"


def _popen_lean(cmd: Sequence[str], cwd: Path, *, bufsize: int = -1, stderr: int = subprocess.PIPE) -> subprocess.Popen[str]:
    kw: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
    return subprocess.Popen(
        list(cmd), cwd=str(Path(cwd).resolve()), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=stderr, text=True, encoding="utf-8", errors="replace",
        bufsize=bufsize, env=_lean_env(), **kw,
    )


class _ReplWorker:
    """Persistent Lean 4.36.0 REPL worker with Mathlib pre-imported, PG-kill, and RSS/check recycle."""

    MAX_CHECKS_BEFORE_RECYCLE = 200
    MAX_RSS_BYTES = int(2.0 * (1024**3))

    def __init__(self, project_dir: Path, repl_bin: Path, init_timeout: float = 240.0) -> None:
        self.project_dir, self.repl_bin, self.init_timeout = Path(project_dir).resolve(), Path(repl_bin).resolve(), init_timeout
        self.proc: subprocess.Popen[str] | None = None
        self.base_env: int | None = None
        self.checks_done, self._baseline_rss_bytes = 0, 0
        self._start()

    def _start(self) -> None:
        self.close()
        self.proc = _popen_lean(["lake", "env", str(self.repl_bin)], self.project_dir, bufsize=1, stderr=subprocess.DEVNULL)
        resp = self._send({"cmd": "import Mathlib\n"}, timeout=self.init_timeout)
        if resp is None or "env" not in resp:
            self.close()
            raise RuntimeError(f"Lean REPL failed to import Mathlib: {resp!r}")
        self.base_env, self.checks_done = int(resp["env"]), 0
        self._baseline_rss_bytes = _proc_tree_rss_bytes(self.proc.pid)

    def _needs_recycle(self, *, check_rss: bool = True) -> bool:
        if self.proc is None or self.proc.poll() is not None or self.base_env is None or self.checks_done >= self.MAX_CHECKS_BEFORE_RECYCLE:
            return True
        return bool(
            check_rss and self.checks_done > 0 and self.checks_done % 10 == 0 and self._baseline_rss_bytes > 0
            and max(0, _proc_tree_rss_bytes(self.proc.pid) - self._baseline_rss_bytes) > self.MAX_RSS_BYTES
        )

    def _send(self, payload: dict[str, Any], timeout: float) -> dict[str, Any] | None:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None or self.proc.poll() is not None:
            return None
        try:
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n\n")
            self.proc.stdin.flush()
        except OSError:
            return None
        result_box: list[str] = []
        err_box: list[Exception] = []

        def _reader() -> None:
            buf: list[str] = []
            try:
                assert self.proc is not None and self.proc.stdout is not None
                while line := self.proc.stdout.readline():
                    if not line.strip():
                        if buf:
                            break
                        continue
                    buf.append(line)
                    try:
                        json.loads("".join(buf))
                        break
                    except json.JSONDecodeError:
                        continue
                result_box.append("".join(buf))
            except Exception as exc:  # pragma: no cover
                err_box.append(exc)

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout=timeout)
        if t.is_alive() or err_box or not result_box or not result_box[0].strip():
            return None
        with suppress(json.JSONDecodeError):
            obj = json.loads(result_box[0])
            return obj if isinstance(obj, dict) else None
        return None

    def verify(self, lean_src: str, timeout_sec: float, decl_name: str | None = None) -> VerifyResult:
        t0 = time.perf_counter()
        if self._needs_recycle(check_rss=False):
            try:
                self._start()
            except Exception as exc:
                return VerifyResult(False, infra_error=f"repl_restart_failed:{exc}", elapsed_sec=time.perf_counter() - t0)
        resp = self._send({"cmd": lean_src, "env": self.base_env}, timeout=timeout_sec)
        self.checks_done += 1
        if resp is None:
            self.close()
            return VerifyResult(False, error="timeout_or_repl_eof", elapsed_sec=time.perf_counter() - t0)
        if "message" in resp and "messages" not in resp and "env" not in resp:
            res = VerifyResult(False, error=str(resp["message"])[:300], elapsed_sec=time.perf_counter() - t0)
        else:
            errors, infos = [], []
            for m in resp.get("messages") or []:
                sev, txt = str(m.get("severity") or "").lower(), str(m.get("data") or "")
                if sev == "error":
                    errors.append(txt.strip())
                elif sev == "warning" and "sorry" in txt.lower():
                    errors.append(f"sorry_warning:{txt.strip()}")
                else:
                    infos.append(txt)
            if errors:
                res = VerifyResult(False, error=errors[0][:300], elapsed_sec=time.perf_counter() - t0)
            else:
                ok_ax, axioms, ax_err = _parse_axioms_from_messages(infos, decl_name=decl_name)
                res = VerifyResult(ok_ax, axioms=axioms, error=None if ok_ax else ax_err, elapsed_sec=time.perf_counter() - t0)
        if self._needs_recycle():
            try:
                self._start()
            except Exception:
                self.close()
        return res

    def close(self) -> None:
        if self.proc is not None:
            _kill_process_group(self.proc)
            self.proc, self.base_env = None, None


class LeanVerifierPool:
    """Thread-safe persistent Lean 4.36.0 REPL pool with `lake env lean --stdin` fallback."""

    def __init__(self, project_dir: Path | str, *, num_workers: int = 8, timeout_sec: float = 30.0) -> None:
        self.project_dir = resolve_lean_project_dir(project_dir).resolve()
        req_w = max(1, int(num_workers))
        if (avail_gb := _available_ram_gb()) is not None:
            req_w = max(1, min(req_w, int(avail_gb // 6.5)))
        self.num_workers, self.timeout_sec = req_w, float(timeout_sec)
        self._repl_bin = self._find_repl_binary()
        self._pool: queue.Queue[_ReplWorker] = queue.Queue()
        self._workers: list[_ReplWorker] = []
        self._using_repl = False
        if self._repl_bin is not None:
            self._init_workers()

    def _find_repl_binary(self) -> Path | None:
        rels = (".lake/packages/REPL/.lake/build/bin/repl", ".lake/packages/REPL/.lake/build/bin/repl.exe", ".lake/build/bin/repl", ".lake/build/bin/repl.exe")
        return next((cand.resolve() for r in rels if (cand := self.project_dir / r).is_file()), None)

    def _init_workers(self) -> None:
        assert self._repl_bin is not None
        errs: list[str] = []
        with ThreadPoolExecutor(max_workers=min(3, self.num_workers)) as ex:
            for fut in [ex.submit(_ReplWorker, self.project_dir, self._repl_bin) for _ in range(self.num_workers)]:
                try:
                    w = fut.result()
                    self._workers.append(w)
                    self._pool.put(w)
                except Exception as exc:
                    errs.append(str(exc))
        self._using_repl = bool(self._workers)
        if not self._using_repl:
            raise RuntimeError(f"Lean REPL binary exists ({self._repl_bin}) but 0/{self.num_workers} workers started: {errs[:2]}")
        print(f"[verifier] Lean 4.36.0 REPL pool ready: {len(self._workers)}/{self.num_workers} workers", flush=True)

    def _can_use_repl(self, theorem_header: str) -> bool:
        return self._using_repl and all(
            (imp := m.group(1).strip()) in ("Mathlib", "Aesop", "Init", "Std") or imp.startswith("Mathlib.")
            for m in re.finditer(r"(?m)^\s*import\s+([^\s]+)", theorem_header)
        )

    def _verify_clean_body(self, theorem_header: str, proof_body: str, *, timeout_sec: float) -> VerifyResult:
        if self._can_use_repl(theorem_header):
            lean_src, decl_name = assemble_lean_verification_unit(theorem_header, proof_body, include_import=False)
            w = self._pool.get()
            try:
                res = w.verify(lean_src, timeout_sec=timeout_sec, decl_name=decl_name)
            finally:
                self._pool.put(w)
            return VerifyResult(res.passed, res.axioms, res.error, res.infra_error, res.elapsed_sec, proof_body)
        return self._verify_subprocess(theorem_header, proof_body, timeout_sec=timeout_sec)

    def verify_one(self, theorem_header: str, completion: str, *, timeout_sec: float | None = None) -> VerifyResult:
        proof_body = extract_lean_proof_body(completion, theorem_header=theorem_header)
        ok_static, static_err = static_check_proof_body(proof_body)
        if not ok_static:
            return VerifyResult(False, error=static_err, proof_body=proof_body)
        return self._verify_clean_body(theorem_header, proof_body, timeout_sec=float(timeout_sec or self.timeout_sec))

    def _verify_subprocess(self, theorem_header: str, proof_body: str, timeout_sec: float) -> VerifyResult:
        t0 = time.perf_counter()
        lean_src, decl_name = assemble_lean_verification_unit(theorem_header, proof_body, include_import=True)
        proc: subprocess.Popen[str] | None = None
        try:
            proc = _popen_lean(["lake", "env", "lean", "--stdin"], self.project_dir)
            stdout, stderr = proc.communicate(input=lean_src, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            if proc is not None:
                _kill_process_group(proc)
            return VerifyResult(False, error="timeout", elapsed_sec=time.perf_counter() - t0, proof_body=proof_body)
        except Exception as exc:
            if proc is not None:
                _kill_process_group(proc)
            return VerifyResult(False, infra_error=str(exc), elapsed_sec=time.perf_counter() - t0, proof_body=proof_body)
        out_all = f"{stdout}\n{stderr}"
        if proc.returncode != 0 or "declaration uses 'sorry'" in out_all:
            first_err = next((ln.strip() for ln in out_all.splitlines() if "error:" in ln.lower()), out_all[:250].strip())
            return VerifyResult(False, error=first_err[:300], elapsed_sec=time.perf_counter() - t0, proof_body=proof_body)
        ok_ax, axioms, ax_err = _parse_axioms_from_messages(out_all.splitlines(), decl_name=decl_name)
        return VerifyResult(ok_ax, axioms, None if ok_ax else ax_err, None, time.perf_counter() - t0, proof_body)

    def verify_batch(self, pairs: Sequence[tuple[str, str]], *, timeout_sec: float | None = None) -> list[VerifyResult]:
        if not pairs:
            return []
        t_out = float(timeout_sec or self.timeout_sec)
        results: list[VerifyResult] = [VerifyResult(False)] * len(pairs)
        key_to_indices: dict[tuple[str, str], list[int]] = {}
        for idx, (hdr, comp) in enumerate(pairs):
            body = extract_lean_proof_body(comp, theorem_header=hdr)
            ok_static, static_err = static_check_proof_body(body)
            if not ok_static:
                results[idx] = VerifyResult(False, error=static_err, proof_body=body)
            else:
                key_to_indices.setdefault((hdr, body), []).append(idx)
        if unique_keys := list(key_to_indices):
            with ThreadPoolExecutor(max_workers=self.num_workers) as ex:
                uniq_res = list(ex.map(lambda p: self._verify_clean_body(p[0], p[1], timeout_sec=t_out), unique_keys))
            for key, res in zip(unique_keys, uniq_res, strict=True):
                for idx in key_to_indices[key]:
                    results[idx] = res
        return results

    def close(self) -> None:
        for w in self._workers:
            w.close()
        self._workers.clear()
        self._using_repl = False

    def __enter__(self) -> LeanVerifierPool:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _compute_provenance_entry_sha256(entry: Mapping[str, Any], *, hash_key: str = "entry_sha256") -> str:
    payload = {k: v for k, v in entry.items() if k != hash_key}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def make_provenance_record(
    *, stmt_hash: str, theorem_header: str, proof_body: str, generation: int, round_id: str,
    adapter_sha256: str, git_sha: str, config_sha256: str, axioms: Sequence[str], source: str,
    lean_version: str = "", seed_sha256: str = "", holdout_manifest_sha256: str = "",
    anchor_sha256: str = "", mine_pass_rate: float | None = None,
) -> dict[str, Any]:
    """Build cryptographically stamped teacher-free provenance record."""
    if mine_pass_rate is not None and not math.isfinite(float(mine_pass_rate)):
        raise ValueError(f"mine_pass_rate must be finite, got {mine_pass_rate!r}")
    return {
        "statement_hash": stmt_hash, "theorem_header": theorem_header, "proof_body": proof_body,
        "proof_sha256": hashlib.sha256(proof_body.encode("utf-8")).hexdigest(), "proof_chars": len(proof_body),
        "proof_lines": sum(1 for ln in proof_body.splitlines() if ln.strip()), "generation": int(generation),
        "round_id": str(round_id), "adapter_sha256": str(adapter_sha256), "git_sha": str(git_sha),
        "config_sha256": str(config_sha256), "lean_version": str(lean_version or ""),
        "seed_sha256": str(seed_sha256 or ""), "holdout_manifest_sha256": str(holdout_manifest_sha256 or ""),
        "anchor_sha256": str(anchor_sha256 or ""), "mine_pass_rate": None if mine_pass_rate is None else round(float(mine_pass_rate), 6),
        "axioms": sorted(set(axioms)), "source": str(source), "external_teacher": False,
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

def append_provenance_record(
    provenance_path: Path, record: Mapping[str, Any], *, lean_version: str | None = None,
    seed_sha256: str | None = None, holdout_manifest_sha256: str | None = None,
    anchor_sha256: str | None = None, mine_pass_rate: float | None = None,
) -> dict[str, Any]:
    """Append a hash-chained provenance entry (`prev_sha256` + `entry_sha256`) to `provenance.jsonl`."""
    prev_sha = GENESIS_PROVENANCE_SHA256
    if provenance_path.is_file() and (lines := [s for ln in provenance_path.read_text(encoding="utf-8").splitlines() if (s := ln.strip())]):
        last_row = json.loads(lines[-1])
        prev_sha = str(last_row.get("entry_sha256") or last_row.get("chain_sha256") or _compute_provenance_entry_sha256(last_row))
    entry = dict(record)
    for k, v in (("lean_version", lean_version), ("seed_sha256", seed_sha256), ("holdout_manifest_sha256", holdout_manifest_sha256), ("anchor_sha256", anchor_sha256)):
        entry[k] = str(v if v is not None else entry.get(k) or "")
    if mine_pass_rate is not None:
        if not math.isfinite(float(mine_pass_rate)):
            raise ValueError(f"mine_pass_rate must be finite, got {mine_pass_rate!r}")
        entry["mine_pass_rate"] = round(float(mine_pass_rate), 6)
    else:
        entry.setdefault("mine_pass_rate", None)
    entry.setdefault("proof_lines", sum(1 for ln in str(entry.get("proof_body") or "").splitlines() if ln.strip()))
    entry["prev_sha256"] = prev_sha
    entry.pop("entry_sha256", None)
    entry["entry_sha256"] = _compute_provenance_entry_sha256(entry)
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    with provenance_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    return entry

def _norm_lora_a_key(raw_key: str) -> str | None:
    k = str(raw_key)
    while k.startswith("base_model.model."):
        k = k[len("base_model.model.") :]
    return next(("" if k == s else k[: -len(s)] for s in (".lora_A.default.weight", ".lora_A.weight", "lora_A.default.weight", "lora_A.weight") if k == s or (s.startswith(".") and k.endswith(s))), None)

def _read_lora_a_raw_np(w_file: Path) -> dict[str, Any]:
    import numpy as np
    data = w_file.read_bytes()
    if len(data) < 8 or not (0 < (hlen := struct.unpack("<Q", data[:8])[0]) <= len(data) - 8) or not isinstance(hdr := json.loads(data[8 : 8 + hlen].decode("utf-8")), Mapping):
        return {}
    base, out, dts = 8 + hlen, {}, {"F32": "<f4", "F16": "<f2", "F64": "<f8"}
    for rk, meta in hdr.items():
        if (nk := _norm_lora_a_key(rk)) is None or not isinstance(meta, Mapping):
            continue
        dt, shape, offs = str(meta.get("dtype") or ""), tuple(int(d) for d in (meta.get("shape") or ())), meta.get("data_offsets") or ()
        if len(offs) != 2 or not (0 <= int(offs[0]) <= int(offs[1]) <= len(data) - base) or (dt != "BF16" and dt not in dts):
            return {}
        buf = memoryview(data)[base + int(offs[0]) : base + int(offs[1])]
        arr = ((np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16).view("<f4") if dt == "BF16" else np.frombuffer(buf, dtype=dts[dt]).astype("<f4", copy=False)).reshape(shape)
        out[nk] = np.ascontiguousarray(arr, dtype="<f4")
    return out

def compute_lora_a_sha256_from_file(adapter_path: Path | str) -> str:
    """Torch-free canonical `a0_sha256` from `adapter_model.safetensors` (exact CUDA/MLX parity)."""
    if not (w_file := ad if (ad := Path(adapter_path)).is_file() else ad / "adapter_model.safetensors").is_file():
        return ""
    import numpy as np
    tensors: dict[str, Any] = {}
    try:
        from safetensors import safe_open
        with safe_open(str(w_file), framework="numpy") as fh:
            tensors = {nk: np.ascontiguousarray(fh.get_tensor(rk), dtype="<f4") for rk in list(fh.keys()) if (nk := _norm_lora_a_key(rk)) is not None}
    except Exception:
        tensors = {}
        with suppress(Exception):
            tensors = _read_lora_a_raw_np(w_file)
    if not tensors:
        return ""
    h = hashlib.sha256()
    for k in sorted(tensors):
        arr = np.ascontiguousarray(tensors[k], dtype="<f4")
        h.update(f"{k}\0{tuple(int(d) for d in arr.shape)}\0".encode() + arr.tobytes())
    return h.hexdigest()

def verify_provenance_chain(
    rows: Iterable[Mapping[str, Any]], holdout_index: HoldoutIndex, *,
    expected_git_sha: str | None = None, allowed_adapter_sha256s: set[str] | None = None,
    require_chain: bool = True, expected_config_sha256: str | None = None,
    expected_lean_version: str | None = None, expected_seed_sha256: str | None = None,
    expected_holdout_manifest_sha256: str | None = None, expected_anchor_sha256: str | None = None,
) -> dict[str, Any]:
    """Audit provenance rows for zero teachers/holdouts, safe headers, valid adapters, and hash chain."""
    checked, violations, expected_prev, chain_active = 0, [], GENESIS_PROVENANCE_SHA256, False
    exp_stamps = tuple((k, v) for k, v in (("git_sha", expected_git_sha), ("config_sha256", expected_config_sha256), ("lean_version", expected_lean_version), ("seed_sha256", expected_seed_sha256), ("holdout_manifest_sha256", expected_holdout_manifest_sha256), ("anchor_sha256", expected_anchor_sha256)) if v)
    no_unk_keys = ("git_sha", "config_sha256", "lean_version", "adapter_sha256", "seed_sha256", "holdout_manifest_sha256", "anchor_sha256")
    for i, row in enumerate(rows):
        checked += 1
        ad_sha, hdr, body, pc = str(row.get("adapter_sha256") or "").strip(), str(row.get("theorem_header") or ""), str(row.get("proof_body") or ""), row.get("proof_chars")
        ok_h, ok_s, bad_ax = static_check_header_safety(hdr), static_check_proof_body(body), set(row.get("axioms") or []) - ALLOWED_AXIOMS
        violations.extend(f"row[{i}]:unknown_{k}" for k in no_unk_keys if str(row.get(k) or "").strip().lower() == "unknown")
        violations.extend(f"row[{i}]:{k}_mismatch" for k, ev in exp_stamps if str(row.get(k) or "") != ev)
        if require_chain:
            violations.extend(f"row[{i}]:missing_{k}" for k in ("lean_version", "seed_sha256", "holdout_manifest_sha256", "anchor_sha256") if not str(row.get(k) or "").strip())
        violations.extend(f"row[{i}]:{tag}" for bad, tag in (
            (row.get("external_teacher") is not False, "external_teacher_not_false"),
            (ad_sha in ("", "grpo_explore"), "placeholder_adapter_sha256"),
            (allowed_adapter_sha256s is not None and ad_sha not in allowed_adapter_sha256s, "adapter_sha256_not_in_lineage"),
            (str(row.get("statement_hash") or "") != statement_hash(hdr), "statement_hash_mismatch"),
            (isinstance(pc, bool) or pc != len(body), "proof_chars_mismatch"),
            (holdout_index.is_contaminated(hdr), "holdout_contamination"),
            (holdout_index.is_contaminated(body), "proof_holdout_contamination"),
            (not ok_h[0], f"header:{ok_h[1]}"), (not ok_s[0], f"static:{ok_s[1]}"),
            (bool(bad_ax), f"axioms:{sorted(bad_ax)}"),
            (str(row.get("proof_sha256") or "") != hashlib.sha256(body.encode("utf-8")).hexdigest(), "proof_sha256_mismatch"),
        ) if bad)
        has_hash_key = ("entry_sha256" in row) or ("chain_sha256" in row)
        if require_chain or ("prev_sha256" in row) or has_hash_key or chain_active:
            if not require_chain and not chain_active and i > 0:
                violations.append(f"row[{i}]:broken_chain_start")
            chain_active = True
            if "prev_sha256" not in row or str(row.get("prev_sha256") or "") != expected_prev:
                violations.append(f"row[{i}]:prev_sha256_mismatch")
            if not has_hash_key:
                violations.append(f"row[{i}]:missing_chain_hash")
                expected_prev = _compute_provenance_entry_sha256(row)
            else:
                hash_key = "chain_sha256" if ("chain_sha256" in row and "entry_sha256" not in row) else "entry_sha256"
                calc = _compute_provenance_entry_sha256(row, hash_key=hash_key)
                if str(row.get(hash_key) or "") != calc:
                    violations.append(f"row[{i}]:{hash_key}_mismatch")
                expected_prev = str(row.get(hash_key) or calc)
    return {"checked": checked, "ok": len(violations) == 0, "violations": violations[:50]}
