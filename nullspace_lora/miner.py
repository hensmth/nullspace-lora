"""Statement-only Arena-Seed builder, vLLM BF16+LoRA rollout engine, Stage-A minimizer, and ProofBank."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

from nullspace_lora.config import (
    atomic_write_text,
    ensure_header_ends_with_by,
    resolve_lean_project_dir,
)
from nullspace_lora.verifier import (
    ALLOWED_AXIOMS,
    HoldoutIndex,
    LeanVerifierPool,
    _kill_process_group,
    _popen_lean,
    is_safe_lean_header,
    statement_hash,
    static_check_proof_body,
    strip_lean_comments,
)

FORBIDDEN_SEED_PROOF_KEYS: frozenset[str] = frozenset({"proof", "reference_proof", "proof_body", "solution", "completion", "verified_proof"})
OLYMPIAD_TEACHER_FREE_SOURCES: frozenset[str] = frozenset({
    "numina-human-complete-lean-ground-truth", "internlm-lean-workbook",
    "compfiles-regional-divisibility-proofs", "imosl-sanjaya-shortlist-generalizations",
})
_FINAL_DECL_RE = re.compile(r"(?m)^[ \t]*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|nonrec|unsafe|partial)\s+)*(?:theorem|lemma|example)\b")
_UNSAFE_SEED_HDR_RE = re.compile(r"\b(?:opaque|\w*_tac_\w*)\b")
_TC_TYPE_VAR_RE = re.compile(r"^(?:[A-Z]|[αβγικστ𝕜])(?:['\d₀-₉])?$")
_TC_GREEK_RE = re.compile(r"(?<![A-Za-z0-9_α-ωΑ-Ω𝕜'])([αβγι])(?![A-Za-z0-9_α-ωΑ-Ω𝕜'])")
_TC_NON_TYPE_HEADS: frozenset[str] = frozenset({"Decidable", "DecidablePred", "DecidableRel", "Fact", "NeZero"})
_TC_SKIP_VARS: frozenset[str] = frozenset({"ℕ", "ℤ", "ℚ", "ℝ", "ℂ", "Prop", "Type", "Sort", "Nat", "Int", "Real", "Rat", "Fin", "Set", "FunLike"})
_HERALD_PRIORITY_RE = re.compile(r"\b(?:Group|Ring|Field|Module|Subgroup|Ideal|TopologicalSpace|MetricSpace|Continuous|Normed|Measure|LinearMap|Algebra)\b")
_SINGLE_DECISION_TACTIC_RE = re.compile(r"^(?:omega|linarith|nlinarith|ring|ring_nf|norm_num|simp|simp_all|aesop|decide|rfl|trivial|tauto|positivity|polyrith|exact\s+\S+|assumption)\s*$")
_TAUT_RE = re.compile(r":\s*([^\s=]+)\s*=\s*\1\s*:=|:\s*(\S[^:\n=]*?\S|\S)\s*=\s*\2\s*:=\s*by\s*$|:\s*(\S[^:\n↔]*?\S|\S)\s*↔\s*\3\s*:=\s*by\s*$")
_MAX_HEARTBEATS_RE = re.compile(r"(?m)^[ \t]*set_option[ \t]+maxHeartbeats\b[^\n]*\n?")
_UNICODE_TRANS = str.maketrans({
    "≤": " <= ", "≥": " >= ", "≠": " != ", "↔": " <-> ", "→": " -> ", "↦": " -> ", "−": "-",
    "π": " pi ", "√": " sqrt ", "∑": " sum ", "∏": " prod ", "∞": " infty ", "∀": " forall ",
    "∃": " exists ", "∈": " in ", "∉": " notin ", "⊆": " subseteq ", "⊂": " subset ",
    "∪": " union ", "∩": " inter ", "×": " times ", "·": " cdot ", "∧": " and ", "∨": " or ",
    "¬": " not ", "ℝ": " real ", "ℕ": " nat ", "ℤ": " int ", "ℚ": " rat ", "ℂ": " complex ", "²": "^2", "³": "^3",
})
_WORD_RE = re.compile(r"[a-z0-9]+|<=|>=|!=|<->|->|=>|[<>=]")
_IDENT_RE = re.compile(r"[a-z_][a-z0-9_']*|[0-9]+|<=|>=|!=|<->|->|=>|[=<>+\-*/^|]")
_PROOF_TOK_RE = re.compile(r"[A-Za-z_α-ωΑ-Ω][A-Za-z0-9_'₀-₉.]*|[0-9]+|:=|<=|>=|!=|<->|->|=>|[^\s]")
_BOILER_RE = re.compile(r"^\s*(?:import|open(?:\s+scoped)?|set_option|namespace|end|section|variable|universe)\b")
_DECL_NAME_RE = re.compile(r"\b(?:theorem|lemma|example)\s+(?:«[^»]+»|[A-Za-z_][A-Za-z0-9_'.]*)")
_GEN_BINDER_RE = re.compile(r"[\(\{]\s*[A-Za-z_α-ωΑ-Ω][A-Za-z0-9_'₀-₉]*(?:\s+[A-Za-z_α-ωΑ-Ω][A-Za-z0-9_'₀-₉]*)*\s*:\s*(?:ℝ|ℕ|ℤ|ℚ|ℂ|Real|Nat|Int|Rat|Complex|Prop|Type(?:\s+\w+|\*)?)\s*[\)\}]")
_BINDER_RE = re.compile(r"[\(\{]\s*([A-Za-z_][A-Za-z0-9_'₀-₉]*(?:\s+[A-Za-z_][A-Za-z0-9_'₀-₉]*)*)\s*:")
_QUANT_RE = re.compile(r"\b(?:forall|exists|fun)\s+([a-z_][a-z0-9_']*(?:\s+[a-z_][a-z0-9_']*)*)")
_ALPHA_KEYWORDS: frozenset[str] = frozenset({
    "forall", "exists", "fun", "let", "in", "if", "then", "else", "by", "sorry", "theorem", "lemma", "example",
    "and", "or", "not", "true", "false", "real", "nat", "int", "rat", "complex", "prop", "type", "set", "finset",
    "list", "fin", "matrix", "group", "ring", "field", "semiring", "module", "commring", "addcommmonoid",
    "topologicalspace", "sin", "cos", "tan", "sqrt", "abs", "gcd", "prime", "sum", "prod", "pi", "infty", "mod",
    "div", "card", "encard", "norm", "den", "num",
})
_HO_SKIP_KEYS: frozenset[str] = frozenset({
    "id", "unique_id", "row_id", "data_id", "source", "source_file", "split", "license", "created_at", "uuid",
    "commit", "file", "rel_path", "repo", "url", "repository", "repository_url", "commit_url", "compiler_feedback",
    "metadata", "proofMetadata", "positionMetadata", "dependencyMetadata", "fileCreated", "theoremCreated",
})


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(s) for ln in path.read_text(encoding="utf-8").splitlines() if (s := ln.strip())] if path.is_file() else []


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def _find_depth0_proof_assign(tail: str) -> int | None:
    """Locate the declaration's bracket-depth-0 `:=` (tracking `()[]{}`, strings, and comments)."""
    n, i, bdepth, cdepth, in_str, in_guil, depth0 = len(tail), 0, 0, 0, False, False, []
    while i < n:
        ch, pair = tail[i], tail[i : i + 2]
        if in_str:
            i, in_str = i + (2 if ch == "\\" and i + 1 < n else 1), (ch != '"')
        elif in_guil:
            i, in_guil = i + 1, ch != "»"
        elif cdepth > 0:
            cdepth, i = (cdepth + 1, i + 2) if pair == "/-" else ((cdepth - 1, i + 2) if pair == "-/" else (cdepth, i + 1))
        elif pair == "--":
            i = n if (nl := tail.find("\n", i + 2)) == -1 else nl + 1
        elif pair == "/-":
            cdepth, i = 1, i + 2
        elif ch in '"«':
            in_str, in_guil, i = (ch == '"'), (ch == "«"), i + 1
        elif ch == "'" and (i == 0 or not (tail[i - 1].isalnum() or tail[i - 1] in "_'»")):
            i += 4 if (i + 3 < n and tail[i + 1] == "\\" and tail[i + 3] == "'") else (3 if (i + 2 < n and tail[i + 1] not in "'\\\n" and tail[i + 2] == "'") else 1)
        elif ch in "([{⦃":
            bdepth, i = bdepth + 1, i + 1
        elif ch in ")]}⦄":
            bdepth, i = max(0, bdepth - 1), i + 1
        elif bdepth == 0 and pair == ":=":
            depth0.append(i)
            i += 2
        else:
            i += 1
    if not depth0:
        return None
    for pos in depth0:
        if re.match(r"^(?:by\b|sorry\b)", strip_lean_comments(tail[pos + 2 :]).lstrip()):
            return pos
    return next((p for p in depth0 if not re.match(r"^let\b", re.split(r"[\n;:,]", strip_lean_comments(tail[:p]))[-1].lstrip())), depth0[-1])


def _is_safe_seed_header(header: str) -> bool:
    """Reject metaprogramming escapes, `opaque`/`*_tac_*` artifacts, and literal `X = X` tautologies."""
    clean = strip_lean_comments(header)
    return is_safe_lean_header(header) and _UNSAFE_SEED_HDR_RE.search(clean) is None and _TAUT_RE.search(clean) is None


def _inject_explicit_typeclass_binders(header: str) -> str:
    """Prepend `variable {V1 ... : Type*}` for unbound typeclass type vars (`autoImplicit false` safe & idempotent)."""
    if "[" not in header or not (decl_ms := list(_FINAL_DECL_RE.finditer(header))):
        return header
    decl_pos, clean_hdr = decl_ms[-1].start(), strip_lean_comments(header)
    clean_ms = list(_FINAL_DECL_RE.finditer(clean_hdr))
    sig = clean_hdr[clean_ms[-1].start() :] if clean_ms else strip_lean_comments(header[decl_pos:])
    if (a_pos := _find_depth0_proof_assign(sig)) is not None:
        sig = sig[:a_pos]
    bound = {t for m in re.finditer(r"[\(\{⦃]\s*([^:\(\)\{\}⦃⦄\[\]\n]+?)\s*:", clean_hdr) for t in m.group(1).split()}
    bound.update(t for m in re.finditer(r"(?m)^\s*universe\s+([^\n]+)", clean_hdr) for t in m.group(1).split())
    bound.update(t for m in re.finditer(r"(?:∀|forall|∃|exists|fun|λ)\s+((?:[A-Za-z_α-ωΑ-Ω𝕜][A-Za-z0-9_'₀-₉]*\s*)+)", clean_hdr) for t in m.group(1).split())
    bound.update(m.group(1) for m in re.finditer(r"(?m)^\s*(?:def|abbrev|structure|class|inductive)\s+([A-Za-z_α-ωΑ-Ω𝕜][A-Za-z0-9_'₀-₉]*)", clean_hdr))
    cands: list[str] = []
    for m in re.finditer(r"\[([^\[\]\n]{2,120})\]", sig):
        inner = re.sub(r"\.\{[^}]*\}", "", m.group(1).strip())
        while (nxt := re.sub(r"\([^()]*\)", " ", inner)) != inner:
            inner = nxt
        inner = re.sub(r"^[A-Za-z_][A-Za-z0-9_']*\s*:\s*", "", inner.strip())
        if "," in inner or len(toks := inner.split()) < 2:
            continue
        head_last = toks[0].rsplit(".", 1)[-1]
        if not head_last or not head_last[0].isupper() or head_last in _TC_NON_TYPE_HEADS:
            continue
        for t in toks[1:]:
            if _TC_TYPE_VAR_RE.match(t) and t not in _TC_SKIP_VARS and t not in bound and t not in cands:
                cands.append(t)
    if cands:
        for g in _TC_GREEK_RE.findall(sig):
            if g not in bound and g not in cands:
                cands.append(g)
    return f"{header[:decl_pos]}variable {{{' '.join(cands)} : Type*}}\n{header[decl_pos:]}" if cands else header


def _strip_proof_from_header(raw_stmt: str) -> str | None:
    """Extract statement-only Lean 4 header ending in `:= by` using a bracket-depth-0 `:=` parser."""
    text = str(raw_stmt or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text or re.search(r"(?m)^\s*#(?:check|eval|print)\b", strip_lean_comments(text)):
        return None
    if not (decl_matches := list(_FINAL_DECL_RE.finditer(text))):
        return None
    prefix, tail = text[: decl_matches[-1].start()], text[decl_matches[-1].start() :]
    if (assign_pos := _find_depth0_proof_assign(tail)) is not None:
        tail = tail[:assign_pos].strip()
    text = (prefix + tail).strip()
    if not (25 <= len(text) <= 3500) or "FermatLastTheorem" in text or re.search(r"\b(?:sorry|admit)\b", strip_lean_comments(text)):
        return None
    return ensure_header_ends_with_by(text if re.search(r"(?m)^\s*import\s+", text) else "import Mathlib\n\n" + text)


def load_arena_seed(seed_path: Path) -> list[dict[str, Any]]:
    """Load `Arena-Seed` and fail closed if ANY row contains proof bytes (`proof_bytes > 0`)."""
    if not (rows := _read_jsonl(seed_path)):
        raise RuntimeError(f"Empty or missing Arena-Seed file: {seed_path}")
    for i, r in enumerate(rows):
        if bad_keys := sorted(FORBIDDEN_SEED_PROOF_KEYS.intersection(r.keys())):
            raise ValueError(f"Arena-Seed row {i} violated proof_bytes==0 invariant: keys={bad_keys}")
        if not str(r.get("theorem_header") or "").rstrip().endswith(":= by"):
            raise ValueError(f"Arena-Seed row {i} theorem_header does not end with ':= by'")
    return rows


def _alpha_norm_body(text: str) -> str:
    """Alpha-normalize a Lean statement body (canonicalizes bound identifiers & Unicode math)."""
    body = "\n".join(ln for ln in strip_lean_comments(str(text or "").replace("\r\n", "\n")).splitlines() if not _BOILER_RE.match(ln))
    if (pos := _find_depth0_proof_assign(body)) is not None:
        body = body[:pos]
    body = _DECL_NAME_RE.sub("", body).translate(_UNICODE_TRANS)
    bvars = {vl for m in _BINDER_RE.finditer(body) for v in m.group(1).split() if (vl := v.lower()) not in _ALPHA_KEYWORDS}
    body = re.sub(r"[\(\{]\s*[A-Za-z_α-ωΑ-Ω][A-Za-z0-9_'₀-₉\s]*:\s*Type(?:\s+\w+|\*)?\s*[\)\}]", " ", body)
    low = body.lower()
    bvars.update(v for m in _QUANT_RE.finditer(low) for v in m.group(1).split() if v not in _ALPHA_KEYWORDS)
    vmap: dict[str, str] = {}
    return " ".join(vmap.setdefault(t, f"v{len(vmap)}") if t in bvars else t for t in _IDENT_RE.findall(low))


def _word_13grams(text: str) -> set[bytes]:
    body = "\n".join(ln for ln in strip_lean_comments(str(text or "").replace("\r\n", "\n")).splitlines() if not _BOILER_RE.match(ln))
    toks = _WORD_RE.findall(_GEN_BINDER_RE.sub(" ", body).translate(_UNICODE_TRANS).lower())
    return {
        hashlib.blake2b(" ".join(toks[i : i + 13]).encode("utf-8"), digest_size=8).digest()
        for i in range(max(0, len(toks) - 12)) if len(set(toks[i : i + 13])) > 2
    }


class _HoldoutScreener:
    """55-suite normalized 13-gram + `_alpha_norm_body` screener complementing `HoldoutIndex`."""

    def __init__(self, word_13: set[bytes], alpha_hashes: set[bytes]) -> None:
        self.word_13, self.alpha_hashes = word_13, alpha_hashes

    @classmethod
    def _iter_strings(cls, obj: Any, depth: int = 0) -> list[str]:
        if depth > 5:
            return []
        if isinstance(obj, str):
            return [obj] if len(obj) >= 20 else []
        if isinstance(obj, list):
            return [s for el in obj for s in cls._iter_strings(el, depth + 1)]
        return [s for k, v in obj.items() if k not in _HO_SKIP_KEYS for s in cls._iter_strings(v, depth + 1)] if isinstance(obj, Mapping) else []

    @classmethod
    def from_holdout_root(cls, holdout_root: Path) -> _HoldoutScreener:
        word_13, alpha_hashes = set(), set()
        for fp in (sorted(holdout_root.rglob("*.jsonl")) if holdout_root.is_dir() else []):
            if ".decontam_cache" in fp.parts:
                continue
            for line in fp.read_text(encoding="utf-8").splitlines():
                if s := line.strip():
                    with suppress(json.JSONDecodeError):
                        for txt in cls._iter_strings(json.loads(s)):
                            word_13.update(_word_13grams(txt))
                            if ("theorem " in txt or "lemma " in txt or "example " in txt) and len((an := _alpha_norm_body(txt)).split()) >= 8:
                                alpha_hashes.add(hashlib.sha256(an.encode("utf-8")).digest())
        return cls(word_13, alpha_hashes)

    def is_contaminated(self, text: str) -> bool:
        return bool(_word_13grams(text) & self.word_13) or (
            len((an := _alpha_norm_body(text)).split()) >= 8 and hashlib.sha256(an.encode("utf-8")).digest() in self.alpha_hashes
        )


def _build_sorry_check_unit(theorem_header: str, *, include_import: bool) -> str:
    hdr = _MAX_HEARTBEATS_RE.sub("", ensure_header_ends_with_by(theorem_header)).strip()
    imports = [ln for ln in hdr.splitlines() if re.match(r"^\s*import\s+", ln)]
    body = "\n".join(ln for ln in hdr.splitlines() if not re.match(r"^\s*import\s+", ln)).strip()
    return f"{(chr(10).join(imports or ['import Mathlib']) + chr(10)) if include_import else ''}set_option maxHeartbeats 200000\nset_option autoImplicit false\n{body}\n  sorry\n"


def _check_header_sorry_elaboration(theorem_header: str, verifier: LeanVerifierPool, *, timeout_sec: float = 20.0) -> bool:
    """Verify a statement header elaborates cleanly in Lean 4.36.0 with `sorry` (0 errors)."""
    if callable(custom_fn := getattr(verifier, "check_header_elaboration", None)):
        return bool(custom_fn(theorem_header, timeout_sec=timeout_sec))
    exotic = any(m.group(1).strip() not in ("Mathlib", "Aesop", "Init", "Std") for m in re.finditer(r"(?m)^\s*import\s+([^\s]+)", theorem_header))
    if getattr(verifier, "_using_repl", False) and not exotic:
        w = verifier._pool.get()
        try:
            if w._needs_recycle():
                w._start()
            resp = w._send({"cmd": _build_sorry_check_unit(theorem_header, include_import=False), "env": w.base_env}, timeout=timeout_sec)
            w.checks_done += 1
            if resp is None:
                w.close()
                return False
            ok = not ("message" in resp and "messages" not in resp and "env" not in resp) and all(str(m.get("severity") or "").lower() != "error" for m in (resp.get("messages") or []))
            if w._needs_recycle():
                with suppress(Exception):
                    w._start()
            return ok
        except Exception:
            return False
        finally:
            verifier._pool.put(w)
    proc: subprocess.Popen[str] | None = None
    try:
        proc = _popen_lean(["lake", "env", "lean", "--stdin"], verifier.project_dir)
        proc.communicate(input=_build_sorry_check_unit(theorem_header, include_import=True), timeout=timeout_sec)
        return proc.returncode == 0
    except Exception:
        if proc is not None:
            _kill_process_group(proc)
        return False


def _filter_lean_elaborated(
    items: Sequence[dict[str, Any]], verifier: LeanVerifierPool | None, *, cap: int | None = None, timeout_sec: float = 20.0
) -> tuple[list[dict[str, Any]], int]:
    """Filter candidate header dicts via parallel Lean 4.36.0 `sorry`-elaboration."""
    if not items or verifier is None:
        return (list(items[:cap]) if (cap is not None and items) else list(items)), 0
    workers, kept, dropped = max(1, int(getattr(verifier, "num_workers", 4))), [], 0
    chunk = max(16, workers * 4) if cap is not None else len(items)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for pos in range(0, len(items), chunk):
            batch = items[pos : pos + chunk]
            for it, ok in zip(batch, ex.map(lambda x: _check_header_sorry_elaboration(str(x["theorem_header"]), verifier, timeout_sec=timeout_sec), batch), strict=True):
                if ok:
                    kept.append(it)
                    if cap is not None and len(kept) >= cap:
                        return kept, dropped
                else:
                    dropped += 1
    return kept, dropped


def _build_pure_nl_anchors(
    *, cache_root: Path, holdout_index: HoldoutIndex, screener: _HoldoutScreener, rng: random.Random,
    anchor_source_rows: Sequence[Mapping[str, Any]] | None = None, target_count: int = 128,
) -> list[dict[str, Any]]:
    """Build 128 teacher-free Apache-2.0 human math problem statements (0 truncation, 0 leaks)."""
    custom = anchor_source_rows is not None
    raw_rows: list[Mapping[str, Any]] = list(anchor_source_rows) if custom else []
    if not custom:
        for sp_name in ("valid.jsonl", "train.jsonl"):
            if (sp := cache_root / "posttrain_distill" / "project-numina-math-1-5" / sp_name).is_file():
                with sp.open(encoding="utf-8") as fh:
                    raw_rows.extend(json.loads(s) for ln in fh if (s := ln.strip()))
                if len(raw_rows) >= target_count * 12:
                    break
    min_len, cands, seen = (20 if custom else 120), [], set()
    for r in raw_rows:
        msgs = r.get("messages")
        txt = (
            next((str(m.get("content") or "").strip() for m in msgs if isinstance(m, Mapping) and m.get("role") == "user"), "")
            if isinstance(msgs, list) else str(r.get("problem") or r.get("text") or "").strip()
        ).replace("\r\n", "\n").replace("\r", "\n").strip()
        low = txt.lower()
        if not (min_len <= len(txt) <= 1800) or (not custom and txt[-1] not in ".?!$)") or any(b in low for b in ("import mathlib", "```", "theorem ", "lemma ", "http://", "https://", "![", "sorry")):
            continue
        if holdout_index.is_contaminated(txt) or screener.is_contaminated(txt) or str(r.get("license") or "Apache-2.0").strip().lower() != "apache-2.0":
            continue
        if (key := hashlib.sha256(re.sub(r"\s+", " ", low).encode("utf-8")).hexdigest()) not in seen:
            seen.add(key)
            cands.append((txt, str(r.get("source") or "project-numina-math-1-5"), "Apache-2.0"))
    rng.shuffle(cands)
    return [{"id": f"anc_{i:04d}", "text": t, "source": s, "license": lic, "external_teacher": False} for i, (t, s, lic) in enumerate(cands[:target_count])]


def build_nullspace_lora_datasets(
    *, cache_root: Path = Path(".arena_cache/datasets"), out_dir: Path = Path(".arena_cache/arena_core"),
    herald_cap: int = 1200, mil_cap: int = 800, passk_n: int = 128, seed: int = 42,
    lean_project_dir: Path | str | None = None, lean_workers: int = 8, verify_lean: bool = True,
    anchor_source_rows: Sequence[Mapping[str, Any]] | None = None, verifier: LeanVerifierPool | None = None,
) -> dict[str, Any]:
    """Build 100% teacher-free Lean-4.36-verified Arena-Seed, OOD manifest, and Apache-2.0 anchors."""
    out_dir.mkdir(parents=True, exist_ok=True)
    holdout_root = cache_root / "eval_holdout"
    holdout_index = HoldoutIndex.from_holdout_root(holdout_root, fail_if_empty=True)
    screener, rng = _HoldoutScreener.from_holdout_root(holdout_root), random.Random(seed)
    owned_verifier, active_verifier = None, verifier
    if active_verifier is None and verify_lean:
        cand_lean = resolve_lean_project_dir(lean_project_dir)
        if not cand_lean.is_dir() and lean_project_dir is None and Path("/root/nullspace_lora_lean/mathlib_pinned").is_dir():
            cand_lean = Path("/root/nullspace_lora_lean/mathlib_pinned")
        if cand_lean.is_dir():
            owned_verifier = LeanVerifierPool(cand_lean, num_workers=lean_workers, timeout_sec=20.0)
            active_verifier = owned_verifier

    try:
        minif2f_items = [
            {"id": str(r.get("theorem_id") or r.get("name") or f"minif2f_{i}"), "suite": "minif2f", "theorem_header": hdr, "statement_hash": statement_hash(hdr)}
            for i, r in enumerate(_read_jsonl(holdout_root / "minif2f-lean4-paired-splits-holdout" / "eval.jsonl"))
            if (hdr := _strip_proof_from_header(r.get("statement") or r.get("declaration") or ""))
        ]
        mf_pk = set(rng.sample(range(len(minif2f_items)), min(passk_n, len(minif2f_items))))
        for i, item in enumerate(minif2f_items):
            item["eval_passk"] = i in mf_pk

        seen_ood: set[str] = {it["statement_hash"] for it in minif2f_items}

        def _collect_ood(rows_iter: Sequence[tuple[str, str, str]]) -> list[dict[str, Any]]:
            out = []
            for uid, suite, raw in rows_iter:
                if (hdr := _strip_proof_from_header(raw)) and (sh := statement_hash(hdr)) not in seen_ood:
                    seen_ood.add(sh)
                    out.append({"id": uid, "suite": suite, "theorem_header": hdr, "statement_hash": sh})
            return out

        pn_ok, d_pn = _filter_lean_elaborated(_collect_ood([(str(r.get("id") or f"proofnet_{i}"), "proofnetsharp", f"{str(r.get('lean4_src_header') or 'import Mathlib').strip()}\n\n{str(r.get('lean4_formalization') or '').strip()}") for i, r in enumerate(_read_jsonl(holdout_root / "proofnetsharp-undergraduate-lean4-holdout" / "eval.jsonl"))]), active_verifier)
        fate_ok, d_fa = _filter_lean_elaborated(_collect_ood([(f"fatem_{r.get('id', i)}", "fate_m", str(r.get("formal_statement") or "")) for i, r in enumerate(_read_jsonl(holdout_root / "fate-tiered-abstract-algebra-holdout" / "eval.jsonl")) if str(r.get("tier") or "") == "FATE-M"]), active_verifier)
        fimo_ok, d_fi = _filter_lean_elaborated(_collect_ood([(str(r.get("id") or f"fimo_{i}"), "fimo_easy", str(r.get("formal_statement_easy") or "")) for i, r in enumerate(_read_jsonl(holdout_root / "fimo-lean4-answer-discovery-holdout" / "eval.jsonl")) if str(r.get("formal_statement_easy") or "").count("sorry") == 1]), active_verifier)
        ood_dropped_lean, ood_items = d_pn + d_fa + d_fi, [*pn_ok, *fate_ok, *fimo_ok]
        if len(fimo_ok) < 50:
            fm_pool = [(f"formalmath_{r.get('theorem_names') or i}", "formalmath_demimath", str(r.get("autoformalization") or "")) for i, r in enumerate(_read_jsonl(holdout_root / "formalmath-demimath-analysis-statement-holdout" / "eval.jsonl")) if bool(r.get("compiler_feedback_bool", True)) and 25 <= len(str(r.get("autoformalization") or "")) <= 900]
            rng.shuffle(fm_pool)
            fm_ok, d_fm = _filter_lean_elaborated([it for it in _collect_ood(fm_pool[:1200]) if _is_safe_seed_header(it["theorem_header"])], active_verifier, cap=150 - len(fimo_ok))
            ood_dropped_lean, ood_items = ood_dropped_lean + d_fm, [*ood_items, *fm_ok]

        ood_by_suite: dict[str, list[int]] = {}
        for i, it in enumerate(ood_items):
            ood_by_suite.setdefault(it["suite"], []).append(i)
        ood_pk = {i for _s, idxs in sorted(ood_by_suite.items()) for i in rng.sample(idxs, min(max(1, round(passk_n * len(idxs) / max(1, len(ood_items)))), len(idxs)))}
        for i, item in enumerate(ood_items):
            item["eval_passk"] = i in ood_pk
        math500_items = [{"id": str(r.get("unique_id") or f"math500_{i}"), "problem": prob, "answer": str(r.get("answer") or "").strip(), "subject": str(r.get("subject") or ""), "level": int(r.get("level") or 0)} for i, r in enumerate(_read_jsonl(holdout_root / "hf-math500-holdout" / "eval.jsonl")) if (prob := str(r.get("problem") or r.get("prompt") or "").strip())]
        manifest_path = out_dir / "holdout_manifest_v1.json"
        manifest_obj = {
            "version": "arena_core_holdout_v1", "minif2f": minif2f_items, "pooled_ood": ood_items, "hf_math500": math500_items, "holdout_index": holdout_index.to_serializable(),
            "counts": {"minif2f": len(minif2f_items), "pooled_ood": len(ood_items), "pooled_ood_by_suite": {k: len(v) for k, v in sorted(ood_by_suite.items())}, "ood_dropped_lean_elab": ood_dropped_lean, "hf_math500": len(math500_items), "holdout_suites_indexed": holdout_index.suites_loaded, "lean_verified": active_verifier is not None},
        }
        atomic_write_text(manifest_path, json.dumps(manifest_obj, ensure_ascii=False, allow_nan=False))

        seen_seed: set[str] = set()
        stats = {"dropped_holdout": 0, "dropped_dup": 0, "dropped_invalid": 0, "dropped_unsafe": 0, "dropped_lean_elab": 0}

        def _make_seed(raw_hdr: str, source: str, domain: str, row_id: str, *, inject_tc: bool = False) -> dict[str, Any] | None:
            if not (hdr := _strip_proof_from_header(raw_hdr)):
                stats["dropped_invalid"] += 1
                return None
            if inject_tc:
                if holdout_index.is_contaminated(hdr) or screener.is_contaminated(hdr):
                    stats["dropped_holdout"] += 1
                    return None
                hdr = _inject_explicit_typeclass_binders(hdr)
            if not _is_safe_seed_header(hdr):
                stats["dropped_unsafe"] += 1
                return None
            if holdout_index.is_contaminated(hdr) or screener.is_contaminated(hdr):
                stats["dropped_holdout"] += 1
                return None
            if (sh := statement_hash(hdr)) in seen_seed:
                stats["dropped_dup"] += 1
                return None
            seen_seed.add(sh)
            return {"id": row_id, "source": source, "domain": domain, "statement_hash": sh, "theorem_header": hdr}

        oly_ok, d_oly = _filter_lean_elaborated([
            item for idx, r in enumerate(_read_jsonl(cache_root / "mixes" / "m5max_grpo_lean_prover_v7" / "train.jsonl"))
            if (src := str(r.get("source") or (r.get("meta") or {}).get("source") or "")) in OLYMPIAD_TEACHER_FREE_SOURCES
            and (item := _make_seed(str(r.get("theorem_header") or ""), src, "olympiad", f"oly_{idx:05d}")) is not None
        ], active_verifier)
        mil_cands, mil_pre = [], (mil_cap * 3 if active_verifier is not None else mil_cap)
        for idx, r in enumerate(_read_jsonl(cache_root / "formal_proofs" / "mil-human-exercise-solution-pairs" / "train.jsonl")):
            if len(mil_cands) >= mil_pre:
                break
            if str(r.get("kind") or "") in ("theorem", "lemma", "example") and bool(r.get("has_proof", False)) and "sorry" not in str(r.get("proof") or "") and (item := _make_seed(str(r.get("statement") or ""), "mil-human-exercises", "undergrad", f"mil_{idx:04d}")):
                mil_cands.append(item)
        mil_ok, d_mil = _filter_lean_elaborated(mil_cands, active_verifier, cap=mil_cap)
        herald_ok, d_her = [], 0
        if (herald_path := cache_root / "formal_proofs" / "frenzymath-herald-lean4" / "train.jsonl").is_file() and herald_cap > 0:
            raw_prio, raw_rest = [], []
            with herald_path.open(encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    if idx % 23 == 0:
                        with suppress(json.JSONDecodeError):
                            asst = next((m.get("content", "") for m in (json.loads(line).get("messages") or []) if m.get("role") == "assistant"), "")
                            if 80 <= len(asst) <= 900 and "import Mathlib" in asst and "extract_aug_" not in asst:
                                (raw_prio if ("[" in asst and _HERALD_PRIORITY_RE.search(asst)) else raw_rest).append((idx, asst))
            rng.shuffle(raw_prio)
            rng.shuffle(raw_rest)
            h_pre, herald_cands = (herald_cap * 4 if active_verifier is not None else herald_cap), []
            for idx, stmt in [*raw_prio, *raw_rest]:
                if len(herald_cands) >= h_pre:
                    break
                if item := _make_seed(stmt, "frenzymath-herald-lean4", "undergrad", f"herald_{idx:06d}", inject_tc=True):
                    herald_cands.append(item)
            herald_ok, d_her = _filter_lean_elaborated(herald_cands, active_verifier, cap=herald_cap)

        stats["dropped_lean_elab"] += d_oly + d_mil + d_her
        seed_rows = [*oly_ok, *mil_ok, *herald_ok]
        rng.shuffle(seed_rows)
        by_source: dict[str, int] = {}
        for r in seed_rows:
            by_source[r["source"]] = by_source.get(r["source"], 0) + 1
        seed_path, anchor_path = out_dir / "arena_seed_v1.jsonl", out_dir / "pure_nl_anchors_v1.jsonl"
        _write_jsonl(seed_path, seed_rows)
        if seed_rows:
            load_arena_seed(seed_path)
        anchor_rows = _build_pure_nl_anchors(cache_root=cache_root, holdout_index=holdout_index, screener=screener, rng=rng, anchor_source_rows=anchor_source_rows)
        if any(str(ar.get("license") or "") != "Apache-2.0" for ar in anchor_rows):
            raise ValueError("Pure-NL anchor violated per-row license=='Apache-2.0' invariant.")
        _write_jsonl(anchor_path, anchor_rows)
    finally:
        if owned_verifier is not None:
            owned_verifier.close()
    summary = {
        "seed_path": str(seed_path), "seed_count": len(seed_rows), "seed_proof_bytes": 0, "seed_by_source": by_source,
        "seed_stats": stats, "lean_verified": active_verifier is not None, "holdout_manifest_path": str(manifest_path),
        "holdout_counts": manifest_obj["counts"], "anchor_path": str(anchor_path), "anchor_count": len(anchor_rows),
        "seed_sha256": hashlib.sha256(seed_path.read_bytes()).hexdigest(), "anchor_sha256": hashlib.sha256(anchor_path.read_bytes()).hexdigest(),
        "holdout_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }
    atomic_write_text(out_dir / "arena_seed_v1_manifest.json", json.dumps(summary, indent=2) + "\n")
    return summary


def generate_vllm_bf16_multi(
    *, model_path: str, jobs: Sequence[Mapping[str, Any]], lora_path: str | None = None,
    max_lora_rank: int = 64, gpu_memory_utilization: float = 0.88, max_model_len: int = 4096,
) -> list[list[list[dict[str, Any]]]]:
    """Run multiple dense BF16 `vLLM` (+ optional unmerged FP32 LoRA) jobs in ONE isolated subprocess."""
    if not jobs:
        return []
    from nullspace_lora.backend_mlx import generate_mlx_bf16_multi, is_apple_silicon

    if is_apple_silicon():
        return generate_mlx_bf16_multi(model_path=model_path, jobs=jobs, lora_path=lora_path, gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len)
    with tempfile.TemporaryDirectory(prefix="nullspace_lora_vllm_") as tmp:
        in_p, out_p = Path(tmp) / "jobs.json", Path(tmp) / "outputs.json"
        in_p.write_text(json.dumps({"model_path": model_path, "lora_path": lora_path, "max_lora_rank": int(max_lora_rank), "jobs": list(jobs), "gpu_memory_utilization": float(gpu_memory_utilization), "max_model_len": int(max_model_len)}), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "nullspace_lora.miner", "_vllm_worker", str(in_p), str(out_p)], check=True)
        return json.loads(out_p.read_text(encoding="utf-8"))


def generate_vllm_bf16(
    *, model_path: str, prompts: Sequence[str], n_samples: int = 1, temperature: float = 0.0,
    top_p: float = 1.0, max_tokens: int = 1536, seed: int = 42, use_chat_template: bool = False,
    stop: Sequence[str] | None = None, lora_path: str | None = None, max_lora_rank: int = 64,
    gpu_memory_utilization: float = 0.88, max_model_len: int = 4096,
) -> list[list[dict[str, Any]]]:
    """Run dense BF16 `vLLM` (+ optional unmerged FP32 LoRA) generation in a clean subprocess."""
    if not prompts:
        return []
    return generate_vllm_bf16_multi(
        model_path=model_path, lora_path=lora_path, max_lora_rank=max_lora_rank, gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
        jobs=[{"prompts": list(prompts), "n_samples": int(n_samples), "temperature": float(temperature), "top_p": float(top_p), "max_tokens": int(max_tokens), "seed": int(seed), "use_chat_template": bool(use_chat_template), "stop": list(stop) if stop is not None else None, "lora_path": lora_path}],
    )[0]


def _encode_single_bos(tok: Any, text: str) -> list[int]:
    """Encode prompt with explicit single BOS (prepending if missing, deduplicating double BOS)."""
    try:
        raw_ids = tok.encode(text, add_special_tokens=False)
    except TypeError:
        raw_ids = tok.encode(text)
    ids = [int(t) for t in (raw_ids.tolist() if hasattr(raw_ids, "tolist") else raw_ids)]
    if (bos_id := getattr(tok, "bos_token_id", None)) is not None:
        bos = int(bos_id)
        while len(ids) >= 2 and ids[0] == bos and ids[1] == bos:
            ids = ids[1:]
        if not ids or ids[0] != bos:
            ids = [bos, *ids]
    return ids


def _validate_lora_adapter_dir(lora_path: str | None) -> tuple[str | None, int]:
    if not lora_path:
        return None, 0
    if not ((p := Path(str(lora_path))).is_dir() and (p / "adapter_model.safetensors").is_file()):
        raise FileNotFoundError(f"PEFT LoRA adapter missing adapter_model.safetensors: {p}")
    rank = 0
    if (cfg_p := p / "adapter_config.json").is_file():
        with suppress(Exception):
            rank = int(json.loads(cfg_p.read_text(encoding="utf-8")).get("r") or 0)
    return str(p), rank


def _run_vllm_worker(in_json: Path, out_json: Path) -> None:
    """Subprocess entrypoint for dense BF16 `vLLM` serving with optional unmerged FP32 `LoRARequest`."""
    import torch
    from vllm import LLM, SamplingParams

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("NullSpace-LoRA requires native CUDA BF16 (RTX 5090 / L4 / A100).")
    req = json.loads(in_json.read_text(encoding="utf-8"))
    default_lora, def_rank = _validate_lora_adapter_dir(req.get("lora_path"))
    lora_ids, need_rank, eff_max_rank, job_loras = {}, def_rank, max(int(req.get("max_lora_rank", 64)), def_rank), []
    for job in req["jobs"]:
        valid_lp, j_rank = _validate_lora_adapter_dir(job.get("lora_path", default_lora))
        need_rank, eff_max_rank = max(need_rank, j_rank), max(eff_max_rank, j_rank)
        job_loras.append(valid_lp)
        if valid_lp and valid_lp not in lora_ids:
            lora_ids[valid_lp] = len(lora_ids) + 1
    vram_gb = torch.cuda.get_device_properties(0).total_memory / float(1024**3)
    eff_max_model_len = int(req.get("max_model_len") or 4096)
    if vram_gb <= 25.0:
        eff_max_model_len, eff_max_rank = min(eff_max_model_len, 2048), min(eff_max_rank, max(need_rank, 32))
    llm_kw: dict[str, Any] = {"model": req["model_path"], "dtype": "bfloat16", "trust_remote_code": True, "seed": 42, "gpu_memory_utilization": float(req["gpu_memory_utilization"]), "max_model_len": eff_max_model_len}
    lora_req_cls: Any = None
    if lora_ids:
        from vllm.lora.request import LoRARequest
        lora_req_cls = LoRARequest
        llm_kw.update({"enable_lora": True, "max_lora_rank": eff_max_rank})
    tokens_prompt_cls: Any = None
    with suppress(Exception):
        from vllm.inputs import TokensPrompt
        tokens_prompt_cls = TokensPrompt
    llm = LLM(**llm_kw)
    tok = llm.get_tokenizer()
    has_chat = bool(hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None))

    def _fmt_chat(p: str) -> str:
        try:
            return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)

    all_outputs: list[list[list[dict[str, Any]]]] = []
    max_p_cap = max(1, eff_max_model_len - 32)
    for job, j_lora in zip(req["jobs"], job_loras, strict=True):
        if not (raw_prompts := job["prompts"]):
            all_outputs.append([])
            continue
        use_chat = bool(job.get("use_chat_template", False)) and has_chat
        formatted = [_fmt_chat(p) for p in raw_prompts] if use_chat else list(raw_prompts)
        ids_list = [([ids[0], *ids[-(max_p_cap - 1) :]] if max_p_cap > 1 else ids[:1]) if len(ids) > max_p_cap else ids for p in formatted for ids in (_encode_single_bos(tok, p),)]
        gen_inputs: Any = (
            [tokens_prompt_cls(prompt_token_ids=ids) for ids in ids_list] if tokens_prompt_cls is not None
            else [tok.decode(ids, skip_special_tokens=False) if len(ids) >= max_p_cap else p for ids, p in zip(ids_list, formatted, strict=True)]
        )
        stop_seqs = (
            list(custom_stop) if (custom_stop := job.get("stop")) is not None else
            (["```", "\n### Question:", "\n### Instruction:", "<|EOT|>"] if (not use_chat and all("```lean4\n" in p and p.count("```") % 2 == 1 for p in raw_prompts)) else ["\n### Question:", "\n### Instruction:", "<|EOT|>"])
        )
        job_max_tokens, temp, n_s, seed_v = int(job["max_tokens"]), float(job["temperature"]), int(job["n_samples"]), int(job["seed"])
        top_p, inc_stop = (float(job["top_p"]) if temp > 0.0 else 1.0), ("```" in stop_seqs)
        sp_list = [
            SamplingParams(n=n_s, temperature=temp, top_p=top_p, max_tokens=max(16, min(job_max_tokens, eff_max_model_len - len(ids))), seed=seed_v, stop=stop_seqs, include_stop_str_in_output=inc_stop)
            for ids in ids_list
        ]
        gen_kw = {"lora_request": lora_req_cls("arena_lora" if (lid := lora_ids[j_lora]) == 1 else f"arena_lora_{lid}", lid, j_lora)} if (j_lora is not None and lora_req_cls is not None) else {}
        all_outputs.append([[{"text": o.text, "tokens": len(o.token_ids), "finish_reason": str(o.finish_reason or "")} for o in r.outputs] for r in llm.generate(gen_inputs, sp_list, **gen_kw)] if gen_inputs else [])
    out_json.write_text(json.dumps(all_outputs, ensure_ascii=False), encoding="utf-8")


def minimize_proof_stage_a(
    theorem_header: str, proof_body: str, verifier: LeanVerifierPool, *, max_checks: int = 12, initial_axioms: Sequence[str] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Deterministic Stage-A dead-line minimizer returning `(minimized_body, verified_axioms)`."""
    orig = proof_body.strip()
    lines = [ln for ln in proof_body.splitlines() if ln.strip() and not ln.strip().startswith("--")]
    cur_body, cur_axioms = "\n".join(lines).strip(), tuple(sorted(set(initial_axioms or ())))
    verified_cur, checks, idx = (initial_axioms is not None and cur_body == orig), 0, len(lines) - 1
    while idx >= 0 and len(lines) > 1 and checks < max_checks:
        cand_lines = lines[:idx] + lines[idx + 1 :]
        cand, checks = "\n".join(cand_lines).strip(), checks + 1
        if cand and (res := verifier.verify_one(theorem_header, cand, timeout_sec=12.0)).passed:
            lines, cur_body, cur_axioms, verified_cur = cand_lines, cand, tuple(sorted(set(res.axioms))), True
        idx -= 1
    if not verified_cur:
        res = verifier.verify_one(theorem_header, cur_body or orig, timeout_sec=12.0)
        if res.passed:
            cur_body, cur_axioms = (cur_body or orig), tuple(sorted(set(res.axioms)))
        elif cur_body != orig:
            cur_body = orig
            if initial_axioms is None and (r0 := verifier.verify_one(theorem_header, orig, timeout_sec=12.0)).passed:
                cur_axioms = tuple(sorted(set(r0.axioms)))
    return cur_body, cur_axioms


def _proof_token_jaccard(a: str, b: str) -> float:
    ta, tb = set(_PROOF_TOK_RE.findall(strip_lean_comments(a))), set(_PROOF_TOK_RE.findall(strip_lean_comments(b)))
    return 1.0 if (not ta and not tb) else len(ta & tb) / float(len(ta | tb))


def _proof_bucket(row: Mapping[str, Any]) -> str:
    body = str(row.get("proof_body") or "")
    lines = int(row["proof_lines"]) if row.get("proof_lines") is not None else sum(1 for ln in body.splitlines() if ln.strip())
    if lines <= 1 and _SINGLE_DECISION_TACTIC_RE.match(body.strip()):
        return "trivial"
    rate = float(row["mine_pass_rate"]) if row.get("mine_pass_rate") is not None else None
    return "hard" if ((rate is not None and 0.0 < rate <= 0.50) or lines >= 3) else ("trivial" if (lines <= 1 and rate is not None and rate > 0.50) else "medium")


def compute_trivial_frac(rows: Sequence[Mapping[str, Any]]) -> float:
    """Return fraction of trivial proofs (single-line decision tactics or `proof_lines <= 1` and `mine_pass_rate > 0.50`)."""
    return 0.0 if not rows else sum(1 for r in rows if _proof_bucket(r) == "trivial") / float(len(rows))


class ProofBank:
    """Top-2 distinct shortest-verified-proof self-lineage bank with hardness-curated sampling."""

    compute_trivial_frac = staticmethod(compute_trivial_frac)

    def __init__(self, bank_path: Path, holdout_index: HoldoutIndex) -> None:
        self.bank_path, self.holdout_index, self._proofs, self.entries = bank_path, holdout_index, {}, {}
        for row in _read_jsonl(bank_path):
            if isinstance(row, dict) and str(row.get("statement_hash") or ""):
                self.add_verified(row)

    def add_verified(self, record: dict[str, Any]) -> bool:
        """Keep shortest proof (slot 0) + up to 1 distinct (`Jaccard <= 0.70`) hard runner-up (slot 1)."""
        sh, hdr, body = str(record.get("statement_hash") or ""), str(record.get("theorem_header") or ""), str(record.get("proof_body") or "")
        if (
            not sh or not hdr.strip() or not body.strip()
            or record.get("external_teacher") is not False
            or statement_hash(hdr) != sh
            or str(record.get("proof_sha256") or "") != hashlib.sha256(body.encode("utf-8")).hexdigest()
            or not static_check_proof_body(body)[0]
            or not _is_safe_seed_header(hdr)
            or self.holdout_index.is_contaminated(hdr)
            or self.holdout_index.is_contaminated(body)
            or not isinstance((axs := record.get("axioms")), (list, tuple))
            or any(not isinstance(a, str) or a not in ALLOWED_AXIOMS for a in axs)
        ):
            return False
        cur = self._proofs.get(sh) or []
        if any(str(r.get("proof_body") or "").strip() == body.strip() for r in cur):
            return False
        rec = {**record, "proof_chars": int(record.get("proof_chars", len(body))), "proof_lines": int(record["proof_lines"]) if record.get("proof_lines") is not None else sum(1 for ln in body.splitlines() if ln.strip())}
        pool = sorted(enumerate([*cur, rec]), key=lambda kv: (int(kv[1].get("proof_chars", len(str(kv[1].get("proof_body") or "")))), kv[0]))
        best, new_slots = pool[0][1], [pool[0][1]]
        if _proof_bucket(best) == "hard":
            best_body = str(best.get("proof_body") or "")
            if (ru := next((c for _, c in pool[1:] if _proof_bucket(c) == "hard" and _proof_token_jaccard(str(c.get("proof_body") or ""), best_body) <= 0.70), None)) is not None:
                new_slots.append(ru)
        if not any(r is rec for r in new_slots):
            return False
        self._proofs[sh], self.entries[sh] = new_slots, new_slots[0]
        return True

    def update_mine_pass_rate(self, stmt_hash: str, pass_rate: float) -> None:
        if math.isfinite(float(pass_rate)) and (plist := self._proofs.get(stmt_hash)):
            rate = round(float(pass_rate), 6)
            for r in plist:
                r["mine_pass_rate"] = rate

    def sample_curated_for_training(
        self, rng: random.Random | None = None, *, max_trivial_frac: float = 0.15, max_rows: int | None = 512, new_round_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Prioritize 100% newly mined proofs first (hard/medium before trivial), capping trivial `<= max_trivial_frac`."""
        rgen = rng if rng is not None else random.Random(42)
        buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in ("new_hard", "new_medium", "new_trivial", "old_hard", "old_medium", "old_trivial")}
        for row in self.rows():
            rid = str(row.get("round_id") or "")
            buckets[("new_" if (new_round_id and (rid == new_round_id or rid.startswith(f"{new_round_id}-"))) else "old_") + _proof_bucket(row)].append(row)
        for b in buckets.values():
            rgen.shuffle(b)
        cap, cap_frac = (int(max_rows) if (max_rows is not None and int(max_rows) > 0) else None), max(0.0, min(0.99, float(max_trivial_frac)))
        new_nt, old_nt = buckets["new_hard"] + buckets["new_medium"], buckets["old_hard"] + buckets["old_medium"]
        new_triv, old_triv = buckets["new_trivial"], buckets["old_trivial"]
        if not new_nt and not old_nt:
            return (new_triv + old_triv)[:cap] if cap is not None else (new_triv + old_triv)

        def _max_triv(n_nt: int) -> int:
            t = math.floor(n_nt * cap_frac / max(1e-9, 1.0 - cap_frac) + 1e-12)
            while t > 0 and (t / float(n_nt + t)) > cap_frac + 1e-12:
                t -= 1
            return t

        sel_new_nt = new_nt[:cap] if cap is not None else list(new_nt)
        rem = (cap - len(sel_new_nt)) if cap is not None else None
        k_new = min(len(new_triv), rem, math.floor(cap * cap_frac + 1e-12)) if (cap is not None and rem is not None) else len(new_triv)
        while k_new > 0 and k_new > _max_triv(len(sel_new_nt) + (min(len(old_nt), rem - k_new) if rem is not None else len(old_nt))):
            k_new -= 1
        sel_old_nt = old_nt[: min(len(old_nt), rem - k_new)] if rem is not None else list(old_nt)
        sel_nt = sel_new_nt + sel_old_nt
        triv_cap = min(_max_triv(len(sel_nt)), max(0, cap - len(sel_nt))) if cap is not None else _max_triv(len(sel_nt))
        return sel_new_nt + new_triv[:k_new] + sel_old_nt + old_triv[: max(0, triv_cap - k_new)]

    def save(self) -> None:
        _write_jsonl(self.bank_path, self.rows())

    def rows(self) -> list[dict[str, Any]]:
        return [r for k in sorted(self._proofs) for r in self._proofs[k]]

    def __len__(self) -> int:
        return len(self.entries)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_vllm_worker":
        _run_vllm_worker(Path(sys.argv[2]), Path(sys.argv[3]))
