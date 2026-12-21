"""Exact deterministic evaluation, Ville-safe McNemar e-gate, and strict RFC-8259 ledger."""

from __future__ import annotations

import json
import math
import numbers
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from nullspace_lora.config import ArenaCoreConfig, extract_lean_proof_body, format_lean_prompt
from nullspace_lora.miner import generate_vllm_bf16_multi
from nullspace_lora.verifier import LeanVerifierPool

_LOOP_REPEAT_RE = re.compile(r"(?m)^([^\n]*\S[^\n]{15,})(?:\r?\n\1){4,}$")
_SKEL_HAVE_RE = re.compile(r"^have\s+[A-Za-z_][A-Za-z0-9_'₀-₉]*\b")
_NUM_HAVE_RE = re.compile(r"^have\s+[A-Za-z_][A-Za-z0-9_']*?(?:_?\d+|[₀-₉]+)'*(?=\s|:|$)")
_SKEL_NUM_RE = re.compile(r"(?:_?\d+|[₀-₉]+|'+)")
_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_MCNEMAR_LOG_P: tuple[float, ...] = tuple(math.log(0.55 + (i + 0.5) * 0.25 / 200.0) for i in range(200))
_MCNEMAR_LOG_Q: tuple[float, ...] = tuple(math.log(1.0 - (0.55 + (i + 0.5) * 0.25 / 200.0)) for i in range(200))
_SYNTAX_DIRTY_MARKERS: tuple[str, ...] = (
    "unexpected token", "expected token", "unknown tactic", "invalid syntax",
    "empty_proof_body", "forbidden_token", "comment_only_proof", "unexpected end of input",
)


def _has_loop_collapse(text: str) -> bool:
    """Catch repeated blocks/lines, `>=6` consec skeleton runs (`len>=8`), `>=6` numbered `have` loops (`len>=18`), or `>=10` long repeats (`len>=20`)."""
    raw = str(text or "")
    if _LOOP_REPEAT_RE.search(raw):
        return True
    s = raw if raw.endswith("\n") else f"{raw}\n"
    if (n := len(s)) >= 80:
        for i in range(0, n - 40, 10):
            probe, j, checks = s[i : i + 10], s.find(s[i : i + 10], i + 20), 0
            while j != -1 and checks < 32:
                checks, per, start = checks + 1, j - i, i
                while start > 0 and i - start < 10 and start - 1 + per < n and s[start - 1] == s[start - 1 + per]:
                    start -= 1
                need = 4 if per > 80 else 5
                if start + need * per <= n and s[start : start + per].strip() and all(s[start + k * per : start + (k + 1) * per] == s[start : start + per] for k in range(1, need)):
                    return True
                j = s.find(probe, j + 1)
    have_counts: Counter[str] = Counter()
    long_counts: Counter[str] = Counter()
    prev_skel, run = "", 0
    for raw_ln in raw.splitlines():
        if not (ln := raw_ln.split("--", 1)[0].strip().lstrip("· ").strip()):
            continue
        skel = re.sub(r"\s+", " ", _SKEL_NUM_RE.sub("#", _SKEL_HAVE_RE.sub("have h#", ln)))
        if skel == prev_skel and len(skel) >= 8:
            run += 1
            if run >= 6:
                return True
        else:
            prev_skel, run = skel, 1
        if len(ln) >= 18 and _NUM_HAVE_RE.match(ln):
            have_counts[skel] += 1
            if have_counts[skel] >= 6:
                return True
        if len(skel) >= 20:
            long_counts[skel] += 1
            if long_counts[skel] >= 10:
                return True
    return False


def pass_at_k_umvue(n: int, c: int, k: int) -> float:
    """Unbiased UMVUE estimator `1 - comb(n - c, k) / comb(n, k)`."""
    return 0.0 if (n <= 0 or k <= 0 or c <= 0) else (1.0 if n - c < k else 1.0 - (math.comb(n - c, k) / float(math.comb(n, k))))


def wilson_lcb_95(wins: int, total: int, z: float = 1.959963984540054) -> float:
    """Two-sided 95% Wilson score lower confidence bound for a binomial proportion."""
    if total <= 0:
        return 0.0
    p, nf, z2 = float(wins) / float(total), float(total), z * z
    return max(0.0, (p + z2 / (2.0 * nf) - z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * nf)) / nf)) / (1.0 + z2 / nf))


def _binom_one_sided_p_half(k: int, d: int) -> float:
    """Exact one-sided Binomial(d, 0.5) upper-tail p-value P(X >= k)."""
    if d <= 0 or k <= 0:
        return 1.0
    if k > d:
        return 0.0
    if d <= 1000:
        return min(1.0, sum(math.comb(d, j) for j in range(k, d + 1)) * (0.5**d))
    log_t = [math.lgamma(d + 1) - math.lgamma(j + 1) - math.lgamma(d - j + 1) - d * math.log(2.0) for j in range(k, d + 1)]
    m = max(log_t)
    return min(1.0, math.exp(m) * sum(math.exp(t - m) for t in log_t))


def mcnemar_e_value(n_10: int, n_01: int) -> tuple[float, float]:
    """Ville-safe paired McNemar `Uniform[0.55, 0.80]` 200-pt midpoint e-value (pure `math`)."""
    n10, n01 = max(0, int(n_10)), max(0, int(n_01))
    if (d := n10 + n01) <= 0:
        return 1.0, 1.0
    p_1s, base = _binom_one_sided_p_half(n10, d), float(d) * math.log(0.5)
    log_lr = [n10 * lp + n01 * lq - base for lp, lq in zip(_MCNEMAR_LOG_P, _MCNEMAR_LOG_Q, strict=True)]
    m_max = max(log_lr)
    return round(math.exp(m_max) * (sum(math.exp(x - m_max) for x in log_lr) / float(len(log_lr))), 6), round(p_1s, 6)


def paired_discordant_counts(
    base_outcomes: Mapping[str, int], cand_outcomes: Mapping[str, int]
) -> tuple[int, int, int]:
    """Return `(n_10_improved, n_01_regressed, n_common)` over aligned item IDs."""
    common = sorted(set(base_outcomes).intersection(cand_outcomes))
    n_10 = sum(1 for k in common if int(cand_outcomes[k]) == 1 and int(base_outcomes[k]) == 0)
    n_01 = sum(1 for k in common if int(cand_outcomes[k]) == 0 and int(base_outcomes[k]) == 1)
    return n_10, n_01, len(common)


def extract_boxed_answer(text: str) -> str:
    """Extract the final balanced `\\boxed{...}` expression from a MATH-500 completion."""
    raw = str(text or "")
    if "</think>" in raw:
        raw = raw.split("</think>")[-1]
    raw = re.split(r"\n(?:###\s*(?:Question|Instruction)|<\|EOT\|>)", raw, maxsplit=1)[0]
    idx = raw.rfind("\\boxed{")
    if idx != -1:
        start, depth, i = idx + 7, 1, idx + 7
        while i < len(raw) and depth > 0:
            depth += 1 if raw[i] == "{" else (-1 if raw[i] == "}" else 0)
            i += 1
        if depth == 0:
            return raw[start : i - 1].strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _norm_math_answer(ans: str) -> str:
    s = str(ans or "").strip()
    for old, new in (("\\left", ""), ("\\right", ""), ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("$", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""), ("\\:", "")):
        s = s.replace(old, new)
    s = re.sub(r"(?<=\d)\{,\}(?=\d)", ",", s).rstrip(".").strip()
    s = (s.replace(",", "") if _THOUSANDS_RE.match(s) else s).replace(" ", "")
    return s[1:-1] if (s.startswith("(") and s.endswith(")") and "," not in s) else s


def _consume_latex_arg(s: str, pos: int) -> tuple[str, int] | None:
    if pos >= len(s):
        return None
    if s[pos] != "{":
        return s[pos], pos + 1
    depth, i = 1, pos + 1
    while i < len(s) and depth > 0:
        depth, i = depth + (1 if s[i] == "{" else (-1 if s[i] == "}" else 0)), i + 1
    return (s[pos + 1 : i - 1], i) if depth == 0 else None


def _parse_exact_rational(expr: str) -> Fraction | None:
    s = expr.strip()
    if not s or "," in s:
        return None
    while s.startswith("(") and s.endswith(")"):
        d = 0
        for ch in s[1:-1]:
            d += 1 if ch == "(" else (-1 if ch == ")" else 0)
            if d < 0:
                break
        if d != 0:
            break
        s = s[1:-1].strip()
    if not s:
        return None
    if s[0] in "+-":
        return None if (sub := _parse_exact_rational(s[1:])) is None else (-sub if s[0] == "-" else sub)
    if s.startswith("\\frac"):
        a1 = _consume_latex_arg(s, 5)
        a2 = _consume_latex_arg(s, a1[1]) if a1 else None
        if not a1 or not a2 or a2[1] != len(s):
            return None
        num, den = _parse_exact_rational(a1[0]), _parse_exact_rational(a2[0])
        return num / den if num is not None and den is not None and den != 0 else None
    if s.count("/") == 1 and "\\" not in s:
        num, den = (_parse_exact_rational(part) for part in s.split("/", 1))
        return num / den if num is not None and den is not None and den != 0 else None
    return Fraction(s) if re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)", s) else None


def _to_sympy_str(raw: str) -> str | None:
    if not (s := raw.strip()) or len(s) > 120 or "," in s or "=" in s:
        return None
    for macro, arity in (("\\frac", 2), ("\\sqrt", 1)):
        for _ in range(8):
            if (idx := s.find(macro)) == -1:
                break
            if macro == "\\sqrt" and idx + 5 < len(s) and s[idx + 5] == "[":
                return None
            a1 = _consume_latex_arg(s, idx + len(macro))
            a2 = _consume_latex_arg(s, a1[1]) if (a1 and arity == 2) else a1
            if not a1 or not a2:
                return None
            s = f"{s[:idx]}{f'(({a1[0]})/({a2[0]}))' if arity == 2 else f'sqrt({a1[0]})'}{s[a2[1]:]}"
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi").replace("{", "(").replace("}", ")").replace("^", "**")
    return None if "\\" in s else s


def _sympy_equal(p: str, g: str) -> bool:
    if (sp_p := _to_sympy_str(p)) is None or (sp_g := _to_sympy_str(g)) is None:
        return False
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        tr, loc = standard_transformations + (implicit_multiplication_application,), {"pi": sympy.pi, "sqrt": sympy.sqrt, "I": sympy.I}
        return bool(sympy.simplify(parse_expr(sp_p, local_dict=loc, transformations=tr) - parse_expr(sp_g, local_dict=loc, transformations=tr)) == 0)
    except Exception:
        return False


def _split_top_level_commas(s: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(s):
        depth += 1 if ch in "([{" else (-1 if ch in ")]}" and depth > 0 else 0)
        if ch == "," and depth == 0:
            parts.append(s[start:i])
            start = i + 1
    parts.append(s[start:])
    return parts


def _math_atom_match(p: str, g: str) -> bool:
    if not p or not g:
        return False
    if p == g:
        return True
    if (fp := _parse_exact_rational(p)) is not None and (fg := _parse_exact_rational(g)) is not None:
        return fp == fg
    return False if ("," in p or "," in g) else _sympy_equal(p, g)


def math500_answers_match(pred_text: str, gold_answer: str) -> bool:
    """Tuple-safe, fraction/decimal/sympy-aware MATH-500 answer matcher."""
    p, g = _norm_math_answer(extract_boxed_answer(pred_text)), _norm_math_answer(gold_answer)
    if not p or not g:
        return False
    if p == g:
        return True
    for lo, hi in (("(", ")"), ("[", "]")):
        if p.startswith(lo) and p.endswith(hi) and g.startswith(lo) and g.endswith(hi):
            ps, gs = _split_top_level_commas(p[1:-1]), _split_top_level_commas(g[1:-1])
            return len(ps) == len(gs) and all(_math_atom_match(a, b) for a, b in zip(ps, gs, strict=True))
    if "," in p or "," in g:
        ps, gs = _split_top_level_commas(p), _split_top_level_commas(g)
        return ("," in p) == ("," in g) and len(ps) == len(gs) and all(_math_atom_match(a, b) for a, b in zip(ps, gs, strict=True))
    return _math_atom_match(p, g)


def _is_syntax_dirty(err: str | None) -> bool:
    return True if not err else any(m in err.lower() for m in _SYNTAX_DIRTY_MARKERS)


def _error_prefix(vr: Any) -> str:
    raw = str(vr.error or vr.infra_error or "unknown_error").strip()
    return re.sub(r"\s+", " ", raw.splitlines()[0].strip())[:64] if raw else "unknown_error"


def _score_lean_greedy_outputs(
    items: Sequence[Mapping[str, Any]], outs: Sequence[Sequence[Mapping[str, Any]]], verifier: LeanVerifierPool
) -> dict[str, Any]:
    vres = verifier.verify_batch([(str(it["theorem_header"]), str(o[0]["text"])) for it, o in zip(items, outs, strict=True)])
    outcomes, passed_proofs, by_suite, err_counts, tok_lens, pass_tok_lens = {}, {}, {}, Counter(), [], []
    truncated = loops = syntax_clean = 0
    for it, o_list, vr in zip(items, outs, vres, strict=True):
        o0, passed, iid, suite, hdr = o_list[0], int(bool(vr.passed)), str(it["id"]), str(it.get("suite") or "lean"), str(it["theorem_header"])
        outcomes[iid] = passed
        st = by_suite.setdefault(suite, {"passed": 0, "total": 0})
        st["passed"], st["total"] = st["passed"] + passed, st["total"] + 1
        t_len, txt = int(o0.get("tokens", 0)), str(o0.get("text") or "")
        tok_lens.append(t_len)
        if vr.passed:
            pass_tok_lens.append(t_len)
            body = extract_lean_proof_body(txt, theorem_header=hdr)
            passed_proofs[iid] = {
                "id": iid, "suite": suite, "theorem_header": hdr, "proof_body": body,
                "tokens": t_len, "axioms": list(vr.axioms or ()), "proof_lines": sum(1 for ln in body.splitlines() if ln.strip()),
            }
        truncated += int(str(o0.get("finish_reason") or "") == "length")
        loops += int((not vr.passed) and _has_loop_collapse(txt))
        syntax_clean += int(vr.passed or not _is_syntax_dirty(vr.error))
        if not vr.passed:
            err_counts[_error_prefix(vr)] += 1
    total, passed_n = len(items), sum(outcomes.values())
    return {
        "passed": passed_n, "total": total, "rate": round(passed_n / max(1, total), 6),
        "mean_tokens": round(sum(tok_lens) / max(1, len(tok_lens)), 2),
        "pass_mean_tokens": round(sum(pass_tok_lens) / max(1, len(pass_tok_lens)), 2),
        "truncation_rate": round(truncated / max(1, total), 6), "loop_count": loops,
        "syntax_clean_rate": round(syntax_clean / max(1, total), 6),
        "error_histogram": dict(err_counts.most_common(8)),
        "by_suite": {k: {**v, "rate": round(v["passed"] / max(1, v["total"]), 6)} for k, v in sorted(by_suite.items())},
        "outcomes": outcomes, "passed_proofs": passed_proofs,
    }


def _score_lean_passk_outputs(
    subset: Sequence[Mapping[str, Any]], outs: Sequence[Sequence[Mapping[str, Any]]], verifier: LeanVerifierPool, *, k: int = 8
) -> dict[str, Any]:
    if not subset:
        return {"n": 0, "k": k, "pass_at_k": 0.0, "pass_at_1": 0.0, "any_solved": 0}
    vres = verifier.verify_batch([(str(it["theorem_header"]), str(o["text"])) for it, ol in zip(subset, outs, strict=True) for o in ol])
    p_k_vals, p_1_vals, outcomes_any, pos = [], [], {}, 0
    for it, ol in zip(subset, outs, strict=True):
        n_s = len(ol)
        c = sum(1 for r in vres[pos : pos + n_s] if r.passed)
        pos += n_s
        p_k_vals.append(pass_at_k_umvue(n_s, c, min(k, n_s)))
        p_1_vals.append(pass_at_k_umvue(n_s, c, 1))
        outcomes_any[str(it["id"])] = int(c > 0)
    return {
        "n": len(subset), "k": k,
        "pass_at_k": round(sum(p_k_vals) / max(1, len(p_k_vals)), 6),
        "pass_at_1": round(sum(p_1_vals) / max(1, len(p_1_vals)), 6),
        "any_solved": sum(outcomes_any.values()), "outcomes_any": outcomes_any,
    }


def _score_math500_outputs(items: Sequence[Mapping[str, Any]], outs: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    outcomes = {str(it["id"]): int(math500_answers_match(str(ol[0]["text"]), str(it["answer"]))) for it, ol in zip(items, outs, strict=True)}
    passed_n, total = sum(outcomes.values()), len(items)
    return {
        "passed": passed_n, "total": total, "rate": round(passed_n / max(1, total), 6),
        "wilson_lcb_95": round(wilson_lcb_95(passed_n, total), 6), "outcomes": outcomes,
    }


def run_full_eval(
    *, model_path: str, lora_path: str | None = None, manifest_path: Path, verifier: LeanVerifierPool,
    cfg: ArenaCoreConfig, include_passk: bool = True, max_items_per_suite: int | None = None,
    greedy_gate_baseline: Mapping[str, Any] | None = None, greedy_gate_gen0: Mapping[str, Any] | None = None,
    e_threshold: float = 6.0, include_fimo_report: bool = False,
) -> dict[str, Any]:
    """Run exact unbiased evaluation (ex-FIMO OOD + 2-stage pass@8 short-circuit on greedy reject)."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mf_items, all_ood, math_items = list(manifest["minif2f"]), list(manifest["pooled_ood"]), list(manifest["hf_math500"])
    ood_items = [it for it in all_ood if str(it.get("suite") or "") != "fimo_easy"]
    fimo_items = [it for it in all_ood if str(it.get("suite") or "") == "fimo_easy"] if include_fimo_report else []
    if max_items_per_suite is not None:
        mf_items, ood_items, fimo_items, math_items = mf_items[:max_items_per_suite], ood_items[:max_items_per_suite], fimo_items[:max_items_per_suite], math_items[:max_items_per_suite]
    mf_pk = [it for it in mf_items if bool(it.get("eval_passk", False))] if include_passk else []
    ood_pk = [it for it in ood_items if bool(it.get("eval_passk", False))] if include_passk else []

    def _ljob(its: Sequence[Mapping[str, Any]], n_s: int, temp: float, tp: float, sd: int) -> dict[str, Any]:
        return {"prompts": [format_lean_prompt(str(it["theorem_header"])) for it in its], "n_samples": n_s, "temperature": temp, "top_p": tp, "max_tokens": cfg.max_new_tokens, "seed": sd, "use_chat_template": False}

    math_job = {"prompts": [f"Solve the following mathematics problem concisely and put your final answer inside \\boxed{{}}.\n\n{it['problem']}" for it in math_items], "n_samples": 1, "temperature": 0.0, "top_p": 1.0, "max_tokens": 1024, "seed": cfg.seed + 2, "use_chat_template": True}
    stage_a_jobs = [_ljob(mf_items, 1, 0.0, 1.0, cfg.seed), _ljob(ood_items, 1, 0.0, 1.0, cfg.seed + 1), math_job, *([_ljob(fimo_items, 1, 0.0, 1.0, cfg.seed + 5)] if fimo_items else [])]
    two_stage = bool(include_passk and greedy_gate_baseline is not None and greedy_gate_gen0 is not None)
    jobs_a = stage_a_jobs if (two_stage or not include_passk) else [*stage_a_jobs, _ljob(mf_pk, 8, 0.7, 0.95, cfg.seed + 3), _ljob(ood_pk, 8, 0.7, 0.95, cfg.seed + 4)]
    outs_a = generate_vllm_bf16_multi(model_path=model_path, lora_path=lora_path, jobs=jobs_a)
    out: dict[str, Any] = {
        "model_path": model_path, "lora_path": lora_path, "minif2f": _score_lean_greedy_outputs(mf_items, outs_a[0], verifier),
        "pooled_ood": _score_lean_greedy_outputs(ood_items, outs_a[1], verifier), "minif2f_pass8": {}, "pooled_ood_pass8": {},
        "hf_math500": _score_math500_outputs(math_items, outs_a[2]),
    }
    if include_fimo_report:
        out["fimo_easy"] = _score_lean_greedy_outputs(fimo_items, outs_a[3], verifier) if fimo_items else _score_lean_greedy_outputs([], [], verifier)
    if not include_passk:
        return out
    if two_stage:
        assert greedy_gate_baseline is not None and greedy_gate_gen0 is not None
        if not evaluate_promotion_gate(baseline_eval=greedy_gate_baseline, gen0_eval=greedy_gate_gen0, candidate_eval=out, e_threshold=e_threshold, check_passk=False)["promote"]:
            out["pass8_skipped_greedy_reject"], out["passk_skipped"] = True, True
            return out
        outs_mf_pk, outs_ood_pk = generate_vllm_bf16_multi(model_path=model_path, lora_path=lora_path, jobs=[_ljob(mf_pk, 8, 0.7, 0.95, cfg.seed + 3), _ljob(ood_pk, 8, 0.7, 0.95, cfg.seed + 4)])
        out["pass8_skipped_greedy_reject"], out["passk_skipped"] = False, False
    else:
        outs_mf_pk, outs_ood_pk = outs_a[-2], outs_a[-1]
    out["minif2f_pass8"], out["pooled_ood_pass8"] = _score_lean_passk_outputs(mf_pk, outs_mf_pk, verifier, k=8), _score_lean_passk_outputs(ood_pk, outs_ood_pk, verifier, k=8)
    return out


def _suite_rate(suite: Mapping[str, Any]) -> float:
    if "rate" in suite:
        return float(suite["rate"])
    return sum(int(v) for v in out.values()) / float(len(out)) if isinstance((out := suite.get("outcomes")), Mapping) and out else 0.0


def _suite_wilson_lcb(suite: Mapping[str, Any]) -> float | None:
    if suite.get("wilson_lcb_95") is not None:
        return float(suite["wilson_lcb_95"])
    if "passed" in suite and int(suite.get("total", 0)) > 0:
        return wilson_lcb_95(int(suite["passed"]), int(suite["total"]))
    return wilson_lcb_95(sum(int(v) for v in o.values()), len(o)) if isinstance((o := suite.get("outcomes")), Mapping) and o else None


def evaluate_promotion_gate(
    *, baseline_eval: Mapping[str, Any], gen0_eval: Mapping[str, Any], candidate_eval: Mapping[str, Any],
    e_threshold: float = 6.0, check_passk: bool = True,
) -> dict[str, Any]:
    """Ville-safe combined McNemar e-gate + gen-0 floors + pass@8 + cumulative anti-bloat + MATH500."""
    mf_10, mf_01, _ = paired_discordant_counts(baseline_eval["minif2f"]["outcomes"], candidate_eval["minif2f"]["outcomes"])
    ood_10, ood_01, ood_n = paired_discordant_counts(baseline_eval["pooled_ood"]["outcomes"], candidate_eval["pooled_ood"]["outcomes"])
    g0_mf_10, g0_mf_01, _ = paired_discordant_counts(gen0_eval["minif2f"]["outcomes"], candidate_eval["minif2f"]["outcomes"])
    g0_ood_10, g0_ood_01, _ = paired_discordant_counts(gen0_eval["pooled_ood"]["outcomes"], candidate_eval["pooled_ood"]["outcomes"])
    (mf_e, mf_p), (ood_e, ood_p) = mcnemar_e_value(mf_10, mf_01), mcnemar_e_value(ood_10, ood_01)
    (comb_e, comb_p), (g0_comb_e, g0_comb_p) = mcnemar_e_value(mf_10 + ood_10, mf_01 + ood_01), mcnemar_e_value(g0_mf_10 + g0_ood_10, g0_mf_01 + g0_ood_01)
    reasons: list[str] = []
    if comb_e < float(e_threshold):
        reasons.append(f"e_value_below_threshold:{comb_e:.3f}<{e_threshold}")
    if g0_comb_e < float(e_threshold):
        reasons.append(f"gen0_e_value_below_threshold:{g0_comb_e:.3f}<{float(e_threshold):.1f}")
    if (net_formal := (mf_10 - mf_01) + (ood_10 - ood_01)) < 6:
        reasons.append(f"net_formal_wins_below_min:{net_formal}<6")
    if mf_01 - mf_10 > 3:
        reasons.append(f"minif2f_regression:{mf_10}-{mf_01}")
    if ood_01 - ood_10 > 5:
        reasons.append(f"ood_regression:{ood_10}-{ood_01}")
    mf_g0_drop = round(_suite_rate(gen0_eval["minif2f"]) - _suite_rate(candidate_eval["minif2f"]), 6)
    ood_g0_drop = round(_suite_rate(gen0_eval["pooled_ood"]) - _suite_rate(candidate_eval["pooled_ood"]), 6)
    ood_floor = 0.020 if int(candidate_eval["pooled_ood"].get("total") or len(candidate_eval["pooled_ood"].get("outcomes") or {}) or ood_n) <= 500 else 0.0155
    if mf_g0_drop > 0.010:
        reasons.append(f"minif2f_gen0_floor_drop:{mf_g0_drop:.4f}>0.010")
    if ood_g0_drop > ood_floor:
        reasons.append(f"ood_gen0_floor_drop:{ood_g0_drop:.4f}>{ood_floor}")
    bloat: dict[str, tuple[float, float, int, float, float]] = {}
    for s_key, pfx in (("minif2f", ""), ("pooled_ood", "ood_")):
        bs, gs, cs = baseline_eval[s_key], gen0_eval[s_key], candidate_eval[s_key]
        b_len = max(1.0, float(bs.get("mean_tokens", 100.0)))
        g0_len, c_len = max(1.0, float(gs.get("mean_tokens", b_len))), float(cs.get("mean_tokens", b_len))
        lr, g0_lr = round(c_len / b_len, 4), round(c_len / g0_len, 4)
        td, g0_td = round(float(cs.get("truncation_rate", 0.0)) - float(bs.get("truncation_rate", 0.0)), 6), round(float(cs.get("truncation_rate", 0.0)) - float(gs.get("truncation_rate", 0.0)), 6)
        b_lp, g0_lp, c_lp = int(bs.get("loop_count", 0)), int(gs.get("loop_count", 0)), int(cs.get("loop_count", 0))
        bloat[s_key] = (lr, td, c_lp, g0_lr, g0_td)
        if lr > 1.25 and c_len > 120.0:
            reasons.append(f"{pfx}length_bloat:{lr:.3f}>1.25")
        if g0_lr > 1.75 and c_len > 240.0:
            reasons.append(f"{pfx}gen0_length_bloat:{g0_lr:.3f}>1.75")
        if td > 0.02:
            reasons.append(f"{pfx}truncation_delta:{td:.4f}>0.02")
        if g0_td > 0.04:
            reasons.append(f"{pfx}gen0_truncation_delta:{g0_td:.4f}>0.04")
        s_total = max(1, int(cs.get("total") or len(cs.get("outcomes") or {}) or bs.get("total") or len(bs.get("outcomes") or {}) or 1))
        round_lp_cap, g0_lp_cap = b_lp + max(4, math.ceil(0.015 * s_total)), g0_lp + max(6, math.ceil(0.020 * s_total))
        if c_lp > round_lp_cap:
            reasons.append(f"{pfx}loop_collapse:{c_lp}>{round_lp_cap}")
        elif c_lp > g0_lp_cap:
            reasons.append(f"{pfx}gen0_loop_collapse:{c_lp}>{g0_lp_cap}")
    g0_m, bl_m, cm = gen0_eval["hf_math500"], baseline_eval["hf_math500"], candidate_eval["hf_math500"]
    math_drop, g0_lcb, c_lcb = round(_suite_rate(g0_m) - _suite_rate(cm), 6), _suite_wilson_lcb(g0_m), _suite_wilson_lcb(cm)
    if math_drop > 0.025:
        reasons.append(f"math500_retention_drop:{math_drop:.4f}>0.025")
    if c_lcb is not None and g0_lcb is not None and c_lcb < g0_lcb - 0.025 - 1e-9:
        reasons.append(f"math500_wilson_lcb:{c_lcb:.4f}<{g0_lcb - 0.025:.4f}")
    m10_g0, m01_g0, _ = paired_discordant_counts(g0_m.get("outcomes") or {}, cm.get("outcomes") or {})
    m10_bl, m01_bl, _ = paired_discordant_counts(bl_m.get("outcomes") or {}, cm.get("outcomes") or {})
    if m01_g0 - m10_g0 > 15:
        reasons.append(f"math500_paired_regression:{m10_g0}-{m01_g0}")
    elif m01_bl - m10_bl > 15:
        reasons.append(f"math500_baseline_paired_regression:{m10_bl}-{m01_bl}")
    p8_drops, p8_g0_drops = {"minif2f_pass8": 0.0, "pooled_ood_pass8": 0.0}, {"minif2f_pass8": 0.0, "pooled_ood_pass8": 0.0}
    if check_passk and not (reasons and (candidate_eval.get("pass8_skipped_greedy_reject") or candidate_eval.get("passk_skipped"))):
        for pk_key, tag in (("minif2f_pass8", "minif2f_pass8"), ("pooled_ood_pass8", "ood_pass8")):
            b_pk, g0_pk, c_pk = baseline_eval.get(pk_key), gen0_eval.get(pk_key), candidate_eval.get(pk_key)
            has_b = isinstance(b_pk, Mapping) and "pass_at_k" in b_pk and int(b_pk.get("n", 1)) > 0
            has_g0 = isinstance(g0_pk, Mapping) and "pass_at_k" in g0_pk and int(g0_pk.get("n", 1)) > 0
            if not (has_b or has_g0):
                continue
            if not isinstance(c_pk, Mapping) or "pass_at_k" not in c_pk:
                reasons.append(f"{tag}_missing")
                p8_drops[pk_key] = p8_g0_drops[pk_key] = 1.0
                continue
            if has_b:
                p8_drops[pk_key] = (db := round(float(b_pk["pass_at_k"]) - float(c_pk["pass_at_k"]), 6))
                if db > 0.05:
                    reasons.append(f"{tag}_collapse:{db:.4f}>0.05")
            if has_g0:
                p8_g0_drops[pk_key] = (dg := round(float(g0_pk["pass_at_k"]) - float(c_pk["pass_at_k"]), 6))
                if dg > 0.04:
                    reasons.append(f"{tag}_collapse_vs_gen0:{dg:.4f}>0.04")
    (mf_lr, mf_td, mf_lp, mf_g0_lr, mf_g0_td), (ood_lr, ood_td, ood_lp, ood_g0_lr, ood_g0_td) = bloat["minif2f"], bloat["pooled_ood"]
    return {
        "promote": not reasons, "reasons": reasons, "e_gate": comb_e, "minif2f_n10": mf_10, "minif2f_n01": mf_01, "minif2f_e": mf_e, "minif2f_p1s": mf_p,
        "ood_n10": ood_10, "ood_n01": ood_01, "ood_e": ood_e, "ood_p1s": ood_p, "combined_e": comb_e, "combined_p1s": comb_p,
        "gen0_combined_e": g0_comb_e, "gen0_combined_p1s": g0_comb_p, "minif2f_gen0_drop": mf_g0_drop, "ood_gen0_drop": ood_g0_drop,
        "minif2f_pass8_drop": p8_drops["minif2f_pass8"], "ood_pass8_drop": p8_drops["pooled_ood_pass8"],
        "minif2f_pass8_gen0_drop": p8_g0_drops["minif2f_pass8"], "ood_pass8_gen0_drop": p8_g0_drops["pooled_ood_pass8"],
        "math500_drop_vs_gen0": math_drop, "math500_wilson_lcb_95": round(c_lcb, 6) if c_lcb is not None else None,
        "math500_n10": m10_g0, "math500_n01": m01_g0, "len_ratio": mf_lr, "truncation_delta": mf_td, "loop_count": mf_lp,
        "gen0_len_ratio": mf_g0_lr, "gen0_truncation_delta": mf_g0_td, "ood_len_ratio": ood_lr, "ood_truncation_delta": ood_td,
        "ood_loop_count": ood_lp, "ood_gen0_len_ratio": ood_g0_lr, "ood_gen0_truncation_delta": ood_g0_td,
    }


def _sanitize_rfc8259(obj: Any, path: str = "$") -> Any:
    """Recursively validate RFC-8259 finiteness and coerce scalar/Path types cleanly."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, numbers.Integral):
        return int(obj)
    if isinstance(obj, (float, numbers.Real)):
        if not math.isfinite(val := float(obj)):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return val
    if hasattr(obj, "item") and callable(obj.item) and getattr(obj, "ndim", 0) == 0:
        return _sanitize_rfc8259(obj.item(), path)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_rfc8259(v, f"{path}.{k}") for k, v in obj.items()}
    return [_sanitize_rfc8259(v, f"{path}[{i}]") for i, v in enumerate(obj)] if isinstance(obj, (list, tuple)) else obj


def append_strict_ledger_row(ledger_path: Path, row: Mapping[str, Any]) -> None:
    """Append a strict RFC-8259 JSON line (`allow_nan=False`) to the single-file ledger."""
    clean = _sanitize_rfc8259(row)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(clean, ensure_ascii=False, allow_nan=False) + "\n")


def summarize_eval_compact(ev: Mapping[str, Any]) -> dict[str, Any]:
    """Strip per-item `outcomes` and `passed_proofs` maps when writing compact ledger summaries."""
    return {
        k: {sk: sv for sk, sv in sub.items() if sk not in ("outcomes", "outcomes_any", "passed_proofs")}
        for k in ("minif2f", "pooled_ood", "minif2f_pass8", "pooled_ood_pass8", "hf_math500", "fimo_easy")
        if isinstance((sub := ev.get(k)), Mapping)
    }


def extract_new_holdout_wins(
    gen0_eval: Mapping[str, Any], cand_eval: Mapping[str, Any], *,
    generation: int, round_index: int, adapter_sha256: str, git_sha: str,
    existing_keys: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Return newly solved (`gen0==0 -> cand==1`) holdout breakthroughs with verified proofs."""
    seen: set[tuple[str, str]] = set(existing_keys) if existing_keys is not None else set()
    wins: list[dict[str, Any]] = []
    for s_key in ("minif2f", "pooled_ood"):
        g0_s, c_s = gen0_eval.get(s_key), cand_eval.get(s_key)
        if not isinstance(g0_s, Mapping) or not isinstance(c_s, Mapping):
            continue
        g0_out, c_out = g0_s.get("outcomes") or {}, c_s.get("outcomes") or {}
        proofs = c_s.get("passed_proofs") if isinstance(c_s.get("passed_proofs"), Mapping) else {}
        for iid in sorted(set(g0_out).intersection(c_out)):
            if int(g0_out[iid]) == 0 and int(c_out[iid]) == 1:
                p = proofs.get(iid) if isinstance(proofs.get(iid), Mapping) else {}
                item_id, suite_name = str(iid), str(p.get("suite") or s_key)
                if (suite_name, item_id) in seen or (s_key, item_id) in seen:
                    continue
                seen.add((suite_name, item_id))
                body = str(p.get("proof_body") or "")
                p_lines = int(p["proof_lines"]) if p.get("proof_lines") is not None else sum(1 for ln in body.splitlines() if ln.strip())
                wins.append({
                    "id": item_id, "benchmark": s_key, "suite": suite_name,
                    "theorem_header": str(p.get("theorem_header") or ""), "proof_body": body,
                    "proof_lines": p_lines, "axioms": list(p.get("axioms") or []),
                    "tokens": int(p.get("tokens", 0)), "generation": int(generation), "round_index": int(round_index),
                    "adapter_sha256": str(adapter_sha256), "git_sha": str(git_sha),
                })
    return wins
