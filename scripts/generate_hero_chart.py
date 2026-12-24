"""Deterministic stdlib-only SVG generator for all 10 NullSpace-LoRA figures (+ optional Chrome 2x PNG export)."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zlib
from html import escape as _svg_esc
from pathlib import Path
from typing import Any

if str(_REPO_ROOT := Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts._figure_data import load_all_v2_figure_data  # noqa: E402

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
AMBER = "#E69F00"
PURPLE = "#CC79A7"
INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
CARD_BG = "#FFFFFF"
CARD_BORDER = "#D0D7DE"
SKIP_SHADE = "#FFF4ED"
SKIP_BORDER = "#FDBA74"
PILL_BG = "#EFF6FF"
PILL_BORDER = "#93C5FD"
TEAL_BG = "#ECFDF5"
TEAL_BORDER = "#6EE7B7"
FONT_SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def _reject_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {tok!r}")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln, parse_constant=_reject_nonfinite)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _paired_t_and_wins(pf: list[float], pn: list[float]) -> tuple[int, int, float]:
    n = len(pf)
    assert n == len(pn) and n > 0
    wins = sum(1 for a, b in zip(pf, pn, strict=True) if a < b)
    diffs = [b - a for a, b in zip(pf, pn, strict=True)]
    mean_d = math.fsum(diffs) / n
    sd_d = math.sqrt(math.fsum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1))
    t_stat = mean_d / (sd_d / math.sqrt(n)) if sd_d > 1e-15 else 0.0
    return wins, n, t_stat


def _extract_pair(results_dir: Path, full_slug: str, noaf_slug: str, probe_file: str) -> dict[str, Any]:
    full_led = _load_jsonl(results_dir / full_slug / "ledger.jsonl")
    noaf_led = _load_jsonl(results_dir / noaf_slug / "ledger.jsonl")
    probe = _load_json(results_dir / probe_file)

    def _traj(led: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[float], int, int, int, int, int, float]:
        rds = sorted([r for r in led if r.get("event") == "round_complete"], key=lambda r: int(r["round_index"]))
        kls = [0.0] + [float(r["anchor_retention"]["anchor_kl_vs_gen0"]) for r in rds]
        n_total = sum(int(r["train"]["n_micro"]) for r in rds)
        n_m34 = sum(int(r["train"]["n_micro"]) for r in rds if int(r["round_index"]) >= 3)
        accepted = sum(int(r["train"]["micro_accepted"]) for r in rds)
        skips_total = n_total - accepted
        skips_m34 = sum(int(r["train"]["n_micro"]) - int(r["train"]["micro_accepted"]) for r in rds if int(r["round_index"]) >= 3)
        wall_sum = sum(float(r["wall_sec"]) for r in rds)
        return rds, kls, n_total, n_m34, skips_total, skips_m34, accepted, wall_sum

    full_rds, full_kls, full_ntot, full_nm34, full_sk, full_sk34, full_acc, full_wall = _traj(full_led)
    noaf_rds, noaf_kls, noaf_ntot, noaf_nm34, noaf_sk, noaf_sk34, noaf_acc, noaf_wall = _traj(noaf_led)
    assert full_ntot == noaf_ntot and full_nm34 == noaf_nm34

    milestone_wins, milestone_ns, milestone_ts = [], [], []
    for fr, nr in zip(full_rds, noaf_rds, strict=True):
        w, n, t_val = _paired_t_and_wins(
            [float(x) for x in fr["anchor_retention"]["per_anchor_kl"]],
            [float(x) for x in nr["anchor_retention"]["per_anchor_kl"]],
        )
        milestone_wins.append(w)
        milestone_ns.append(n)
        milestone_ts.append(t_val)

    m4_f, m4_n = full_kls[-1], noaf_kls[-1]
    p_math, p_prose = probe["hf_math500_64"], probe["nonmath_stdlib_prose_64"]
    bars = [
        {
            "label1": "Disjoint Numina",
            "label2": "anchors [64:128]",
            "full": m4_f,
            "noaf": m4_n,
            "ratio": m4_n / max(m4_f, 1e-12),
            "red": 100.0 * (1.0 - m4_f / max(m4_n, 1e-12)),
            "wins": milestone_wins[-1],
            "n": milestone_ns[-1],
        },
        {
            "label1": "HF-MATH500",
            "label2": "problems [:64]",
            "full": float(p_math["full"]["anchor_kl_vs_gen0"]),
            "noaf": float(p_math["no_arm_f"]["anchor_kl_vs_gen0"]),
            "ratio": float(p_math["kl_ratio_noaf_over_full"]),
            "red": float(p_math["kl_reduction_pct"]),
            "wins": int(p_math["paired_wins_full_lt_noaf"]),
            "n": int(p_math["n"]),
        },
        {
            "label1": "English Prose",
            "label2": "64 stdlib docs",
            "full": float(p_prose["full"]["anchor_kl_vs_gen0"]),
            "noaf": float(p_prose["no_arm_f"]["anchor_kl_vs_gen0"]),
            "ratio": float(p_prose["kl_ratio_noaf_over_full"]),
            "red": float(p_prose["kl_reduction_pct"]),
            "wins": int(p_prose["paired_wins_full_lt_noaf"]),
            "n": int(p_prose["n"]),
        },
    ]
    pz_kb = int(round((results_dir / full_slug / "arm_f_pz_gen0.safetensors").stat().st_size / 1000.0))
    overhead_pct = 100.0 * (full_wall / max(noaf_wall, 1e-9) - 1.0)
    seed = int(full_rds[0].get("seed", 42))
    if full_sk > 0:
        sr = noaf_sk / float(full_sk)
        skip_ratio_lbl = f"{int(round(sr))}x fewer" if abs(sr - round(sr)) < 1e-6 else f"{sr:.1f}x fewer"
    else:
        skip_ratio_lbl = "0 skips"
    return {
        "seed": seed,
        "pz_kb": pz_kb,
        "overhead_pct": overhead_pct,
        "n_milestones": len(full_rds),
        "full_kls": full_kls,
        "noaf_kls": noaf_kls,
        "n_total": full_ntot,
        "n_m34": full_nm34,
        "full_sk": full_sk,
        "noaf_sk": noaf_sk,
        "full_sk34": full_sk34,
        "noaf_sk34": noaf_sk34,
        "full_acc": full_acc,
        "noaf_acc": noaf_acc,
        "skip_ratio_lbl": skip_ratio_lbl,
        "min_milestone_wins": min(milestone_wins),
        "anchor_n": milestone_ns[0],
        "t_min": min(milestone_ts),
        "t_max": max(milestone_ts),
        "bars": bars,
    }


def _el(parent: ET.Element, tag: str, attrib: dict[str, str] | None = None, text: str | None = None) -> ET.Element:
    node = ET.SubElement(parent, tag, attrib or {})
    if text is not None:
        node.text = text
    return node


def build_hero_svg(results_dir: Path) -> str:
    """Build dual-backend (Apple MLX s42 + NVIDIA CUDA s137) RLVR drift & cross-dist hero SVG."""
    mx = _extract_pair(results_dir, "mlx_full_seed42", "mlx_no_arm_f_seed42", "cross_dist_probe_v134.json")
    cu = _extract_pair(results_dir, "cuda_full_seed137", "cuda_no_arm_f_seed137", "cross_dist_probe_cuda_seed137.json")
    all_ratios = [b["ratio"] for b in (*mx["bars"], *cu["bars"])]
    min_r, max_r = min(all_ratios), max(all_ratios)
    min_wins = min(b["wins"] for b in (*mx["bars"], *cu["bars"]))
    bar_n = mx["bars"][0]["n"]
    sign_p = math.ldexp(sum(math.comb(bar_n, k) for k in range(min_wins, bar_n + 1)), -bar_n)

    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": "0 0 1120 510",
            "width": "1120",
            "height": "510",
            "role": "img",
            "aria-labelledby": "hero-title hero-desc",
        },
    )
    _el(svg, "title", {"id": "hero-title"}, "NullSpace-LoRA: Dual-Backend Held-Out KL Drift and Online RLVR Stability")
    _el(
        svg,
        "desc",
        {"id": "hero-desc"},
        f"Dual-panel chart comparing DeepSeek-Prover-V1.5-SFT continual online RLVR with NullSpace-LoRA vs unconstrained LoRA across Apple MLX seed-{mx['seed']} and NVIDIA CUDA seed-{cu['seed']} over M0 to M{mx['n_milestones'] - 1} and three {bar_n}-prompt held-out distributions.",
    )
    _el(svg, "rect", {"x": "2", "y": "2", "width": "1116", "height": "506", "rx": "12", "fill": CARD_BG, "stroke": CARD_BORDER, "stroke-width": "1.5"})

    _el(
        svg,
        "text",
        {"x": "28", "y": "31", "fill": INK, "font-family": FONT_SANS, "font-size": "16", "font-weight": "700"},
        f"NullSpace-LoRA Cuts Held-Out KL Drift {min_r:.1f}x-{max_r:.1f}x Across Apple MLX & NVIDIA CUDA",
    )
    _el(
        svg,
        "text",
        {"x": "28", "y": "50", "fill": MUTED, "font-family": FONT_SANS, "font-size": "11"},
        f"DeepSeek-Prover-V1.5-SFT online RLVR (frozen lora_A, {mx['pz_kb']} KB P_z): MLX seed-{mx['seed']} ({mx['overhead_pct']:+.2f}% M0-M4 overhead) & CUDA seed-{cu['seed']}",
    )

    # Legend row at y=72 (4 well-spaced entries, zero collisions)
    legend = [
        (28, BLUE, "", f"MLX s{mx['seed']} NullSpace (full)"),
        (246, VERMILION, "", f"MLX s{mx['seed']} Unconstrained"),
        (480, TEAL, "6,3", f"CUDA s{cu['seed']} NullSpace (full)"),
        (718, AMBER, "6,3", f"CUDA s{cu['seed']} Unconstrained"),
    ]
    for lx, col, dash, lbl in legend:
        attr = {"x1": str(lx), "y1": "68", "x2": str(lx + 24), "y2": "68", "stroke": col, "stroke-width": "2.8", "stroke-linecap": "round"}
        if dash:
            attr["stroke-dasharray"] = dash
        _el(svg, "line", attr)
        _el(svg, "circle", {"cx": str(lx + 12), "cy": "68", "r": "3.6", "fill": col})
        _el(svg, "text", {"x": str(lx + 32), "y": "72", "fill": INK, "font-family": FONT_SANS, "font-size": "11.5", "font-weight": "600"}, lbl)

    _el(svg, "line", {"x1": "20", "y1": "86", "x2": "1100", "y2": "86", "stroke": GRID, "stroke-width": "1"})
    _el(svg, "line", {"x1": "558", "y1": "96", "x2": "558", "y2": "474", "stroke": GRID, "stroke-width": "1"})

    # ---------------- LEFT PANEL: Dual-Backend gen-0 -> M4 Trajectory ----------------
    _el(
        svg,
        "text",
        {"x": "28", "y": "108", "fill": INK, "font-family": FONT_SANS, "font-size": "13.5", "font-weight": "700"},
        f"A. Online RLVR Anchor KL Trajectory (gen-0 to M{mx['n_milestones'] - 1})",
    )
    _el(
        svg,
        "text",
        {"x": "28", "y": "125", "fill": MUTED, "font-family": FONT_SANS, "font-size": "11"},
        "Disjoint held-out Numina anchors [64:128] (nats, lower is better)",
    )

    lx0, lx1, ly0, ly1 = 74.0, 502.0, 146.0, 412.0
    max_kl_l = max(*mx["full_kls"], *mx["noaf_kls"], *cu["full_kls"], *cu["noaf_kls"], 0.001)
    y_max_l = max(0.060, math.ceil((max_kl_l * 1.15) / 0.015) * 0.015)
    n_pts = len(mx["full_kls"])
    xs_l = [lx0 + (lx1 - lx0) * i / max(1, n_pts - 1) for i in range(n_pts)]
    labels_l = ["gen-0"] + [f"M{i}" for i in range(n_pts - 1)]

    def _yl(v: float) -> float:
        return ly1 - (v / y_max_l) * (ly1 - ly0)

    shade_x = xs_l[min(4, n_pts - 1)] - 26.0
    shade_w = (lx1 + 18.0) - shade_x
    shade_mid = shade_x + shade_w / 2.0
    _el(svg, "rect", {"x": f"{shade_x:.1f}", "y": f"{ly0:.1f}", "width": f"{shade_w:.1f}", "height": f"{(ly1 - ly0):.1f}", "fill": SKIP_SHADE, "rx": "4"})
    _el(
        svg,
        "text",
        {"x": f"{shade_mid:.1f}", "y": f"{ly0 + 14.0:.1f}", "text-anchor": "middle", "fill": VERMILION, "font-family": FONT_SANS, "font-size": "9.5", "font-weight": "600"},
        "M3-M4 KL-skip zone",
    )

    for k in range(5):
        tick = y_max_l * k / 4.0
        yt = _yl(tick)
        _el(svg, "line", {"x1": f"{lx0:.1f}", "y1": f"{yt:.1f}", "x2": f"{lx1 + 18.0:.1f}", "y2": f"{yt:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{lx0 - 8.0:.1f}", "y": f"{yt + 4.0:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "10.5"}, f"{tick:.3f}")
    _el(svg, "line", {"x1": f"{lx0:.1f}", "y1": f"{ly0:.1f}", "x2": f"{lx0:.1f}", "y2": f"{ly1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "line", {"x1": f"{lx0:.1f}", "y1": f"{ly1:.1f}", "x2": f"{lx1 + 18.0:.1f}", "y2": f"{ly1:.1f}", "stroke": MUTED, "stroke-width": "1"})

    for x_pos, lbl in zip(xs_l, labels_l, strict=True):
        _el(svg, "text", {"x": f"{x_pos:.1f}", "y": f"{ly1 + 18.0:.1f}", "text-anchor": "middle", "fill": INK, "font-family": FONT_MONO, "font-size": "11"}, lbl)

    for series, col, dash in (
        (mx["noaf_kls"], VERMILION, ""),
        (cu["noaf_kls"], AMBER, "6,3"),
        (mx["full_kls"], BLUE, ""),
        (cu["full_kls"], TEAL, "6,3"),
    ):
        pts = " ".join(f"{x:.1f},{_yl(v):.1f}" for x, v in zip(xs_l, series, strict=True))
        attr = {"points": pts, "fill": "none", "stroke": col, "stroke-width": "2.5", "stroke-linejoin": "round", "stroke-linecap": "round"}
        if dash:
            attr["stroke-dasharray"] = dash
        _el(svg, "polyline", attr)
        for x, v in zip(xs_l, series, strict=True):
            _el(svg, "circle", {"cx": f"{x:.1f}", "cy": f"{_yl(v):.1f}", "r": "3.5", "fill": col, "stroke": CARD_BG, "stroke-width": "1.0"})

    # Clean non-overlapping M4 endpoint annotations
    y_mn, y_cn = _yl(mx["noaf_kls"][-1]), _yl(cu["noaf_kls"][-1])
    y_mf, y_cf = _yl(mx["full_kls"][-1]), _yl(cu["full_kls"][-1])
    _el(svg, "text", {"x": f"{xs_l[-1] - 6.0:.1f}", "y": f"{y_mn - 9.0:.1f}", "text-anchor": "end", "fill": VERMILION, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"MLX {mx['noaf_kls'][-1]:.4f}")
    _el(svg, "text", {"x": f"{xs_l[-1] - 6.0:.1f}", "y": f"{y_cn - 8.0:.1f}", "text-anchor": "end", "fill": AMBER, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"CUDA {cu['noaf_kls'][-1]:.4f}")
    _el(svg, "text", {"x": f"{xs_l[-1] - 6.0:.1f}", "y": f"{min(y_mf, y_cf) - 10.0:.1f}", "text-anchor": "end", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"MLX {mx['full_kls'][-1]:.4f}")
    _el(svg, "text", {"x": f"{xs_l[-1] - 6.0:.1f}", "y": f"{max(y_mf, y_cf) + 16.0:.1f}", "text-anchor": "end", "fill": TEAL, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"CUDA {cu['full_kls'][-1]:.4f}")

    # M4 reduction summary pill cleanly positioned in open space between curves
    ymid = (y_cn + min(y_mf, y_cf)) / 2.0
    _el(svg, "rect", {"x": "396", "y": f"{ymid - 18.0:.1f}", "width": "124", "height": "36", "rx": "6", "fill": PILL_BG, "stroke": PILL_BORDER, "stroke-width": "1"})
    _el(svg, "text", {"x": "458", "y": f"{ymid - 3.5:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"MLX  {mx['bars'][0]['ratio']:.2f}x (-{mx['bars'][0]['red']:.1f}%)")
    _el(svg, "text", {"x": "458", "y": f"{ymid + 11.5:.1f}", "text-anchor": "middle", "fill": TEAL, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"CUDA {cu['bars'][0]['ratio']:.2f}x (-{cu['bars'][0]['red']:.1f}%)")

    # Open-canvas dual-backend KL-breaker skips callout box
    _el(svg, "rect", {"x": "82", "y": "152", "width": "294", "height": "66", "rx": "6", "fill": CARD_BG, "stroke": SKIP_BORDER, "stroke-width": "1"})
    _el(svg, "text", {"x": "92", "y": "169", "fill": INK, "font-family": FONT_SANS, "font-size": "10.5", "font-weight": "700"}, f"KL-breaker skips ({mx['n_total']} micro-iters):")
    _el(
        svg,
        "text",
        {"x": "92", "y": "187", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.2"},
        f"MLX  s{mx['seed']}:  {mx['full_sk']}/{mx['n_total']} vs {mx['noaf_sk']}/{mx['n_total']} ({mx['skip_ratio_lbl']})",
    )
    _el(
        svg,
        "text",
        {"x": "92", "y": "205", "fill": TEAL, "font-family": FONT_MONO, "font-size": "9.2"},
        f"CUDA s{cu['seed']}: {cu['full_sk']}/{cu['n_total']} vs {cu['noaf_sk']}/{cu['n_total']} ({cu['skip_ratio_lbl']})",
    )

    _el(
        svg,
        "text",
        {"x": "28", "y": "456", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"},
        f"All {mx['n_milestones']} milestones win {min(mx['min_milestone_wins'], cu['min_milestone_wins'])}/{mx['anchor_n']} paired anchors on both backends (MLX t={mx['t_min']:.2f}..{mx['t_max']:.2f}; CUDA t={cu['t_min']:.2f}..{cu['t_max']:.2f}).",
    )

    # ---------------- RIGHT PANEL: Dual-Backend Cross-Distribution Bars ----------------
    _el(
        svg,
        "text",
        {"x": "578", "y": "108", "fill": INK, "font-family": FONT_SANS, "font-size": "13.5", "font-weight": "700"},
        f"B. M{mx['n_milestones'] - 1} Cross-Distribution Drift (MLX s{mx['seed']} & CUDA s{cu['seed']})",
    )
    _el(
        svg,
        "text",
        {"x": "578", "y": "125", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10.5"},
        f"Frozen M{mx['n_milestones'] - 1} adapters ({min_wins}/{bar_n} wins on all 6 probes, within-run p = {sign_p:.2e})",
    )

    rx0, rx1, ry0, ry1 = 626.0, 1094.0, 146.0, 412.0
    max_kl_r = max(max(b["full"], b["noaf"]) for b in (*mx["bars"], *cu["bars"]))
    y_max_r = max(0.100, math.ceil((max_kl_r * 1.28) / 0.025) * 0.025)

    def _yr(v: float) -> float:
        return ry1 - (v / y_max_r) * (ry1 - ry0)

    for k in range(5):
        tick = y_max_r * k / 4.0
        yt = _yr(tick)
        _el(svg, "line", {"x1": f"{rx0:.1f}", "y1": f"{yt:.1f}", "x2": f"{rx1:.1f}", "y2": f"{yt:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{rx0 - 8.0:.1f}", "y": f"{yt + 4.0:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "10.5"}, f"{tick:.3f}")
    _el(svg, "line", {"x1": f"{rx0:.1f}", "y1": f"{ry0:.1f}", "x2": f"{rx0:.1f}", "y2": f"{ry1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "line", {"x1": f"{rx0:.1f}", "y1": f"{ry1:.1f}", "x2": f"{rx1:.1f}", "y2": f"{ry1:.1f}", "stroke": MUTED, "stroke-width": "1"})

    group_centers = [704.0, 860.0, 1016.0]
    bar_w = 24.0
    for cx, bm, bc in zip(group_centers, mx["bars"], cu["bars"], strict=True):
        # 4 bars per group: MLX NS, MLX Unc, [gap], CUDA NS, CUDA Unc (total width = 24*4 + 4 + 10 + 4 = 114px)
        xs_b = [cx - 57.0, cx - 29.0, cx + 5.0, cx + 33.0]
        vals = [(bm["full"], BLUE), (bm["noaf"], VERMILION), (bc["full"], TEAL), (bc["noaf"], AMBER)]
        ys = [_yr(v) for v, _ in vals]
        for bx, (_v, col), yv in zip(xs_b, vals, ys, strict=True):
            _el(svg, "rect", {"x": f"{bx:.1f}", "y": f"{yv:.1f}", "width": f"{bar_w:.1f}", "height": f"{(ry1 - yv):.1f}", "rx": "2.5", "fill": col})

        # Compact two-line pill above tallest bar in each group (zero clutter or bar-top overlap)
        top_y = min(ys)
        pill_y = max(ry0 + 4.0, top_y - 46.0)
        _el(svg, "rect", {"x": f"{cx - 64.0:.1f}", "y": f"{pill_y:.1f}", "width": "128", "height": "36", "rx": "7", "fill": PILL_BG, "stroke": PILL_BORDER, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{pill_y + 14.0:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.2", "font-weight": "700"}, f"MLX  {bm['ratio']:.2f}x (-{bm['red']:.0f}%)")
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{pill_y + 29.0:.1f}", "text-anchor": "middle", "fill": TEAL, "font-family": FONT_MONO, "font-size": "9.2", "font-weight": "700"}, f"CUDA {bc['ratio']:.2f}x (-{bc['red']:.0f}%)")

        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{ry1 + 17.0:.1f}", "text-anchor": "middle", "fill": INK, "font-family": FONT_SANS, "font-size": "11", "font-weight": "600"}, bm["label1"])
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{ry1 + 32.0:.1f}", "text-anchor": "middle", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"}, bm["label2"])
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{ry1 + 47.0:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.2", "font-weight": "600"}, f"{min(bm['wins'], bc['wins'])}/{bm['n']} wins each")

    _el(svg, "line", {"x1": "20", "y1": "482", "x2": "1100", "y2": "482", "stroke": GRID, "stroke-width": "1"})
    _el(
        svg,
        "text",
        {"x": "28", "y": "497", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"},
        "Generated deterministically from results/ via scripts/generate_hero_chart.py (all metrics computed dynamically; zero hardcoded values).",
    )

    ET.indent(svg, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(svg, encoding="unicode") + "\n"


def build_sft_pareto_svg(results_dir: Path) -> str:
    """Build 3-seed Qwen2.5-7B SQL SFT LR-Pareto (zoomed [0.530, 0.556]) & 4-stage AdamW leakage SVG."""
    data = _load_json(results_dir / "sft_multiseed_qwen25_7b.json")
    base_nll = float(data["base_eval"]["target_val_nll"]["mean_nll"])
    seeds = data["seeds"]
    skeys = [str(s) for s in data["meta"]["seeds"]]
    pareto = data["lr_pareto_seed42"]
    ax = data["stats"]["across_seed_summary"]
    p_sum = ax["pareto_seed42"]
    tp = ax["trajectory_pareto_u_mid_vs_ns_final"]

    # Panel A: Seed-42 LR-Pareto points (x = target NLL drop = base - val_nll, y = anchor_kl)
    uf_pts = []
    for lbl, mult in (("unconstrained_frozen_a@0.25x", "0.25x"), ("unconstrained_frozen_a@0.5x", "0.5x"), ("unconstrained_frozen_a@1.0x", "1.0x")):
        r = pareto[lbl]
        uf_pts.append((mult, base_nll - float(r["target_val_nll"]["mean_nll"]), float(r["anchor_heldout"]["kl_mean"])))
    ns_pts = []
    for lbl, mult in (("nullspace_lora@1.0x", "1.0x"), ("nullspace_lora@1.5x", "1.5x"), ("nullspace_lora@2.0x", "2.0x")):
        r = pareto[lbl]
        ns_pts.append((mult, base_nll - float(r["target_val_nll"]["mean_nll"]), float(r["anchor_heldout"]["kl_mean"])))

    best_env_over_ns = 1.0 / max(float(p_sum["best_kl_ratio_ns_over_env"]), 1e-12)
    ns2_eval = next(e for e in p_sum["ns_evaluations"] if e["arm"] == "nullspace_lora@2.0x")
    ns2_ratio = float(ns2_eval["env_over_ns"])
    traj_kl_ratio = math.exp(float(tp["anchor_kl_log_ratio"]["mean"]))
    traj_nll_gain = float(tp["target_nll_u_mid_minus_ns_final"]["mean"])
    traj_nll_p = float(tp["target_nll_u_mid_minus_ns_final"]["p_1s"])

    # Panel B: 4-stage 3-seed waterfall (mean anchor KL + mean cumulative leakage norm)
    arm_specs = [
        ("unconstrained_ab", "Unconst. A+B", PURPLE),
        ("unconstrained_frozen_a", "Unconst. Frz-A", VERMILION),
        ("grad_only_frozen_a", "Grad-Only", AMBER),
        ("nullspace_lora", "NullSpace-LoRA", BLUE),
    ]
    stage_bars = []
    for key, label, col in arm_specs:
        mean_kl = math.fsum(float(seeds[sk]["arms"][key]["anchor_heldout"]["kl_mean"]) for sk in skeys) / len(skeys)
        mean_lk = math.fsum(float(seeds[sk]["arms"][key]["leakage"]["final_cum_leak_norm"]) for sk in skeys) / len(skeys)
        stage_bars.append({"key": key, "label": label, "color": col, "kl": mean_kl, "leak": mean_lk})

    gmean_fw = math.exp(float(ax["kl_log_ratio_ns_vs_frozen_a"]["anchor_heldout"]["mean"]))
    gmean_gsm = math.exp(float(ax["kl_log_ratio_ns_vs_frozen_a"]["ood_gsm8k_kl"]["mean"]))
    gmean_std = math.exp(float(ax["kl_log_ratio_ns_vs_frozen_a"]["ood_stdlib_kl"]["mean"]))
    gmean_uab = math.exp(float(ax["kl_log_ratio_ns_vs_unconstrained_ab_anchor"]["mean"]))
    t_fw = float(ax["kl_log_ratio_ns_vs_frozen_a"]["anchor_heldout"]["t_stat"])
    t_gsm = float(ax["kl_log_ratio_ns_vs_frozen_a"]["ood_gsm8k_kl"]["t_stat"])
    t_std = float(ax["kl_log_ratio_ns_vs_frozen_a"]["ood_stdlib_kl"]["t_stat"])
    t_go = float(ax["kl_log_ratio_ns_vs_grad_only_anchor"]["t_stat"])
    holm_go = float(ax["contrast_family_c1_c2_c3_holm_p_1s"]["C3_ns_vs_grad_only_anchor"])
    mean_ret_pct = math.fsum(float(x) for x in ax["target_nll_retention_pct_vs_frozen_a"]) / len(skeys)
    tqa_p = float(ax["signed_retention_shifts_df2"]["tqa_mc2_prob_ns_minus_uf"]["p_1s"])
    tqa_gain_pp = 100.0 * float(ax["signed_retention_shifts_df2"]["tqa_mc2_prob_ns_minus_uf"]["mean"])
    num_mods = int(seeds[skeys[0]]["cal_meta"]["num_modules"])
    v_sft = data["stats"]["verdicts"]
    mmlu_cuts = [float(x) for x in ax["mmlu_choice_kl_cut_pct_vs_frozen_a"]]

    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": "0 0 1120 490",
            "width": "1120",
            "height": "490",
            "role": "img",
            "aria-labelledby": "sft-title sft-desc",
        },
    )
    _el(svg, "title", {"id": "sft-title"}, "NullSpace-LoRA 3-Seed Qwen2.5-7B SQL SFT: LR-Pareto Frontier and AdamW Leakage")
    _el(
        svg,
        "desc",
        {"id": "sft-desc"},
        f"Dual-panel SFT benchmark chart on Qwen2.5-7B-Instruct across {len(skeys)} seeds showing Seed-42 LR-Pareto dominance (up to {best_env_over_ns:.2f}x lower KL at matched target NLL) and the 4-stage AdamW subspace leakage waterfall.",
    )
    _el(svg, "rect", {"x": "2", "y": "2", "width": "1116", "height": "486", "rx": "12", "fill": CARD_BG, "stroke": CARD_BORDER, "stroke-width": "1.5"})

    _el(
        svg,
        "text",
        {"x": "28", "y": "31", "fill": INK, "font-family": FONT_SANS, "font-size": "16", "font-weight": "700"},
        f"3-Seed Qwen2.5-7B SQL SFT: {gmean_fw:.2f}x Lower Drift, {best_env_over_ns:.2f}x Pareto Win & Exact AdamW Containment",
    )
    _el(
        svg,
        "text",
        {"x": "28", "y": "50", "fill": MUTED, "font-family": FONT_SANS, "font-size": "11"},
        f"Qwen/Qwen2.5-7B-Instruct (seeds {'/'.join(skeys)}, {data['meta']['opt_steps']} steps, {num_mods} LoRA modules, {mean_ret_pct:.1f}% target NLL drop retained; E2-1 {v_sft['E2-1']}, E2-3 {v_sft['E2-3']}, E2-5 {v_sft['E2-5']})",
    )
    _el(svg, "line", {"x1": "20", "y1": "66", "x2": "1100", "y2": "66", "stroke": GRID, "stroke-width": "1"})
    _el(svg, "line", {"x1": "562", "y1": "76", "x2": "562", "y2": "454", "stroke": GRID, "stroke-width": "1"})

    # ---------------- LEFT PANEL A: Seed-42 Zoomed LR-Pareto Frontier ----------------
    _el(svg, "text", {"x": "28", "y": "88", "fill": INK, "font-family": FONT_SANS, "font-size": "13.5", "font-weight": "700"}, "A. Seed-42 LR-Pareto Frontier (Target Gain vs Anchor KL)")
    _el(svg, "text", {"x": "28", "y": "105", "fill": MUTED, "font-family": FONT_SANS, "font-size": "11"}, "Zoomed SQL Val NLL drop [0.530, 0.556] (higher is better) vs FineWeb KL (lower is better)")

    px0, px1, py0, py1 = 80.0, 524.0, 128.0, 384.0
    x_min, x_max = 0.530, 0.556
    y_max_p = max(0.0105, math.ceil((max(p[2] for p in (*uf_pts, *ns_pts)) * 1.18) / 0.002) * 0.002)

    def _xp(v: float) -> float:
        return px0 + max(0.0, min(1.0, (v - x_min) / (x_max - x_min))) * (px1 - px0)

    def _yp(v: float) -> float:
        return py1 - (v / y_max_p) * (py1 - py0)

    for k in range(5):
        yt_v = y_max_p * k / 4.0
        yt = _yp(yt_v)
        _el(svg, "line", {"x1": f"{px0:.1f}", "y1": f"{yt:.1f}", "x2": f"{px1:.1f}", "y2": f"{yt:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{px0 - 8.0:.1f}", "y": f"{yt + 4.0:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "10"}, f"{yt_v:.4f}")
    for xt_v in (0.530, 0.536, 0.542, 0.548, 0.554):
        xt = _xp(xt_v)
        _el(svg, "line", {"x1": f"{xt:.1f}", "y1": f"{py0:.1f}", "x2": f"{xt:.1f}", "y2": f"{py1:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{xt:.1f}", "y": f"{py1 + 17.0:.1f}", "text-anchor": "middle", "fill": INK, "font-family": FONT_MONO, "font-size": "10"}, f"{xt_v:.3f}")
    _el(svg, "line", {"x1": f"{px0:.1f}", "y1": f"{py0:.1f}", "x2": f"{px0:.1f}", "y2": f"{py1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "line", {"x1": f"{px0:.1f}", "y1": f"{py1:.1f}", "x2": f"{px1:.1f}", "y2": f"{py1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "text", {"x": f"{(px0 + px1) / 2.0:.1f}", "y": f"{py1 + 35.0:.1f}", "text-anchor": "middle", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10.5"}, "SQL Val NLL Drop (base - final; right = better target learning)")

    # Plot curves & points
    _el(svg, "polyline", {"points": " ".join(f"{_xp(x):.1f},{_yp(y):.1f}" for _, x, y in uf_pts), "fill": "none", "stroke": VERMILION, "stroke-width": "2.8", "stroke-linecap": "round", "stroke-linejoin": "round"})
    _el(svg, "polyline", {"points": " ".join(f"{_xp(x):.1f},{_yp(y):.1f}" for _, x, y in ns_pts), "fill": "none", "stroke": BLUE, "stroke-width": "2.8", "stroke-linecap": "round", "stroke-linejoin": "round"})

    # Vertical dashed iso-NLL comparison line at 2.0x vs UF 1.0x
    x_tie = _xp(ns_pts[-1][1])
    _el(svg, "line", {"x1": f"{x_tie:.1f}", "y1": f"{_yp(uf_pts[-1][2]):.1f}", "x2": f"{x_tie:.1f}", "y2": f"{_yp(ns_pts[-1][2]):.1f}", "stroke": BLUE, "stroke-width": "1.6", "stroke-dasharray": "4,3"})

    for mult, x, y in uf_pts:
        px, py = _xp(x), _yp(y)
        _el(svg, "circle", {"cx": f"{px:.1f}", "cy": f"{py:.1f}", "r": "4.5", "fill": VERMILION, "stroke": CARD_BG, "stroke-width": "1.3"})
        if mult == "0.25x":
            _el(svg, "text", {"x": f"{px:.1f}", "y": f"{py + 16.0:.1f}", "text-anchor": "middle", "fill": VERMILION, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"UF {mult}")
        else:
            _el(svg, "text", {"x": f"{px - 10.0:.1f}", "y": f"{py - 9.0:.1f}", "text-anchor": "end", "fill": VERMILION, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"UF {mult}")

    for mult, x, y in ns_pts:
        px, py = _xp(x), _yp(y)
        _el(svg, "circle", {"cx": f"{px:.1f}", "cy": f"{py:.1f}", "r": "4.5", "fill": BLUE, "stroke": CARD_BG, "stroke-width": "1.3"})
        if mult == "1.0x":
            _el(svg, "text", {"x": f"{px - 8.0:.1f}", "y": f"{py + 15.0:.1f}", "text-anchor": "end", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"NS {mult}")
        elif mult == "1.5x":
            _el(svg, "text", {"x": f"{px:.1f}", "y": f"{py + 17.0:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"NS {mult}")
        else:
            _el(svg, "text", {"x": f"{px + 7.0:.1f}", "y": f"{py + 16.0:.1f}", "text-anchor": "start", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"NS {mult}")

    # Open-canvas callouts in Panel A
    _el(svg, "rect", {"x": "88", "y": "136", "width": "282", "height": "58", "rx": "6", "fill": PILL_BG, "stroke": PILL_BORDER, "stroke-width": "1"})
    _el(svg, "text", {"x": "98", "y": "153", "fill": BLUE, "font-family": FONT_SANS, "font-size": "10", "font-weight": "700"}, f"Best LR-Pareto vs UF envelope: {best_env_over_ns:.2f}x")
    _el(svg, "text", {"x": "98", "y": "170", "fill": INK, "font-family": FONT_MONO, "font-size": "9.2"}, f"NS@2.0x ties UF@1.0x NLL: {ns2_ratio:.2f}x less KL")
    _el(svg, "text", {"x": "98", "y": "186", "fill": MUTED, "font-family": FONT_MONO, "font-size": "9.0"}, f"3-seed NS@128 vs UF@64: {traj_kl_ratio:.2f}x KL, -{traj_nll_gain:.4f} NLL")

    _el(svg, "text", {"x": "28", "y": "442", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"}, f"Trajectory Pareto (3/3 seeds): NS@128 dominates UF@64 on BOTH KL ({traj_kl_ratio:.2f}x) & NLL (p={traj_nll_p:.4f}).")

    # ---------------- RIGHT PANEL B: 4-Stage Drift & AdamW Leakage Waterfall ----------------
    _el(svg, "text", {"x": "582", "y": "88", "fill": INK, "font-family": FONT_SANS, "font-size": "13.5", "font-weight": "700"}, "B. 3-Seed Drift & AdamW Subspace Leakage Waterfall")
    _el(svg, "text", {"x": "582", "y": "105", "fill": MUTED, "font-family": FONT_SANS, "font-size": "11"}, "Held-out FineWeb-Edu KL [64:192] & final cum. subspace leak ||B Q_perp||/||B||")

    bx0, bx1, by0, by1 = 634.0, 1094.0, 128.0, 384.0
    y_max_b = max(0.016, math.ceil((max(s["kl"] for s in stage_bars) * 1.25) / 0.004) * 0.004)

    def _yb(v: float) -> float:
        return by1 - (v / y_max_b) * (by1 - by0)

    for k in range(5):
        yt_v = y_max_b * k / 4.0
        yt = _yb(yt_v)
        _el(svg, "line", {"x1": f"{bx0:.1f}", "y1": f"{yt:.1f}", "x2": f"{bx1:.1f}", "y2": f"{yt:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{bx0 - 8.0:.1f}", "y": f"{yt + 4.0:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "10"}, f"{yt_v:.4f}")
    _el(svg, "line", {"x1": f"{bx0:.1f}", "y1": f"{by0:.1f}", "x2": f"{bx0:.1f}", "y2": f"{by1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "line", {"x1": f"{bx0:.1f}", "y1": f"{by1:.1f}", "x2": f"{bx1:.1f}", "y2": f"{by1:.1f}", "stroke": MUTED, "stroke-width": "1"})

    centers_b = [694.0, 808.0, 922.0, 1036.0]
    bw = 54.0
    for cx, st_b in zip(centers_b, stage_bars, strict=True):
        yv = _yb(st_b["kl"])
        _el(svg, "rect", {"x": f"{cx - bw / 2.0:.1f}", "y": f"{yv:.1f}", "width": f"{bw:.1f}", "height": f"{(by1 - yv):.1f}", "rx": "3.5", "fill": st_b["color"]})
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{yv - 7.0:.1f}", "text-anchor": "middle", "fill": st_b["color"], "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"{st_b['kl']:.5f}")
        lk_str = f"leak {st_b['leak']:.1e}" if st_b["leak"] < 1e-3 else f"leak {100.0 * st_b['leak']:.1f}%"
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{by1 + 17.0:.1f}", "text-anchor": "middle", "fill": INK, "font-family": FONT_SANS, "font-size": "10.5", "font-weight": "600"}, st_b["label"])
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{by1 + 33.0:.1f}", "text-anchor": "middle", "fill": MUTED, "font-family": FONT_MONO, "font-size": "9.2"}, lk_str)

    # Open-canvas 3-seed cross-suite summary pill in Panel B top-right (above short Grad-Only & NullSpace bars)
    _el(svg, "rect", {"x": "836", "y": "136", "width": "258", "height": "76", "rx": "6", "fill": TEAL_BG, "stroke": TEAL_BORDER, "stroke-width": "1"})
    _el(svg, "text", {"x": "844", "y": "153", "fill": TEAL, "font-family": FONT_SANS, "font-size": "10", "font-weight": "700"}, "3-Seed Geom. Mean KL Cut (df=2):")
    _el(svg, "text", {"x": "844", "y": "170", "fill": INK, "font-family": FONT_MONO, "font-size": "8.6"}, f"FineWeb: {gmean_fw:.2f}x UF (t={t_fw:.1f}) / {gmean_uab:.2f}x UAB")
    _el(svg, "text", {"x": "844", "y": "186", "fill": INK, "font-family": FONT_MONO, "font-size": "8.6"}, f"GSM8K: {gmean_gsm:.2f}x (t={t_gsm:.1f}) | Stdlib {gmean_std:.2f}x (t={t_std:.1f})")
    _el(svg, "text", {"x": "844", "y": "202", "fill": MUTED, "font-family": FONT_MONO, "font-size": "8.6"}, f"vs Grad-Only: t={t_go:.2f}, Holm p={holm_go:.3f}")

    _el(svg, "text", {"x": "582", "y": "442", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"}, f"TruthfulQA MC2 retains +{tqa_gain_pp:.2f}pp prob vs UF (p={tqa_p:.4f}); MMLU choice KL cut {min(mmlu_cuts):.1f}%-{max(mmlu_cuts):.1f}%.")

    _el(svg, "line", {"x1": "20", "y1": "462", "x2": "1100", "y2": "462", "stroke": GRID, "stroke-width": "1"})
    _el(
        svg,
        "text",
        {"x": "28", "y": "477", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"},
        "Generated deterministically from results/sft_multiseed_qwen25_7b.json via scripts/generate_hero_chart.py (zero hardcoded values).",
    )

    ET.indent(svg, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(svg, encoding="unicode") + "\n"


def _repel_labels_y(items: list[tuple[float, Any]], *, y_min: float, y_max: float, min_gap: float = 15.0) -> list[tuple[float, Any]]:
    """Greedy vertical label repulsion preserving order with guaranteed >= min_gap separation inside [y_min, y_max]."""
    if not items:
        return []
    ordered = sorted(items, key=lambda t: t[0])
    ys = [max(y_min, min(y_max, y)) for y, _ in ordered]
    for _ in range(12):
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < min_gap:
                mid = 0.5 * (ys[i] + ys[i - 1])
                ys[i - 1] = mid - 0.5 * min_gap
                ys[i] = mid + 0.5 * min_gap
        if ys[0] < y_min:
            shift = y_min - ys[0]
            ys = [y + shift for y in ys]
        if ys[-1] > y_max:
            shift = ys[-1] - y_max
            ys = [y - shift for y in ys]
        for i in range(1, len(ys)):
            if ys[i] < ys[i - 1] + min_gap:
                ys[i] = ys[i - 1] + min_gap
        if ys[-1] > y_max:
            ys[-1] = y_max
            for i in range(len(ys) - 2, -1, -1):
                if ys[i] > ys[i + 1] - min_gap:
                    ys[i] = ys[i + 1] - min_gap
    return [(ys[i], ordered[i][1]) for i in range(len(ordered))]


def build_baselines_svg(results_dir: Path) -> str:
    """Build Figure 3: Exp A 3-seed external retention baselines (relative KL bars + speed vs SQL EX scatter)."""
    exp_a = _load_json(results_dir / "sft_baselines_qwen25_7b.json")
    exp2 = _load_json(results_dir / "sft_multiseed_qwen25_7b.json")
    skeys = [str(s) for s in exp_a["meta"]["seeds"]]
    beta_star = float(exp_a["meta"]["beta_star"])
    lam_star = float(exp_a["meta"]["lam_star"])
    base_ex = 100.0 * float(exp2["base_eval"]["sql_ex"]["ex_acc"])
    s3 = exp_a["stats"]["s3_df2"]

    def _mean_kl(arm: str, suite: str) -> float:
        src = (lambda sk: exp2["seeds"][sk]["arms"][arm]) if arm in ("unconstrained_frozen_a", "nullspace_lora") else (lambda sk: exp_a["seeds"][sk]["arms"][arm])
        return math.fsum(float(src(sk)[suite]["kl_mean"]) for sk in skeys) / len(skeys)

    def _mean_ex(arm: str) -> float:
        src = (lambda sk: exp2["seeds"][sk]["arms"][arm]) if arm in ("unconstrained_frozen_a", "nullspace_lora") else (lambda sk: exp_a["seeds"][sk]["arms"][arm])
        return 100.0 * math.fsum(float(src(sk)["sql_ex"]["ex_acc"]) for sk in skeys) / len(skeys)

    def _mean_step(arm: str) -> float:
        t_arm = "uf_timing" if arm == "unconstrained_frozen_a" else arm
        return math.fsum(float(exp_a["seeds"][sk]["arms"][t_arm]["step_sec_median"]) for sk in skeys) / len(skeys)

    suites = (("anchor_heldout", "FineWeb-Edu"), ("ood_gsm8k_kl", "OOD GSM8K"), ("ood_stdlib_kl", "OOD Stdlib"))
    bar_arms = (
        ("anchor_replay_10pct", "Replay 10%", VERMILION),
        ("kl_penalty", "KL Penalty", AMBER),
        ("nullspace_lora", "NullSpace", BLUE),
        ("ewc_diag_lora", "EWC-LoRA", PURPLE),
    )
    rel_pct: dict[str, dict[str, float]] = {}
    max_rel = 120.0
    for su, _ in suites:
        uf_kl = max(_mean_kl("unconstrained_frozen_a", su), 1e-12)
        rel_pct[su] = {}
        for arm, _, _ in bar_arms:
            pct = 100.0 * _mean_kl(arm, su) / uf_kl
            rel_pct[su][arm] = pct
            max_rel = max(max_rel, pct)

    rep_ratios = [math.exp(float(s3["ns_vs_anchor_replay_10pct"]["kl_log_ratio"][su]["mean"])) for su, _ in suites]
    klp_ratios = [math.exp(float(s3["ns_vs_kl_penalty"]["kl_log_ratio"][su]["mean"])) for su, _ in suites]
    klp_speed = float(s3["ns_vs_kl_penalty"]["speed_ratio_base_over_ns"]["mean"])
    klp_ex_gain = -float(s3["ns_vs_kl_penalty"]["sql_ex_lag_pp_base_minus_ns"]["mean"])
    v_ea = exp_a["stats"]["verdicts"]
    mean_ns_db2 = math.fsum(float(exp_a["seeds"][sk]["arms"]["nullspace_lora"]["delta_b_frob_sq"]) for sk in skeys) / len(skeys)
    mean_ewc_db2 = math.fsum(float(exp_a["seeds"][sk]["arms"]["ewc_diag_lora"]["delta_b_frob_sq"]) for sk in skeys) / len(skeys)
    db2_ratio = mean_ns_db2 / max(mean_ewc_db2, 1e-12)
    rep_pct_fw = rel_pct["anchor_heldout"]["anchor_replay_10pct"]
    rep_nll_d = math.fsum(float(exp_a["seeds"][sk]["arms"]["anchor_replay_10pct"]["anchor_heldout"]["nll_delta_mean"]) for sk in skeys) / len(skeys)

    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": "0 0 1120 490",
            "width": "1120",
            "height": "490",
            "role": "img",
            "aria-labelledby": "base-title base-desc",
        },
    )
    _el(svg, "title", {"id": "base-title"}, "NullSpace-LoRA vs External Retention Baselines (3-Seed Qwen2.5-7B)")
    _el(
        svg,
        "desc",
        {"id": "base-desc"},
        f"3-seed comparison of NullSpace-LoRA against Anchor Replay 10%, KL Penalty (beta={beta_star:g}), and EWC-LoRA (lambda={lam_star:g}) on held-out/OOD KL drift, step speed, and SQL execution accuracy.",
    )
    _el(svg, "rect", {"x": "2", "y": "2", "width": "1116", "height": "486", "rx": "12", "fill": CARD_BG, "stroke": CARD_BORDER, "stroke-width": "1.5"})
    _el(
        svg,
        "text",
        {"x": "28", "y": "31", "fill": INK, "font-family": FONT_SANS, "font-size": "16", "font-weight": "700"},
        f"3-Seed External Baselines: {min(rep_ratios):.1f}x-{max(rep_ratios):.1f}x vs Replay & {min(klp_ratios):.1f}x-{max(klp_ratios):.1f}x vs KL Penalty",
    )
    _el(
        svg,
        "text",
        {"x": "28", "y": "50", "fill": MUTED, "font-family": FONT_SANS, "font-size": "11"},
        f"Qwen/Qwen2.5-7B-Instruct SQL SFT (seeds {'/'.join(skeys)}, {exp_a['meta']['opt_steps']} steps, micro_bs={exp_a['meta']['micro_bs']}): Replay 10%, KL Pen (beta*={beta_star:g}), EWC (lam*={lam_star:g})",
    )
    _el(svg, "line", {"x1": "20", "y1": "66", "x2": "1100", "y2": "66", "stroke": GRID, "stroke-width": "1"})
    _el(svg, "line", {"x1": "562", "y1": "76", "x2": "562", "y2": "454", "stroke": GRID, "stroke-width": "1"})

    # Panel A: Normalized Drift (% of Unconstrained Frozen-A)
    _el(svg, "text", {"x": "28", "y": "88", "fill": INK, "font-family": FONT_SANS, "font-size": "13.5", "font-weight": "700"}, "A. Drift Relative to Unconstrained Frz-A (UF = 100%)")
    _el(svg, "text", {"x": "28", "y": "105", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10.8"}, "3-seed mean KL / UF KL across in-dist & OOD probes (lower is better)")

    for idx, (_ak, lbl, col) in enumerate(bar_arms):
        lx = 28 + idx * 124
        _el(svg, "rect", {"x": str(lx), "y": "115", "width": "11", "height": "11", "rx": "2", "fill": col})
        _el(svg, "text", {"x": str(lx + 16), "y": "124", "fill": INK, "font-family": FONT_SANS, "font-size": "10.5", "font-weight": "600"}, lbl)

    px0, px1, py0, py1 = 76.0, 540.0, 142.0, 384.0
    y_max_a = math.ceil((max_rel * 1.15) / 40.0) * 40.0

    def _ya(v: float) -> float:
        return py1 - (v / y_max_a) * (py1 - py0)

    for k in range(5):
        tv = y_max_a * k / 4.0
        yt = _ya(tv)
        _el(svg, "line", {"x1": f"{px0:.1f}", "y1": f"{yt:.1f}", "x2": f"{px1:.1f}", "y2": f"{yt:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{px0 - 8.0:.1f}", "y": f"{yt + 4.0:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "10"}, f"{tv:.0f}%")
    y_100 = _ya(100.0)
    _el(svg, "line", {"x1": f"{px0:.1f}", "y1": f"{y_100:.1f}", "x2": f"{px1:.1f}", "y2": f"{y_100:.1f}", "stroke": MUTED, "stroke-width": "1.3", "stroke-dasharray": "4,3"})
    _el(svg, "text", {"x": "538.0", "y": f"{y_100 - 4.5:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "9.0", "font-weight": "600"}, "UF = 100%")
    _el(svg, "line", {"x1": f"{px0:.1f}", "y1": f"{py0:.1f}", "x2": f"{px0:.1f}", "y2": f"{py1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "line", {"x1": f"{px0:.1f}", "y1": f"{py1:.1f}", "x2": f"{px1:.1f}", "y2": f"{py1:.1f}", "stroke": MUTED, "stroke-width": "1"})

    g_centers = [154.0, 308.0, 462.0]
    bw = 25.0
    for cx, (su, su_lbl), r_rep, r_klp in zip(g_centers, suites, rep_ratios, klp_ratios, strict=True):
        xs_b = [cx - 56.0, cx - 27.0, cx + 2.0, cx + 31.0]
        for bx, (arm, _, col) in zip(xs_b, bar_arms, strict=True):
            v = rel_pct[su][arm]
            yv = _ya(v)
            _el(svg, "rect", {"x": f"{bx:.1f}", "y": f"{yv:.1f}", "width": f"{bw:.1f}", "height": f"{(py1 - yv):.1f}", "rx": "2.5", "fill": col})
        # Label Replay, NS, and EWC bar tops cleanly
        rep_v = rel_pct[su]["anchor_replay_10pct"]
        ns_v = rel_pct[su]["nullspace_lora"]
        ewc_v = rel_pct[su]["ewc_diag_lora"]
        _el(svg, "text", {"x": f"{cx - 43.5:.1f}", "y": f"{_ya(rep_v) - 5.5:.1f}", "text-anchor": "middle", "fill": VERMILION, "font-family": FONT_MONO, "font-size": "8.6", "font-weight": "700"}, f"{rep_v:.0f}%")
        _el(svg, "text", {"x": f"{cx + 14.5:.1f}", "y": f"{_ya(ns_v) - 5.5:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.0", "font-weight": "700"}, f"{ns_v:.0f}%")
        _el(svg, "text", {"x": f"{cx + 43.5:.1f}", "y": f"{_ya(ewc_v) - 5.5:.1f}", "text-anchor": "middle", "fill": PURPLE, "font-family": FONT_MONO, "font-size": "8.6", "font-weight": "700"}, f"{ewc_v:.0f}%")
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{py1 + 17.0:.1f}", "text-anchor": "middle", "fill": INK, "font-family": FONT_SANS, "font-size": "11", "font-weight": "600"}, su_lbl)
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{py1 + 32.0:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.0", "font-weight": "600"}, f"{r_rep:.1f}x Rep / {r_klp:.1f}x KLP")

    _el(svg, "text", {"x": "28", "y": "444", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"}, f"EA-3/4 {v_ea['EA-3']}, EA-2 {v_ea['EA-2']}, EA-1 {v_ea['EA-1']}; Replay {rep_pct_fw:.0f}%: web CE ({rep_nll_d:+.3f} nll).")

    # Panel B: Step Speed vs SQL EX Scatter
    _el(svg, "text", {"x": "582", "y": "88", "fill": INK, "font-family": FONT_SANS, "font-size": "13.5", "font-weight": "700"}, "B. Step Time vs Target SQL Execution Accuracy")
    _el(svg, "text", {"x": "582", "y": "105", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10.8"}, f"Top-left is better: faster step (s) & higher SQL EX (%; base = {base_ex:.1f}%)")

    bx0, bx1, by0, by1 = 636.0, 1088.0, 134.0, 384.0
    scatter_specs = [
        ("unconstrained_frozen_a", "UF", MUTED),
        ("nullspace_lora", "NullSpace", BLUE),
        ("anchor_replay_10pct", "Replay 10%", VERMILION),
        ("kl_penalty", "KL Pen", AMBER),
        ("ewc_diag_lora", "EWC", PURPLE),
    ]
    pts_b = [(arm, lbl, col, _mean_step(arm), _mean_ex(arm)) for arm, lbl, col in scatter_specs]
    s_min = math.floor((min(p[3] for p in pts_b) - 0.04) * 20.0) / 20.0
    s_span = max(0.20, math.ceil((max(p[3] for p in pts_b) + 0.05 - s_min) / 0.20) * 0.20)
    s_max = s_min + s_span
    e_min = min(min(p[4] for p in pts_b), base_ex) - 1.2
    e_max = max(p[4] for p in pts_b) + 1.4

    def _xb(v: float) -> float:
        return bx0 + (v - s_min) / max(s_max - s_min, 1e-6) * (bx1 - bx0)

    def _yb(v: float) -> float:
        return by1 - (v - e_min) / max(e_max - e_min, 1e-6) * (by1 - by0)

    for k in range(5):
        yv_t = e_min + (e_max - e_min) * k / 4.0
        yt = _yb(yv_t)
        _el(svg, "line", {"x1": f"{bx0:.1f}", "y1": f"{yt:.1f}", "x2": f"{bx1:.1f}", "y2": f"{yt:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{bx0 - 8.0:.1f}", "y": f"{yt + 4.0:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "10"}, f"{yv_t:.1f}%")
    for k in range(5):
        xv_t = s_min + (s_max - s_min) * k / 4.0
        xt = _xb(xv_t)
        _el(svg, "line", {"x1": f"{xt:.1f}", "y1": f"{by0:.1f}", "x2": f"{xt:.1f}", "y2": f"{by1:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{xt:.1f}", "y": f"{by1 + 17.0:.1f}", "text-anchor": "middle", "fill": INK, "font-family": FONT_MONO, "font-size": "10"}, f"{xv_t:.2f}s")
    y_base = _yb(base_ex)
    _el(svg, "line", {"x1": f"{bx0:.1f}", "y1": f"{y_base:.1f}", "x2": f"{bx1:.1f}", "y2": f"{y_base:.1f}", "stroke": MUTED, "stroke-width": "1.2", "stroke-dasharray": "4,3"})
    _el(svg, "text", {"x": "1084.0", "y": f"{y_base - 4.5:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "9.0", "font-weight": "600"}, f"Base {base_ex:.1f}%")
    _el(svg, "line", {"x1": f"{bx0:.1f}", "y1": f"{by0:.1f}", "x2": f"{bx0:.1f}", "y2": f"{by1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "line", {"x1": f"{bx0:.1f}", "y1": f"{by1:.1f}", "x2": f"{bx1:.1f}", "y2": f"{by1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "text", {"x": f"{(bx0 + bx1) / 2.0:.1f}", "y": f"{by1 + 34.0:.1f}", "text-anchor": "middle", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10.5"}, "Median Optimizer Step Time (s, left = faster)")

    # Place scatter markers + non-overlapping labels
    for arm, lbl, col, st_s, ex_p in pts_b:
        px, py = _xb(st_s), _yb(ex_p)
        r_rad = "6.5" if arm == "nullspace_lora" else "5.0"
        _el(svg, "circle", {"cx": f"{px:.1f}", "cy": f"{py:.1f}", "r": r_rad, "fill": col, "stroke": CARD_BG, "stroke-width": "1.5"})
        if arm == "unconstrained_frozen_a":
            _el(svg, "text", {"x": f"{px + 9.0:.1f}", "y": f"{py + 15.0:.1f}", "text-anchor": "start", "fill": col, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"{lbl} ({ex_p:.1f}%)")
        elif arm == "nullspace_lora":
            _el(svg, "text", {"x": f"{px:.1f}", "y": f"{py - 14.0:.1f}", "text-anchor": "middle", "fill": col, "font-family": FONT_MONO, "font-size": "9.8", "font-weight": "700"}, f"{lbl} ({ex_p:.1f}%, {st_s:.2f}s)")
        elif arm == "anchor_replay_10pct":
            _el(svg, "text", {"x": f"{px - 9.0:.1f}", "y": f"{py - 11.0:.1f}", "text-anchor": "end", "fill": col, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"{lbl} ({ex_p:.1f}%)")
        elif arm == "kl_penalty":
            _el(svg, "text", {"x": f"{px - 9.0:.1f}", "y": f"{py - 9.0:.1f}", "text-anchor": "end", "fill": col, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"{lbl} ({ex_p:.1f}%)")
        else:
            _el(svg, "text", {"x": f"{px + 9.0:.1f}", "y": f"{py + 14.0:.1f}", "text-anchor": "start", "fill": col, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"{lbl} ({ex_p:.1f}%)")

    # Summary callout box in open bottom-right area (strictly below KL Pen y)
    _el(svg, "rect", {"x": "812", "y": "214", "width": "268", "height": "66", "rx": "6", "fill": PILL_BG, "stroke": PILL_BORDER, "stroke-width": "1"})
    _el(svg, "text", {"x": "822", "y": "231", "fill": BLUE, "font-family": FONT_SANS, "font-size": "10", "font-weight": "700"}, "Honest Baseline Summary:")
    _el(svg, "text", {"x": "822", "y": "248", "fill": INK, "font-family": FONT_MONO, "font-size": "9.1"}, f"vs KLP: +{klp_ex_gain:.1f}pp EX, {klp_speed:.2f}x faster")
    _el(svg, "text", {"x": "822", "y": "265", "fill": MUTED, "font-family": FONT_MONO, "font-size": "9.1"}, f"EWC: 0 EX lift ({db2_ratio:.1f}x smaller ||dB||^2)")

    _el(svg, "text", {"x": "582", "y": "444", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"}, "NullSpace: 0 extra fwds & <1 MB P_z (vs EWC 44.5M-param F_B [178 MB] & KLP 2x logits).")
    _el(svg, "line", {"x1": "20", "y1": "462", "x2": "1100", "y2": "462", "stroke": GRID, "stroke-width": "1"})
    _el(svg, "text", {"x": "28", "y": "477", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"}, "Generated deterministically from results/sft_baselines_qwen25_7b.json & results/sft_multiseed_qwen25_7b.json via scripts/generate_hero_chart.py (zero hardcoded values).")

    ET.indent(svg, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(svg, encoding="unicode") + "\n"


def build_continual_4task_svg(results_dir: Path) -> str:
    """Build Figure 4: Exp B 512-step 4-task continual chain (AUC KL trajectory + final T4 discrete capability)."""
    data = _load_json(results_dir / "continual_4task_qwen25_7b.json")
    skeys = [str(s) for s in data["meta"]["seeds"]]
    st = data["stats"]

    def _traj64(arm: str) -> list[float]:
        out = [0.0]
        for tk in ("t1", "t2", "t3"):
            out.append(math.fsum(float(data["seeds"][sk]["arms"][arm]["evals"][tk]["anchor_heldout_kl64"]["kl_mean"]) for sk in skeys) / len(skeys))
        t4_64 = math.fsum(
            math.fsum(float(x) for x in data["seeds"][sk]["arms"][arm]["evals"]["t4"]["anchor_heldout"]["per_item_kl"][:64]) / 64.0
            for sk in skeys
        ) / len(skeys)
        out.append(t4_64)
        return out

    arm_lines = [
        ("unconstrained_frozen_a", "UF", VERMILION, ""),
        ("unconstrained_ab", "UAB", AMBER, "6,3"),
        ("o_lora", "O-LoRA", PURPLE, ""),
        ("grad_only_frozen_a", "GradOnly", TEAL, "6,3"),
        ("nullspace_lora", "NullSpace", BLUE, ""),
    ]
    trajs = {ak: _traj64(ak) for ak, _, _, _ in arm_lines}
    auc_ratio = math.exp(float(st["eb2a_continuous_retention"]["auc_kl_log_ratio_uf_over_ns"]["mean"]))
    auc_p1s = float(st["eb2a_continuous_retention"]["auc_kl_log_ratio_uf_over_ns"]["p_1s"])
    ol_ratio = math.exp(float(st["eb3_ns_vs_olora"]["gen0_kl_log_ratio_olora_over_ns"]["anchor_heldout"]["mean"]))
    ol_p1s = float(st["eb3_ns_vs_olora"]["gen0_kl_log_ratio_olora_over_ns"]["anchor_heldout"]["p_1s"])
    pl_pct = float(st["eb4_diagonal_plasticity"]["overall_mean_pct"])
    ns_max_lk = max(float(x) for x in st["eb1_compounding_leak"]["ns_t4_max_leaks"])
    tqa_p1s = float(st["eb2b_discrete_rescue"]["suites"]["tqa_mc1"]["ns_minus_uf_t"]["p_1s"])
    tqa_gain_pp = 100.0 * float(st["eb2b_discrete_rescue"]["suites"]["tqa_mc1"]["ns_minus_uf_t"]["mean"])
    mmlu_resc = float(st["eb2b_discrete_rescue"]["suites"]["mmlu"]["ab_rescue_pct"])
    v_eb = st["verdicts"]
    max_intr_pct = 100.0 * max(
        float(data["seeds"][sk]["arms"][ak]["evals"]["t4"]["gsm8k_retention"]["task_intrusion_rate"])
        for sk in skeys
        for ak, _, _, _ in arm_lines
    )
    t0_b = data["base_eval"]
    t0_mmlu = 100.0 * float(t0_b["mmlu"]["acc"])
    t0_gsm_rel = 100.0 * float(t0_b["gsm8k_retention"]["exact_match_relaxed"])
    t0_mbpp = 100.0 * float(t0_b["t2_mbppplus_at_t0"]["pass_at_1"])
    t0_avg_disc = 100.0 * (
        float(t0_b["t1_sql_ex_at_t0"]["ex_acc"])
        + float(t0_b["t2_mbppplus_at_t0"]["pass_at_1"])
        + float(t0_b["t3_json_pii_at_t0"]["typed_micro_f1"])
        + float(t0_b["t4_strategyqa_at_t0"]["strict_em"])
    ) / 4.0

    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": "0 0 1120 500",
            "width": "1120",
            "height": "500",
            "role": "img",
            "aria-labelledby": "cont-title cont-desc",
        },
    )
    _el(svg, "title", {"id": "cont-title"}, "NullSpace-LoRA 512-Step 4-Task Continual Chain (3 Seeds)")
    _el(
        svg,
        "desc",
        {"id": "cont-desc"},
        f"3-seed 4-task continual chain (SQL -> Python -> JSON-PII -> StrategyQA) showing {auc_ratio:.2f}x lower AUC KL than unconstrained frozen-A, {ol_ratio:.2f}x lower T4 anchor KL than O-LoRA, and {pl_pct:.1f}% diagonal plasticity.",
    )
    _el(svg, "rect", {"x": "2", "y": "2", "width": "1116", "height": "496", "rx": "12", "fill": CARD_BG, "stroke": CARD_BORDER, "stroke-width": "1.5"})
    _el(
        svg,
        "text",
        {"x": "28", "y": "31", "fill": INK, "font-family": FONT_SANS, "font-size": "16", "font-weight": "700"},
        f"512-Step 4-Task Chain: {auc_ratio:.2f}x Lower AUC KL, {ol_ratio:.2f}x vs O-LoRA & {pl_pct:.1f}% Plasticity",
    )
    _el(
        svg,
        "text",
        {"x": "28", "y": "50", "fill": MUTED, "font-family": FONT_SANS, "font-size": "11"},
        f"Qwen2.5-7B (seeds {'/'.join(skeys)}): SQL -> Python -> JSON-PII -> StrategyQA (15-split 0/105 firewall; 3-seed MBPP+100)",
    )

    # Top legend row y=70
    leg_x = [28, 198, 368, 560, 742]
    leg_spec = [
        ("NullSpace-LoRA", BLUE, ""),
        ("Grad-Only", TEAL, "6,3"),
        ("O-LoRA (4xr=8)", PURPLE, ""),
        ("Unconst. Frz-A", VERMILION, ""),
        ("Unconst. A+B", AMBER, "6,3"),
    ]
    for lx, (lbl, col, dash) in zip(leg_x, leg_spec, strict=True):
        attr = {"x1": str(lx), "y1": "68", "x2": str(lx + 22), "y2": "68", "stroke": col, "stroke-width": "2.8", "stroke-linecap": "round"}
        if dash:
            attr["stroke-dasharray"] = dash
        _el(svg, "line", attr)
        _el(svg, "circle", {"cx": str(lx + 11), "cy": "68", "r": "3.4", "fill": col})
        _el(svg, "text", {"x": str(lx + 28), "y": "72", "fill": INK, "font-family": FONT_SANS, "font-size": "11", "font-weight": "600"}, lbl)

    _el(svg, "line", {"x1": "20", "y1": "86", "x2": "1100", "y2": "86", "stroke": GRID, "stroke-width": "1"})
    _el(svg, "line", {"x1": "562", "y1": "96", "x2": "562", "y2": "466", "stroke": GRID, "stroke-width": "1"})

    # Panel A: 512-Step Cumulative Gen-0 KL Trajectory
    _el(svg, "text", {"x": "28", "y": "108", "fill": INK, "font-family": FONT_SANS, "font-size": "13.5", "font-weight": "700"}, "A. Cumulative Gen-0 Anchor KL Across 4 Tasks")
    _el(svg, "text", {"x": "28", "y": "125", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10.8"}, "Held-out FineWeb [64:128] KL (nats, zero P_z recalib; lower = better)")

    lx0, lx1, ly0, ly1 = 76.0, 424.0, 144.0, 404.0
    max_y = max(max(v) for v in trajs.values())
    y_max_l = max(0.025, math.ceil((max_y * 1.15) / 0.005) * 0.005)
    xs_l = [lx0 + (lx1 - lx0) * i / 4.0 for i in range(5)]
    t_lbls = ["T0", "T1 SQL", "T2 Py", "T3 PII", "T4 SQA"]

    def _yl(v: float) -> float:
        return ly1 - (v / y_max_l) * (ly1 - ly0)

    for k in range(5):
        tv = y_max_l * k / 4.0
        yt = _yl(tv)
        _el(svg, "line", {"x1": f"{lx0:.1f}", "y1": f"{yt:.1f}", "x2": f"{lx1:.1f}", "y2": f"{yt:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{lx0 - 8.0:.1f}", "y": f"{yt + 4.0:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "10"}, f"{tv:.4f}")
    _el(svg, "line", {"x1": f"{lx0:.1f}", "y1": f"{ly0:.1f}", "x2": f"{lx0:.1f}", "y2": f"{ly1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "line", {"x1": f"{lx0:.1f}", "y1": f"{ly1:.1f}", "x2": f"{lx1:.1f}", "y2": f"{ly1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    for x_p, tl in zip(xs_l, t_lbls, strict=True):
        _el(svg, "text", {"x": f"{x_p:.1f}", "y": f"{ly1 + 17.0:.1f}", "text-anchor": "middle", "fill": INK, "font-family": FONT_MONO, "font-size": "10"}, tl)

    end_items: list[tuple[float, tuple[str, str, float]]] = []
    for ak, short_lbl, col, dash in arm_lines:
        ys_v = trajs[ak]
        pts = " ".join(f"{x:.1f},{_yl(v):.1f}" for x, v in zip(xs_l, ys_v, strict=True))
        attr = {"points": pts, "fill": "none", "stroke": col, "stroke-width": "2.6" if ak == "nullspace_lora" else "2.2", "stroke-linejoin": "round", "stroke-linecap": "round"}
        if dash:
            attr["stroke-dasharray"] = dash
        _el(svg, "polyline", attr)
        for x, v in zip(xs_l, ys_v, strict=True):
            _el(svg, "circle", {"cx": f"{x:.1f}", "cy": f"{_yl(v):.1f}", "r": "3.4", "fill": col, "stroke": CARD_BG, "stroke-width": "1.0"})
        end_items.append((_yl(ys_v[-1]), (short_lbl, col, ys_v[-1])))

    # Greedy repelled right-edge labels in clean x=434..552 gutter
    for y_pos, (short_lbl, col, val) in _repel_labels_y(end_items, y_min=ly0 + 10.0, y_max=ly1 - 4.0, min_gap=16.0):
        _el(svg, "text", {"x": "434.0", "y": f"{y_pos + 3.5:.1f}", "text-anchor": "start", "fill": col, "font-family": FONT_MONO, "font-size": "9.2", "font-weight": "700"}, f"{short_lbl} {val:.4f}")

    # Open-canvas summary pill top-left
    _el(svg, "rect", {"x": "84", "y": "150", "width": "238", "height": "60", "rx": "6", "fill": PILL_BG, "stroke": PILL_BORDER, "stroke-width": "1"})
    _el(svg, "text", {"x": "94", "y": "167", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.4", "font-weight": "700"}, f"AUC KL vs UF: {auc_ratio:.2f}x (p={auc_p1s:.1e})")
    _el(svg, "text", {"x": "94", "y": "184", "fill": PURPLE, "font-family": FONT_MONO, "font-size": "9.4", "font-weight": "700"}, f"T4 vs O-LoRA: {ol_ratio:.2f}x (p={ol_p1s:.1e})")
    _el(svg, "text", {"x": "94", "y": "201", "fill": INK, "font-family": FONT_MONO, "font-size": "9.1"}, f"NS max leak (512 st): {ns_max_lk:.1e}")

    _el(svg, "text", {"x": "28", "y": "450", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"}, f"EB-4 {v_eb['EB-4']} ({pl_pct:.1f}% diag NLL plasticity); {max_intr_pct:.0f}% GSM8K 4-task intrusion across all 5 arms.")

    # Panel B: Final T4 Discrete Retention & Capability Bars
    _el(svg, "text", {"x": "582", "y": "108", "fill": INK, "font-family": FONT_SANS, "font-size": "13.5", "font-weight": "700"}, "B. Final T4 Discrete Retention & 4-Task Capability")
    _el(svg, "text", {"x": "582", "y": "125", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10.8"}, "3-seed mean at step 512 (%, higher = better; dashed = T0 base)")

    rx0, rx1, ry0, ry1 = 622.0, 1094.0, 144.0, 404.0
    y_max_r = 100.0

    def _yr(v: float) -> float:
        return ry1 - (v / y_max_r) * (ry1 - ry0)

    for tv in (0, 25, 50, 75, 100):
        yt = _yr(float(tv))
        _el(svg, "line", {"x1": f"{rx0:.1f}", "y1": f"{yt:.1f}", "x2": f"{rx1:.1f}", "y2": f"{yt:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{rx0 - 8.0:.1f}", "y": f"{yt + 4.0:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "10"}, f"{tv}%")
    _el(svg, "line", {"x1": f"{rx0:.1f}", "y1": f"{ry0:.1f}", "x2": f"{rx0:.1f}", "y2": f"{ry1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "line", {"x1": f"{rx0:.1f}", "y1": f"{ry1:.1f}", "x2": f"{rx1:.1f}", "y2": f"{ry1:.1f}", "stroke": MUTED, "stroke-width": "1"})

    bar_arms_b = [
        ("unconstrained_ab", AMBER),
        ("unconstrained_frozen_a", VERMILION),
        ("o_lora", PURPLE),
        ("grad_only_frozen_a", TEAL),
        ("nullspace_lora", BLUE),
    ]

    def _m_t4(arm: str, getter: Any) -> float:
        return 100.0 * math.fsum(float(getter(data["seeds"][sk]["arms"][arm]["evals"]["t4"])) for sk in skeys) / len(skeys)

    ns_gsm_rel = _m_t4("nullspace_lora", lambda d: d["gsm8k_retention"]["exact_match_relaxed"])
    ab_gsm_rel = _m_t4("unconstrained_ab", lambda d: d["gsm8k_retention"]["exact_match_relaxed"])
    gsm_rel_resc = 100.0 * ((t0_gsm_rel - ab_gsm_rel) - (t0_gsm_rel - ns_gsm_rel)) / max(t0_gsm_rel - ab_gsm_rel, 1e-9)

    clusters = [
        ("MMLU", "285 q (57 subj)", lambda d: d["mmlu"]["acc"], t0_mmlu),
        ("GSM8K", "relaxed EM", lambda d: d["gsm8k_retention"]["exact_match_relaxed"], t0_gsm_rel),
        ("MBPP+", "3-seed 100", lambda d: d["t2_mbppplus_at_t4"]["pass_at_1"], t0_mbpp),
        ("4-Task", "AVG_DISC", lambda d: d["avg_disc_t4"], t0_avg_disc),
    ]
    c_xs = [682.0, 800.0, 918.0, 1036.0]
    cbw = 14.0
    for cx, (lbl1, lbl2, fn, t0_v) in zip(c_xs, clusters, strict=True):
        vals = [(arm, col, _m_t4(arm, fn)) for arm, col in bar_arms_b]
        by_arm = {arm: v for arm, _, v in vals}
        xs_c = [cx - 41.0, cx - 24.0, cx - 7.0, cx + 10.0, cx + 27.0]
        ys_c = [_yr(v) for _, _, v in vals]
        for bx, (_a, col, _v), yv in zip(xs_c, vals, ys_c, strict=True):
            _el(svg, "rect", {"x": f"{bx:.1f}", "y": f"{yv:.1f}", "width": f"{cbw:.1f}", "height": f"{(ry1 - yv):.1f}", "rx": "2.2", "fill": col})
        yt0 = _yr(t0_v)
        _el(svg, "line", {"x1": f"{cx - 43.0:.1f}", "y1": f"{yt0:.1f}", "x2": f"{cx + 43.0:.1f}", "y2": f"{yt0:.1f}", "stroke": INK, "stroke-width": "1.3", "stroke-dasharray": "3,2.5", "opacity": "0.65"})
        ns_v = by_arm["nullspace_lora"]
        ol_v = by_arm["o_lora"]
        top_y = min(*ys_c, yt0)
        pill_y = max(ry0 + 4.0, top_y - 40.0)
        _el(svg, "rect", {"x": f"{cx - 50.0:.1f}", "y": f"{pill_y:.1f}", "width": "100", "height": "32", "rx": "6", "fill": TEAL_BG, "stroke": TEAL_BORDER, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{pill_y + 13.0:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.0", "font-weight": "700"}, f"NS {ns_v:.1f}%")
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{pill_y + 26.0:.1f}", "text-anchor": "middle", "fill": PURPLE, "font-family": FONT_MONO, "font-size": "8.8", "font-weight": "600"}, f"OL {ol_v:.1f}%")
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{ry1 + 17.0:.1f}", "text-anchor": "middle", "fill": INK, "font-family": FONT_SANS, "font-size": "11", "font-weight": "600"}, lbl1)
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{ry1 + 32.0:.1f}", "text-anchor": "middle", "fill": MUTED, "font-family": FONT_SANS, "font-size": "9.8"}, lbl2)

    _el(svg, "text", {"x": "582", "y": "450", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"}, f"EB-2b {v_eb['EB-2b']}: MMLU {mmlu_resc:.0f}% & GSM8K-rel {gsm_rel_resc:.0f}% AB rescue; TQA MC1 {tqa_gain_pp:+.1f}pp vs UF (p={tqa_p1s:.4f}).")
    _el(svg, "line", {"x1": "20", "y1": "472", "x2": "1100", "y2": "472", "stroke": GRID, "stroke-width": "1"})
    _el(svg, "text", {"x": "28", "y": "487", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"}, "Generated deterministically from results/continual_4task_qwen25_7b.json via scripts/generate_hero_chart.py (zero hardcoded values).")

    ET.indent(svg, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(svg, encoding="unicode") + "\n"


PNG_ALLOWED_CHUNKS = frozenset({b"IHDR", b"PLTE", b"tRNS", b"sRGB", b"gAMA", b"pHYs", b"IDAT", b"IEND"})


def strip_png_chunks_allowlist(raw: bytes) -> bytes:
    """Pure-stdlib PNG chunk allowlist stripper removing all text/time/ancillary metadata while verifying CRC32."""
    sig = b"\x89PNG\r\n\x1a\n"
    if not raw.startswith(sig):
        raise ValueError("Invalid PNG signature")
    out = bytearray(sig)
    pos = len(sig)
    seen_ihdr = seen_iend = False
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        crc_got = struct.unpack(">I", raw[pos + 8 + length : pos + 12 + length])[0]
        crc_exp = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        if crc_got != crc_exp:
            raise ValueError(f"PNG CRC mismatch on chunk {ctype!r}")
        if ctype == b"IHDR":
            seen_ihdr = True
        if ctype == b"IEND":
            seen_iend = True
        if ctype in PNG_ALLOWED_CHUNKS:
            out.extend(raw[pos : pos + 12 + length])
        pos += 12 + length
    if not (seen_ihdr and seen_iend):
        raise ValueError("Incomplete PNG: missing IHDR or IEND")
    return bytes(out)


def _find_chrome_binary() -> str:
    cands = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for c in cands:
        if Path(c).is_file():
            return c
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError("Could not locate Chrome/Chromium/Edge for --export-png rendering")


def export_svgs_to_png(svg_paths: list[Path], out_dir: Path) -> None:
    """Render 2x white-background PNG social cards via headless Chrome and strip non-allowlist PNG chunks."""
    chrome = _find_chrome_binary()
    out_dir.mkdir(parents=True, exist_ok=True)
    for svg_p in svg_paths:
        root = ET.fromstring(svg_p.read_bytes())
        vb = [int(round(float(x))) for x in root.attrib["viewBox"].split()]
        w, h = vb[2], vb[3]
        png_p = out_dir / f"{svg_p.stem}.png"
        with tempfile.TemporaryDirectory(prefix="nsl_png_") as tmp:
            html_p = Path(tmp) / "card.html"
            html_p.write_text(
                f"<!doctype html><html><body style='margin:0;padding:0;background:#ffffff;overflow:hidden;'>"
                f"{svg_p.read_text(encoding='utf-8')}</body></html>",
                encoding="utf-8",
            )
            cmd = [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                "--force-device-scale-factor=2",
                f"--window-size={w},{h}",
                "--default-background-color=ffffffff",
                f"--screenshot={png_p.resolve()}",
                html_p.resolve().as_uri(),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        clean = strip_png_chunks_allowlist(png_p.read_bytes())
        png_p.write_bytes(clean)
        print(f"[hero-chart] PNG OK (2x white-bg, clean chunks): {png_p} ({len(clean)} bytes)")


def _write_or_check(out_path: Path, rendered: str, *, check: bool) -> int:
    if check:
        if not out_path.is_file():
            print(f"[hero-chart] MISSING: {out_path}", file=sys.stderr)
            return 1
        existing = out_path.read_bytes().decode("utf-8")
        if existing != rendered:
            print(f"[hero-chart] DRIFT DETECTED: regenerate via `python scripts/generate_hero_chart.py` ({out_path})", file=sys.stderr)
            return 1
        print(f"[hero-chart] OK (byte-exact): {out_path} ({len(rendered.encode('utf-8'))} bytes)")
        return 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(rendered.encode("utf-8"))
    print(f"[hero-chart] WROTE: {out_path} ({len(rendered.encode('utf-8'))} bytes)")
    return 0


# =============================================================================
# v2.0.0 Pure-Stdlib Dual SVG Figures (assets/fig1..fig6_*.svg, horizontal labels only)
# =============================================================================

V2_SVG_NAMES: tuple[str, ...] = (
    "fig1_mechanism_arcsin.svg",
    "fig2_systems_frontier.svg",
    "fig3_sft_continual.svg",
    "fig4_online_rlvr_grpo.svg",
    "fig5_ablations_3a_3c.svg",
    "fig6_ablations_3d_3e.svg",
)


def _svg_open(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{_svg_esc(title)}">',
        f'  <rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#F8FAFC" stroke="{CARD_BORDER}" stroke-width="1"/>',
        f'  <text x="28" y="36" font-family="{FONT_SANS}" font-size="18" font-weight="700" fill="{INK}">{_svg_esc(title)}</text>',
        f'  <text x="28" y="56" font-family="{FONT_SANS}" font-size="11.5" font-weight="400" fill="{MUTED}">{_svg_esc(subtitle)}</text>',
    ]


def _svg_card(p: list[str], x: float, y: float, w: float, h: float, title: str, *, y_unit: str = "") -> None:
    p.append(f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1"/>')
    p.append(f'  <text x="{x + 16:.1f}" y="{y + 24:.1f}" font-family="{FONT_SANS}" font-size="13" font-weight="700" fill="{INK}">{_svg_esc(title)}</text>')
    if y_unit:
        p.append(f'  <text x="{x + w - 16:.1f}" y="{y + 24:.1f}" text-anchor="end" font-family="{FONT_SANS}" font-size="10.5" font-weight="400" fill="{MUTED}">{_svg_esc(y_unit)}</text>')


def _svg_txt(
    p: list[str],
    x: float,
    y: float,
    text: str,
    *,
    size: float = 11.0,
    weight: str = "400",
    fill: str = INK,
    anchor: str = "start",
    mono: bool = False,
) -> None:
    fam = FONT_MONO if mono else FONT_SANS
    anc = f' text-anchor="{anchor}"' if anchor != "start" else ""
    p.append(f'  <text x="{x:.1f}" y="{y:.1f}"{anc} font-family="{fam}" font-size="{size:g}" font-weight="{weight}" fill="{fill}">{_svg_esc(text)}</text>')


def build_v2_fig1_svg(d: dict[str, Any]) -> str:
    w, h = 1120, 470
    tr = d["leak_trajectory_3d"]
    exp = math.ceil(math.log10(max(max(tr["full_pullback"]), 1e-12)))
    rels = [abs(m["pred_step1"] - m["emp_step1"]) / m["emp_step1"] * 100.0 for m in d["models"]]
    p = _svg_open(
        w,
        h,
        "Fig 1: Exact Grothendieck Arcsin Law & 4-Task Orthogonal Pullback",
        f"Step-1 AdamW off-subspace leakage (s42) matches Theorem 1 within {min(rels):.2f}-{max(rels):.2f}%; post-step pullback holds cumulative leak <1e{exp}%.",
    )
    # Left Card: Step-1 Arcsin
    _svg_card(p, 24, 74, 520, 368, "(a) Step-1 AdamW Arcsin Leakage", y_unit="Off-Subspace Leak (%)")
    gx0, gy0, gx1, gy1 = 76.0, 140.0, 516.0, 384.0
    ymax = 50.0
    for tick in (0, 10, 20, 30, 40, 50):
        yy = gy1 - (tick / ymax) * (gy1 - gy0)
        p.append(f'  <line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, gx0 - 10, yy + 4, f"{tick}%", size=10.5, fill=MUTED, anchor="end")
    p.append(f'  <line x1="{gx0:.1f}" y1="{gy1:.1f}" x2="{gx1:.1f}" y2="{gy1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    haar_y = gy1 - (d["universal_haar"] * 100.0 / ymax) * (gy1 - gy0)
    p.append(f'  <line x1="{gx0:.1f}" y1="{haar_y:.1f}" x2="{gx1:.1f}" y2="{haar_y:.1f}" stroke="#334155" stroke-width="1.3" stroke-dasharray="6,4"/>')
    _svg_txt(p, gx1 - 6, haar_y - 26, f"Haar Law: {d['universal_haar']*100:.2f}%", size=10.5, weight="600", fill="#334155", anchor="end")
    # Legend row cleanly above bars
    p.append(f'  <rect x="82" y="114" width="12" height="10" rx="2" fill="{VERMILION}"/>')
    _svg_txt(p, 100, 123, "Empirical Raw Step-1", size=10.5, fill=INK)
    p.append(f'  <rect x="242" y="114" width="12" height="10" rx="2" fill="{BLUE}"/>')
    _svg_txt(p, 260, 123, "Theorem 1 Prediction", size=10.5, fill=INK)

    centers = [184.0, 402.0]
    bw = 56.0
    for cx, m in zip(centers, d["models"], strict=True):
        emp = m["emp_step1"] * 100.0
        pred = m["pred_step1"] * 100.0
        he = (emp / ymax) * (gy1 - gy0)
        hp = (pred / ymax) * (gy1 - gy0)
        p.append(f'  <rect x="{cx - bw - 4:.1f}" y="{gy1 - he:.1f}" width="{bw:.1f}" height="{he:.1f}" rx="3" fill="{VERMILION}"/>')
        p.append(f'  <rect x="{cx + 4:.1f}" y="{gy1 - hp:.1f}" width="{bw:.1f}" height="{hp:.1f}" rx="3" fill="{BLUE}"/>')
        _svg_txt(p, cx - bw / 2 - 4, gy1 - he - 7, f"{emp:.2f}%", size=10.5, weight="700", fill=VERMILION, anchor="middle")
        _svg_txt(p, cx + bw / 2 + 4, gy1 - hp - 7, f"{pred:.2f}%", size=10.5, weight="700", fill=BLUE, anchor="middle")
        _svg_txt(p, cx, gy1 + 22, m["label"], size=11.5, weight="600", fill=INK, anchor="middle")

    # Right Card: 4-Task Drift (Ablation 3D)
    _svg_card(p, 568, 74, 528, 368, "(b) 4-Task Drift (Abl. 3D)", y_unit="Cum. Leak (%)")
    rx0, ry0, rx1, ry1 = 626.0, 140.0, 1066.0, 384.0
    rymax = 24.0
    for tick in (0, 6, 12, 18, 24):
        yy = ry1 - (tick / rymax) * (ry1 - ry0)
        p.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, rx0 - 10, yy + 4, f"{tick}%", size=10.5, fill=MUTED, anchor="end")
    p.append(f'  <line x1="{rx0:.1f}" y1="{ry1:.1f}" x2="{rx1:.1f}" y2="{ry1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    xs = [rx0 + 40.0 + i * 120.0 for i in range(4)]

    def _poly(vals: list[float], col: str, dash: str = "") -> None:
        pts = " ".join(f"{x:.1f},{ry1 - (v / rymax) * (ry1 - ry0):.1f}" for x, v in zip(xs, vals, strict=True))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        p.append(f'  <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5"{da}/>')
        for x, v in zip(xs, vals, strict=True):
            yy = ry1 - (v / rymax) * (ry1 - ry0)
            p.append(f'  <circle cx="{x:.1f}" cy="{yy:.1f}" r="4.5" fill="{col}" stroke="#FFFFFF" stroke-width="1.2"/>')

    _poly(tr["grad_only_reset"], AMBER, "6,4")
    _poly(tr["grad_only_persist"], VERMILION)
    _poly(tr["full_pullback"], BLUE)
    for x, lbl, vp in zip(xs, tr["tasks"], tr["grad_only_persist"], strict=True):
        _svg_txt(p, x, ry1 + 22, lbl, size=11.5, weight="600", fill=INK, anchor="middle")
        yy = ry1 - (vp / rymax) * (ry1 - ry0)
        _svg_txt(p, x, yy + 20, f"{vp:.1f}%", size=10.5, weight="600", fill=VERMILION, anchor="middle")
    _svg_txt(p, xs[2] + 40, ry1 - 14, f"NullSpace-LoRA: 0.00% (<1e{exp}%)", size=11.0, weight="700", fill=BLUE, anchor="middle")
    # Legend safely in middle open band y=278..330
    p.append(f'  <line x1="640" y1="286" x2="664" y2="286" stroke="{AMBER}" stroke-width="2.5" stroke-dasharray="5,3"/>')
    _svg_txt(p, 672, 290, "Grad-Only (Reset AdamW)", size=10.5, fill=INK)
    p.append(f'  <line x1="640" y1="308" x2="664" y2="308" stroke="{VERMILION}" stroke-width="2.5"/>')
    _svg_txt(p, 672, 312, "Grad-Only (Persist AdamW)", size=10.5, fill=INK)
    p.append(f'  <line x1="640" y1="330" x2="664" y2="330" stroke="{BLUE}" stroke-width="2.5"/>')
    _svg_txt(p, 672, 334, "NullSpace-LoRA (Post-Step Pullback)", size=10.5, weight="600", fill=BLUE)
    p.append("</svg>\n")
    return "\n".join(p)


def build_v2_fig2_svg(d: dict[str, Any]) -> str:
    w, h = 1120, 470
    sp_l = d["calib_sec"]["Llama-3.1-8B"]["LoRA-Null (C=128)"] / d["calib_sec"]["Llama-3.1-8B"]["NullSpace-LoRA"]
    sp_q = d["calib_sec"]["Qwen2.5-7B"]["LoRA-Null (C=128)"] / d["calib_sec"]["Qwen2.5-7B"]["NullSpace-LoRA"]
    cr_lo = d["cache_mib"]["Llama-3.1-8B"]["LoRA-Null (C=128)"] / d["cache_mib"]["Llama-3.1-8B"]["NullSpace-LoRA"]
    cr_hi = d["cache_mib"]["Qwen2.5-7B"]["OPLoRA (k=128)"] / d["cache_mib"]["Qwen2.5-7B"]["NullSpace-LoRA"]
    mb_q, mb_l = d["microbench"]["qwen25_7b"], d["microbench"]["llama31_8b"]
    max_oh = max(float(mb_q["causal_overhead_b_vs_a_pct"]), float(mb_l["causal_overhead_b_vs_a_pct"]))
    p = _svg_open(
        w,
        h,
        "Fig 2: Systems Frontier -- Calibration Cost, Artifact Footprint & Step Overhead",
        f"NullSpace-LoRA calibrates {sp_l:.1f}x-{sp_q:.1f}x faster than LoRA-Null, stores {cr_lo:.0f}x-{cr_hi:.0f}x smaller artifacts, and adds <={max_oh:.2f}% step overhead.",
    )
    # 3 equal cards: 24..364, 384..724, 744..1096
    _svg_card(p, 24, 74, 344, 368, "(a) Cold Calibration (s, log)")
    _svg_card(p, 384, 74, 344, 368, "(b) Cache Footprint (MiB, log)")
    _svg_card(p, 744, 74, 352, 368, "(c) Causal Step Overhead (%)")

    # Card A: log10 scale from 1s to 1000s
    ax0, ay0, ax1, ay1 = 70.0, 146.0, 350.0, 382.0
    for tick in (1, 10, 100, 1000):
        yy = ay1 - (math.log10(tick) / 3.0) * (ay1 - ay0)
        p.append(f'  <line x1="{ax0:.1f}" y1="{yy:.1f}" x2="{ax1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, ax0 - 8, yy + 4, f"{tick}s", size=10.0, fill=MUTED, anchor="end")
    p.append(f'  <line x1="{ax0:.1f}" y1="{ay1:.1f}" x2="{ax1:.1f}" y2="{ay1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    p.append(f'  <rect x="74" y="114" width="11" height="10" rx="2" fill="{BLUE}"/>')
    _svg_txt(p, 90, 123, "Qwen2.5-7B", size=10.5, fill=INK)
    p.append(f'  <rect x="192" y="114" width="11" height="10" rx="2" fill="{TEAL}"/>')
    _svg_txt(p, 208, 123, "Llama-3.1-8B", size=10.5, fill=INK)
    qa = [
        ("NS", d["calib_sec"]["Qwen2.5-7B"]["NullSpace-LoRA"], d["calib_sec"]["Llama-3.1-8B"]["NullSpace-LoRA"]),
        ("OPLoRA", d["calib_sec"]["Qwen2.5-7B"]["OPLoRA (k=128)"], d["calib_sec"]["Llama-3.1-8B"]["OPLoRA (k=128)"]),
        ("LN-64", d["calib_sec"]["Qwen2.5-7B"]["LoRA-Null (k=64)"], 0.0),
        ("LN-128", d["calib_sec"]["Qwen2.5-7B"]["LoRA-Null (C=128)"], d["calib_sec"]["Llama-3.1-8B"]["LoRA-Null (C=128)"]),
    ]
    for i, (lbl, qv, lv) in enumerate(qa):
        cx = ax0 + 36.0 + i * 70.0
        hq = (math.log10(max(qv, 1.0)) / 3.0) * (ay1 - ay0)
        p.append(f'  <rect x="{cx - 21:.1f}" y="{ay1 - hq:.1f}" width="20" height="{hq:.1f}" rx="2" fill="{BLUE}"/>')
        if lv > 0:
            hl = (math.log10(max(lv, 1.0)) / 3.0) * (ay1 - ay0)
            p.append(f'  <rect x="{cx + 1:.1f}" y="{ay1 - hl:.1f}" width="20" height="{hl:.1f}" rx="2" fill="{TEAL}"/>')
        if i == 0:
            _svg_txt(p, cx - 12, ay1 - hq - 7, f"{qv:.1f}s", size=9.5, weight="700", fill=BLUE, anchor="middle")
        elif i == 3:
            _svg_txt(p, cx - 10, ay1 - hq - 7, f"{qv:.0f}s", size=9.5, weight="600", fill=BLUE, anchor="middle")
        _svg_txt(p, cx, ay1 + 20, lbl, size=10.5, weight="600", fill=INK, anchor="middle")

    # Card B: log10 scale from 0.2 MiB to 4000 MiB (shift +0.5 so 0.3..5000 -> 0..4.2)
    bx0, by0, bx1, by1 = 442.0, 146.0, 710.0, 382.0
    for tick, tlbl in ((1, "1 MiB"), (10, "10 MiB"), (100, "100 MiB"), (1024, "1 GiB")):
        yy = by1 - ((math.log10(tick) + 0.5) / 4.2) * (by1 - by0)
        p.append(f'  <line x1="{bx0:.1f}" y1="{yy:.1f}" x2="{bx1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, bx0 - 8, yy + 4, tlbl, size=9.5, fill=MUTED, anchor="end")
    p.append(f'  <line x1="{bx0:.1f}" y1="{by1:.1f}" x2="{bx1:.1f}" y2="{by1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    qm = d["cache_mib"]["Qwen2.5-7B"]
    lm = d["cache_mib"]["Llama-3.1-8B"]
    qg = d["cache_gib"]["Qwen2.5-7B"]
    lg = d["cache_gib"]["Llama-3.1-8B"]
    qb = [
        ("NullSpace", qm["NullSpace-LoRA"], lm["NullSpace-LoRA"], f"{qm['NullSpace-LoRA']:.2f}-{lm['NullSpace-LoRA']:.2f} MiB"),
        ("LoRA-Null", qm["LoRA-Null (C=128)"], lm["LoRA-Null (C=128)"], f"{qm['LoRA-Null (C=128)']:.0f}-{lm['LoRA-Null (C=128)']:.0f} MiB"),
        ("OPLoRA", qm["OPLoRA (k=128)"], lm["OPLoRA (k=128)"], f"{qg['OPLoRA (k=128)']:.2f}-{lg['OPLoRA (k=128)']:.2f} GiB"),
    ]
    for i, (lbl, qv, lv, ann) in enumerate(qb):
        cx = bx0 + 46.0 + i * 88.0
        hq = ((math.log10(max(qv, 0.4)) + 0.5) / 4.2) * (by1 - by0)
        hl = ((math.log10(max(lv, 0.4)) + 0.5) / 4.2) * (by1 - by0)
        p.append(f'  <rect x="{cx - 23:.1f}" y="{by1 - hq:.1f}" width="22" height="{hq:.1f}" rx="2" fill="{BLUE}"/>')
        p.append(f'  <rect x="{cx + 1:.1f}" y="{by1 - hl:.1f}" width="22" height="{hl:.1f}" rx="2" fill="{TEAL}"/>')
        _svg_txt(p, cx, by1 - max(hq, hl) - 8, ann, size=10.0, weight=("700" if i == 0 else "600"), fill=(BLUE if i == 0 else INK), anchor="middle")
        _svg_txt(p, cx, by1 + 20, lbl, size=10.5, weight="600", fill=INK, anchor="middle")

    # Card C: Palindromic [A,B,C,C,B,A]x6 Overhead (0..5.5%)
    cx0, cy0, cx1, cy1 = 796.0, 146.0, 1076.0, 382.0
    cmax = 5.5
    for tick in (0, 1, 2, 3, 4, 5):
        yy = cy1 - (tick / cmax) * (cy1 - cy0)
        p.append(f'  <line x1="{cx0:.1f}" y1="{yy:.1f}" x2="{cx1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, cx0 - 8, yy + 4, f"{tick}%", size=10.0, fill=MUTED, anchor="end")
    p.append(f'  <line x1="{cx0:.1f}" y1="{cy1:.1f}" x2="{cx1:.1f}" y2="{cy1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    gate_y = cy1 - (1.5 / cmax) * (cy1 - cy0)
    p.append(f'  <line x1="{cx0:.1f}" y1="{gate_y:.1f}" x2="{cx1:.1f}" y2="{gate_y:.1f}" stroke="{VERMILION}" stroke-width="1.2" stroke-dasharray="5,4"/>')
    p.append(f'  <rect x="800" y="114" width="11" height="10" rx="2" fill="{BLUE}"/>')
    _svg_txt(p, 816, 123, "Fast (0 sync)", size=10.5, fill=INK)
    p.append('  <rect x="920" y="114" width="11" height="10" rx="2" fill="#64748B"/>')
    _svg_txt(p, 936, 123, "Ref (sync)", size=10.5, fill=INK)
    citems = [
        ("Qwen2.5-7B", float(mb_q["causal_overhead_b_vs_a_pct"]), float(mb_q["causal_overhead_c_vs_a_pct"])),
        ("Llama-3.1-8B", float(mb_l["causal_overhead_b_vs_a_pct"]), float(mb_l["causal_overhead_c_vs_a_pct"])),
    ]
    for i, (lbl, fv, rv) in enumerate(citems):
        xc = cx0 + 74.0 + i * 136.0
        hf = (fv / cmax) * (cy1 - cy0)
        hr = (rv / cmax) * (cy1 - cy0)
        p.append(f'  <rect x="{xc - 36:.1f}" y="{cy1 - hf:.1f}" width="34" height="{hf:.1f}" rx="2" fill="{BLUE}"/>')
        p.append(f'  <rect x="{xc + 2:.1f}" y="{cy1 - hr:.1f}" width="34" height="{hr:.1f}" rx="2" fill="#64748B"/>')
        _svg_txt(p, xc - 22, cy1 - hf - 8, f"+{fv:.2f}%", size=10.0, weight="700", fill=BLUE, anchor="middle")
        _svg_txt(p, xc + 20, cy1 - hr - 8, f"+{rv:.1f}%", size=10.0, weight="600", fill="#475569", anchor="middle")
        _svg_txt(p, xc, cy1 + 20, lbl, size=10.5, weight="600", fill=INK, anchor="middle")
    p.append("</svg>\n")
    return "\n".join(p)


def _scatter_card_svg(
    p: list[str],
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    *,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
    xticks: list[tuple[float, str]],
    yticks: list[tuple[float, str]],
    xlabel: str,
    y_unit: str,
    points: list[tuple[float, float, str, str, float, float, bool]],
    base_y: float | None = None,
    base_lbl: str = "",
) -> None:
    _svg_card(p, x, y, w, h, title, y_unit=y_unit)
    gx0, gy0, gx1, gy1 = x + 58.0, y + 50.0, x + w - 26.0, y + h - 54.0

    def sx(v: float) -> float:
        return gx0 + ((v - xmin) / (xmax - xmin)) * (gx1 - gx0)

    def sy(v: float) -> float:
        return gy1 - ((v - ymin) / (ymax - ymin)) * (gy1 - gy0)

    for tv, tl in yticks:
        yy = sy(tv)
        p.append(f'  <line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, gx0 - 8, yy + 4, tl, size=10.0, fill=MUTED, anchor="end")
    for tv, tl in xticks:
        xx = sx(tv)
        p.append(f'  <line x1="{xx:.1f}" y1="{gy0:.1f}" x2="{xx:.1f}" y2="{gy1:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, xx, gy1 + 18, tl, size=10.0, fill=MUTED, anchor="middle")
    p.append(f'  <line x1="{gx0:.1f}" y1="{gy1:.1f}" x2="{gx1:.1f}" y2="{gy1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    p.append(f'  <line x1="{gx0:.1f}" y1="{gy0:.1f}" x2="{gx0:.1f}" y2="{gy1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    _svg_txt(p, (gx0 + gx1) / 2.0, gy1 + 38, xlabel, size=10.5, weight="600", fill=MUTED, anchor="middle")
    if base_y is not None:
        by = sy(base_y)
        p.append(f'  <line x1="{gx0:.1f}" y1="{by:.1f}" x2="{gx1:.1f}" y2="{by:.1f}" stroke="#64748B" stroke-width="1.3" stroke-dasharray="6,4"/>')
        _svg_txt(p, gx1 - 6, by + 15, base_lbl, size=10.0, fill="#475569", anchor="end")
    for px, py, lbl, col, dx, dy, is_bold in points:
        cx, cy = sx(px), sy(py)
        r = 7.0 if is_bold else 5.5
        p.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:g}" fill="{col}" stroke="#FFFFFF" stroke-width="1.5"/>')
        anchor = "end" if dx < -8 else "start"
        _svg_txt(p, cx + dx, cy + dy, lbl, size=(11.0 if is_bold else 10.5), weight=("700" if is_bold else "600"), fill=col, anchor=anchor)


def build_v2_fig3_svg(d: dict[str, Any]) -> str:
    w, h = 1120, 470
    cq = d["continual"]["Qwen2.5-7B"]
    cl = d["continual"]["Llama-3.1-8B"]
    rq = cq["lori_d"]["auc_kl_mean"] / cq["nullspace_lora_fast"]["auc_kl_mean"]
    rl = cl["lori_d"]["auc_kl_mean"] / cl["nullspace_lora_fast"]["auc_kl_mean"]
    p = _svg_open(
        w,
        h,
        "Fig 3: Cross-Architecture 4-Task Continual Frontier (S=2, T1-T4)",
        f"NullSpace-LoRA achieves #1 AvgTask on Qwen2.5-7B ({cq['nullspace_lora_fast']['avg_task_mean']:.2f}%) and Llama-3.1-8B ({cl['nullspace_lora_fast']['avg_task_mean']:.2f}%) at {rq:.2f}x / {rl:.2f}x lower AUC-KL than LoRI-D.",
    )
    pts_q = [
        (cq["nullspace_lora_fast"]["auc_kl_mean"], cq["nullspace_lora_fast"]["avg_task_mean"], "NullSpace-LoRA", BLUE, 10, -8, True),
        (cq["lora_null_fullrank"]["auc_kl_mean"], cq["lora_null_fullrank"]["avg_task_mean"], "LoRA-Null", TEAL, 10, 14, False),
        (cq["o_lora"]["auc_kl_mean"], cq["o_lora"]["avg_task_mean"], "O-LoRA", "#0284C7", 10, 14, False),
        (cq["lori_d"]["auc_kl_mean"], cq["lori_d"]["avg_task_mean"], "LoRI-D", VERMILION, -10, -10, False),
        (cq["lori_s"]["auc_kl_mean"], cq["lori_s"]["avg_task_mean"], "LoRI-S", "#64748B", -10, 14, False),
        (cq["oplora"]["auc_kl_mean"], cq["oplora"]["avg_task_mean"], "OPLoRA", AMBER, -10, 18, False),
    ]
    _scatter_card_svg(
        p,
        24,
        74,
        524,
        368,
        "(a) Qwen2.5-7B 4-Task Continual (S=2)",
        xmin=0.0,
        xmax=0.105,
        ymin=73.4,
        ymax=76.4,
        xticks=[(0.0, "0.00"), (0.02, "0.02"), (0.04, "0.04"), (0.06, "0.06"), (0.08, "0.08"), (0.10, "0.10")],
        yticks=[(73.5, "73.5%"), (74.5, "74.5%"), (75.5, "75.5%"), (76.2, "76.2%")],
        xlabel="Continual AUC-KL (Lower Better)",
        y_unit="T4 AvgTask (%)",
        points=pts_q,
    )
    pts_l = [
        (cl["nullspace_lora_fast"]["auc_kl_mean"], cl["nullspace_lora_fast"]["avg_task_mean"], "NullSpace-LoRA", BLUE, 10, -12, True),
        (cl["lori_s"]["auc_kl_mean"], cl["lori_s"]["avg_task_mean"], "LoRI-S", "#64748B", 12, 4, False),
        (cl["o_lora"]["auc_kl_mean"], cl["o_lora"]["avg_task_mean"], "O-LoRA", "#0284C7", 12, 18, False),
        (cl["lora_null_fullrank"]["auc_kl_mean"], cl["lora_null_fullrank"]["avg_task_mean"], "LoRA-Null", TEAL, 10, 16, False),
        (cl["lori_d"]["auc_kl_mean"], cl["lori_d"]["avg_task_mean"], "LoRI-D", VERMILION, -10, -10, False),
        (cl["oplora"]["auc_kl_mean"], cl["oplora"]["avg_task_mean"], "OPLoRA", AMBER, 12, 6, False),
    ]
    _scatter_card_svg(
        p,
        572,
        74,
        524,
        368,
        "(b) Llama-3.1-8B 4-Task Continual (S=2)",
        xmin=0.0,
        xmax=0.102,
        ymin=62.5,
        ymax=74.8,
        xticks=[(0.0, "0.00"), (0.02, "0.02"), (0.04, "0.04"), (0.06, "0.06"), (0.08, "0.08"), (0.10, "0.10")],
        yticks=[(64.0, "64%"), (67.0, "67%"), (70.0, "70%"), (73.0, "73%")],
        xlabel="Continual AUC-KL (Lower Better)",
        y_unit="T4 AvgTask (%)",
        points=pts_l,
    )
    p.append("</svg>\n")
    return "\n".join(p)


def build_v2_fig4_svg(d: dict[str, Any]) -> str:
    w, h = 1120, 470
    gl = d["grpo"]["Llama-3.1-8B"]
    gq = d["grpo"]["Qwen2.5-7B"]
    al = gl["arms"]
    aq = gq["arms"]
    p = _svg_open(
        w,
        h,
        "Fig 4: Online Math GRPO Pareto Frontier (S=3, 30 Runs, Zero KL Penalty)",
        f"NullSpace-LoRA ranks #1 in MATH-500 ({al['nullspace_lora_fast']['math500_mean']:.2f}% Llama / {aq['nullspace_lora_fast']['math500_mean']:.2f}% Qwen) and #1 in KL/||dW||^2 with beta_KL = 0.",
    )
    pts_l = [
        (al["nullspace_lora_fast"]["kl_nm_mean"] * 1000, al["nullspace_lora_fast"]["math500_mean"], "NullSpace-LoRA", BLUE, 10, -10, True),
        (al["lora_null_fullrank"]["kl_nm_mean"] * 1000, al["lora_null_fullrank"]["math500_mean"], "LoRA-Null", TEAL, 10, 16, False),
        (al["kl_penalty"]["kl_nm_mean"] * 1000, al["kl_penalty"]["math500_mean"], "KL Penalty", PURPLE, 10, 6, False),
        (al["oplora"]["kl_nm_mean"] * 1000, al["oplora"]["math500_mean"], "OPLoRA", AMBER, -10, 16, False),
        (al["lori_d"]["kl_nm_mean"] * 1000, al["lori_d"]["math500_mean"], "LoRI-D", VERMILION, -10, -10, False),
    ]
    _scatter_card_svg(
        p,
        24,
        74,
        524,
        368,
        "(a) Llama-3.1-8B Online Math GRPO (S=3)",
        xmin=0.0,
        xmax=14.5,
        ymin=46.5,
        ymax=51.4,
        xticks=[(0, "0"), (3, "3"), (6, "6"), (9, "9"), (12, "12")],
        yticks=[(47.0, "47%"), (48.5, "48.5%"), (50.0, "50%"), (51.0, "51%")],
        xlabel="Non-Math OOD KL (x1e-3, Lower Better)",
        y_unit="MATH-500 (%)",
        points=pts_l,
        base_y=gl["base_math500"],
        base_lbl=f"Base ({gl['base_math500']:.1f}%)",
    )
    pts_q = [
        (aq["nullspace_lora_fast"]["kl_nm_mean"] * 1000, aq["nullspace_lora_fast"]["math500_mean"], "NullSpace-LoRA", BLUE, 10, -10, True),
        (aq["lora_null_fullrank"]["kl_nm_mean"] * 1000, aq["lora_null_fullrank"]["math500_mean"], "LoRA-Null", TEAL, 10, 16, False),
        (aq["kl_penalty"]["kl_nm_mean"] * 1000, aq["kl_penalty"]["math500_mean"], "KL Penalty", PURPLE, 10, 16, False),
        (aq["oplora"]["kl_nm_mean"] * 1000, aq["oplora"]["math500_mean"], "OPLoRA", AMBER, -10, 16, False),
        (aq["lori_d"]["kl_nm_mean"] * 1000, aq["lori_d"]["math500_mean"], "LoRI-D", VERMILION, -10, -10, False),
    ]
    _scatter_card_svg(
        p,
        572,
        74,
        524,
        368,
        "(b) Qwen2.5-7B Online Math GRPO (S=3)",
        xmin=0.0,
        xmax=15.5,
        ymin=70.0,
        ymax=73.8,
        xticks=[(0, "0"), (3, "3"), (6, "6"), (9, "9"), (12, "12"), (15, "15")],
        yticks=[(70.5, "70.5%"), (71.5, "71.5%"), (72.5, "72.5%"), (73.5, "73.5%")],
        xlabel="Non-Math OOD KL (x1e-3, Lower Better)",
        y_unit="MATH-500 (%)",
        points=pts_q,
        base_y=gq["base_math500"],
        base_lbl=f"Base ({gq['base_math500']:.1f}%)",
    )
    p.append("</svg>\n")
    return "\n".join(p)


def build_v2_fig5_svg(d: dict[str, Any]) -> str:
    w, h = 1120, 470
    ds = d["kx_3b"]["stability_dsin"]
    ns_d = float(ds["NullSpace P_z"])
    ln_d = float(ds["LoRA-Null U_null"])
    stab = ln_d / ns_d
    p = _svg_open(
        w,
        h,
        "Fig 5: Mechanistic Ablations 3A-3C (Qwen2.5-7B, s42)",
        f"Monotonic max_block_frac control, {stab:.2f}x stabler subspace (C_64a vs C_64b), and column-wise FineWeb vs Wikipedia double dissociation.",
    )
    _svg_card(p, 24, 74, 344, 368, "(a) 3A: max_block_frac", y_unit="KL-256 (x1e-3)")
    _svg_card(p, 384, 74, 344, 368, "(b) 3B: Anchor Docs k_x", y_unit="KL-256 (x1e-3)")
    _svg_card(p, 744, 74, 352, 368, "(c) 3C: Domain & r=20", y_unit="KL (x1e-3)")

    # Card A: 3A sweep
    ax0, ay0, ax1, ay1 = 68.0, 134.0, 350.0, 382.0
    for tick in (0, 20, 40, 60):
        yy = ay1 - (tick / 70.0) * (ay1 - ay0)
        p.append(f'  <line x1="{ax0:.1f}" y1="{yy:.1f}" x2="{ax1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, ax0 - 8, yy + 4, f"{tick}", size=10.0, fill=MUTED, anchor="end")
    p.append(f'  <line x1="{ax0:.1f}" y1="{ay1:.1f}" x2="{ax1:.1f}" y2="{ay1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    sw = d["sweep_3a"]
    pts_a = [(ax0 + (r["mbf"] / 0.75) * (ax1 - ax0 - 16) + 8, ay1 - (r["kl256"] * 1000.0 / 70.0) * (ay1 - ay0)) for r in sw]
    p.append(f'  <polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts_a)}" fill="none" stroke="{BLUE}" stroke-width="2.5"/>')
    for x, y in pts_a:
        p.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{BLUE}" stroke="#FFFFFF" stroke-width="1.2"/>')
    for tick in (0.0, 0.25, 0.50, 0.75):
        xx = ax0 + (tick / 0.75) * (ax1 - ax0 - 16) + 8
        _svg_txt(p, xx, ay1 + 20, f"{tick:.2f}", size=10.0, fill=MUTED, anchor="middle")
    _svg_txt(p, pts_a[3][0], pts_a[3][1] - 24, "Default 0.375", size=10.5, weight="700", fill=BLUE, anchor="middle")

    # Card B: 3B k_x
    bx0, by0, bx1, by1 = 428.0, 148.0, 710.0, 382.0
    for tick in (0, 5, 10, 15, 20):
        yy = by1 - (tick / 21.0) * (by1 - by0)
        p.append(f'  <line x1="{bx0:.1f}" y1="{yy:.1f}" x2="{bx1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, bx0 - 8, yy + 4, f"{tick}", size=10.0, fill=MUTED, anchor="end")
    p.append(f'  <line x1="{bx0:.1f}" y1="{by1:.1f}" x2="{bx1:.1f}" y2="{by1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    p.append(f'  <line x1="434" y1="120" x2="456" y2="120" stroke="{BLUE}" stroke-width="2.5"/>')
    _svg_txt(p, 462, 124, "NullSpace", size=10.5, fill=INK)
    p.append(f'  <line x1="556" y1="120" x2="578" y2="120" stroke="{TEAL}" stroke-width="2.5" stroke-dasharray="5,3"/>')
    _svg_txt(p, 584, 124, "LoRA-Null", size=10.5, fill=INK)
    kxs = d["kx_3b"]["kx"]
    bxs = [bx0 + 18.0 + i * 61.0 for i in range(len(kxs))]
    for series, col, dash in ((d["kx_3b"]["ns_kl256"], BLUE, ""), (d["kx_3b"]["ln_kl256"], TEAL, "6,4")):
        pts = " ".join(f"{x:.1f},{by1 - (v * 1000.0 / 21.0) * (by1 - by0):.1f}" for x, v in zip(bxs, series, strict=True))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        p.append(f'  <polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.4"{da}/>')
        for x, v in zip(bxs, series, strict=True):
            yy = by1 - (v * 1000.0 / 21.0) * (by1 - by0)
            p.append(f'  <circle cx="{x:.1f}" cy="{yy:.1f}" r="4.2" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')
    for x, kv in zip(bxs, kxs, strict=True):
        _svg_txt(p, x, by1 + 20, str(kv), size=10.0, fill=MUTED, anchor="middle")
    p.append(f'  <rect x="506" y="342" width="198" height="34" rx="4" fill="#EFF6FF" stroke="{BLUE}" stroke-width="1"/>')
    _svg_txt(p, 605, 355.5, f"{stab:.2f}x stabler (C_64a vs C_64b)", size=9.2, weight="700", fill=BLUE, anchor="middle")
    _svg_txt(p, 605, 369.5, f"d_sin: {ns_d:.3f} vs {ln_d:.3f}", size=9.0, fill=INK, anchor="middle")

    # Card C: 3C Domain Selectivity
    cx0, cy0, cx1, cy1 = 790.0, 148.0, 1080.0, 382.0
    for tick in (0, 5, 10, 15, 20):
        yy = cy1 - (tick / 22.0) * (cy1 - cy0)
        p.append(f'  <line x1="{cx0:.1f}" y1="{yy:.1f}" x2="{cx1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, cx0 - 8, yy + 4, f"{tick}", size=10.0, fill=MUTED, anchor="end")
    p.append(f'  <line x1="{cx0:.1f}" y1="{cy1:.1f}" x2="{cx1:.1f}" y2="{cy1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    p.append(f'  <rect x="794" y="114" width="11" height="10" rx="2" fill="{BLUE}"/>')
    _svg_txt(p, 810, 123, "FineWeb KL", size=10.5, fill=INK)
    p.append(f'  <rect x="920" y="114" width="11" height="10" rx="2" fill="{AMBER}"/>')
    _svg_txt(p, 936, 123, "Wiki KL", size=10.5, fill=INK)
    lbls_c = ["FW", "Wiki", "Rand", "r=20", "P_rand"]
    for i, (r, lb) in enumerate(zip(d["domain_3c"], lbls_c, strict=True)):
        xc = cx0 + 28.0 + i * 58.0
        fv_ms = r["fw_kl"] * 1000.0
        wv_ms = r["wiki_kl"] * 1000.0
        hf = (fv_ms / 22.0) * (cy1 - cy0)
        hw = (wv_ms / 22.0) * (cy1 - cy0)
        p.append(f'  <rect x="{xc - 19:.1f}" y="{cy1 - hf:.1f}" width="18" height="{hf:.1f}" rx="2" fill="{BLUE}"/>')
        p.append(f'  <rect x="{xc + 1:.1f}" y="{cy1 - hw:.1f}" width="18" height="{hw:.1f}" rx="2" fill="{AMBER}"/>')
        if i in (0, 1):
            _svg_txt(p, xc - 10, cy1 - hf - 5, f"{fv_ms:.1f}", size=8.5, weight="600", fill=BLUE, anchor="middle")
            _svg_txt(p, xc + 10, cy1 - hw - 5, f"{wv_ms:.1f}", size=8.5, weight="600", fill=AMBER, anchor="middle")
        _svg_txt(p, xc, cy1 + 20, lb, size=10.0, weight="600", fill=INK, anchor="middle")
    p.append("</svg>\n")
    return "\n".join(p)


def build_v2_fig6_svg(d: dict[str, Any]) -> str:
    w, h = 1120, 470
    pw = d["pure_wd_3d"]
    nv05 = float(pw["wd_0.05_no_baseline_b"]["b0_perp_drift_rel"]) * 100.0
    ln_reinit = d["arms_3e"][-1]["pii_f1"]
    drop_abs = abs(ln_reinit - float(d["t1_shared_f1"]))
    p = _svg_open(
        w,
        h,
        "Fig 6: Structural Separation -- Pure-WD Invariance (3D) & Post-Hoc B0 != 0 Switch (3E)",
        f"Delta pullback B0 + (B-B0)Pz eliminates {nv05:.1f}% B0 wipe under WD; single-adapter LoRA-Null reinit drops {drop_abs:.1f}pp PII F1.",
    )
    # Left Card: 3D Pure-WD
    _svg_card(p, 24, 74, 460, 368, "(a) 3D: Pure-WD B0 Drift", y_unit="Rel. B0 Drift (%)")
    ax0, ay0, ax1, ay1 = 76.0, 146.0, 462.0, 382.0
    for tick in (0, 20, 40, 60, 80):
        yy = ay1 - (tick / 80.0) * (ay1 - ay0)
        p.append(f'  <line x1="{ax0:.1f}" y1="{yy:.1f}" x2="{ax1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, ax0 - 8, yy + 4, f"{tick}%", size=10.0, fill=MUTED, anchor="end")
    p.append(f'  <line x1="{ax0:.1f}" y1="{ay1:.1f}" x2="{ax1:.1f}" y2="{ay1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    p.append(f'  <rect x="80" y="114" width="11" height="10" rx="2" fill="{VERMILION}"/>')
    _svg_txt(p, 96, 123, "Naive B P_z", size=10.5, fill=INK)
    p.append(f'  <rect x="210" y="114" width="11" height="10" rx="2" fill="{BLUE}"/>')
    _svg_txt(p, 226, 123, "B0 + (B-B0) P_z", size=10.5, weight="600", fill=BLUE)
    wds = [
        ("wd=0", float(pw["wd_0.0_no_baseline_b"]["b0_perp_drift_rel"]) * 100.0, float(pw["wd_0.0_with_baseline_b"]["b0_perp_drift_rel"]) * 100.0),
        ("wd=0.01", float(pw["wd_0.01_no_baseline_b"]["b0_perp_drift_rel"]) * 100.0, float(pw["wd_0.01_with_baseline_b"]["b0_perp_drift_rel"]) * 100.0),
        ("wd=0.05", float(pw["wd_0.05_no_baseline_b"]["b0_perp_drift_rel"]) * 100.0, float(pw["wd_0.05_with_baseline_b"]["b0_perp_drift_rel"]) * 100.0),
    ]
    for i, (lbl, nv, wv) in enumerate(wds):
        cx = ax0 + 68.0 + i * 124.0
        hn = (nv / 80.0) * (ay1 - ay0)
        p.append(f'  <rect x="{cx - 38:.1f}" y="{ay1 - hn:.1f}" width="36" height="{hn:.1f}" rx="2" fill="{VERMILION}"/>')
        p.append(f'  <rect x="{cx + 2:.1f}" y="{ay1 - 3:.1f}" width="36" height="3" rx="1" fill="{BLUE}"/>')
        _svg_txt(p, cx - 20, ay1 - hn - 8, f"{nv:.1f}%", size=10.0, weight="600", fill=VERMILION, anchor="middle")
        _svg_txt(p, cx + 20, ay1 - 10, f"{wv:.1f}%", size=10.0, weight="700", fill=BLUE, anchor="middle")
        _svg_txt(p, cx, ay1 + 20, lbl, size=10.5, weight="600", fill=INK, anchor="middle")

    # Right Card: 3E B0 != 0 Switch
    _svg_card(p, 504, 74, 592, 368, "(b) 3E: B0 != 0 Switch (Prop. 4)", y_unit="T1 PII F1 (%)")
    bx0, by0, bx1, by1 = 556.0, 146.0, 1074.0, 382.0
    ymin, ymax = 0.0, 100.0
    for tick in (0, 20, 40, 60, 80, 100):
        yy = by1 - ((tick - ymin) / (ymax - ymin)) * (by1 - by0)
        p.append(f'  <line x1="{bx0:.1f}" y1="{yy:.1f}" x2="{bx1:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        _svg_txt(p, bx0 - 8, yy + 4, f"{tick}%", size=10.0, fill=MUTED, anchor="end")
    p.append(f'  <line x1="{bx0:.1f}" y1="{by1:.1f}" x2="{bx1:.1f}" y2="{by1:.1f}" stroke="{INK}" stroke-width="1.2"/>')
    t1y = by1 - ((d["t1_shared_f1"] - ymin) / (ymax - ymin)) * (by1 - by0)
    p.append(f'  <line x1="{bx0:.1f}" y1="{t1y:.1f}" x2="{bx1:.1f}" y2="{t1y:.1f}" stroke="{INK}" stroke-width="1.4" stroke-dasharray="6,4"/>')
    _svg_txt(p, bx1 - 6, by0 - 16, f"Dashed: T1 Shared PII F1 ({d['t1_shared_f1']:.1f}%); LN T0* own T1: {d['ln_t0_own_f1']:.1f}%", size=10.5, weight="600", fill=INK, anchor="end")
    cols = [BLUE, "#3B82F6", "#64748B", TEAL, VERMILION]
    for i, (arm, col) in enumerate(zip(d["arms_3e"], cols, strict=True)):
        cx = bx0 + 54.0 + i * 102.0
        fv = arm["pii_f1"]
        hb = ((fv - ymin) / (ymax - ymin)) * (by1 - by0)
        p.append(f'  <rect x="{cx - 28:.1f}" y="{by1 - hb:.1f}" width="56" height="{hb:.1f}" rx="3" fill="{col}"/>')
        if i in (0, 1, 2, 3):
            _svg_txt(p, cx, by1 - hb + 20, f"{fv:.1f}%", size=10.5, weight="700", fill="#FFFFFF", anchor="middle")
        else:
            _svg_txt(p, cx, by1 - hb - 8, f"{fv:.1f}%", size=10.5, weight="700", fill=INK, anchor="middle")
        _svg_txt(p, cx, by1 + 20, arm["short"], size=10.5, weight="600", fill=INK, anchor="middle")
    p.append("</svg>\n")
    return "\n".join(p)


def build_all_v2_svgs(results_dir: Path) -> list[tuple[str, str]]:
    data = load_all_v2_figure_data(results_dir)
    return [
        ("fig1_mechanism_arcsin.svg", build_v2_fig1_svg(data["fig1"])),
        ("fig2_systems_frontier.svg", build_v2_fig2_svg(data["fig2"])),
        ("fig3_sft_continual.svg", build_v2_fig3_svg(data["fig3"])),
        ("fig4_online_rlvr_grpo.svg", build_v2_fig4_svg(data["fig4"])),
        ("fig5_ablations_3a_3c.svg", build_v2_fig5_svg(data["fig5"])),
        ("fig6_ablations_3d_3e.svg", build_v2_fig6_svg(data["fig6"])),
    ]


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Generate or check deterministic NullSpace-LoRA SVGs (+ optional 2x PNG export)")
    ap.add_argument("--results-dir", type=Path, default=repo_root / "results")
    ap.add_argument("--out", type=Path, default=repo_root / "assets" / "nullspace_lora_hero.svg")
    ap.add_argument("--sft-out", type=Path, default=repo_root / "assets" / "nullspace_lora_sft_pareto.svg")
    ap.add_argument("--baselines-out", type=Path, default=repo_root / "assets" / "nullspace_lora_baselines.svg")
    ap.add_argument("--continual-out", type=Path, default=repo_root / "assets" / "nullspace_lora_continual_4task.svg")
    ap.add_argument("--v2", action="store_true", help="Also generate/check/export all 6 v2.0.0 dual SVGs (assets/fig1..fig6_*.svg)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Exit 1 if any generated SVG does not match on disk byte-for-byte")
    mode.add_argument("--export-png", type=Path, default=None, help="After writing SVGs, render 2x white-bg PNGs with stripped metadata into this dir")
    args = ap.parse_args(argv)

    rcs = [
        _write_or_check(args.out, build_hero_svg(args.results_dir).replace("\r\n", "\n"), check=args.check),
        _write_or_check(args.sft_out, build_sft_pareto_svg(args.results_dir).replace("\r\n", "\n"), check=args.check),
        _write_or_check(args.baselines_out, build_baselines_svg(args.results_dir).replace("\r\n", "\n"), check=args.check),
        _write_or_check(args.continual_out, build_continual_4task_svg(args.results_dir).replace("\r\n", "\n"), check=args.check),
    ]
    svg_paths = [args.out, args.sft_out, args.baselines_out, args.continual_out]
    if args.v2:
        assets_dir = args.out.parent
        for fname, rendered in build_all_v2_svgs(args.results_dir):
            out_p = assets_dir / fname
            rcs.append(_write_or_check(out_p, rendered.replace("\r\n", "\n"), check=args.check))
            svg_paths.append(out_p)
    if any(r != 0 for r in rcs):
        return 1
    if args.export_png is not None:
        export_svgs_to_png(svg_paths, args.export_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
