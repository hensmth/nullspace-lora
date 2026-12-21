"""Deterministic stdlib-only SVG generator for the NullSpace-LoRA hero chart."""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

BLUE = "#0072B2"
VERMILION = "#D55E00"
INK = "#0F172A"
MUTED = "#475569"
GRID = "#E2E8F0"
CARD_BG = "#FFFFFF"
CARD_BORDER = "#D0D7DE"
SKIP_SHADE = "#FFF4ED"
SKIP_BORDER = "#FDBA74"
PILL_BG = "#EFF6FF"
PILL_BORDER = "#93C5FD"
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


def _extract_metrics(results_dir: Path) -> dict[str, Any]:
    full_led = _load_jsonl(results_dir / "mlx_full_seed42" / "ledger.jsonl")
    noaf_led = _load_jsonl(results_dir / "mlx_no_arm_f_seed42" / "ledger.jsonl")
    probe = _load_json(results_dir / "cross_dist_probe_v134.json")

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

    milestone_wins: list[int] = []
    milestone_ns: list[int] = []
    milestone_ts: list[float] = []
    for fr, nr in zip(full_rds, noaf_rds, strict=True):
        pf = [float(x) for x in fr["anchor_retention"]["per_anchor_kl"]]
        pn = [float(x) for x in nr["anchor_retention"]["per_anchor_kl"]]
        w, n, t_val = _paired_t_and_wins(pf, pn)
        milestone_wins.append(w)
        milestone_ns.append(n)
        milestone_ts.append(t_val)

    m4_f, m4_n = full_kls[-1], noaf_kls[-1]
    numina_ratio = m4_n / max(m4_f, 1e-12)
    numina_red = 100.0 * (1.0 - m4_f / max(m4_n, 1e-12))

    p_math = probe["hf_math500_64"]
    p_prose = probe["nonmath_stdlib_prose_64"]
    bars = [
        {
            "label1": "Disjoint Numina",
            "label2": "anchors [64:128]",
            "full": m4_f,
            "noaf": m4_n,
            "ratio": numina_ratio,
            "red": numina_red,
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

    pz_path = results_dir / "mlx_full_seed42" / "arm_f_pz_gen0.safetensors"
    pz_kb = int(round(pz_path.stat().st_size / 1000.0))
    overhead_pct = 100.0 * (full_wall / max(noaf_wall, 1e-9) - 1.0)
    seed = int(full_rds[0].get("seed", 42))

    if full_sk > 0:
        sr = noaf_sk / float(full_sk)
        skip_ratio_lbl = f"{int(round(sr))}x fewer" if abs(sr - round(sr)) < 1e-6 else f"{sr:.1f}x fewer"
    else:
        skip_ratio_lbl = "0 skips"

    min_bar_wins = min(b["wins"] for b in bars)
    bar_n = bars[0]["n"]
    sign_p = sum(math.comb(bar_n, k) for k in range(min_bar_wins, bar_n + 1)) / float(2**bar_n)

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
        "min_ratio": min(b["ratio"] for b in bars),
        "max_ratio": max(b["ratio"] for b in bars),
        "min_bar_wins": min_bar_wins,
        "bar_n": bar_n,
        "sign_p": sign_p,
        "bars": bars,
    }


def _el(parent: ET.Element, tag: str, attrib: dict[str, str] | None = None, text: str | None = None) -> ET.Element:
    node = ET.SubElement(parent, tag, attrib or {})
    if text is not None:
        node.text = text
    return node


def build_hero_svg(results_dir: Path) -> str:
    m = _extract_metrics(results_dir)
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": "0 0 1120 470",
            "width": "1120",
            "height": "470",
            "role": "img",
            "aria-labelledby": "hero-title hero-desc",
        },
    )
    _el(svg, "title", {"id": "hero-title"}, "NullSpace-LoRA: Held-Out KL Drift and Online RLVR Stability")
    _el(
        svg,
        "desc",
        {"id": "hero-desc"},
        f"Dual-panel chart comparing DeepSeek-Prover-V1.5-SFT continual online RLVR with NullSpace-LoRA vs unconstrained LoRA across M0 to M{m['n_milestones'] - 1} and three {m['bar_n']}-prompt held-out distributions.",
    )

    _el(svg, "rect", {"x": "2", "y": "2", "width": "1116", "height": "466", "rx": "12", "fill": CARD_BG, "stroke": CARD_BORDER, "stroke-width": "1.5"})

    # Dedicated full-width header (title, subtitle, and own legend row with zero collision/clipping)
    _el(
        svg,
        "text",
        {"x": "28", "y": "32", "fill": INK, "font-family": FONT_SANS, "font-size": "16.5", "font-weight": "700"},
        f"NullSpace-LoRA Cuts Held-Out KL Drift {m['min_ratio']:.1f}x-{m['max_ratio']:.1f}x & Stabilizes Online RLVR",
    )
    _el(
        svg,
        "text",
        {"x": "28", "y": "52", "fill": MUTED, "font-family": FONT_SANS, "font-size": "11.5"},
        f"Paired MLX BF16 seed-{m['seed']} runs (DeepSeek-Prover-V1.5-SFT, frozen lora_A, {m['pz_kb']} KB P_z cache; {m['overhead_pct']:+.2f}% M0-M{m['n_milestones'] - 1} overhead)",
    )

    # Dedicated legend row at y=72 (shifted x=296..328 for +34.4px clearance between labels)
    _el(svg, "line", {"x1": "28", "y1": "68", "x2": "52", "y2": "68", "stroke": BLUE, "stroke-width": "3", "stroke-linecap": "round"})
    _el(svg, "circle", {"cx": "40", "cy": "68", "r": "4", "fill": BLUE})
    _el(svg, "text", {"x": "60", "y": "72", "fill": INK, "font-family": FONT_SANS, "font-size": "12", "font-weight": "600"}, "NullSpace-LoRA (Arm-F, full)")

    _el(svg, "line", {"x1": "296", "y1": "68", "x2": "320", "y2": "68", "stroke": VERMILION, "stroke-width": "3", "stroke-linecap": "round"})
    _el(svg, "circle", {"cx": "308", "cy": "68", "r": "4", "fill": VERMILION})
    _el(svg, "text", {"x": "328", "y": "72", "fill": INK, "font-family": FONT_SANS, "font-size": "12", "font-weight": "600"}, "Unconstrained LoRA (no_arm_f)")

    _el(svg, "line", {"x1": "20", "y1": "86", "x2": "1100", "y2": "86", "stroke": GRID, "stroke-width": "1"})
    _el(svg, "line", {"x1": "564", "y1": "96", "x2": "564", "y2": "434", "stroke": GRID, "stroke-width": "1"})

    # ---------------- LEFT PANEL: gen-0 -> M4 Trajectory ----------------
    _el(
        svg,
        "text",
        {"x": "28", "y": "108", "fill": INK, "font-family": FONT_SANS, "font-size": "13.5", "font-weight": "700"},
        f"A. Online RLVR Anchor KL Trajectory (gen-0 to M{m['n_milestones'] - 1})",
    )
    _el(
        svg,
        "text",
        {"x": "28", "y": "125", "fill": MUTED, "font-family": FONT_SANS, "font-size": "11"},
        "Disjoint held-out Numina anchors [64:128] (nats, lower is better)",
    )

    lx0, lx1, ly0, ly1 = 76.0, 506.0, 146.0, 382.0
    max_kl_l = max(max(m["full_kls"]), max(m["noaf_kls"]), 0.001)
    y_max_l = max(0.060, math.ceil((max_kl_l * 1.15) / 0.015) * 0.015)
    n_pts = len(m["full_kls"])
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

    pts_n = " ".join(f"{x:.1f},{_yl(v):.1f}" for x, v in zip(xs_l, m["noaf_kls"], strict=True))
    pts_f = " ".join(f"{x:.1f},{_yl(v):.1f}" for x, v in zip(xs_l, m["full_kls"], strict=True))
    _el(svg, "polyline", {"points": pts_n, "fill": "none", "stroke": VERMILION, "stroke-width": "2.8", "stroke-linejoin": "round", "stroke-linecap": "round"})
    _el(svg, "polyline", {"points": pts_f, "fill": "none", "stroke": BLUE, "stroke-width": "2.8", "stroke-linejoin": "round", "stroke-linecap": "round"})

    for x, vf, vn in zip(xs_l, m["full_kls"], m["noaf_kls"], strict=True):
        _el(svg, "circle", {"cx": f"{x:.1f}", "cy": f"{_yl(vn):.1f}", "r": "4", "fill": VERMILION, "stroke": CARD_BG, "stroke-width": "1.2"})
        _el(svg, "circle", {"cx": f"{x:.1f}", "cy": f"{_yl(vf):.1f}", "r": "4", "fill": BLUE, "stroke": CARD_BG, "stroke-width": "1.2"})

    yn4, yf4 = _yl(m["noaf_kls"][-1]), _yl(m["full_kls"][-1])
    _el(svg, "text", {"x": f"{xs_l[-1] - 6.0:.1f}", "y": f"{yn4 - 9.0:.1f}", "text-anchor": "end", "fill": VERMILION, "font-family": FONT_MONO, "font-size": "10.5", "font-weight": "700"}, f"{m['noaf_kls'][-1]:.4f}")
    _el(svg, "text", {"x": f"{xs_l[-1] - 6.0:.1f}", "y": f"{yf4 + 16.0:.1f}", "text-anchor": "end", "fill": BLUE, "font-family": FONT_MONO, "font-size": "10.5", "font-weight": "700"}, f"{m['full_kls'][-1]:.4f}")

    bx = xs_l[-1] + 12.0
    _el(svg, "path", {"d": f"M {bx - 4.0:.1f} {yn4:.1f} H {bx:.1f} V {yf4:.1f} H {bx - 4.0:.1f}", "fill": "none", "stroke": BLUE, "stroke-width": "1.6"})
    ymid = (yn4 + yf4) / 2.0
    _el(svg, "rect", {"x": f"{bx - 90.0:.1f}", "y": f"{ymid - 16.0:.1f}", "width": "86", "height": "32", "rx": "6", "fill": PILL_BG, "stroke": PILL_BORDER, "stroke-width": "1"})
    b0 = m["bars"][0]
    _el(svg, "text", {"x": f"{bx - 47.0:.1f}", "y": f"{ymid - 2.5:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "10.5", "font-weight": "700"}, f"{b0['ratio']:.2f}x")
    _el(svg, "text", {"x": f"{bx - 47.0:.1f}", "y": f"{ymid + 11.5:.1f}", "text-anchor": "middle", "fill": INK, "font-family": FONT_MONO, "font-size": "9.5"}, f"(-{b0['red']:.1f}%)")

    # Open-canvas KL-breaker skips callout box (aligned 14-char prefixes -> huge right inner padding)
    _el(svg, "rect", {"x": "84", "y": "152", "width": "288", "height": "62", "rx": "6", "fill": CARD_BG, "stroke": SKIP_BORDER, "stroke-width": "1"})
    _el(svg, "text", {"x": "94", "y": "169", "fill": INK, "font-family": FONT_SANS, "font-size": "10.5", "font-weight": "700"}, f"KL-breaker skips ({m['n_total']} micro-iters):")
    _el(
        svg,
        "text",
        {"x": "94", "y": "186", "fill": VERMILION, "font-family": FONT_MONO, "font-size": "9.5"},
        f"Unconstrained: {m['noaf_sk']}/{m['n_total']} ({m['noaf_sk34']}/{m['n_m34']} M3-M4; {m['noaf_acc']}/{m['n_total']} kept)",
    )
    _el(
        svg,
        "text",
        {"x": "94", "y": "203", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.5"},
        f"NullSpace:     {m['full_sk']}/{m['n_total']} ({m['skip_ratio_lbl']}; {m['full_acc']}/{m['n_total']} kept)",
    )

    _el(
        svg,
        "text",
        {"x": "28", "y": "426", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10.5"},
        f"All {m['n_milestones']} milestones (M0..M{m['n_milestones'] - 1}) win {m['min_milestone_wins']}/{m['anchor_n']} paired anchors (t = {m['t_min']:.2f}..{m['t_max']:.2f}).",
    )

    # ---------------- RIGHT PANEL: M4 Cross-Distribution Bars ----------------
    _el(
        svg,
        "text",
        {"x": "584", "y": "108", "fill": INK, "font-family": FONT_SANS, "font-size": "13.5", "font-weight": "700"},
        f"B. M{m['n_milestones'] - 1} Cross-Distribution Drift Across 3 Probe Sets",
    )
    _el(
        svg,
        "text",
        {"x": "584", "y": "125", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10.5"},
        f"Frozen M{m['n_milestones'] - 1} adapters (1 paired MLX s{m['seed']} run; {m['min_bar_wins']}/{m['bar_n']} wins each, p = {m['sign_p']:.2e})",
    )

    rx0, rx1, ry0, ry1 = 636.0, 1088.0, 146.0, 382.0
    max_kl_r = max(max(b["full"], b["noaf"]) for b in m["bars"])
    y_max_r = max(0.100, math.ceil((max_kl_r * 1.25) / 0.025) * 0.025)

    def _yr(v: float) -> float:
        return ry1 - (v / y_max_r) * (ry1 - ry0)

    for k in range(5):
        tick = y_max_r * k / 4.0
        yt = _yr(tick)
        _el(svg, "line", {"x1": f"{rx0:.1f}", "y1": f"{yt:.1f}", "x2": f"{rx1:.1f}", "y2": f"{yt:.1f}", "stroke": GRID, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{rx0 - 8.0:.1f}", "y": f"{yt + 4.0:.1f}", "text-anchor": "end", "fill": MUTED, "font-family": FONT_MONO, "font-size": "10.5"}, f"{tick:.3f}")
    _el(svg, "line", {"x1": f"{rx0:.1f}", "y1": f"{ry0:.1f}", "x2": f"{rx0:.1f}", "y2": f"{ry1:.1f}", "stroke": MUTED, "stroke-width": "1"})
    _el(svg, "line", {"x1": f"{rx0:.1f}", "y1": f"{ry1:.1f}", "x2": f"{rx1:.1f}", "y2": f"{ry1:.1f}", "stroke": MUTED, "stroke-width": "1"})

    group_centers = [712.0, 862.0, 1012.0]
    bar_w = 40.0
    gap = 12.0
    for cx, bar in zip(group_centers, m["bars"], strict=True):
        x_f = cx - bar_w - gap / 2.0
        x_n = cx + gap / 2.0
        yf = _yr(bar["full"])
        yn = _yr(bar["noaf"])
        _el(svg, "rect", {"x": f"{x_f:.1f}", "y": f"{yf:.1f}", "width": f"{bar_w:.1f}", "height": f"{(ry1 - yf):.1f}", "rx": "3", "fill": BLUE})
        _el(svg, "rect", {"x": f"{x_n:.1f}", "y": f"{yn:.1f}", "width": f"{bar_w:.1f}", "height": f"{(ry1 - yn):.1f}", "rx": "3", "fill": VERMILION})

        _el(svg, "text", {"x": f"{x_f + bar_w / 2.0:.1f}", "y": f"{yf - 6.0:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"{bar['full']:.4f}")
        _el(svg, "text", {"x": f"{x_n + bar_w / 2.0:.1f}", "y": f"{yn - 6.0:.1f}", "text-anchor": "middle", "fill": VERMILION, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"{bar['noaf']:.4f}")

        pill_y = max(ry0 + 6.0, min(yf, yn) - 43.0)
        _el(svg, "rect", {"x": f"{cx - 58.0:.1f}", "y": f"{pill_y:.1f}", "width": "116", "height": "22", "rx": "11", "fill": PILL_BG, "stroke": PILL_BORDER, "stroke-width": "1"})
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{pill_y + 14.5:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "700"}, f"{bar['ratio']:.2f}x (-{bar['red']:.1f}%)")

        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{ry1 + 17.0:.1f}", "text-anchor": "middle", "fill": INK, "font-family": FONT_SANS, "font-size": "11", "font-weight": "600"}, bar["label1"])
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{ry1 + 32.0:.1f}", "text-anchor": "middle", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"}, bar["label2"])
        _el(svg, "text", {"x": f"{cx:.1f}", "y": f"{ry1 + 47.0:.1f}", "text-anchor": "middle", "fill": BLUE, "font-family": FONT_MONO, "font-size": "9.5", "font-weight": "600"}, f"{bar['wins']}/{bar['n']} wins")

    _el(svg, "line", {"x1": "20", "y1": "444", "x2": "1100", "y2": "444", "stroke": GRID, "stroke-width": "1"})
    _el(
        svg,
        "text",
        {"x": "28", "y": "458", "fill": MUTED, "font-family": FONT_SANS, "font-size": "10"},
        "Generated deterministically from results/ via scripts/generate_hero_chart.py (all metrics computed dynamically; zero hardcoded values).",
    )

    ET.indent(svg, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(svg, encoding="unicode") + "\n"


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Generate or check assets/nullspace_lora_hero.svg from audited results/")
    ap.add_argument("--results-dir", type=Path, default=repo_root / "results")
    ap.add_argument("--out", type=Path, default=repo_root / "assets" / "nullspace_lora_hero.svg")
    ap.add_argument("--check", action="store_true", help="Exit 1 if --out does not match generated SVG byte-for-byte")
    args = ap.parse_args(argv)

    rendered = build_hero_svg(args.results_dir).replace("\r\n", "\n")
    if args.check:
        if not args.out.is_file():
            print(f"[hero-chart] MISSING: {args.out}", file=sys.stderr)
            return 1
        existing = args.out.read_bytes().decode("utf-8")
        if existing != rendered:
            print(f"[hero-chart] DRIFT DETECTED: regenerate via `python scripts/generate_hero_chart.py --out {args.out}`", file=sys.stderr)
            return 1
        print(f"[hero-chart] OK (byte-exact): {args.out} ({len(rendered.encode('utf-8'))} bytes)")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(rendered.encode("utf-8"))
    print(f"[hero-chart] WROTE: {args.out} ({len(rendered.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
