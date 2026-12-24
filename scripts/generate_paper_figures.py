"""Generate or verify the 6 publication PDF figures (`5.50 in`, `pdf.fonttype=42`, deterministic metadata).

Uses lazy `matplotlib` imports so `--help` and module imports work in zero-matplotlib CPU CI environments.
"""

from __future__ import annotations

import argparse
import io
import math
import sys
from pathlib import Path
from typing import Any

if str(_REPO_ROOT := Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts._figure_data import load_all_v2_figure_data  # noqa: E402

FIGURE_FILES: tuple[str, ...] = (
    "fig1_mechanism_arcsin.pdf",
    "fig2_systems_frontier.pdf",
    "fig3_sft_continual.pdf",
    "fig4_online_rlvr_grpo.pdf",
    "fig5_ablations_3a_3c.pdf",
    "fig6_ablations_3d_3e.pdf",
)

PALETTE = {
    "ns": "#1D4ED8",
    "lori_d": "#DC2626",
    "lora_null": "#059669",
    "oplora": "#D97706",
    "kl_pen": "#7C3AED",
    "o_lora": "#0EA5E9",
    "lori_s": "#64748B",
    "ab": "#334155",
    "grid": "#E2E8F0",
    "text": "#0F172A",
}

def _bbox_overlap(a: Any, b: Any, tol: float = 0.5) -> bool:
    ix = min(a.x1, b.x1) - max(a.x0, b.x0)
    iy = min(a.y1, b.y1) - max(a.y0, b.y0)
    return ix > tol and iy > tol


def verify_mpl_layout(fig: Any, *, name: str) -> None:
    """5-filter layout gate: canvas clip, spine spill, text/legend/title/marker/bar/errorbar collisions."""
    from matplotlib.collections import PathCollection
    from matplotlib.colors import to_rgb
    from matplotlib.container import ErrorbarContainer
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.bbox

    for ax in fig.axes:
        ax_bb = ax.bbox
        xmin, xmax = sorted(ax.get_xlim())
        ymin, ymax = sorted(ax.get_ylim())
        xspan = max(abs(xmax - xmin), 1e-9)
        yspan = max(abs(ymax - ymin), 1e-9)

        # Filter 1: visible ticks strictly inside [xlim]/[ylim] + canvas-clip check
        vis_xticks = [
            lbl
            for val, lbl in zip(ax.get_xticks(), ax.get_xticklabels(), strict=False)
            if xmin - 1e-6 * xspan <= val <= xmax + 1e-6 * xspan
        ]
        vis_yticks = [
            lbl
            for val, lbl in zip(ax.get_yticks(), ax.get_yticklabels(), strict=False)
            if ymin - 1e-6 * yspan <= val <= ymax + 1e-6 * yspan
        ]
        for txt in [*ax.texts, ax.title, ax.xaxis.label, ax.yaxis.label, *vis_xticks, *vis_yticks]:
            if not txt.get_text().strip() or not txt.get_visible():
                continue
            bb = txt.get_window_extent(renderer=renderer)
            assert (
                bb.x0 >= fig_bbox.x0 - 1.5
                and bb.y0 >= fig_bbox.y0 - 1.5
                and bb.x1 <= fig_bbox.x1 + 1.5
                and bb.y1 <= fig_bbox.y1 + 1.5
            ), (
                f"{name}: clipped text {txt.get_text()!r} bbox=({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f}) "
                f"vs canvas=({fig_bbox.x1:.1f},{fig_bbox.y1:.1f})"
            )

        vis_texts: list[tuple[Any, Any]] = []
        for txt in ax.texts:
            if not txt.get_text().strip() or not txt.get_visible():
                continue
            bb = txt.get_window_extent(renderer=renderer)
            vis_texts.append((txt, bb))
            # Filter 2: spine spill on ax.texts
            assert (
                bb.x0 >= ax_bb.x0 - 0.5
                and bb.y0 >= ax_bb.y0 - 0.5
                and bb.x1 <= ax_bb.x1 + 0.5
                and bb.y1 <= ax_bb.y1 + 0.5
            ), (
                f"{name}: spine spill for {txt.get_text()!r} bbox=({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f}) "
                f"vs axes=({ax_bb.x0:.1f},{ax_bb.y0:.1f},{ax_bb.x1:.1f},{ax_bb.y1:.1f})"
            )

        # Filter 3: pairwise ax.texts + ax.texts vs legend & title
        for i in range(len(vis_texts)):
            t1, bb1 = vis_texts[i]
            for j in range(i + 1, len(vis_texts)):
                t2, bb2 = vis_texts[j]
                assert not _bbox_overlap(bb1, bb2, tol=0.5), (
                    f"{name}: text overlap {t1.get_text()!r} vs {t2.get_text()!r}"
                )
        leg = ax.get_legend()
        leg_bb = leg.get_window_extent(renderer=renderer) if (leg is not None and leg.get_visible()) else None
        title_bb = (
            ax.title.get_window_extent(renderer=renderer)
            if (ax.title.get_text().strip() and ax.title.get_visible())
            else None
        )
        for txt, bb in vis_texts:
            if leg_bb is not None:
                assert not _bbox_overlap(bb, leg_bb, tol=0.5), f"{name}: text {txt.get_text()!r} overlaps legend"
            if title_bb is not None:
                assert not _bbox_overlap(bb, title_bb, tol=0.5), f"{name}: text {txt.get_text()!r} overlaps title"

        # Filter 4: ax.texts vs scatter PathCollection markers & non-white ax.texts vs Rectangle bars
        marker_bbs: list[Any] = []
        for col in ax.collections:
            if not isinstance(col, PathCollection):
                continue
            offsets = col.get_offsets()
            sizes = col.get_sizes()
            tf = col.get_offset_transform()
            for idx_m, pt in enumerate(offsets):
                px, py = tf.transform(pt)
                sz = float(sizes[idx_m]) if idx_m < len(sizes) else (float(sizes[0]) if len(sizes) else 20.0)
                r_px = math.sqrt(max(sz, 1.0) / math.pi) * (fig.dpi / 72.0)
                marker_bbs.append(Bbox.from_bounds(px - r_px, py - r_px, 2.0 * r_px, 2.0 * r_px))
        bar_bbs = [
            patch.get_window_extent(renderer=renderer)
            for patch in ax.patches
            if isinstance(patch, Rectangle)
            and patch is not ax.patch
            and patch.get_visible()
            and abs(patch.get_width()) > 0
            and abs(patch.get_height()) > 0
        ]
        for txt, bb in vis_texts:
            for mbb in marker_bbs:
                assert not _bbox_overlap(bb, mbb, tol=0.5), f"{name}: text {txt.get_text()!r} overlaps scatter marker"
            if to_rgb(txt.get_color()) != (1.0, 1.0, 1.0):
                for bbb in bar_bbs:
                    assert not _bbox_overlap(bb, bbb, tol=0.5), f"{name}: text {txt.get_text()!r} overlaps bar"

        # Filter 5: ErrorbarContainer segments vs xlim/ylim and vs ax.texts
        for cont in ax.containers:
            if not isinstance(cont, ErrorbarContainer):
                continue
            for lc in cont.lines[2]:
                for seg in lc.get_segments():
                    if len(seg) < 2:
                        continue
                    xs_s = [float(p[0]) for p in seg]
                    ys_s = [float(p[1]) for p in seg]
                    assert (
                        min(xs_s) >= xmin - 1e-6 * xspan
                        and max(xs_s) <= xmax + 1e-6 * xspan
                        and min(ys_s) >= ymin - 1e-6 * yspan
                        and max(ys_s) <= ymax + 1e-6 * yspan
                    ), f"{name}: errorbar segment out of axes limits: {seg}"
                    disp = ax.transData.transform(seg)
                    sbb = Bbox.from_extents(
                        min(float(disp[0][0]), float(disp[1][0])) - 0.5,
                        min(float(disp[0][1]), float(disp[1][1])) - 0.5,
                        max(float(disp[0][0]), float(disp[1][0])) + 0.5,
                        max(float(disp[0][1]), float(disp[1][1])) + 0.5,
                    )
                    for txt, bb in vis_texts:
                        assert not _bbox_overlap(bb, sbb, tol=0.5), (
                            f"{name}: text {txt.get_text()!r} overlaps errorbar segment"
                        )


def _setup_mpl() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    return plt


def _fig_to_pdf_bytes(fig: Any, *, name: str) -> bytes:
    verify_mpl_layout(fig, name=name)
    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="pdf",
        metadata={"Creator": "matplotlib", "Producer": "matplotlib", "CreationDate": None},
    )
    return buf.getvalue()


def _build_fig1(plt: Any, d: dict[str, Any]) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.50, 2.30), gridspec_kw={"width_ratios": [1.02, 1.18]})
    # Panel A: Theorem 1 Arcsin Law (Empirical vs Predicted Step-1 AdamW Leak)
    labels = [m["label"] for m in d["models"]]
    emp = [m["emp_step1"] * 100.0 for m in d["models"]]
    pred = [m["pred_step1"] * 100.0 for m in d["models"]]
    x = [0.0, 1.0]
    w = 0.30
    b1 = ax1.bar([xi - w / 2 - 0.015 for xi in x], emp, width=w, color=PALETTE["lori_d"], label="Empirical Step-1")
    b2 = ax1.bar([xi + w / 2 + 0.015 for xi in x], pred, width=w, color=PALETTE["ns"], label="Thm. 1 Prediction")
    ax1.axhline(d["universal_haar"] * 100.0, color="#334155", ls="--", lw=0.9, label=f"Haar ({d['universal_haar']*100:.2f}%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.7, f"{h:.2f}%", ha="center", va="bottom", fontsize=6.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 58.0)
    ax1.set_ylabel("Off-Subspace Leak (%)")
    ax1.set_title("(a) Step-1 Arcsin Leakage", fontweight="bold", fontsize=8.0)
    ax1.grid(axis="y", color=PALETTE["grid"], lw=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper center", ncol=1, fontsize=6.0)

    # Panel B: 4-Task Cumulative Leak (Grad-Only vs Full Pullback)
    tr = d["leak_trajectory_3d"]
    tx = list(range(len(tr["tasks"])))
    ax2.plot(tx, tr["grad_only_reset"], "o--", color=PALETTE["oplora"], lw=1.4, ms=4, label="Grad-Only (Reset Opt)")
    ax2.plot(tx, tr["grad_only_persist"], "s-", color=PALETTE["lori_d"], lw=1.4, ms=4, label="Grad-Only (Persist AdamW)")
    ax2.plot(tx, tr["full_pullback"], "^-", color=PALETTE["ns"], lw=1.6, ms=4.5, label="NullSpace-LoRA (Pullback)")
    for xi, yv in zip(tx, tr["grad_only_persist"], strict=True):
        ax2.text(xi, yv - 1.4, f"{yv:.1f}%", ha="center", va="top", fontsize=6.1, color=PALETTE["lori_d"])
    exp = math.ceil(math.log10(max(max(tr["full_pullback"]), 1e-12)))
    ax2.text(
        2.35,
        1.1,
        rf"0.00% (<$\mathbf{{10^{{{exp}}}}}$%)",
        ha="center",
        va="bottom",
        fontsize=6.3,
        fontweight="bold",
        color=PALETTE["ns"],
    )
    ax2.set_xticks(tx)
    ax2.set_xticklabels(tr["tasks"])
    ax2.set_xlim(-0.28, 3.28)
    ax2.set_ylim(-1.2, 24.5)
    ax2.set_ylabel("Cum. Leak (%)", labelpad=3)
    ax2.set_title("(b) 4-Task Drift (Abl. 3D)", fontweight="bold", fontsize=8.0)
    ax2.grid(axis="y", color=PALETTE["grid"], lw=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.36), fontsize=5.9)

    fig.tight_layout(pad=0.55, w_pad=0.9)
    out = _fig_to_pdf_bytes(fig, name="fig1_mechanism_arcsin.pdf")
    plt.close(fig)
    return out


def _build_fig2(plt: Any, d: dict[str, Any]) -> bytes:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(5.50, 2.25), gridspec_kw={"width_ratios": [1.22, 0.94, 0.94]})
    # Panel A: Cold Calibration Wall Time (log scale)
    methods_a = ["NS", "OPLoRA", "LN\n($k_x$=64)", "LN\n(C=128)"]
    q_vals = [
        d["calib_sec"]["Qwen2.5-7B"]["NullSpace-LoRA"],
        d["calib_sec"]["Qwen2.5-7B"]["OPLoRA (k=128)"],
        d["calib_sec"]["Qwen2.5-7B"]["LoRA-Null (k=64)"],
        d["calib_sec"]["Qwen2.5-7B"]["LoRA-Null (C=128)"],
    ]
    l_vals = [
        d["calib_sec"]["Llama-3.1-8B"]["NullSpace-LoRA"],
        d["calib_sec"]["Llama-3.1-8B"]["OPLoRA (k=128)"],
        0.0,
        d["calib_sec"]["Llama-3.1-8B"]["LoRA-Null (C=128)"],
    ]
    xa = [0, 1, 2, 3]
    w = 0.32
    ax1.bar([i - w / 2 for i in xa], q_vals, width=w, color=PALETTE["ns"], label="Qwen2.5-7B")
    ax1.bar([i + w / 2 for i in [0, 1, 3]], [l_vals[0], l_vals[1], l_vals[3]], width=w, color=PALETTE["lora_null"], label="Llama-3.1-8B")
    ax1.set_yscale("log")
    ax1.set_xlim(-0.68, 3.68)
    ax1.set_ylim(2, 2200)
    ax1.text(0 - 0.05, q_vals[0] * 1.16, f"{q_vals[0]:.1f}s", ha="right", va="bottom", fontsize=5.2, color=PALETTE["ns"], fontweight="bold")
    ax1.text(3 - 0.04, q_vals[3] * 1.16, f"{q_vals[3]:.0f}s", ha="right", va="bottom", fontsize=5.2, color=PALETTE["ns"])
    ax1.text(3 + 0.04, l_vals[3] * 1.16, f"{l_vals[3]:.0f}s", ha="left", va="bottom", fontsize=5.2, color=PALETTE["lora_null"])
    ax1.set_xticks(xa)
    ax1.set_xticklabels(methods_a, fontsize=6.2)
    ax1.set_ylabel("Cold Calib Time (s, log)")
    ax1.set_title("(a) Calibration Time", fontweight="bold", fontsize=8.0)
    ax1.grid(axis="y", color=PALETTE["grid"], lw=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper left", fontsize=5.8)

    # Panel B: Projector Cache Footprint (MiB, log scale)
    methods_b = ["NS", "LN\n(C=128)", "OPLoRA"]
    qc = [
        d["cache_mib"]["Qwen2.5-7B"]["NullSpace-LoRA"],
        d["cache_mib"]["Qwen2.5-7B"]["LoRA-Null (C=128)"],
        d["cache_mib"]["Qwen2.5-7B"]["OPLoRA (k=128)"],
    ]
    lc = [
        d["cache_mib"]["Llama-3.1-8B"]["NullSpace-LoRA"],
        d["cache_mib"]["Llama-3.1-8B"]["LoRA-Null (C=128)"],
        d["cache_mib"]["Llama-3.1-8B"]["OPLoRA (k=128)"],
    ]
    qg = [
        d["cache_gib"]["Qwen2.5-7B"]["NullSpace-LoRA"],
        d["cache_gib"]["Qwen2.5-7B"]["LoRA-Null (C=128)"],
        d["cache_gib"]["Qwen2.5-7B"]["OPLoRA (k=128)"],
    ]
    lg = [
        d["cache_gib"]["Llama-3.1-8B"]["NullSpace-LoRA"],
        d["cache_gib"]["Llama-3.1-8B"]["LoRA-Null (C=128)"],
        d["cache_gib"]["Llama-3.1-8B"]["OPLoRA (k=128)"],
    ]
    xb = [0, 1, 2]
    ax2.bar([i - w / 2 for i in xb], qc, width=w, color=PALETTE["ns"])
    ax2.bar([i + w / 2 for i in xb], lc, width=w, color=PALETTE["lora_null"])
    ax2.set_yscale("log")
    ax2.set_xlim(-0.62, 2.62)
    ax2.set_ylim(0.2, 12000)
    ax2.text(0, lc[0] * 1.32, f"{qc[0]:.2f}–{lc[0]:.2f}\nMiB", ha="center", va="bottom", fontsize=5.2, linespacing=1.05, fontweight="bold", color=PALETTE["ns"])
    ax2.text(1, lc[1] * 1.28, f"{qc[1]:.0f}–{lc[1]:.0f}\nMiB", ha="center", va="bottom", fontsize=5.2, linespacing=1.05)
    ax2.text(2, lc[2] * 1.24, f"{qg[2]:.2f}–{lg[2]:.2f}\nGiB", ha="center", va="bottom", fontsize=5.2, linespacing=1.05)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(methods_b, fontsize=6.3)
    ax2.set_ylabel("Cache Size (MiB, log)")
    ax2.set_title("(b) Cache Footprint", fontweight="bold", fontsize=8.0)
    ax2.grid(axis="y", color=PALETTE["grid"], lw=0.5)
    ax2.set_axisbelow(True)

    # Panel C: Palindromic [A,B,C,C,B,A]x6 Step Overhead (Fast vs Ref)
    mb_q = d["microbench"]["qwen25_7b"]
    mb_l = d["microbench"]["llama31_8b"]
    xc = [0, 1]
    wc = 0.30
    fast_oh = [float(mb_q["causal_overhead_b_vs_a_pct"]), float(mb_l["causal_overhead_b_vs_a_pct"])]
    ref_oh = [float(mb_q["causal_overhead_c_vs_a_pct"]), float(mb_l["causal_overhead_c_vs_a_pct"])]
    ax3.bar([i - 0.18 for i in xc], fast_oh, width=wc, color=PALETTE["ns"], label="Fast (0 sync)")
    ax3.bar([i + 0.18 for i in xc], ref_oh, width=wc, color=PALETTE["lori_s"], label="Ref (sync)")
    for i in xc:
        ax3.text(i - 0.04, fast_oh[i] + 0.10, f"+{fast_oh[i]:.2f}%", ha="right", va="bottom", fontsize=5.0, color=PALETTE["ns"], fontweight="bold")
        ax3.text(i + 0.18, ref_oh[i] + 0.14, f"+{ref_oh[i]:.1f}%", ha="center", va="bottom", fontsize=5.2, color=PALETTE["lori_s"])
    ax3.axhline(1.5, color="#DC2626", ls=":", lw=0.8, label="1.5% gate")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["Qwen", "Llama"], fontsize=6.8)
    ax3.set_xlim(-0.68, 1.68)
    ax3.set_ylim(0, 6.2)
    ax3.set_ylabel("Causal Step Overhead (%)")
    ax3.set_title("(c) Step Overhead", fontweight="bold", fontsize=8.0)
    ax3.grid(axis="y", color=PALETTE["grid"], lw=0.5)
    ax3.set_axisbelow(True)
    ax3.legend(frameon=False, loc="upper left", fontsize=5.2, handlelength=1.4)

    fig.tight_layout(pad=0.55, w_pad=0.75)
    out = _fig_to_pdf_bytes(fig, name="fig2_systems_frontier.pdf")
    plt.close(fig)
    return out


def _build_fig3(plt: Any, d: dict[str, Any]) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.50, 2.35))
    styles = {
        "nullspace_lora_fast": ("NullSpace-LoRA", PALETTE["ns"], "o", 55),
        "lora_null_fullrank": ("LoRA-Null", PALETTE["lora_null"], "s", 42),
        "lori_d": ("LoRI-D", PALETTE["lori_d"], "^", 42),
        "oplora": ("OPLoRA", PALETTE["oplora"], "D", 42),
        "lori_s": ("LoRI-S", PALETTE["lori_s"], "v", 38),
        "o_lora": ("O-LoRA", PALETTE["o_lora"], "P", 44),
    }

    # Panel A: Step 1B Continual 4-Task Qwen2.5-7B (AUC_KL vs AvgTask)
    cq = d["continual"]["Qwen2.5-7B"]
    offsets_q = {
        "nullspace_lora_fast": (0.002, 0.24),
        "lora_null_fullrank": (0.003, -0.28),
        "o_lora": (0.003, -0.28),
        "lori_d": (-0.017, 0.22),
        "oplora": (-0.015, -0.35),
        "lori_s": (0.011, 0.16),
    }
    for arm, (lbl, col, mk, sz) in styles.items():
        r = cq[arm]
        ax1.scatter(r["auc_kl_mean"], r["avg_task_mean"], c=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.5)
        dx, dy = offsets_q[arm]
        ha = "right" if arm == "lori_s" else "left"
        ax1.text(r["auc_kl_mean"] + dx, r["avg_task_mean"] + dy, lbl, ha=ha, fontsize=6.3, color=col, fontweight=("bold" if arm == "nullspace_lora_fast" else "normal"))
    ax1.set_xlim(0.0, 0.106)
    ax1.set_ylim(73.4, 76.4)
    ax1.set_xlabel("Continual AUC-KL (Lower Better)")
    ax1.set_ylabel("T4 AvgTask Accuracy (%)")
    ax1.set_title("(a) Qwen2.5-7B 4-Task CL (S=2)", fontweight="bold", fontsize=8.0)
    ax1.grid(True, color=PALETTE["grid"], lw=0.5)
    ax1.set_axisbelow(True)

    # Panel B: Step 1B Continual 4-Task Llama-3.1-8B (AUC_KL vs AvgTask)
    cl = d["continual"]["Llama-3.1-8B"]
    offsets_l = {
        "nullspace_lora_fast": (-0.002, 0.72),
        "lora_null_fullrank": (0.003, -1.00),
        "o_lora": (0.004, -1.05),
        "lori_s": (0.005, -0.15),
        "lori_d": (-0.022, 0.65),
        "oplora": (0.004, 0.45),
    }
    for arm, (lbl, col, mk, sz) in styles.items():
        r = cl[arm]
        ax2.scatter(
            r["auc_kl_mean"],
            r["avg_task_mean"],
            c=col,
            marker=mk,
            s=sz,
            zorder=(5 if arm == "nullspace_lora_fast" else 4),
            edgecolors="white",
            linewidths=0.5,
        )
        dx, dy = offsets_l[arm]
        ax2.text(r["auc_kl_mean"] + dx, r["avg_task_mean"] + dy, lbl, fontsize=6.3, color=col, fontweight=("bold" if arm == "nullspace_lora_fast" else "normal"))
    ax2.set_xlim(0.0, 0.102)
    ax2.set_ylim(62.8, 74.8)
    ax2.set_xlabel("Continual AUC-KL (Lower Better)")
    ax2.set_ylabel("T4 AvgTask Accuracy (%)")
    ax2.set_title("(b) Llama-3.1-8B 4-Task CL (S=2)", fontweight="bold", fontsize=8.0)
    ax2.grid(True, color=PALETTE["grid"], lw=0.5)
    ax2.set_axisbelow(True)

    fig.tight_layout(pad=0.6)
    out = _fig_to_pdf_bytes(fig, name="fig3_sft_continual.pdf")
    plt.close(fig)
    return out


def _build_fig4(plt: Any, d: dict[str, Any]) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.50, 2.40))
    styles = {
        "nullspace_lora_fast": ("NullSpace-LoRA", PALETTE["ns"], "o", 60),
        "lora_null_fullrank": ("LoRA-Null", PALETTE["lora_null"], "s", 45),
        "kl_penalty": ("KL Penalty", PALETTE["kl_pen"], "P", 48),
        "oplora": ("OPLoRA", PALETTE["oplora"], "D", 44),
        "lori_d": ("LoRI-D", PALETTE["lori_d"], "^", 46),
    }

    # Panel A: Llama-3.1-8B GRPO S=3 (KL_nonmath * 1e3 vs MATH-500)
    gl = d["grpo"]["Llama-3.1-8B"]
    ax1.axhline(gl["base_math500"], color="#64748B", ls="--", lw=0.8, label=f"Base ({gl['base_math500']:.1f}%)")
    off_l = {
        "nullspace_lora_fast": (0.45, 0.28),
        "lora_null_fullrank": (0.45, -0.52),
        "kl_penalty": (0.50, -0.32),
        "oplora": (-3.6, -0.45),
        "lori_d": (0.30, 0.28),
    }
    for arm, (lbl, col, mk, sz) in styles.items():
        r = gl["arms"][arm]
        kx, sx = r["kl_nm_mean"] * 1000.0, r["kl_nm_sd"] * 1000.0
        ax1.errorbar(kx, r["math500_mean"], xerr=sx, yerr=r["math500_sd"], fmt="none", ecolor=col, elinewidth=0.8, alpha=0.55, zorder=2)
        ax1.scatter(kx, r["math500_mean"], c=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.5)
        dx, dy = off_l[arm]
        ax1.text(kx + dx, r["math500_mean"] + dy, lbl, fontsize=6.2, color=col, fontweight=("bold" if arm == "nullspace_lora_fast" else "normal"))
    ax1.set_xlim(0.0, 14.9)
    ax1.set_xticks([0, 3, 6, 9, 12])
    ax1.set_ylim(45.85, 51.6)
    ax1.set_xlabel(r"Non-Math OOD KL ($\times 10^{-3}$)")
    ax1.set_ylabel("MATH-500 Accuracy (%)")
    ax1.set_title("(a) Llama-3.1-8B GRPO (S=3)", fontweight="bold", fontsize=8.0)
    ax1.grid(True, color=PALETTE["grid"], lw=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="lower right", fontsize=6.0)

    # Panel B: Qwen2.5-7B GRPO S=3 (KL_nonmath * 1e3 vs MATH-500)
    gq = d["grpo"]["Qwen2.5-7B"]
    ax2.axhline(gq["base_math500"], color="#64748B", ls="--", lw=0.8, label=f"Base ({gq['base_math500']:.1f}%)")
    off_q = {
        "nullspace_lora_fast": (0.55, 0.22),
        "lora_null_fullrank": (0.55, -0.45),
        "kl_penalty": (0.50, -0.42),
        "oplora": (-3.6, -0.40),
        "lori_d": (-3.1, 0.25),
    }
    for arm, (lbl, col, mk, sz) in styles.items():
        r = gq["arms"][arm]
        kx, sx = r["kl_nm_mean"] * 1000.0, r["kl_nm_sd"] * 1000.0
        ax2.errorbar(kx, r["math500_mean"], xerr=sx, yerr=r["math500_sd"], fmt="none", ecolor=col, elinewidth=0.8, alpha=0.55, zorder=2)
        ax2.scatter(kx, r["math500_mean"], c=col, marker=mk, s=sz, zorder=4, edgecolors="white", linewidths=0.5)
        dx, dy = off_q[arm]
        ax2.text(kx + dx, r["math500_mean"] + dy, lbl, fontsize=6.2, color=col, fontweight=("bold" if arm == "nullspace_lora_fast" else "normal"))
    ax2.set_xlim(0.0, 15.5)
    ax2.set_xticks([0, 3, 6, 9, 12, 15])
    ax2.set_ylim(69.8, 74.4)
    ax2.set_xlabel(r"Non-Math OOD KL ($\times 10^{-3}$)")
    ax2.set_ylabel("MATH-500 Accuracy (%)")
    ax2.set_title("(b) Qwen2.5-7B GRPO (S=3)", fontweight="bold", fontsize=8.0)
    ax2.grid(True, color=PALETTE["grid"], lw=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="lower right", fontsize=6.0)

    fig.tight_layout(pad=0.6)
    out = _fig_to_pdf_bytes(fig, name="fig4_online_rlvr_grpo.pdf")
    plt.close(fig)
    return out


def _build_fig5(plt: Any, d: dict[str, Any]) -> bytes:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(5.50, 2.20), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})
    # Panel A: 3A max_block_frac sweep
    sw = d["sweep_3a"]
    xs = [r["mbf"] for r in sw]
    ys = [r["kl256"] * 1000.0 for r in sw]
    ax1.plot(xs, ys, "o-", color=PALETTE["ns"], lw=1.5, ms=4)
    ax1.set_xlabel(r"Blocked Fraction ($\rho_{\max}$)")
    ax1.set_ylabel(r"KL-256 ($\times 10^{-3}$)")
    ax1.set_title("(a) 3A: Blocked Frac.", fontweight="bold", fontsize=8.0)
    ax1.set_xticks([0.0, 0.25, 0.50, 0.75])
    ax1.set_ylim(0, 72)
    ax1.grid(True, color=PALETTE["grid"], lw=0.5)
    ax1.set_axisbelow(True)
    ax1.annotate(
        "Default\n0.375",
        xy=(sw[3]["mbf"], ys[3]),
        xytext=(0.42, 33.0),
        arrowprops={"arrowstyle": "->", "lw": 0.7, "color": PALETTE["ns"]},
        fontsize=6.0,
        color=PALETTE["ns"],
        fontweight="bold",
    )

    # Panel B: 3B k_x anchor docs & stability badge
    kx = d["kx_3b"]["kx"]
    ax2.plot(kx, [v * 1000.0 for v in d["kx_3b"]["ns_kl256"]], "o-", color=PALETTE["ns"], lw=1.4, ms=4, label="NullSpace")
    ax2.plot(kx, [v * 1000.0 for v in d["kx_3b"]["ln_kl256"]], "s--", color=PALETTE["lora_null"], lw=1.4, ms=4, label="LoRA-Null")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(kx)
    ax2.set_xticklabels([str(v) for v in kx], fontsize=6.5)
    ax2.set_xlabel(r"Anchor Docs $k_x$")
    ax2.set_ylabel(r"KL-256 ($\times 10^{-3}$)")
    ax2.set_title(r"(b) 3B: Anchor Docs $k_x$", fontweight="bold", fontsize=8.0)
    ax2.set_ylim(0, 22.0)
    ax2.grid(True, color=PALETTE["grid"], lw=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper right", fontsize=5.8, handlelength=1.6, borderaxespad=0.25)
    ds = d["kx_3b"]["stability_dsin"]
    ns_d = float(ds["NullSpace P_z"])
    ln_d = float(ds["LoRA-Null U_null"])
    stab = ln_d / ns_d
    ax2.text(
        0.97,
        0.04,
        f"{stab:.2f}× stabler (C64a/b)\n$d_{{\\sin}}$: {ns_d:.3f} vs {ln_d:.3f}",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=4.8,
        color=PALETTE["ns"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "fc": "#EEF4FF", "ec": PALETTE["ns"], "lw": 0.5},
    )

    # Panel C: 3C Domain Selectivity & Equal-DoF r=20
    dom = d["domain_3c"]
    assert [r["arm"] for r in dom] == ["P_z FineWeb", "P_z Wiki", "P_z RandTok", "LoRI-D r=20", "P_rand Haar"]
    xc = list(range(len(dom)))
    w = 0.36
    fw_vals = [r["fw_kl"] * 1000.0 for r in dom]
    wk_vals = [r["wiki_kl"] * 1000.0 for r in dom]
    ax3.bar([i - w / 2 for i in xc], fw_vals, width=w, color=PALETTE["ns"], label="FineWeb KL")
    ax3.bar([i + w / 2 for i in xc], wk_vals, width=w, color=PALETTE["oplora"], label="Wiki KL")
    for i in (0, 1):
        ax3.text(i - 0.03, fw_vals[i] + 0.4, f"{fw_vals[i]:.1f}", ha="right", va="bottom", fontsize=4.6, color=PALETTE["ns"])
        ax3.text(i + 0.03, wk_vals[i] + 0.4, f"{wk_vals[i]:.1f}", ha="left", va="bottom", fontsize=4.6, color=PALETTE["oplora"])
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["FW", "Wiki", "Rand\nTok", "r=20", r"$P_{\mathrm{rand}}$"], fontsize=6.0)
    ax3.set_xlim(-0.56, 4.56)
    ax3.set_ylabel(r"Held-Out KL ($\times 10^{-3}$)")
    ax3.set_title("(c) 3C: Domain & r=20", fontweight="bold", fontsize=8.0)
    ax3.set_ylim(0, 23.0)
    ax3.grid(axis="y", color=PALETTE["grid"], lw=0.5)
    ax3.set_axisbelow(True)
    ax3.legend(frameon=False, loc="upper left", fontsize=5.8)

    fig.tight_layout(pad=0.55)
    out = _fig_to_pdf_bytes(fig, name="fig5_ablations_3a_3c.pdf")
    plt.close(fig)
    return out


def _build_fig6(plt: Any, d: dict[str, Any]) -> bytes:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.50, 2.25), gridspec_kw={"width_ratios": [1.0, 1.35]})
    # Panel A: 3D Pure-WD B_0 != 0 Preservation
    pw = d["pure_wd_3d"]
    wds = ["wd=0", "wd=0.01", "wd=0.05"]
    no_base = [
        float(pw["wd_0.0_no_baseline_b"]["b0_perp_drift_rel"]) * 100.0,
        float(pw["wd_0.01_no_baseline_b"]["b0_perp_drift_rel"]) * 100.0,
        float(pw["wd_0.05_no_baseline_b"]["b0_perp_drift_rel"]) * 100.0,
    ]
    with_base = [
        float(pw["wd_0.0_with_baseline_b"]["b0_perp_drift_rel"]) * 100.0,
        float(pw["wd_0.01_with_baseline_b"]["b0_perp_drift_rel"]) * 100.0,
        float(pw["wd_0.05_with_baseline_b"]["b0_perp_drift_rel"]) * 100.0,
    ]
    x = [0, 1, 2]
    w = 0.32
    ax1.bar([i - 0.18 for i in x], no_base, width=w, color=PALETTE["lori_d"], label=r"Naive $B P_z$")
    ax1.bar([i + 0.18 for i in x], [max(v, 0.8) for v in with_base], width=w, color=PALETTE["ns"], label=r"$B_0 + (B-B_0) P_z$")
    for i in x:
        ax1.text(i - 0.18, no_base[i] + 1.8, f"{no_base[i]:.1f}%", ha="center", va="bottom", fontsize=5.8, color=PALETTE["lori_d"])
        ax1.text(i + 0.20, 2.5, f"{with_base[i]:.1f}%", ha="center", va="bottom", fontsize=5.8, color=PALETTE["ns"], fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(wds, fontsize=6.6)
    ax1.set_ylim(0, 86)
    ax1.set_ylabel(r"Rel. $B_0$ Drift (%)")
    ax1.set_title("(a) 3D: Pure-WD Invariance", fontweight="bold", fontsize=8.0)
    ax1.grid(axis="y", color=PALETTE["grid"], lw=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper center", ncol=1, fontsize=5.8)

    # Panel B: 3E Post-Hoc B_0 != 0 Anchor Switch (T1 PII F1 retention)
    arms = d["arms_3e"]
    x2 = list(range(len(arms)))
    f1s = [r["pii_f1"] for r in arms]
    cols = [PALETTE["ns"], "#3B82F6", PALETTE["lori_s"], PALETTE["lora_null"], PALETTE["lori_d"]]
    bars = ax2.bar(x2, f1s, width=0.62, color=cols)
    ax2.axhline(d["t1_shared_f1"], color="#0F172A", ls="--", lw=0.9, label=f"T1 Shared ({d['t1_shared_f1']:.1f}%)")
    for b, fv in zip(bars, f1s, strict=True):
        cx = b.get_x() + b.get_width() / 2
        if fv >= 70.0:
            ax2.text(cx, fv - 9.0, f"{fv:.1f}%", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color="white")
        else:
            ax2.text(cx, fv + 2.0, f"{fv:.1f}%", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=PALETTE["text"])
    ax2.set_xticks(x2)
    ax2.set_xticklabels([r["short"] for r in arms], fontsize=6.2)
    ax2.set_ylim(0, 102)
    ax2.set_ylabel("T1 PII Typed Micro-F1 (%)")
    ax2.set_title(r"(b) 3E: $B_0 \neq 0$ Switch (Prop. 4)", fontweight="bold", fontsize=8.0)
    ax2.grid(axis="y", color=PALETTE["grid"], lw=0.5)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="upper right", fontsize=5.9)

    fig.tight_layout(pad=0.6)
    out = _fig_to_pdf_bytes(fig, name="fig6_ablations_3d_3e.pdf")
    plt.close(fig)
    return out


def generate_all_pdfs(results_dir: Path, out_dir: Path, *, check: bool = False) -> int:
    plt = _setup_mpl()
    data = load_all_v2_figure_data(results_dir)
    builders = (
        ("fig1_mechanism_arcsin.pdf", _build_fig1, data["fig1"]),
        ("fig2_systems_frontier.pdf", _build_fig2, data["fig2"]),
        ("fig3_sft_continual.pdf", _build_fig3, data["fig3"]),
        ("fig4_online_rlvr_grpo.pdf", _build_fig4, data["fig4"]),
        ("fig5_ablations_3a_3c.pdf", _build_fig5, data["fig5"]),
        ("fig6_ablations_3d_3e.pdf", _build_fig6, data["fig6"]),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = 0
    for fname, fn, sub in builders:
        pdf_bytes = fn(plt, sub)
        p = out_dir / fname
        if check:
            if not p.is_file():
                print(f"[paper-figs] MISSING: {p}", file=sys.stderr)
                rc = 1
                continue
            existing = p.read_bytes()
            if existing != pdf_bytes:
                print(f"[paper-figs] DRIFT DETECTED: {p}", file=sys.stderr)
                rc = 1
            else:
                print(f"[paper-figs] OK (byte-exact): {p} ({len(pdf_bytes)} B)")
        else:
            p.write_bytes(pdf_bytes)
            print(f"[paper-figs] WROTE: {p} ({len(pdf_bytes)} B)")
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate or check all 6 publication PDF figures in paper/figures/")
    ap.add_argument("--results-dir", type=Path, default=_REPO_ROOT / "results")
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "paper" / "figures")
    ap.add_argument("--check", action="store_true", help="Exit 1 if any PDF figure drifts from results/ JSONs")
    args = ap.parse_args(argv)
    return generate_all_pdfs(args.results_dir, args.out_dir, check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
