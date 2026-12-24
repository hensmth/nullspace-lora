"""Pure-stdlib CPU unit tests for paper macro export, figure data loader, and 3-channel PDF anonymity verification."""

from __future__ import annotations

import re
import sys
import zlib
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import _figure_data as fd  # noqa: E402
from scripts import export_paper_numbers as epn  # noqa: E402
from scripts import render_paper_md as rpm  # noqa: E402
from scripts import verify_anon_pdf as vap  # noqa: E402


def _w_utf8(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def test_export_paper_numbers_alpha_macros_and_check_passes() -> None:
    cold_payload = epn.build_cold_calib_bench_payload(REPO_ROOT / "results")
    macros = epn.compute_all_macros(REPO_ROOT / "results", cold_payload)
    assert len(macros) >= 400
    for name, val in macros.items():
        assert re.fullmatch(r"[A-Za-z]+", name), f"Non-alpha macro name: {name!r}"
        assert isinstance(val, str) and val.strip(), f"Empty macro value for {name!r}"
    assert epn.main(["--results-dir", str(REPO_ROOT / "results"), "--paper-dir", str(REPO_ROOT / "paper"), "--check"]) == 0


def test_stale_number_denylist_catches_bad_and_ignores_comments(tmp_path: Path) -> None:
    # Clean commented file must pass
    good = tmp_path / "good.tex"
    good.write_text("% 1058.65 and 7.28x in comment\nExact value 0.031733 and 148 steps.\n", encoding="utf-8")
    assert epn.check_stale_denylist(tmp_path) == []

    # Active stale number must be caught
    bad = tmp_path / "bad.tex"
    bad.write_text("Stale speedup 150x, cache 803 KiB, and ratios 1,120.2 / 1{,}120.2 / 830.3.\n", encoding="utf-8")
    hits = epn.check_stale_denylist(tmp_path)
    assert len(hits) >= 3
    assert any("stale_cov_ratio_1120_830" in h for h in hits)
    for bad_cov in ("1,120.2x", "1{,}120.2\\times", "830.3x"):
        cov_dir = tmp_path / f"cov_{abs(hash(bad_cov))}"
        _w_utf8(cov_dir / "c.tex", f"Ratio {bad_cov} fewer.\n")
        assert any("stale_cov_ratio_1120_830" in h for h in epn.check_stale_denylist(cov_dir))


def test_figure_data_loader_pure_stdlib() -> None:
    data = fd.load_all_v2_figure_data(REPO_ROOT / "results")
    assert set(data.keys()) == {"fig1", "fig2", "fig3", "fig4", "fig5", "fig6"}
    assert len(data["fig1"]["models"]) == 2
    assert data["fig2"]["calib_sec"]["Qwen2.5-7B"]["NullSpace-LoRA"] < 15.0
    assert data["fig3"]["continual"]["Llama-3.1-8B"]["nullspace_lora_fast"]["avg_task_mean"] > 72.0
    assert data["fig4"]["grpo"]["Qwen2.5-7B"]["arms"]["nullspace_lora_fast"]["math500_mean"] > 72.0
    assert len(data["fig5"]["sweep_3a"]) == 6
    assert len(data["fig6"]["arms_3e"]) == 5
    assert data["fig6"]["arms_3e"][3]["short"] == "LN T0*"
    assert 80.0 < float(data["fig6"]["ln_t0_own_f1"]) < 85.0


def test_verify_anon_pdf_synthetic_scrub_and_overfull(tmp_path: Path) -> None:
    # Clean text passes
    assert vap.check_text_anonymity("Anonymous Authors. Built with Llama.", channel="test") == []

    # Split-string banned fixtures must be caught
    fake_gh = "See https://git" + "hub.com/hen" + "smth/repo"
    fake_root = "Path /ro" + "ot/bench"
    assert len(vap.check_text_anonymity(fake_gh, channel="pdftotext")) >= 2
    assert len(vap.check_text_anonymity(fake_root, channel="pdfinfo")) >= 1

    # Compressed FlateDecode stream scrubbing
    compressed = zlib.compress(("Hidden /mn" + "t/c/secret").encode("latin-1"))
    fake_pdf = b"%PDF-1.5\nstream\n" + compressed + b"\nendstream\n%%EOF\n"
    decoded = vap.extract_pdf_raw_and_decompressed_text(fake_pdf)
    assert len(vap.check_text_anonymity(decoded, channel="raw_zlib")) >= 1

    # Overfull threshold check
    assert vap.check_log_overfull("Overfull \\hbox (1.20pt too wide)", max_pt=1.5) == []
    assert len(vap.check_log_overfull("Overfull \\hbox (4.55pt too wide)", max_pt=1.5)) == 1

    # Fail-closed .log and --preprint checks under PATH="" (Poppler-mocked)
    anon_pdf = tmp_path / "main_anon.pdf"
    anon_pdf.write_bytes(b"%PDF-1.5\n%%EOF\n")
    _w_utf8(tmp_path / "main_anon.aux", r"\newlabel{end:mainbody}{{6}{8}{Conclusion}{section*.1}{}}" + "\n")

    def _fake_run_tool(cmd: list[str]) -> str:
        if cmd[0] == "pdfinfo":
            return "Title: NullSpace-LoRA\nAuthor: Anonymous\nPages: 15\n"
        if "-f" in cmd:
            pg = cmd[cmd.index("-f") + 1]
            return "Main body page 8.\n" if pg == "8" else "References\n[1] Ref.\n"
        return "Anonymous\nBuilt with Llama\n"

    with patch.object(vap, "_run_tool", side_effect=_fake_run_tool):
        missing_log_errs = vap.verify_single_pdf(anon_pdf, is_anon=True)
        assert any("missing LaTeX .log" in e for e in missing_log_errs)
        _w_utf8(tmp_path / "main_anon.log", "Output written on main_anon.pdf (15 pages).\n")
        assert vap.verify_single_pdf(anon_pdf, is_anon=True) == []
        assert vap.main([str(anon_pdf)]) == 0
        assert vap.main([str(anon_pdf), "--preprint", str(tmp_path / "nonexistent_preprint.pdf")]) == 1


def test_bib_bbl_parity_and_no_fabricated_authors() -> None:
    """Verify exact 1:1 parity across cited body.tex keys, references.bib, and main.bbl with zero fabricated authors."""
    body_raw = (REPO_ROOT / "paper" / "body.tex").read_text(encoding="utf-8")
    body_clean = epn._strip_tex_comments(body_raw)
    cited: set[str] = set()
    for grp in re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", body_clean):
        for k in grp.split(","):
            k_s = k.strip()
            if k_s:
                cited.add(k_s)

    bib_raw = (REPO_ROOT / "paper" / "references.bib").read_text(encoding="utf-8")
    bib_keys: list[str] = []
    for entry_type, key in re.findall(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", bib_raw):
        if entry_type.lower() in {"comment", "preamble", "string"}:
            continue
        bib_keys.append(key.strip())
    assert len(bib_keys) == len(set(bib_keys)), f"Duplicate BibTeX keys: {len(bib_keys)} vs {len(set(bib_keys))}"
    bib_set = set(bib_keys)

    bbl_raw = (REPO_ROOT / "paper" / "main.bbl").read_text(encoding="utf-8")
    bbl_keys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\s*\{([^}]+)\}", bbl_raw))

    assert cited == bib_set, f"body.tex vs references.bib drift: only_cited={cited - bib_set}, only_bib={bib_set - cited}"
    assert bib_set == bbl_keys, f"references.bib vs main.bbl drift: only_bib={bib_set - bbl_keys}, only_bbl={bbl_keys - bib_set}"

    banned_lits = (
        "wei2025" + "oplora",
        "tang2025" + "loranull",
        "Wei, " + "Yuhang",
        "Dong, " + "Yongqi",
        "Wang, " + "Jiaming",
    )
    banned_short_re = re.compile(r"\b(?:Y\.~?We" + r"i|Y\.~?Do" + r"ng|J\.~?Wa" + r"ng)\b")
    for name, txt in (("references.bib", bib_raw), ("main.bbl", bbl_raw)):
        for lit in banned_lits:
            assert lit not in txt, f"Fabricated/stale entry {lit!r} found in {name}"
        m = banned_short_re.search(txt)
        assert m is None, f"Fabricated abbreviated author {m.group(0)!r} found in {name}"
    assert "Tang, Pengwei" in bib_raw


def test_table_bolding_and_zero_raw_sci_notation(tmp_path: Path) -> None:
    """Verify Table 2 & 3B column-winner bolding, zero raw sci notation in TeX, comment/non-TeX stale scan, and pdfinfo checks."""
    cold = epn.build_cold_calib_bench_payload(REPO_ROOT / "results")
    macros = epn.compute_all_macros(REPO_ROOT / "results", cold)
    body_raw = (REPO_ROOT / "paper" / "body.tex").read_text(encoding="utf-8")
    body_clean = epn._strip_tex_comments(body_raw)

    raw_sci_re = re.compile(r"(?<!\\)\b\d+(?:\.\d+)?(?:\\(?:text|mathrm)\{)?[eE][+-]\d+\b")
    for k, v in macros.items():
        assert raw_sci_re.search(v) is None, f"Raw sci notation in macro {k}: {v!r}"
    for fp in sorted((REPO_ROOT / "paper").glob("*.tex")):
        cleaned = epn._strip_tex_comments(fp.read_text(encoding="utf-8"))
        m = raw_sci_re.search(cleaned)
        assert m is None, f"Raw sci notation {m.group(0)!r} in {fp.name}"

    def _expand_num(cell: str) -> float | None:
        exp = re.sub(r"\\([A-Za-z]+)(?![A-Za-z])", lambda m: macros.get(m.group(1), m.group(0)), cell)
        if "---" in exp:
            return None
        cleaned = re.sub(r"\\(?:textbf|mathbf|boldsymbol|text|mathrm|times)\b", "", exp)
        cleaned = re.sub(r"[${}%~,a-zA-Z\s]+", "", cleaned)
        return float(cleaned) if cleaned else None

    def _verify_table(
        tex_block: str,
        *,
        expected_cols: int,
        unbolded_col: int,
        dirs_by_col: dict[int, str],
        label: str,
    ) -> None:
        groups: list[list[list[str]]] = []
        cur: list[list[str]] = []
        for ln in tex_block.splitlines():
            s = ln.strip()
            if not s or s.startswith(("\\toprule", "\\bottomrule", "\\multicolumn", "Method ", "Backend ", "& ")):
                continue
            if s.startswith("\\midrule"):
                if cur:
                    groups.append(cur)
                    cur = []
                continue
            if "&" not in s:
                continue
            row_s = re.sub(r"\\\\\s*$", "", s)
            cols = [c.strip() for c in row_s.split("&")]
            assert len(cols) == expected_cols, f"{label}: expected {expected_cols} cols, got {len(cols)} in {s!r}"
            cur.append(cols)
        if cur:
            groups.append(cur)
        assert len(groups) == 2, f"{label}: expected 2 model groups, got {len(groups)}"
        for g_idx, rows in enumerate(groups):
            for r in rows:
                assert not re.search(r"\\(?:textbf|mathbf)\b", r[unbolded_col]), (
                    f"{label}[g{g_idx}]: unbolded col {unbolded_col} has bold cell {r[unbolded_col]!r}"
                )
            for c_idx, direction in dirs_by_col.items():
                parsed: list[tuple[float, bool]] = []
                for r in rows:
                    is_bold = bool(re.search(r"\\(?:textbf|mathbf)\b", r[c_idx]))
                    val = _expand_num(r[c_idx])
                    if val is not None:
                        parsed.append((val, is_bold))
                target = max(v for v, _ in parsed) if direction == "max" else min(v for v, _ in parsed)
                bold_vals = [v for v, b in parsed if b]
                assert len(bold_vals) >= 1, f"{label}[g{g_idx}] col {c_idx}: expected >=1 bold winner"
                for bv in bold_vals:
                    assert abs(bv - target) <= 1e-9, (
                        f"{label}[g{g_idx}] col {c_idx}: bolded {bv} != true {direction} {target}"
                    )

    m_t2 = re.search(r"\\label\{tab:sft_cl\}.*?\\begin\{tabular\}.*?\n(.*?)\\end\{tabular\}", body_clean, re.S)
    assert m_t2 is not None
    _verify_table(
        m_t2.group(1),
        expected_cols=9,
        unbolded_col=4,
        dirs_by_col={1: "max", 2: "min", 3: "max", 5: "min", 6: "max", 7: "max", 8: "max"},
        label="tab:sft_cl",
    )

    m_t3 = re.search(r"\\label\{tab:rlvr\}.*?Panel B:.*?\n(.*?)\\end\{tabular\}", body_clean, re.S)
    assert m_t3 is not None
    _verify_table(
        m_t3.group(1),
        expected_cols=8,
        unbolded_col=6,
        dirs_by_col={1: "max", 2: "max", 3: "max", 4: "min", 5: "min", 7: "min"},
        label="tab:rlvr_B",
    )

    # Stale scan: escaped \% in .tex must NOT hide stale values; raw % in .md/.svg must NOT truncate lines
    p_dir = tmp_path / "paper"
    _w_utf8(p_dir / "esc.tex", r"Gain 100\% at 1.28 GiB cache." + "\n")
    _w_utf8(tmp_path / "README.md", "Save 99% memory vs 1.28 GiB OPLoRA.\n")
    _w_utf8(tmp_path / "assets" / "x.svg", "<svg><text>100% 38.8x</text></svg>\n")
    hits = epn.check_stale_denylist(p_dir, repo_root=tmp_path)
    assert any("esc.tex" in h for h in hits)
    assert any("README.md" in h for h in hits)
    assert any("assets/x.svg" in h for h in hits)

    # Pure-Python pdfinfo metadata + generic email + hex /URI checks
    assert vap.check_pdfinfo_metadata("Title:\r\nAuthor: Anonymous\r\n", is_anon=True)
    assert vap.check_pdfinfo_metadata("Title:   \nAuthor: Someone\n", is_anon=False)
    assert vap.check_pdfinfo_metadata("Title: NullSpace-LoRA\r\nAuthor: Anonymous\r\n", is_anon=True) == []
    assert vap.check_pdfinfo_metadata("Title: NullSpace-LoRA\nAuthor: NullSpace-LoRA Contributors\n", is_anon=False) == []
    assert vap.check_pdfinfo_metadata("Title: NullSpace-LoRA\nAuthor: NullSpace-LoRA Contributors\n", is_anon=True)
    assert vap.check_text_anonymity("Contact " + "author" + "@uni.edu", channel="test")
    hex_uri = ("https://git" + "hub.com/hen" + "smth/repo").encode("latin-1").hex()
    raw_hex_pdf = f"%PDF-1.5\n/URI <{hex_uri}>\n%%EOF\n".encode("latin-1")
    assert vap.check_text_anonymity(vap.extract_pdf_raw_and_decompressed_text(raw_hex_pdf), channel="raw_zlib")

    # Energy accounting & additive _figure_data keys
    ea = cold["energy_accounting"]
    assert len(ea) == 17 and abs(float(ea["ablation_3e_pz_joint_calib_sec"]) - 8.01) <= 1e-6
    fig_data = fd.load_all_v2_figure_data(REPO_ROOT / "results")
    assert "cache_gib" in fig_data["fig2"] and "causal_delta_ms" in fig_data["fig2"]

    # P11 regression locks: exact App C cov ratios, Table 2 negative BWT math wraps, and Table 7 macros/header
    assert "34{,}616" in body_clean and "53{,}766" in body_clean
    for neg_macro in (
        "STwoQwenLoriDBwtSql",
        "STwoQwenOploraBwtSql",
        "STwoQwenOLoraBwtSql",
        "STwoLlamaOploraBwtSql",
        "STwoLlamaOLoraBwtSql",
    ):
        assert f"$\\{neg_macro}$" in body_clean, f"Expected math-wrapped negative BWT cell $\\{neg_macro}$"
    for tok in (
        r"$\|(B{-}B_0)Q\|_F/\|B_0\|_F$",
        r"$\AblThreeELnReinitDropPp$",
        r"$\AblThreeELnContOwnDropPp^\dagger$",
        r"\textbf{\AblThreeENsGenDropPp}",
    ):
        assert tok in body_clean, f"Missing Table 7 regression token: {tok}"


def test_render_paper_md_byte_exact_and_gfm_invariants() -> None:
    """Verify PAPER.md is byte-exact, LF-only, <100 KiB, and satisfies all GFM/MathJax/anchor invariants."""
    assert (
        rpm.main(
            [
                "--paper-dir",
                str(REPO_ROOT / "paper"),
                "--output",
                str(REPO_ROOT / "PAPER.md"),
                "--check",
            ]
        )
        == 0
    )
    raw_bytes = (REPO_ROOT / "PAPER.md").read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in raw_bytes
    assert len(raw_bytes) < 100 * 1024
    md = raw_bytes.decode("utf-8")
    assert "Built with Llama" in md

    svgs = sorted(set(re.findall(r"!\[[^\]]*\]\((assets/fig[1-6]_[^)]+\.svg)\)", md)))
    assert len(svgs) == 6
    for rel_svg in svgs:
        assert (REPO_ROOT / rel_svg).is_file(), f"Missing referenced SVG: {rel_svg}"

    anchors = re.findall(r'<a\s+id="([^"]+)"></a>', md)
    assert len(anchors) == 70 and len(set(anchors)) == 70
    for n in range(1, 49):
        assert f'<a id="ref-{n}"></a>**[{n}]**' in md

    # Exact 13 uniform GFM tables with zero raw \| inside table rows
    tables: list[list[str]] = []
    cur: list[str] = []
    for ln in md.splitlines():
        if ln.startswith("|") and ln.endswith("|"):
            cur.append(ln)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    assert len(tables) == 13
    for tbl in tables:
        assert all(r"\|" not in r for r in tbl)
        assert len({len(r.strip("|").split("|")) for r in tbl}) == 1

    # Zero leaked TeX / unexpanded macros and zero stale denylist hits on PAPER.md
    macros = rpm._parse_macros(REPO_ROOT / "paper" / "generated_numbers.tex")
    assert rpm.validate_paper_markdown(md, repo_root=REPO_ROOT, macro_names=set(macros)) == []
    assert epn.check_stale_denylist(REPO_ROOT / "paper", repo_root=REPO_ROOT) == []


def test_render_paper_md_fail_closed_residue_and_table_checks(tmp_path: Path) -> None:
    """Verify validate_paper_markdown and check_stale_denylist fail closed on residue, CRLF, and stale tokens."""
    good_md = (REPO_ROOT / "PAPER.md").read_text(encoding="utf-8")
    assert rpm.validate_paper_markdown(good_md, repo_root=REPO_ROOT) == []

    # Leaked macro, raw < in math, raw \| in table, PII leak, CRLF
    bad_macro = good_md + "\nLeaked \\SysQwenPzSec here.\n"
    assert any("Unexpanded macro" in e for e in rpm.validate_paper_markdown(bad_macro))

    bad_lt = good_md.replace(r"\lt 10^{-7}", "< 10^{-7}", 1)
    assert any("Raw < or >" in e for e in rpm.validate_paper_markdown(bad_lt))

    bad_op = good_md + "\n$`\\operatorname{tr}(A)`$\n"
    assert any("operatorname" in e for e in rpm.validate_paper_markdown(bad_op))
    bad_tag = good_md + "\n$$ x = 1 \\tag{9} $$\n"
    assert any("tag{" in e for e in rpm.validate_paper_markdown(bad_tag))

    bad_pipe = good_md.replace("| Method |", r"| Method \|", 1)
    assert any("Raw '\\|'" in e or "Non-uniform" in e for e in rpm.validate_paper_markdown(bad_pipe))

    bad_pii = good_md + "\nPath /" + "root/leak\n"
    assert any("Banned PII" in e for e in rpm.validate_paper_markdown(bad_pii))

    bad_crlf = good_md.replace("\n", "\r\n", 1)
    assert any("CR/CRLF" in e for e in rpm.validate_paper_markdown(bad_crlf))

    # --check must fail closed on CRLF copy
    crlf_file = tmp_path / "PAPER.md"
    crlf_file.write_bytes(good_md.replace("\n", "\r\n").encode("utf-8"))
    assert (
        rpm.main(["--paper-dir", str(REPO_ROOT / "paper"), "--output", str(crlf_file), "--check"])
        == 1
    )

    # export_paper_numbers.check_stale_denylist must catch stale tokens in PAPER.md
    fake_paper = tmp_path / "paper"
    fake_paper.mkdir()
    _w_utf8(tmp_path / "PAPER.md", "Stale ratio 1,120.2x and 1.28 GiB and Y. Wei.\n")
    hits = epn.check_stale_denylist(fake_paper, repo_root=tmp_path)
    assert any("PAPER.md" in h and "stale_cov_ratio_1120_830" in h for h in hits)
    assert any("PAPER.md" in h and "stale_gib_1p28" in h for h in hits)
    assert any("PAPER.md" in h and "stale_bib_authors" in h for h in hits)
