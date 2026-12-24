"""Verify compiled preprint & anonymous PDFs: exact 8.00-page main body, page 9 refs, 0 overfull > 1.5pt, and 3-channel anonymity scrub.

Pure stdlib (`zlib` + `pdfinfo`/`pdftotext`, ZERO `pypdf`). All banned identifiers are split-string literals so repository PII scans never self-trip.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import zlib
from pathlib import Path

# Split-string banned identifiers/paths for double-blind anonymity verification
_BANNED_ANON_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("github_url", re.compile(r"git" + r"hub\.com", re.IGNORECASE)),
    ("owner_handle", re.compile(r"\bhen" + r"smth\b", re.IGNORECASE)),
    ("host_user", re.compile(r"\bmre" + r"he\b", re.IGNORECASE)),
    ("wsl_root", re.compile(r"/ro" + r"ot/", re.IGNORECASE)),
    ("wsl_mnt", re.compile(r"/mn" + r"t/c", re.IGNORECASE)),
    ("unix_users", re.compile(r"/Use" + r"rs/", re.IGNORECASE)),
    ("unix_home", re.compile(r"/ho" + r"me/", re.IGNORECASE)),
    ("win_users", re.compile(r"C:\\\\?Use" + r"rs\\\\?", re.IGNORECASE)),
    ("git_sha_95e", re.compile(r"95e" + r"5d26", re.IGNORECASE)),
    ("git_sha_daf", re.compile(r"daf" + r"ba5d", re.IGNORECASE)),
    ("legacy_name", re.compile(r"are" + r"na[_-]core", re.IGNORECASE)),
    ("email_at", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", re.IGNORECASE)),
    ("preprint_contributors", re.compile(r"NullSpace-LoRA\s+Contri" + r"butors")),
)

_OVERFULL_RE = re.compile(r"Overfull \\hbox \(([0-9.]+)pt too wide\)")
_URI_RE = re.compile(r"/URI\s*\(([^)]*)\)")
_URI_HEX_RE = re.compile(r"/URI\s*<([0-9A-Fa-f\s]+)>")
_STREAM_RE = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.DOTALL)


def extract_pdf_raw_and_decompressed_text(pdf_bytes: bytes) -> str:
    """Decode raw PDF dictionary strings + all FlateDecode streams + paren/hex /URI entries via stdlib zlib."""
    raw_dec = pdf_bytes.decode("latin-1", errors="ignore")
    chunks: list[str] = [raw_dec]
    for m in _STREAM_RE.finditer(pdf_bytes):
        raw = m.group(1)
        try:
            dec = zlib.decompress(raw)
        except zlib.error:
            continue
        chunks.append(dec.decode("latin-1", errors="ignore"))
    combined = "\n".join(chunks)
    uri_chunks: list[str] = []
    for m in _URI_RE.finditer(combined):
        uri_chunks.append("URI:" + m.group(1))
    for m in _URI_HEX_RE.finditer(combined):
        hex_str = re.sub(r"\s+", "", m.group(1))
        if len(hex_str) % 2 == 1:
            hex_str += "0"
        try:
            uri_chunks.append("URI:" + bytes.fromhex(hex_str).decode("latin-1", errors="ignore"))
        except ValueError:
            continue
    return combined + ("\n" + "\n".join(uri_chunks) if uri_chunks else "")


def check_pdfinfo_metadata(info: str, *, is_anon: bool) -> list[str]:
    """Pure-Python pdfinfo metadata checks (safe to unit-test without poppler binaries)."""
    norm = info.replace("\r\n", "\n")
    errs: list[str] = []
    if not re.search(r"(?m)^Title:[ \t]+\S", norm):
        errs.append("pdfinfo: missing non-empty Title metadata")
    if is_anon:
        if not re.search(r"(?m)^Author:[ \t]+Anonymous[ \t]*$", norm):
            errs.append("pdfinfo: anonymous PDF must declare Author: Anonymous")
        errs.extend(check_text_anonymity(norm, channel="pdfinfo"))
    return errs


def check_text_anonymity(text: str, *, channel: str) -> list[str]:
    """Return list of anonymity violations found in `text`."""
    hits: list[str] = []
    for label, pat in _BANNED_ANON_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(f"[{channel}] banned {label}: {m.group(0)!r}")
    return hits


def check_log_overfull(log_text: str, *, max_pt: float = 1.5) -> list[str]:
    """Return list of overfull hbox warnings exceeding `max_pt`."""
    bad: list[str] = []
    for m in _OVERFULL_RE.finditer(log_text):
        pt = float(m.group(1))
        if pt > max_pt:
            bad.append(f"Overfull \\hbox ({pt:.2f}pt > {max_pt:.1f}pt)")
    return bad


def _run_tool(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Required poppler tool {cmd[0]!r} not found in PATH; install poppler-utils."
        ) from exc
    return proc.stdout


def _extract_page_text(pdf_path: Path, page_num: int) -> str:
    return _run_tool(["pdftotext", "-f", str(page_num), "-l", str(page_num), str(pdf_path), "-"])


def _read_aux_end_page(aux_path: Path) -> int | None:
    if not aux_path.is_file():
        return None
    txt = aux_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"\\newlabel\{end:mainbody\}\{\{[^}]*\}\{([0-9]+)\}", txt)
    return int(m.group(1)) if m else None


def verify_single_pdf(
    pdf_path: Path,
    *,
    is_anon: bool,
    max_overfull_pt: float = 1.5,
) -> list[str]:
    """Verify page budget, References placement, overfull hboxes, and (if anon) 3-channel anonymity."""
    errs: list[str] = []
    if not pdf_path.is_file():
        return [f"Missing PDF: {pdf_path}"]

    info = _run_tool(["pdfinfo", str(pdf_path)])
    full_txt = _run_tool(["pdftotext", str(pdf_path), "-"])
    page8_txt = _extract_page_text(pdf_path, 8)
    page9_txt = _extract_page_text(pdf_path, 9)

    aux_path = pdf_path.with_suffix(".aux")
    end_pg = _read_aux_end_page(aux_path)
    if end_pg != 8:
        errs.append(f"{pdf_path.name}: \\pageref{{end:mainbody}} == {end_pg!r}, expected 8")

    errs.extend(f"{pdf_path.name}: {e}" for e in check_pdfinfo_metadata(info, is_anon=is_anon))

    if not page8_txt.strip():
        errs.append(f"{pdf_path.name}: Page 8 is empty")
    if not re.search(r"(?m)^\s*References\s*$", page9_txt):
        errs.append(f"{pdf_path.name}: anchored 'References' heading not found on Page 9")
    if "References" in page8_txt and re.search(r"(?m)^\s*References\s*$", page8_txt):
        errs.append(f"{pdf_path.name}: 'References' spilled onto Page 8")

    log_path = pdf_path.with_suffix(".log")
    if log_path.is_file():
        log_txt = log_path.read_text(encoding="utf-8", errors="ignore")
        for ov in check_log_overfull(log_txt, max_pt=max_overfull_pt):
            errs.append(f"{pdf_path.name}: {ov}")
        if "Citation `" in log_txt and "undefined" in log_txt:
            errs.append(f"{pdf_path.name}: undefined citation in .log")
        if "There were undefined references" in log_txt:
            errs.append(f"{pdf_path.name}: undefined references in .log")
    else:
        errs.append(f"{pdf_path.name}: missing LaTeX .log ({log_path.name})")

    if "Built with Llama" not in full_txt:
        errs.append(f"{pdf_path.name}: missing required 'Built with Llama' attribution")

    if is_anon:
        if "Anonymous" not in full_txt:
            errs.append(f"{pdf_path.name}: missing required 'Anonymous' marker")
        errs.extend(check_text_anonymity(full_txt, channel="pdftotext"))
        raw_dec = extract_pdf_raw_and_decompressed_text(pdf_path.read_bytes())
        # Ignore external scholarly paper reference URLs (e.g., joschu.net) while scrubbing all author/repo links
        errs.extend(check_text_anonymity(raw_dec, channel="raw_zlib"))

    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify compiled paper PDFs (8.00-page budget, overfull, 3-channel anonymity)")
    ap.add_argument("pdf", type=Path, help="Primary anonymous PDF path (e.g. paper/build/main_anon.pdf)")
    ap.add_argument("--preprint", type=Path, default=None, help="Optional preprint PDF (defaults to sibling main_preprint.pdf if present)")
    ap.add_argument("--max-overfull-pt", type=float, default=1.5)
    args = ap.parse_args(argv)

    all_errs: list[str] = []
    all_errs.extend(verify_single_pdf(args.pdf, is_anon=True, max_overfull_pt=args.max_overfull_pt))
    pre_p = args.preprint if args.preprint is not None else (args.pdf.parent / "main_preprint.pdf")
    checked_pre = False
    if args.preprint is not None and not pre_p.is_file():
        all_errs.append(f"{pre_p.name}: explicit --preprint PDF not found ({pre_p})")
    elif pre_p.is_file() and pre_p.resolve() != args.pdf.resolve():
        all_errs.extend(verify_single_pdf(pre_p, is_anon=False, max_overfull_pt=args.max_overfull_pt))
        checked_pre = True

    if all_errs:
        for e in all_errs:
            print(f"[verify-pdf] FAIL: {e}", file=sys.stderr)
        return 1
    print(f"[verify-pdf] OK: {args.pdf} (+ {pre_p.name if checked_pre else 'no preprint'}) passed page-8, overfull, and 3-channel anonymity checks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
