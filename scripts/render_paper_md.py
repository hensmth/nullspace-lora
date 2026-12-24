"""Deterministic pure-stdlib LaTeX-to-GitHub-Markdown renderer for NullSpace-LoRA PAPER.md.

Generates `PAPER.md` deterministically from `paper/body.tex`, `paper/generated_numbers.tex`,
and `paper/main.bbl`, applying all GitHub GFM + MathJax safety rules (universal ``$`...`$``
inline math, ``$$...$$`` display math with ``gathered``, paired ``\\lVert``/``\\rVert`` &
``\\lvert``/``\\rvert``, ``\\lt``/``\\gt``, zero-``<br>`` anchors, and 13 uniform GFM tables).

Usage:
    python scripts/render_paper_md.py           # write PAPER.md (LF, UTF-8 no-BOM)
    python scripts/render_paper_md.py --check   # fail-closed residue + byte-exact drift check
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_RELEASE_PDF_URL = (
    "https://github.com/hensmth/nullspace-lora/releases/download/v2.0.0/main_preprint.pdf"
)

_MACRO_PREFIXES = (
    "Abl",
    "SThree",
    "STwo",
    "Grpo",
    "Sys",
    "Theory",
    "Compute",
    "LeanOne",
    "Legacy",
    "Unseen",
)

_UNIT_WORDS = r"(?:s|ms|h|pp|GiB|MiB|KiB|kWh|kg|W|kg/kWh|tok/s)"
_SIMPLE_NUM_RE = re.compile(
    r"^(?:"
    r"(?:\\sim|\\approx)\s*"
    r"|[+-]?\s*"
    r")?"
    r"(?:\d+(?:(?:\{,\}|,)\d{3})*(?:\.\d+)?)"
    r"(?:\s*(?:\\text\{\s*" + _UNIT_WORDS + r"\s*\}|\\%|\\times|\%))?"
    r"(?:\s*\^\{\s*(?:\\dagger|\\ddagger|\\S|\*)\s*\}|\s*\^(?:\\dagger|\\ddagger|\\S|\*))?$"
)
_SIMPLE_BOLD_NUM_RE = re.compile(
    r"^(?:\\boldsymbol\{-\})?"
    r"\\mathbf\{([+-]?\d+(?:(?:\{,\}|,)\d{3})*(?:\.\d+)?)\}"
    r"(?:\\boldsymbol\{\\times\}|\\times)?$"
)
_FOOTNOTE_SYM_MAP = {
    r"^\dagger": "†",
    r"^{\dagger}": "†",
    r"^\ddagger": "‡",
    r"^{\ddagger}": "‡",
    r"^\S": "§",
    r"^{\S}": "§",
    r"^*": "*",
    r"^{*}": "*",
}

_BANNED_PII_LITS = (
    "/" + "root/",
    "/" + "Users/",
    "/" + "home/",
    "C:\\" + "Users\\",
    "hf" + "_",
    "TB" + "D",
)

_LATEX_ACCENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\{\\'\{\\i\}\}|\{\\'\\i\}|\\'\{\\i\}|\\'\\i"), "í"),
    (re.compile(r"\{\\v\{c\}\}|\\v\{c\}"), "č"),
    (re.compile(r"\{\\'a\}|\{\\'\{a\}\}|\\'\{a\}|\\'a"), "á"),
    (re.compile(r"\{\\'e\}|\{\\'\{e\}\}|\\'\{e\}|\\'e"), "é"),
    (re.compile(r"\{\\'o\}|\{\\'\{o\}\}|\\'\{o\}|\\'o"), "ó"),
    (re.compile(r"\{\\'u\}|\{\\'\{u\}\}|\\'\{u\}|\\'u"), "ú"),
    (re.compile(r"\{\\`e\}|\\`\{e\}|\\`e"), "è"),
    (re.compile(r"\{\\\"u\}|\\\"\{u\}|\\\"u"), "ü"),
    (re.compile(r"\{\\\"o\}|\\\"\{o\}|\\\"o"), "ö"),
    (re.compile(r"\{\\\"a\}|\\\"\{a\}|\\\"a"), "ä"),
    (re.compile(r"\{\\~n\}|\\~\{n\}|\\~n"), "ñ"),
    (re.compile(r"\{\\c\{c\}\}|\\c\{c\}"), "ç"),
]


def github_slug(heading: str) -> str:
    """Reproduce github-slugger anchor IDs for Markdown headings."""
    raw = re.sub(r"<[^>]+>", "", heading)
    raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
    raw = raw.replace("`", "").replace("*", "").strip().lower()
    slug = re.sub(r"[^\w\s-]", "", raw)
    return slug.replace(" ", "-")


def _read_lf(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _strip_tex_comments(tex: str) -> str:
    out_lines: list[str] = []
    for line in tex.split("\n"):
        i = 0
        cut = len(line)
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                i += 2
                continue
            if ch == "%":
                cut = i
                break
            i += 1
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _find_matching_brace(s: str, open_idx: int) -> int:
    assert open_idx < len(s) and s[open_idx] == "{", f"Expected '{{' at {open_idx}"
    depth = 0
    i = open_idx
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched '{{' at index {open_idx}: {s[open_idx : open_idx + 60]!r}")


def _find_matching_bracket(s: str, open_idx: int) -> int:
    assert open_idx < len(s) and s[open_idx] == "[", f"Expected '[' at {open_idx}"
    depth = 0
    i = open_idx
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s):
            i += 2
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"Unmatched '[' at index {open_idx}")


def _extract_cmd_arg(s: str, cmd: str, start: int = 0) -> tuple[int, int, str] | None:
    pat = re.compile(r"\\" + re.escape(cmd) + r"(?![A-Za-z])")
    m = pat.search(s, start)
    if m is None:
        return None
    i = m.end()
    while i < len(s) and s[i] in " \t\n":
        i += 1
    if i >= len(s) or s[i] != "{":
        return None
    end = _find_matching_brace(s, i)
    return m.start(), end + 1, s[i + 1 : end]


def _replace_cmd_1arg(s: str, cmd: str, fn) -> str:
    pat = re.compile(r"\\" + re.escape(cmd) + r"(?![A-Za-z])")
    out: list[str] = []
    pos = 0
    while True:
        m = pat.search(s, pos)
        if m is None:
            out.append(s[pos:])
            break
        i = m.end()
        while i < len(s) and s[i] in " \t":
            i += 1
        if i >= len(s) or s[i] != "{":
            out.append(s[pos : m.end()])
            pos = m.end()
            continue
        end = _find_matching_brace(s, i)
        out.append(s[pos : m.start()])
        out.append(fn(s[i + 1 : end]))
        pos = end + 1
    return "".join(out)


def _replace_cmd_2arg(s: str, cmd: str, fn) -> str:
    pat = re.compile(r"\\" + re.escape(cmd) + r"(?![A-Za-z])")
    out: list[str] = []
    pos = 0
    while True:
        m = pat.search(s, pos)
        if m is None:
            out.append(s[pos:])
            break
        i1 = m.end()
        while i1 < len(s) and s[i1] in " \t":
            i1 += 1
        if i1 >= len(s) or s[i1] != "{":
            out.append(s[pos : m.end()])
            pos = m.end()
            continue
        e1 = _find_matching_brace(s, i1)
        i2 = e1 + 1
        while i2 < len(s) and s[i2] in " \t":
            i2 += 1
        if i2 >= len(s) or s[i2] != "{":
            out.append(s[pos : m.end()])
            pos = m.end()
            continue
        e2 = _find_matching_brace(s, i2)
        out.append(s[pos : m.start()])
        out.append(fn(s[i1 + 1 : e1], s[i2 + 1 : e2]))
        pos = e2 + 1
    return "".join(out)


def _parse_macros(gen_tex_path: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    for line in _read_lf(gen_tex_path).split("\n"):
        m = re.match(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", line.strip())
        if m:
            macros[m.group(1)] = m.group(2)
    assert len(macros) >= 600, f"Expected >= 600 macros in {gen_tex_path}, got {len(macros)}"
    return macros


def _unwrap_ensuremath(val: str) -> tuple[bool, str]:
    s = val.strip()
    if s.startswith(r"\ensuremath{") and _find_matching_brace(s, len(r"\ensuremath")) == len(s) - 1:
        return True, s[len(r"\ensuremath{") : -1]
    return False, val


def _expand_macros_stateful(tex: str, macros: dict[str, str]) -> str:
    """Single-pass macro expansion tracking math mode for \\ensuremath macros."""
    out: list[str] = []
    n = len(tex)
    i = 0
    in_inline_math = False
    display_env: str | None = None
    env_pat = re.compile(r"\\(begin|end)\{(equation\*?|align\*?)\}")

    while i < n:
        ch = tex[i]
        if ch == "$":
            if i > 0 and tex[i - 1] == "\\":
                out.append("$")
                i += 1
                continue
            in_inline_math = not in_inline_math
            out.append("$")
            i += 1
            continue
        if ch == "\\":
            em = env_pat.match(tex, i)
            if em:
                kind, env = em.group(1), em.group(2)
                if kind == "begin":
                    display_env = env
                elif display_env == env:
                    display_env = None
                out.append(em.group(0))
                i = em.end()
                continue
            mm = re.match(r"\\([A-Za-z]+)(?![A-Za-z])", tex[i:])
            if mm and mm.group(1) in macros:
                name = mm.group(1)
                is_ens, payload = _unwrap_ensuremath(macros[name])
                if is_ens:
                    if in_inline_math or display_env is not None:
                        out.append(payload)
                    else:
                        out.append(f"${payload}$")
                else:
                    out.append(payload)
                i += len(mm.group(0))
                continue
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _parse_bbl(bbl_path: Path) -> tuple[dict[str, int], list[str]]:
    raw = _read_lf(bbl_path)
    first = raw.find(r"\bibitem[")
    assert first != -1, f"No \\bibitem found in {bbl_path}"
    end = raw.find(r"\end{thebibliography}")
    body = raw[first:end] if end != -1 else raw[first:]
    chunks = [c.strip() for c in re.split(r"(?=\\bibitem\[)", body, flags=re.S) if c.strip()]
    assert len(chunks) == 48, f"Expected 48 references in {bbl_path}, got {len(chunks)}"

    bib_index: dict[str, int] = {}
    rendered: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        b_open = chunk.index("[")
        b_close = _find_matching_bracket(chunk, b_open)
        k_open = chunk.index("{", b_close + 1)
        k_close = _find_matching_brace(chunk, k_open)
        key = chunk[k_open + 1 : k_close].strip()
        bib_index[key] = idx
        txt = chunk[k_close + 1 :].strip()

        # Collapse line wraps first while preserving accents and commands
        txt = re.sub(r"\s*\n\s*", " ", txt)

        # 1. Decode LaTeX accents BEFORE brace stripping
        for pat, rep in _LATEX_ACCENTS:
            txt = pat.sub(rep, txt)

        # 2. {\natexlab{a|b}} -> a|b
        txt = re.sub(r"\{\\natexlab\{([a-z])\}\}", r"\1", txt)

        # 3. Link \doi{X}, \url{X}, and arXiv:XXXX.XXXXX BEFORE \emph
        txt = _replace_cmd_1arg(txt, "doi", lambda x: f"doi: [{x.strip()}](https://doi.org/{x.strip()})")
        txt = _replace_cmd_1arg(txt, "url", lambda x: f"[{x.strip()}]({x.strip()})")
        txt = re.sub(
            r"(?<!\[)arXiv:(\d{4}\.\d{4,5})",
            lambda m: f"[arXiv:{m.group(1)}](https://arxiv.org/abs/{m.group(1)})",
            txt,
        )

        # 4. Clean \penalty0, \newblock, ~, --, \emph{X} -> *X*
        txt = txt.replace(r"\penalty0", "")
        txt = txt.replace(r"\newblock", " ")
        txt = txt.replace("~", " ")
        txt = txt.replace("--", "–")
        txt = _replace_cmd_1arg(txt, "emph", lambda x: f"*{x.strip()}*")

        # 5. Fixed-point {([^{}]*)} strip LAST
        prev = None
        while prev != txt:
            prev = txt
            txt = re.sub(r"\{([^{}]*)\}", r"\1", txt)

        txt = re.sub(r"[ \t]{2,}", " ", txt).strip()
        txt = re.sub(r"\s+([.,;:])", r"\1", txt)
        rendered.append(f'<a id="ref-{idx}"></a>**[{idx}]** {txt}')

    return bib_index, rendered


def _fix_math_bars_and_ltgt(expr: str, *, is_display: bool) -> str:
    """Apply G2 (display escapes), G3 (paired lVert/rVert & lvert/rvert), and G4 (lt/gt)."""
    s = expr.replace(r"\operatorname{", r"\mathrm{")
    if is_display:
        s = s.replace(r"\{", r"\lbrace ")
        s = s.replace(r"\}", r"\rbrace ")
        s = s.replace(r"\,", " ")
        s = s.replace(r"\;", " ")
        s = s.replace(r"\!", "")

    # G3: pair \| -> \lVert / \rVert and raw | -> \lvert / \rvert
    out: list[str] = []
    d_open = False
    s_open = False
    i = 0
    n = len(s)
    while i < n:
        if s[i] == "\\" and i + 1 < n and s[i + 1] == "|":
            tok = r"\rVert" if d_open else r"\lVert"
            d_open = not d_open
            nxt = s[i + 2] if i + 2 < n else ""
            out.append(tok + (" " if nxt.isalpha() else ""))
            i += 2
            continue
        if s[i] == "\\" and i + 1 < n:
            # Preserve escaped commands like \mid, \lvert, \rvert, \lVert, \rVert
            mm = re.match(r"\\[A-Za-z]+", s[i:])
            if mm:
                out.append(mm.group(0))
                i += len(mm.group(0))
                continue
            out.append(s[i : i + 2])
            i += 2
            continue
        if s[i] == "|":
            tok = r"\rvert" if s_open else r"\lvert"
            s_open = not s_open
            nxt = s[i + 1] if i + 1 < n else ""
            out.append(tok + (" " if nxt.isalpha() else ""))
            i += 1
            continue
        out.append(s[i])
        i += 1
    assert not d_open and not s_open, f"Unpaired norm/abs bar in math expression: {expr!r}"
    s = "".join(out)

    # G4: rewrite < and > to \lt and \gt with safe spacing before alphanumeric chars
    s = s.replace("{<}", r"{\lt}").replace("{>}", r"{\gt}")
    s = re.sub(r"<(?=[A-Za-z0-9])", r"\\lt ", s).replace("<", r"\lt")
    s = re.sub(r">(?=[A-Za-z0-9])", r"\\gt ", s).replace(">", r"\gt")

    if not is_display:
        s = s.replace("^*", r"^{\ast}")
    return s


def _try_unwrap_simple_math(inner: str) -> str | None:
    """Safely unwrap standalone simple numbers/units/multipliers/symbols to plain text."""
    s = inner.strip()
    if not s:
        return ""
    if s in _FOOTNOTE_SYM_MAP:
        return f"<sup>{_FOOTNOTE_SYM_MAP[s]}</sup>"
    if s == r"\text{CO}_2\text{e}":
        return "CO<sub>2</sub>e"
    if s == r"73^\circ\text{C}":
        return "73°C"
    if s == r"\approx 0\%":
        return "≈ 0%"
    if s == r"\times 6":
        return "×6"
    if s == r"\times":
        return "×"
    if s == r"\downarrow":
        return "↓"
    if s == r"\uparrow":
        return "↑"

    bm = _SIMPLE_BOLD_NUM_RE.fullmatch(s)
    if bm:
        val = bm.group(1).replace("{,}", ",")
        if s.startswith(r"\boldsymbol{-}"):
            val = "−" + val.lstrip("-")
        elif val.startswith("-"):
            val = "−" + val[1:]
        suffix = "×" if (r"\times" in s) else ""
        return f"**{val}{suffix}**"

    if not _SIMPLE_NUM_RE.fullmatch(s):
        return None

    # Extract optional trailing footnote symbol
    sup = ""
    fm = re.search(r"\s*\^(?:\{(\\dagger|\\ddagger|\\S|\*)\}|(\\dagger|\\ddagger|\\S|\*))$", s)
    if fm:
        sym = fm.group(1) or fm.group(2)
        sym_map = {r"\dagger": "†", r"\ddagger": "‡", r"\S": "§", "*": "*"}
        sup = f"<sup>{sym_map[sym]}</sup>"
        s = s[: fm.start()].strip()

    s = s.replace("{,}", ",")
    s = re.sub(r"^\\sim\s*", "~", s)
    s = re.sub(r"^\\approx\s*", "≈ ", s)
    if s.startswith("-"):
        s = "−" + s[1:].lstrip()
    s = re.sub(r"\s*\\text\{\s*(" + _UNIT_WORDS + r")\s*\}", r" \1", s)
    s = s.replace(r"\%", "%").replace(r"\times", "×")
    s = re.sub(r"\s+%", "%", s)
    s = re.sub(r"\s+×", "×", s)
    return f"{s}{sup}"


def _wrap_inline_math(inner: str) -> str:
    cleaned = _fix_math_bars_and_ltgt(inner.strip(), is_display=False)
    return f"$`{cleaned}`$"


def _process_inline_math_2pass(text: str) -> str:
    """Apply G1 2-pass simple-number/range unwrapper + universal ``$`...`$``."""
    # Pre-handle special glued idioms before range/standalone scanning
    text = text.replace(r"\texttt{[A,B,C,C,B,A]}$\times 6$", "`[A,B,C,C,B,A]`×6")
    text = text.replace(r"MATH-64$\times$8", "MATH-64×8")
    text = text.replace(r"$\text{CO}_2\text{e}$", "CO<sub>2</sub>e")
    text = text.replace(r"$73^\circ\text{C}$", "73°C")

    # Tokenize into literal text segments and inline $...$ spans (never crossing $$)
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(text)
    buf: list[str] = []
    while i < n:
        if text[i] == "\\" and i + 1 < n and text[i + 1] == "$":
            buf.append("$")
            i += 2
            continue
        if text[i] == "$" and (i + 1 >= n or text[i + 1] != "$"):
            if buf:
                tokens.append(("text", "".join(buf)))
                buf = []
            j = i + 1
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if text[j] == "$":
                    break
                j += 1
            assert j < n, f"Unclosed inline $ in: {text[i : i + 80]!r}"
            tokens.append(("math", text[i + 1 : j]))
            i = j + 1
            continue
        buf.append(text[i])
        i += 1
    if buf:
        tokens.append(("text", "".join(buf)))

    # Pass 1: Ranges ("math", A), ("text", "--"), ("math", B)
    out: list[str] = []
    k = 0
    nt = len(tokens)
    while k < nt:
        if (
            k + 2 < nt
            and tokens[k][0] == "math"
            and tokens[k + 1] == ("text", "--")
            and tokens[k + 2][0] == "math"
        ):
            a_raw, b_raw = tokens[k][1], tokens[k + 2][1]
            a_u = _try_unwrap_simple_math(a_raw)
            b_u = _try_unwrap_simple_math(b_raw)
            if a_u is not None and b_u is not None:
                out.append(f"{a_u}–{b_u}")
            elif (a_u is not None) ^ (b_u is not None):
                merged = f"{a_raw.strip()}\\text{{--}}{b_raw.strip()}"
                out.append(_wrap_inline_math(merged))
            else:
                out.append(f"{_wrap_inline_math(a_raw)}–{_wrap_inline_math(b_raw)}")
            k += 3
            continue

        kind, val = tokens[k]
        if kind == "math":
            u = _try_unwrap_simple_math(val)
            out.append(u if u is not None else _wrap_inline_math(val))
        else:
            out.append(val)
        k += 1

    return "".join(out)


def _fmt_bold(x: str) -> str:
    if not x.strip():
        return x
    m = re.match(r"^([ \t]*)(.*?)([ \t]*)$", x, flags=re.S)
    assert m is not None
    return f"{m.group(1)}**{m.group(2)}**{m.group(3)}"


def _fmt_italic(x: str) -> str:
    if not x.strip():
        return x
    m = re.match(r"^([ \t]*)(.*?)([ \t]*)$", x, flags=re.S)
    assert m is not None
    return f"{m.group(1)}*{m.group(2)}*{m.group(3)}"


def _normalize_emphasis_spacing(text: str) -> str:
    """Merge genuinely adjacent bold spans (G6) without ever crossing unbolded prose."""
    protected: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        protected.append(m.group(0))
        return f"\x00P{len(protected) - 1}\x00"

    s = re.sub(r"\$`[^`]+`\$|`[^`]+`", _stash, text)
    prev = None
    while prev != s:
        prev = s
        s = s.replace("****", "").replace("** **", " ")
    return re.sub(r"\x00P(\d+)\x00", lambda m: protected[int(m.group(1))], s)


def _convert_inline_tex(
    text: str,
    *,
    label_map: dict[str, tuple[str, str]],
    bib_index: dict[str, int],
) -> str:
    """Convert inline LaTeX prose, citations, refs, macros, and math to GFM."""
    s = text

    # 1. Strip \texorpdfstring{a}{b} -> b before ref resolution
    s = _replace_cmd_2arg(s, "texorpdfstring", lambda _a, b: b)

    # 2. Merge adjacent \texttt{...}\allowbreak\texttt{...}
    s = s.replace(r"\allowbreak", "")
    s = re.sub(r"\\texttt\{([^{}]*)\}\\texttt\{([^{}]*)\}", r"\\texttt{\1\2}", s)

    # 3. Resolve \eqref and \ref in strict 5-step order
    def _lbl_num(key: str) -> str:
        assert key in label_map, f"Unknown \\ref label: {key!r}"
        return label_map[key][0]

    def _lbl_id(key: str) -> str:
        assert key in label_map, f"Unknown \\ref label: {key!r}"
        return label_map[key][1]

    # Step (1): \eqref{eq:X} -> [Eq. (N)](#eq-N)
    s = re.sub(
        r"\\eqref\{([^}]+)\}",
        lambda m: f"[Eq. ({_lbl_num(m.group(1))})](#{_lbl_id(m.group(1))})",
        s,
    )
    # Step (2): Figure~\ref{k}([a-c]) -> [Figure N\1](#fig-N)
    s = re.sub(
        r"Figure(?:~|\s)+\\ref\{([^}]+)\}([a-c])\b",
        lambda m: f"[Figure {_lbl_num(m.group(1))}{m.group(2)}](#{_lbl_id(m.group(1))})",
        s,
    )
    # Step (3): plural ranges (Figures|Tables|Propositions|Appendices)~\ref{a}--\ref{b}
    s = re.sub(
        r"(Figures|Tables|Propositions|Appendices)(?:~|\s)+\\ref\{([^}]+)\}--\\ref\{([^}]+)\}",
        lambda m: (
            f"{m.group(1)} [{_lbl_num(m.group(2))}](#{_lbl_id(m.group(2))})"
            f"–[{_lbl_num(m.group(3))}](#{_lbl_id(m.group(3))})"
        ),
        s,
    )
    # Step (4): plural pairs (Tables|Propositions|Sections)~\ref{a} and~\ref{b}
    s = re.sub(
        r"(Tables|Propositions|Sections)(?:~|\s)+\\ref\{([^}]+)\}\s+and(?:~|\s)+\\ref\{([^}]+)\}",
        lambda m: (
            f"{m.group(1)} [{_lbl_num(m.group(2))}](#{_lbl_id(m.group(2))})"
            f" and [{_lbl_num(m.group(3))}](#{_lbl_id(m.group(3))})"
        ),
        s,
    )
    # Step (5): singular (Figure|Table|Section|Appendix|Theorem|Proposition|Prop\.)~\ref{k}
    s = re.sub(
        r"(Figure|Table|Section|Appendix|Theorem|Proposition|Prop\\\.)(?:~|\s)+\\ref\{([^}]+)\}",
        lambda m: (
            f"[{m.group(1).replace(chr(92), '')} {_lbl_num(m.group(2))}](#{_lbl_id(m.group(2))})"
        ),
        s,
    )
    # Any remaining bare \ref{k}
    s = re.sub(
        r"\\ref\{([^}]+)\}",
        lambda m: f"[{_lbl_num(m.group(1))}](#{_lbl_id(m.group(1))})",
        s,
    )

    # 4. Sort and link all \citep{...} calls ascending by main.bbl index
    def _cite_repl(m: re.Match[str]) -> str:
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        nums = sorted(bib_index[k] for k in keys)
        inner = ", ".join(f"[{n}](#ref-{n})" for n in nums)
        return f"[{inner}]"

    s = re.sub(r"~?\\citep\{([^}]+)\}", lambda m: " " + _cite_repl(m), s)
    s = re.sub(r"\(\s+\[", "([", s)
    s = re.sub(r"^\s+\[", "[", s)

    # 5. Inline formatting commands BEFORE math unwrapping (balanced-brace!)
    s = _replace_cmd_1arg(
        s,
        "texttt",
        lambda x: "`" + x.replace(r"\_", "_").replace(r"\%", "%").replace(r"\&", "&") + "`",
    )
    s = _replace_cmd_1arg(s, "textsc", lambda x: x)
    s = _replace_cmd_1arg(s, "textbf", _fmt_bold)
    s = _replace_cmd_1arg(s, "textit", _fmt_italic)
    s = _replace_cmd_1arg(s, "emph", _fmt_italic)

    # 6. Inline math 2-pass unwrapping + universal $`...`$
    s = _process_inline_math_2pass(s)

    # 7. Protect math & code spans before text-level TeX punctuation cleanups
    protected: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        protected.append(m.group(0))
        return f"\x00T{len(protected) - 1}\x00"

    s = re.sub(r"\$`[^`]+`\$|`[^`]+`", _stash, s)

    s = re.sub(r"(?<!\\)\\ ", " ", s)
    s = s.replace("~", " ")
    s = s.replace("---", "—")
    s = s.replace("--", "–")
    s = s.replace(r"\&", "&")
    s = s.replace(r"\%", "%")
    s = s.replace(r"\_", "_")
    s = s.replace(r"\#", "#")
    s = s.replace("{,}", ",")
    s = re.sub(r"\\qedhere\b|\\qed\b", "∎", s)
    # Remove harmless grouping braces around digits like 2{,}048 (already replaced) or {n}
    s = re.sub(r"\x00T(\d+)\x00", lambda m: protected[int(m.group(1))], s)

    # 8. G6 bold/italic edge-space cleanup & merge
    s = _normalize_emphasis_spacing(s)

    # Collapse spaces introduced by citation/punctuation handling
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _render_display_equation(
    env: str,
    inner: str,
    *,
    eq_num: int | None,
    in_blockquote: bool,
) -> tuple[str, bool]:
    """Render equation / equation* / align* to GitHub $$...$$ (G2 + G3 + G4)."""
    has_qed = False
    s = re.sub(r"\\label\{[^}]+\}", "", inner).strip()
    if r"\tag*{\qedsymbol}" in s:
        s = s.replace(r"\tag*{\qedsymbol}", "").strip()
        has_qed = True

    if env == "align*":
        rows = [r.strip() for r in s.split(r"\\") if r.strip()]
        clean_rows: list[str] = []
        for row in rows:
            row = re.sub(r"\s*&\s*", " ", row)
            row = re.sub(r"\s+", " ", row).strip()
            row = _fix_math_bars_and_ltgt(row, is_display=True)
            clean_rows.append(row)
        prefix = "> " if in_blockquote else ""
        return "\n\n".join(f"{prefix}$$ {r} $$" for r in clean_rows), has_qed
    else:
        if r"\begin{aligned}" in s and r"\\" not in s:
            s = s.replace(r"\begin{aligned}", "").replace(r"\end{aligned}", "")
            s = re.sub(r"\s*&\s*", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        expr = _fix_math_bars_and_ltgt(s, is_display=True)

    tag = f" \\qquad \\text{{({eq_num})}}" if eq_num is not None else ""
    line = f"$$ {expr}{tag} $$"
    if in_blockquote:
        return f"> {line}", has_qed
    return line, has_qed


def _split_latex_row_cells(row: str) -> list[str]:
    """Split a LaTeX tabular row on unescaped & while respecting nested braces."""
    cells: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(row)
    while i < n:
        ch = row[i]
        if ch == "\\" and i + 1 < n:
            buf.append(row[i : i + 2])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "&" and depth == 0:
            cells.append("".join(buf).strip())
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def _parse_multicolumn(cell: str) -> tuple[int, str] | None:
    s = cell.strip()
    if not s.startswith(r"\multicolumn"):
        return None
    i1 = s.index("{", len(r"\multicolumn"))
    e1 = _find_matching_brace(s, i1)
    span = int(s[i1 + 1 : e1].strip())
    i2 = s.index("{", e1 + 1)
    e2 = _find_matching_brace(s, i2)
    i3 = s.index("{", e2 + 1)
    e3 = _find_matching_brace(s, i3)
    return span, s[i3 + 1 : e3].strip()


def _format_gfm_table(headers: list[str], rows: list[list[str]]) -> str:
    ncols = len(headers)
    assert ncols >= 2, f"Invalid GFM table with {ncols} columns"
    for r in rows:
        assert len(r) == ncols, f"Non-uniform GFM table row: expected {ncols}, got {len(r)}: {r!r}"
    # Guard against any raw | inside cell text
    def _clean_cell(c: str) -> str:
        c = re.sub(r"\s+", " ", c).strip()
        assert "|" not in c, f"Raw pipe leaked into GFM table cell: {c!r}"
        return c

    hdr = [_clean_cell(h) for h in headers]
    align = ["---"] + ["---:" for _ in range(ncols - 1)]
    lines = [
        "| " + " | ".join(hdr) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(_clean_cell(c) for c in r) + " |")
    return "\n".join(lines)


def _render_table_env(
    table_tex: str,
    *,
    tab_num: int,
    tab_label: str,
    label_map: dict[str, tuple[str, str]],
    bib_index: dict[str, int],
) -> str:
    """Render each of the 7 LaTeX tables into uniform GFM sub-tables (total 13 tables)."""
    cap_info = _extract_cmd_arg(table_tex, "caption")
    assert cap_info is not None, f"Missing \\caption in Table {tab_num}"
    caption_md = _convert_inline_tex(cap_info[2], label_map=label_map, bib_index=bib_index)
    # Strip leading redundant bold prefix spacing cleanly
    caption_line = f'<a id="tab-{tab_num}"></a>**Table {tab_num}.** {caption_md}'

    # Extract tabular body using balanced-brace spec scan (handles @{} in col spec!)
    tb_start = table_tex.index(r"\begin{tabular}")
    spec_open = table_tex.index("{", tb_start + len(r"\begin{tabular}"))
    spec_close = _find_matching_brace(table_tex, spec_open)
    tb_end = table_tex.index(r"\end{tabular}", spec_close + 1)
    tabular_body = table_tex[spec_close + 1 : tb_end]

    # Extract optional footnote after \end{tabular}
    after_tab = table_tex[tb_end + len(r"\end{tabular}") :]
    footnote_md = ""
    fn_m = re.search(r"\{\\raggedright\\footnotesize\s+(.*?)\\par\}", after_tab, flags=re.S)
    if fn_m:
        footnote_md = _convert_inline_tex(fn_m.group(1), label_map=label_map, bib_index=bib_index)

    # Parse tabular lines (split on \\ or structural rules)
    raw_lines: list[str] = []
    for ln in tabular_body.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s in {r"\toprule", r"\midrule", r"\bottomrule"}:
            raw_lines.append(s)
            continue
        raw_lines.append(re.sub(r"\\\\\s*$", "", s).strip())

    def _conv_cell(c: str) -> str:
        mc = _parse_multicolumn(c)
        if mc is not None:
            c = mc[1]
        return _convert_inline_tex(c, label_map=label_map, bib_index=bib_index)

    blocks: list[str] = [caption_line]

    if tab_label in {"tab:systems", "tab:app_sft_ext", "tab:app_grpo_ext"}:
        data_lines = [ln for ln in raw_lines if ln not in {r"\toprule", r"\midrule", r"\bottomrule"}]
        headers = [_conv_cell(c) for c in _split_latex_row_cells(data_lines[0])]
        rows = [[_conv_cell(c) for c in _split_latex_row_cells(ln)] for ln in data_lines[1:]]
        blocks.append(_format_gfm_table(headers, rows))

    elif tab_label == "tab:sft_cl":
        # Table 2: 9 cols, split into Qwen and Llama sub-tables
        data_lines = [ln for ln in raw_lines if ln not in {r"\toprule", r"\midrule", r"\bottomrule"}]
        # Line 0 is group header (& \multicolumn{4}...); Line 1 is actual 9-col header
        headers = [_conv_cell(c) for c in _split_latex_row_cells(data_lines[1])]
        cur_sub: str | None = None
        cur_rows: list[list[str]] = []
        for ln in data_lines[2:]:
            mc = _parse_multicolumn(ln)
            if mc is not None and mc[0] == 9:
                if cur_sub is not None and cur_rows:
                    blocks.append(cur_sub)
                    blocks.append(_format_gfm_table(headers, cur_rows))
                sub_txt = _convert_inline_tex(mc[1], label_map=label_map, bib_index=bib_index)
                cur_sub = f"**Table 2 — {sub_txt}** (Left: Step 1A SFT, $`S=3`$ · Right: Step 1B 4-Task CL, $`S=2`$)"
                cur_rows = []
            else:
                cur_rows.append([_conv_cell(c) for c in _split_latex_row_cells(ln)])
        if cur_sub is not None and cur_rows:
            blocks.append(cur_sub)
            blocks.append(_format_gfm_table(headers, cur_rows))

    elif tab_label == "tab:rlvr":
        # Table 3: 3 sub-tables (Panel A 5 cols, Panel B Llama 8 cols, Panel B Qwen 8 cols)
        data_lines = [ln for ln in raw_lines if ln not in {r"\toprule", r"\midrule", r"\bottomrule"}]
        # Find Panel A & Panel B split
        panel_b_idx = next(i for i, ln in enumerate(data_lines) if "Panel B:" in ln)
        # Panel A
        pa_banner = _parse_multicolumn(data_lines[0])
        assert pa_banner is not None
        blocks.append(_convert_inline_tex(pa_banner[1], label_map=label_map, bib_index=bib_index))
        pa_headers = [_conv_cell(c) for c in _split_latex_row_cells(data_lines[1])]
        pa_rows = [[_conv_cell(c) for c in _split_latex_row_cells(ln)] for ln in data_lines[2:panel_b_idx]]
        blocks.append(_format_gfm_table(pa_headers, pa_rows))

        # Panel B
        pb_banner = _parse_multicolumn(data_lines[panel_b_idx])
        assert pb_banner is not None
        pb_banner_md = _convert_inline_tex(pb_banner[1], label_map=label_map, bib_index=bib_index)
        pb_headers = [_conv_cell(c) for c in _split_latex_row_cells(data_lines[panel_b_idx + 1])]
        cur_sub = None
        cur_rows = []
        first_pb = True
        for ln in data_lines[panel_b_idx + 2 :]:
            mc = _parse_multicolumn(ln)
            if mc is not None and mc[0] == 8:
                if cur_sub is not None and cur_rows:
                    blocks.append(cur_sub)
                    blocks.append(_format_gfm_table(pb_headers, cur_rows))
                sub_txt = _convert_inline_tex(mc[1], label_map=label_map, bib_index=bib_index)
                if first_pb:
                    cur_sub = f"{pb_banner_md} — {sub_txt}"
                    first_pb = False
                else:
                    cur_sub = f"**Panel B (cont.)** — {sub_txt}"
                cur_rows = []
            else:
                cur_rows.append([_conv_cell(c) for c in _split_latex_row_cells(ln)])
        if cur_sub is not None and cur_rows:
            blocks.append(cur_sub)
            blocks.append(_format_gfm_table(pb_headers, cur_rows))

    elif tab_label == "tab:app_abl":
        # Table 6: side-by-side 4 + 4 cols -> 2 sub-tables: Table 6 (3A) & Table 6 (3C)
        data_lines = [ln for ln in raw_lines if ln not in {r"\toprule", r"\midrule", r"\bottomrule"}]
        hdr_cells = [_conv_cell(c) for c in _split_latex_row_cells(data_lines[1])]
        assert len(hdr_cells) == 8
        h_left, h_right = hdr_cells[:4], hdr_cells[4:]
        rows_left: list[list[str]] = []
        rows_right: list[list[str]] = []
        for ln in data_lines[2:]:
            cells = _split_latex_row_cells(ln)
            assert len(cells) == 8
            left_c = [_conv_cell(c) for c in cells[:4]]
            right_c = [_conv_cell(c) for c in cells[4:]]
            if any(left_c):
                rows_left.append(left_c)
            if any(right_c):
                rows_right.append(right_c)
        blocks.append("**Table 6 (3A): `max_block_frac` Sweep (s42)**")
        blocks.append(_format_gfm_table(h_left, rows_left))
        blocks.append("**Table 6 (3C): Domain Selectivity (Held-Out KL)**")
        blocks.append(_format_gfm_table(h_right, rows_right))

    elif tab_label == "tab:app_abl_ext":
        # Table 7: 3 stacked 7-col panels (3B, 3D, 3E)
        data_lines = [ln for ln in raw_lines if ln not in {r"\toprule", r"\midrule", r"\bottomrule"}]
        panels: list[tuple[str, list[str], list[list[str]]]] = []
        idx = 0
        while idx < len(data_lines):
            mc = _parse_multicolumn(data_lines[idx])
            assert mc is not None and mc[0] == 7, f"Expected 7-col banner at Table 7 line {idx}: {data_lines[idx]!r}"
            banner_md = _convert_inline_tex(mc[1], label_map=label_map, bib_index=bib_index)
            # Prefix Table 7 (3B/3D/3E) cleanly while preserving full stat banner
            tag_m = re.search(r"(3[BDE]):", banner_md)
            panel_tag = tag_m.group(1) if tag_m else "Sub"
            title_line = f"**Table 7 ({panel_tag})** — {banner_md}"
            idx += 1
            headers = [_conv_cell(c) for c in _split_latex_row_cells(data_lines[idx])]
            idx += 1
            rows = []
            while idx < len(data_lines):
                nxt_mc = _parse_multicolumn(data_lines[idx])
                if nxt_mc is not None and nxt_mc[0] == 7:
                    break
                rows.append([_conv_cell(c) for c in _split_latex_row_cells(data_lines[idx])])
                idx += 1
            panels.append((title_line, headers, rows))
        assert len(panels) == 3, f"Expected 3 panels in Table 7, got {len(panels)}"
        for title_line, headers, rows in panels:
            blocks.append(title_line)
            blocks.append(_format_gfm_table(headers, rows))
    else:
        raise ValueError(f"Unhandled table label: {tab_label!r}")

    if footnote_md:
        blocks.append(footnote_md)

    return "\n\n".join(blocks)


def _render_figure_env(
    fig_tex: str,
    *,
    fig_num: int,
    fig_label: str,
    label_map: dict[str, tuple[str, str]],
    bib_index: dict[str, int],
) -> str:
    inc_m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^.}]+)\.pdf\}", fig_tex)
    assert inc_m is not None, f"Missing \\includegraphics in Figure {fig_num}"
    stem = inc_m.group(1)
    cap_info = _extract_cmd_arg(fig_tex, "caption")
    assert cap_info is not None, f"Missing \\caption in Figure {fig_num}"
    cap_md = _convert_inline_tex(cap_info[2], label_map=label_map, bib_index=bib_index)

    # Extract concise plain-text alt text from leading bold phrase (zero brackets/math/backticks)
    alt_m = re.match(r"\*\*([^*]+)\*\*", cap_md)
    alt_raw = alt_m.group(1).rstrip(".") if alt_m else f"Figure {fig_num}"
    alt_clean = re.sub(r"\$`([^`]+)`\$", r"\1", alt_raw)
    alt_clean = (
        alt_clean.replace(r"\neq", "!=")
        .replace(r"\pm", "±")
        .replace(r"\mathbf{", "")
        .replace("{", "")
        .replace("}", "")
    )
    alt_clean = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", alt_clean)
    alt_clean = alt_clean.replace("[", "(").replace("]", ")").replace("`", "").replace("$", "")
    alt_clean = re.sub(r"\s+", " ", alt_clean).strip()

    if fig_label == "fig:grpo":
        cap_md += (
            f" *(SVG plots 3-seed means; ± SD error bars appear in the "
            f"[v2.0.0 PDF]({_RELEASE_PDF_URL}).)*"
        )

    return (
        f'<a id="fig-{fig_num}"></a>\n\n'
        f"![Figure {fig_num}: {alt_clean}](assets/{stem}.svg)\n\n"
        f"**Figure {fig_num}.** {cap_md}"
    )


def _render_prose_paragraph(
    raw_para: str,
    *,
    label_map: dict[str, tuple[str, str]],
    bib_index: dict[str, int],
    is_checklist: bool = False,
) -> str:
    """Render a paragraph of prose (possibly starting with \\paragraph{...} or containing enumerate)."""
    s = raw_para.strip()
    if not s:
        return ""

    # Handle \begin{enumerate}[...]...\end{enumerate}
    if r"\begin{enumerate}" in s:
        enum_m = re.search(r"\\begin\{enumerate\}(?:\[[^\]]*\])?(.*?)\\end\{enumerate\}", s, flags=re.S)
        assert enum_m is not None
        before = s[: enum_m.start()].strip()
        after = s[enum_m.end() :].strip()
        items = [it.strip() for it in re.split(r"\\item\b", enum_m.group(1)) if it.strip()]
        parts: list[str] = []
        if before:
            parts.append(
                _render_prose_paragraph(before, label_map=label_map, bib_index=bib_index)
            )
        rendered_items = []
        for i, it in enumerate(items, start=1):
            norm_it = re.sub(r"\s+", " ", it)
            rendered_items.append(
                f"{i}. {_convert_inline_tex(norm_it, label_map=label_map, bib_index=bib_index)}"
            )
        parts.append("\n".join(rendered_items))
        if after:
            parts.append(
                _render_prose_paragraph(after, label_map=label_map, bib_index=bib_index)
            )
        return "\n\n".join(parts)

    # Handle leading \paragraph{Title}
    prefix = ""
    if s.startswith(r"\paragraph"):
        p_info = _extract_cmd_arg(s, "paragraph")
        assert p_info is not None and p_info[0] == 0
        title_md = _convert_inline_tex(p_info[2], label_map=label_map, bib_index=bib_index)
        prefix = f"**{title_md}** "
        s = s[p_info[1] :].strip()

        # Bulletize NeurIPS Reproducibility Checklist Q1-Q16 items cleanly
        if is_checklist and "NeurIPS Reproducibility Checklist" in title_md:
            q_lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
            bullets = [
                "- " + _convert_inline_tex(ln, label_map=label_map, bib_index=bib_index)
                for ln in q_lines
            ]
            return f"**{title_md}**\n\n" + "\n".join(bullets)

    joined = re.sub(r"\s*\n\s*", " ", s)
    body_md = _convert_inline_tex(joined, label_map=label_map, bib_index=bib_index)
    return _normalize_emphasis_spacing(f"{prefix}{body_md}".strip())


def _render_theorem_like(
    kind: str,
    num: int,
    anchor_id: str,
    env_body: str,
    *,
    label_map: dict[str, tuple[str, str]],
    bib_index: dict[str, int],
    eq_counter: list[int],
) -> str:
    """Render theorem or proposition blockquote with G5a inline anchor & G5b equation anchor."""
    s = env_body.strip()
    opt_title = ""
    if s.startswith("["):
        b_end = _find_matching_bracket(s, 0)
        opt_title = s[1:b_end].strip()
        s = s[b_end + 1 :].strip()
    s = re.sub(r"\\label\{[^}]+\}\s*", "", s, count=1).strip()

    title_md = (
        f" ({_convert_inline_tex(opt_title, label_map=label_map, bib_index=bib_index)})"
        if opt_title
        else ""
    )
    head = f'> <a id="{anchor_id}"></a>**{kind} {num}{title_md}.** '

    # Check if an equation environment lives inside the theorem/proposition
    eq_m = re.search(r"\\begin\{equation\}(.*?)\\end\{equation\}", s, flags=re.S)
    if eq_m is None:
        body_md = _convert_inline_tex(re.sub(r"\s*\n\s*", " ", s), label_map=label_map, bib_index=bib_index)
        return head + body_md

    eq_counter[0] += 1
    eq_n = eq_counter[0]
    before = re.sub(r"\s*\n\s*", " ", s[: eq_m.start()].strip())
    after = re.sub(r"\s*\n\s*", " ", s[eq_m.end() :].strip())
    before_md = _convert_inline_tex(before, label_map=label_map, bib_index=bib_index)
    eq_line, _ = _render_display_equation("equation", eq_m.group(1), eq_num=eq_n, in_blockquote=True)

    lines = [
        f'{head}{before_md}<a id="eq-{eq_n}"></a>',
        ">",
        eq_line,
    ]
    if after:
        after_md = _convert_inline_tex(after, label_map=label_map, bib_index=bib_index)
        lines.append(">")
        lines.append(f"> {after_md}")
    return "\n".join(lines)


def _prescan_labels_and_headings(
    expanded_body: str,
) -> tuple[dict[str, tuple[str, str]], list[tuple[int, str, str]], str]:
    """Pre-scan body.tex to build exact label_map, ToC headings, and plain H1 title."""
    label_map: dict[str, tuple[str, str]] = {}
    toc_entries: list[tuple[int, str, str]] = []

    t_info = _extract_cmd_arg(expanded_body, "nslmaketitle")
    assert t_info is not None, "Missing \\nslmaketitle in body.tex"
    h1_title = t_info[2].replace("Rank-$r$", "Rank-r").strip()

    # Walk environments and headings in document order
    in_appendix = False
    sec_num = 0
    subsec_num = 0
    app_idx = 0
    eq_num = 0
    thm_num = 0
    prop_num = 0
    fig_num = 0
    tab_num = 0

    # Strip macro-only lines / locate all structural markers in order
    token_re = re.compile(
        r"\\appendix(?![A-Za-z])"
        r"|\\bibliography\{[^}]+\}"
        r"|\\section(?![A-Za-z])"
        r"|\\subsection(?![A-Za-z])"
        r"|\\begin\{(equation|theorem|proposition|figure|table)\}"
    )

    pos = 0
    while True:
        m = token_re.search(expanded_body, pos)
        if m is None:
            break
        tok = m.group(0)
        if tok == r"\appendix":
            in_appendix = True
            pos = m.end()
            continue
        if tok.startswith(r"\bibliography"):
            toc_entries.append((2, "References", github_slug("References")))
            pos = m.end()
            continue
        if tok == r"\section":
            info = _extract_cmd_arg(expanded_body, "section", m.start())
            assert info is not None
            raw_t = _replace_cmd_2arg(info[2], "texorpdfstring", lambda _a, b: b)
            raw_t = raw_t.replace("--", "–").strip()
            if in_appendix:
                letter = chr(ord("A") + app_idx)
                app_idx += 1
                heading = f"Appendix {letter}. {raw_t}"
                num_str = letter
            else:
                sec_num += 1
                subsec_num = 0
                heading = f"{sec_num}. {raw_t}"
                num_str = str(sec_num)
            slug = github_slug(heading)
            toc_entries.append((2, heading, slug))
            lbl_m = re.match(r"\s*\\label\{([^}]+)\}", expanded_body[info[1] :])
            if lbl_m:
                label_map[lbl_m.group(1)] = (num_str, slug)
            pos = info[1]
            continue
        if tok == r"\subsection":
            info = _extract_cmd_arg(expanded_body, "subsection", m.start())
            assert info is not None
            raw_t = _replace_cmd_2arg(info[2], "texorpdfstring", lambda _a, b: b)
            raw_t = raw_t.replace("--", "–").strip()
            subsec_num += 1
            num_str = f"{sec_num}.{subsec_num}"
            heading = f"{num_str} {raw_t}"
            slug = github_slug(heading)
            toc_entries.append((3, heading, slug))
            lbl_m = re.match(r"\s*\\label\{([^}]+)\}", expanded_body[info[1] :])
            if lbl_m:
                label_map[lbl_m.group(1)] = (num_str, slug)
            pos = info[1]
            continue

        env = m.group(1)
        end_tag = f"\\end{{{env}}}"
        end_idx = expanded_body.index(end_tag, m.end())
        inner = expanded_body[m.end() : end_idx]

        if env == "equation":
            eq_num += 1
            lbl_m = re.search(r"\\label\{([^}]+)\}", inner)
            if lbl_m:
                label_map[lbl_m.group(1)] = (str(eq_num), f"eq-{eq_num}")
            pos = end_idx + len(end_tag)
        elif env == "theorem":
            thm_num += 1
            lbl_m = re.search(r"\\label\{([^}]+)\}", inner)
            if lbl_m:
                label_map[lbl_m.group(1)] = (str(thm_num), f"thm-{thm_num}")
            # Also scan any equation inside theorem
            for eq_m in re.finditer(r"\\begin\{equation\}(.*?)\\end\{equation\}", inner, flags=re.S):
                eq_num += 1
                el_m = re.search(r"\\label\{([^}]+)\}", eq_m.group(1))
                if el_m:
                    label_map[el_m.group(1)] = (str(eq_num), f"eq-{eq_num}")
            pos = end_idx + len(end_tag)
        elif env == "proposition":
            prop_num += 1
            lbl_m = re.search(r"\\label\{([^}]+)\}", inner)
            if lbl_m:
                label_map[lbl_m.group(1)] = (str(prop_num), f"prop-{prop_num}")
            for eq_m in re.finditer(r"\\begin\{equation\}(.*?)\\end\{equation\}", inner, flags=re.S):
                eq_num += 1
                el_m = re.search(r"\\label\{([^}]+)\}", eq_m.group(1))
                if el_m:
                    label_map[el_m.group(1)] = (str(eq_num), f"eq-{eq_num}")
            pos = end_idx + len(end_tag)
        elif env == "figure":
            fig_num += 1
            lbl_m = re.search(r"\\label\{([^}]+)\}", inner)
            if lbl_m:
                label_map[lbl_m.group(1)] = (str(fig_num), f"fig-{fig_num}")
            pos = end_idx + len(end_tag)
        elif env == "table":
            tab_num += 1
            lbl_m = re.search(r"\\label\{([^}]+)\}", inner)
            if lbl_m:
                label_map[lbl_m.group(1)] = (str(tab_num), f"tab-{tab_num}")
            pos = end_idx + len(end_tag)

    assert eq_num == 4, f"Expected 4 numbered equations, got {eq_num}"
    assert thm_num == 1 and prop_num == 4, f"Expected 1 thm + 4 props, got {thm_num}, {prop_num}"
    assert fig_num == 6 and tab_num == 7, f"Expected 6 figs + 7 tables, got {fig_num}, {tab_num}"
    return label_map, toc_entries, h1_title


def render_paper_markdown(paper_dir: Path) -> str:
    """Deterministically compile paper/{body.tex,generated_numbers.tex,main.bbl} -> PAPER.md."""
    macros = _parse_macros(paper_dir / "generated_numbers.tex")
    bib_index, rendered_refs = _parse_bbl(paper_dir / "main.bbl")
    body_raw = _strip_tex_comments(_read_lf(paper_dir / "body.tex"))
    body = _expand_macros_stateful(body_raw, macros)

    # Strip outer document envelope & non-printing directives
    body = re.sub(r"\\begin\{document\}|\\end\{document\}", "", body)
    body = re.sub(r"\\label\{end:mainbody\}", "", body)
    body = re.sub(r"\\clearpage(?![A-Za-z])", "", body)
    body = re.sub(r"\\bibliographystyle\{[^}]+\}", "", body)

    label_map, toc_entries, h1_title = _prescan_labels_and_headings(body)

    # Remove \nslmaketitle{...}
    t_info = _extract_cmd_arg(body, "nslmaketitle")
    assert t_info is not None
    body = body[: t_info[0]] + body[t_info[1] :]

    # Build header + clickable ToC (no # heading for ToC -> exact 18 # headings total)
    toc_lines = [
        f"  - [{title}](#{slug})" if lvl == 3 else f"- [{title}](#{slug})"
        for lvl, title, slug in [(2, "Abstract", "abstract"), *toc_entries]
    ]
    out_blocks: list[str] = [
        f"# {h1_title}",
        "**NullSpace-LoRA Contributors** · Preprint (`v2.0.0`) · **Built with Llama**",
        (
            "License: [MIT](LICENSE) (code) · "
            "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (paper) · "
            "Upstream notices in [NOTICE](NOTICE)"
        ),
        (
            f"[Preprint PDF (v2.0.0)]({_RELEASE_PDF_URL}) · "
            "[LaTeX Source](paper/body.tex) · "
            "[README](README.md) · "
            "[MODEL_CARD](MODEL_CARD.md) · "
            "[Audited Results](results/README.md)"
        ),
        (
            "> *Auto-generated deterministically from `paper/body.tex`, "
            "`paper/generated_numbers.tex`, and `paper/main.bbl` via "
            "`scripts/render_paper_md.py`. Do not edit by hand.*"
        ),
        "<details open>\n<summary><strong>Contents</strong></summary>\n\n"
        + "\n".join(toc_lines)
        + "\n\n</details>",
        "---",
    ]

    # Walk body top-level blocks in strict order
    block_re = re.compile(
        r"\\appendix(?![A-Za-z])"
        r"|\\bibliography\{[^}]+\}"
        r"|\\section(?![A-Za-z])"
        r"|\\subsection(?![A-Za-z])"
        r"|\\begin\{(abstract|theorem|proposition|figure|table|equation\*?|align\*?)\}"
    )

    in_appendix = False
    current_sec_label = ""
    sec_num = 0
    subsec_num = 0
    app_idx = 0
    eq_counter = [0]
    thm_num = 0
    prop_num = 0
    fig_num = 0
    tab_num = 0

    # Deferred Sec. 5 floats (relocated cleanly right before 3A and 3D)
    deferred_sec5_figs: dict[str, str] = {}
    emitted_sec5_figs: dict[str, int] = {}

    def _emit_prose_chunk(chunk: str, *, pending_eq_anchor: str | None = None) -> None:
        raw_paras = [p.strip() for p in re.split(r"\n[ \t]*\n", chunk) if p.strip()]
        if not raw_paras:
            return
        for p_idx, rp in enumerate(raw_paras):
            # Relocate Sec. 5 floats deterministically before \paragraph{3A / \paragraph{3D
            if rp.startswith(r"\paragraph{3A") and "fig:abl_3ac" in deferred_sec5_figs:
                out_blocks.append(deferred_sec5_figs.pop("fig:abl_3ac"))
                emitted_sec5_figs["fig:abl_3ac"] = emitted_sec5_figs.get("fig:abl_3ac", 0) + 1
            if rp.startswith(r"\paragraph{3D") and "fig:abl_3de" in deferred_sec5_figs:
                out_blocks.append(deferred_sec5_figs.pop("fig:abl_3de"))
                emitted_sec5_figs["fig:abl_3de"] = emitted_sec5_figs.get("fig:abl_3de", 0) + 1

            rendered = _render_prose_paragraph(
                rp,
                label_map=label_map,
                bib_index=bib_index,
                is_checklist=(current_sec_label == "app:checklist"),
            )
            if rendered:
                if pending_eq_anchor and p_idx == len(raw_paras) - 1:
                    rendered = rendered + pending_eq_anchor
                out_blocks.append(rendered)

    pos = 0
    while True:
        m = block_re.search(body, pos)
        if m is None:
            _emit_prose_chunk(body[pos:])
            break

        preceding = body[pos : m.start()]
        tok = m.group(0)

        # If next token is a numbered \begin{equation}, attach <a id="eq-N"></a> to preceding clause (G5b)
        if tok == r"\begin{equation}":
            eq_counter[0] += 1
            eq_n = eq_counter[0]
            _emit_prose_chunk(preceding, pending_eq_anchor=f'<a id="eq-{eq_n}"></a>')
            end_tag = r"\end{equation}"
            end_idx = body.index(end_tag, m.end())
            eq_md, _ = _render_display_equation(
                "equation", body[m.end() : end_idx], eq_num=eq_n, in_blockquote=False
            )
            out_blocks.append(eq_md)
            pos = end_idx + len(end_tag)
            continue

        _emit_prose_chunk(preceding)

        if tok == r"\appendix":
            in_appendix = True
            out_blocks.append("---")
            pos = m.end()
            continue

        if tok.startswith(r"\bibliography"):
            out_blocks.append("---")
            out_blocks.append("## References")
            out_blocks.extend(rendered_refs)
            pos = m.end()
            continue

        if tok == r"\section":
            info = _extract_cmd_arg(body, "section", m.start())
            assert info is not None
            raw_t = _replace_cmd_2arg(info[2], "texorpdfstring", lambda _a, b: b)
            raw_t = raw_t.replace("--", "–").strip()
            if in_appendix:
                letter = chr(ord("A") + app_idx)
                app_idx += 1
                out_blocks.append(f"## Appendix {letter}. {raw_t}")
            else:
                sec_num += 1
                subsec_num = 0
                out_blocks.append(f"## {sec_num}. {raw_t}")
            pos = info[1]
            lbl_m = re.match(r"\s*\\label\{([^}]+)\}", body[pos:])
            if lbl_m:
                current_sec_label = lbl_m.group(1)
                pos += lbl_m.end()
            else:
                current_sec_label = ""
            continue

        if tok == r"\subsection":
            info = _extract_cmd_arg(body, "subsection", m.start())
            assert info is not None
            raw_t = _replace_cmd_2arg(info[2], "texorpdfstring", lambda _a, b: b)
            raw_t = raw_t.replace("--", "–").strip()
            subsec_num += 1
            out_blocks.append(f"### {sec_num}.{subsec_num} {raw_t}")
            pos = info[1]
            lbl_m = re.match(r"\s*\\label\{([^}]+)\}", body[pos:])
            if lbl_m:
                current_sec_label = lbl_m.group(1)
                pos += lbl_m.end()
            continue

        env = m.group(1)
        end_tag = f"\\end{{{env}}}"
        end_idx = body.index(end_tag, m.end())
        inner = body[m.end() : end_idx]
        pos = end_idx + len(end_tag)

        if env == "abstract":
            out_blocks.append("## Abstract")
            abs_txt = re.sub(r"\s*\n\s*", " ", inner.strip())
            out_blocks.append(_convert_inline_tex(abs_txt, label_map=label_map, bib_index=bib_index))
        elif env == "theorem":
            thm_num += 1
            out_blocks.append(
                _render_theorem_like(
                    "Theorem",
                    thm_num,
                    f"thm-{thm_num}",
                    inner,
                    label_map=label_map,
                    bib_index=bib_index,
                    eq_counter=eq_counter,
                )
            )
        elif env == "proposition":
            prop_num += 1
            out_blocks.append(
                _render_theorem_like(
                    "Proposition",
                    prop_num,
                    f"prop-{prop_num}",
                    inner,
                    label_map=label_map,
                    bib_index=bib_index,
                    eq_counter=eq_counter,
                )
            )
        elif env in {"equation*", "align*"}:
            eq_md, has_qed = _render_display_equation(env, inner, eq_num=None, in_blockquote=False)
            out_blocks.append(eq_md)
            if has_qed:
                out_blocks.append("∎")
        elif env == "figure":
            fig_num += 1
            lbl_m = re.search(r"\\label\{([^}]+)\}", inner)
            fig_label = lbl_m.group(1) if lbl_m else f"fig:{fig_num}"
            fig_md = _render_figure_env(
                inner,
                fig_num=fig_num,
                fig_label=fig_label,
                label_map=label_map,
                bib_index=bib_index,
            )
            if fig_label in {"fig:abl_3ac", "fig:abl_3de"}:
                deferred_sec5_figs[fig_label] = fig_md
            else:
                out_blocks.append(fig_md)
        elif env == "table":
            tab_num += 1
            lbl_m = re.search(r"\\label\{([^}]+)\}", inner)
            tab_label = lbl_m.group(1) if lbl_m else f"tab:{tab_num}"
            out_blocks.append(
                _render_table_env(
                    inner,
                    tab_num=tab_num,
                    tab_label=tab_label,
                    label_map=label_map,
                    bib_index=bib_index,
                )
            )

    assert emitted_sec5_figs == {"fig:abl_3ac": 1, "fig:abl_3de": 1}, (
        f"Sec. 5 figure relocation mismatch: {emitted_sec5_figs}"
    )
    assert not deferred_sec5_figs, f"Unemitted deferred figures: {list(deferred_sec5_figs)}"

    return "\n\n".join(b for b in out_blocks if b.strip()) + "\n"


def validate_paper_markdown(
    md: str,
    *,
    repo_root: Path | None = None,
    macro_names: set[str] | None = None,
) -> list[str]:
    """Fail-closed residue, GFM table, MathJax, anchor, link, and PII validator for PAPER.md."""
    errs: list[str] = []

    if md.startswith("\ufeff"):
        errs.append("UTF-8 BOM detected")
    if "\r" in md:
        errs.append("CR/CRLF line ending detected")
    size_bytes = len(md.encode("utf-8"))
    if size_bytes >= 100 * 1024:
        errs.append(f"PAPER.md size {size_bytes} B >= 100 KiB budget")
    if "Built with Llama" not in md:
        errs.append("Missing required 'Built with Llama' attribution")
    if "??" in md:
        errs.append("Unresolved '??' marker detected")
    for lit in _BANNED_PII_LITS:
        if lit in md:
            errs.append(f"Banned PII/host/placeholder literal detected: {lit!r}")

    # Split out display math $$...$$ and inline math $`...`$
    display_blocks: list[str] = []
    inline_blocks: list[str] = []

    def _cap_disp(m: re.Match[str]) -> str:
        display_blocks.append(m.group(1))
        return "\x00DISP\x00"

    def _cap_inl(m: re.Match[str]) -> str:
        inline_blocks.append(m.group(1))
        return "\x00INL\x00"

    stripped = re.sub(r"\$\$(.*?)\$\$", _cap_disp, md, flags=re.S)
    stripped = re.sub(r"\$`([^`]+)`\$", _cap_inl, stripped)

    # Check raw < / > inside math (strip blockquote prefixes (?m)^>[ \t]? inside $$...$$ first!)
    for idx, dm in enumerate(display_blocks):
        dm_clean = re.sub(r"(?m)^>[ \t]?", "", dm)
        if "<" in dm_clean or ">" in dm_clean:
            errs.append(f"Raw < or > inside display math #{idx + 1}: {dm_clean[:60]!r}")
    for idx, im in enumerate(inline_blocks):
        if "<" in im or ">" in im:
            errs.append(f"Raw < or > inside inline math #{idx + 1}: {im[:60]!r}")

    # Outside $`...`$ and $$...$$: reject plain $...$, \\, unexpanded macros, and TeX commands
    no_code = re.sub(r"```.*?```", "", stripped, flags=re.S)
    no_code = re.sub(r"`[^`]+`", "", no_code)

    if "$" in no_code:
        m_dol = re.search(r".{0,20}\$.{0,20}", no_code)
        errs.append(f"Stray plain '$' outside $`...`$/$$...$$: {m_dol.group(0) if m_dol else '$'}")
    if r"\\" in no_code:
        errs.append("Stray '\\\\' outside display math $$...$$")

    # Unexpanded macros (prefixes + loaded macro_names)
    macro_prefix_re = re.compile(r"\\(?:" + "|".join(_MACRO_PREFIXES) + r")[A-Za-z]+\b")
    for m in macro_prefix_re.finditer(md):
        errs.append(f"Unexpanded macro prefix leaked: {m.group(0)!r}")
    if macro_names:
        for m in re.finditer(r"\\([A-Za-z]+)(?![A-Za-z])", md):
            if m.group(1) in macro_names:
                errs.append(f"Unexpanded macro leaked: \\{m.group(1)}")

    # Non-math TeX commands anywhere outside code blocks
    tex_cmd_re = re.compile(
        r"\\(?:textbf|textit|emph|texttt|textsc|citep?|eq?ref|label|section|subsection"
        r"|paragraph|multicolumn|toprule|midrule|bottomrule|caption|includegraphics"
        r"|bibitem|newblock|natexlab|doi|url|par|vspace|allowbreak|texorpdfstring"
        r"|qedhere|qed|S|item|clearpage|appendix|bibliography|bibliographystyle)(?![A-Za-z])"
    )
    for m in tex_cmd_re.finditer(no_code):
        errs.append(f"Leaked TeX command in prose: {m.group(0)!r}")
    for m in re.finditer(r"\\begin\{([^}]+)\}", md):
        if m.group(1) not in {"aligned", "gathered"}:
            errs.append(f"Leaked \\begin{{{m.group(1)}}}")
    if r"\operatorname" in md:
        errs.append("Disallowed GitHub MathJax macro '\\operatorname' found (use \\mathrm)")
    for bad_macro in (r"\thickspace", r"\thinspace", r"\tag{"):
        if bad_macro in md:
            errs.append(f"Unsupported/broken GitHub MathML macro {bad_macro!r} found")

    # Headings count (exact 18, zero math in headings)
    headings = re.findall(r"^(#{1,6})\s+(.+?)\s*$", md, flags=re.M)
    if len(headings) != 18:
        errs.append(f"Expected 18 '#' headings, got {len(headings)}")
    heading_slugs: set[str] = set()
    for _hashes, htxt in headings:
        if "$" in htxt:
            errs.append(f"Math '$' inside heading: {htxt!r}")
        heading_slugs.add(github_slug(htxt))

    # Anchors: exact 70 unique IDs, no duplicates, no heading-slug collision
    anchor_ids = re.findall(r'<a\s+id="([^"]+)"></a>', md)
    expected_ids = (
        {f"eq-{i}" for i in range(1, 5)}
        | {"thm-1"}
        | {f"prop-{i}" for i in range(1, 5)}
        | {f"fig-{i}" for i in range(1, 7)}
        | {f"tab-{i}" for i in range(1, 8)}
        | {f"ref-{i}" for i in range(1, 49)}
    )
    if len(anchor_ids) != len(set(anchor_ids)):
        dups = [a for a in set(anchor_ids) if anchor_ids.count(a) > 1]
        errs.append(f"Duplicate <a id> anchors: {dups}")
    missing_ids = sorted(expected_ids - set(anchor_ids))
    extra_ids = sorted(set(anchor_ids) - expected_ids)
    if missing_ids or extra_ids:
        errs.append(f"Anchor ID mismatch: missing={missing_ids}, extra={extra_ids}")
    collisions = sorted(set(anchor_ids) & heading_slugs)
    if collisions:
        errs.append(f"Anchor ID collides with heading slug: {collisions}")

    # GFM tables: exact 13, uniform column count, zero raw | or \| inside math/cells
    lines = md.split("\n")
    tables: list[list[str]] = []
    cur_tbl: list[str] = []
    for ln in lines:
        if ln.startswith("|") and ln.endswith("|"):
            cur_tbl.append(ln)
        else:
            if cur_tbl:
                tables.append(cur_tbl)
                cur_tbl = []
    if cur_tbl:
        tables.append(cur_tbl)
    if len(tables) != 13:
        errs.append(f"Expected 13 GFM tables, got {len(tables)}")
    for t_idx, tbl in enumerate(tables, start=1):
        if len(tbl) < 3:
            errs.append(f"GFM table #{t_idx} has < 3 lines")
            continue
        col_counts = set()
        for row in tbl:
            if r"\|" in row:
                errs.append(f"Raw '\\|' inside GFM table #{t_idx}: {row[:80]!r}")
            # Check raw pipe inside inline math on this row
            for im in re.findall(r"\$`([^`]+)`\$", row):
                if "|" in im:
                    errs.append(f"Raw '|' inside GFM table #{t_idx} math: {im!r}")
            col_counts.add(len(row.strip("|").split("|")))
        if len(col_counts) != 1:
            errs.append(f"Non-uniform column counts in GFM table #{t_idx}: {sorted(col_counts)}")

    # 6/6 SVG figures
    svgs = sorted(set(re.findall(r"!\[[^\]]*\]\((assets/fig[1-6]_[^)]+\.svg)\)", md)))
    if len(svgs) != 6:
        errs.append(f"Expected 6 inline SVG figures, got {len(svgs)}: {svgs}")

    # 48/48 references and no out-of-range #ref-N
    ref_links = [int(n) for n in re.findall(r"\(#ref-(\d+)\)", md)]
    bad_refs = sorted({n for n in ref_links if n < 1 or n > 48})
    if bad_refs:
        errs.append(f"Out-of-range #ref links: {bad_refs}")
    for n in range(1, 49):
        if f'<a id="ref-{n}"></a>**[{n}]**' not in md:
            errs.append(f"Missing reference entry [{n}]")

    # Relative links and same-file #anchors
    all_valid_anchors = heading_slugs | set(anchor_ids)
    for target in re.findall(r"!?\[[^\]]*\]\(([^)\s]+)\)", no_code):
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        if target.startswith("#"):
            if target[1:] not in all_valid_anchors:
                errs.append(f"Broken same-file anchor: {target!r}")
        elif repo_root is not None:
            rel_path, _, _frag = target.partition("#")
            if not (repo_root / rel_path).exists():
                errs.append(f"Broken relative link: {target!r}")

    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Render deterministic GitHub-native PAPER.md from paper/ LaTeX sources."
    )
    ap.add_argument("--paper-dir", type=Path, default=_REPO_ROOT / "paper")
    ap.add_argument("--output", type=Path, default=_REPO_ROOT / "PAPER.md")
    ap.add_argument(
        "--check",
        action="store_true",
        help="Verify byte-exact LF parity and run fail-closed residue/GFM checks.",
    )
    args = ap.parse_args(argv)

    macros = _parse_macros(args.paper_dir / "generated_numbers.tex")
    md = render_paper_markdown(args.paper_dir)
    repo_root = _REPO_ROOT if args.paper_dir.resolve() == (_REPO_ROOT / "paper").resolve() else None
    errs = validate_paper_markdown(md, repo_root=repo_root, macro_names=set(macros))
    if errs:
        for e in errs:
            print(f"[render-paper-md] FAIL: {e}", file=sys.stderr)
        return 1

    payload = md.encode("utf-8")
    if args.check:
        if not args.output.is_file():
            print(f"[render-paper-md] MISSING: {args.output}", file=sys.stderr)
            return 1
        existing = args.output.read_bytes()
        if existing != payload:
            print(
                f"[render-paper-md] DRIFT DETECTED: run `python scripts/render_paper_md.py` ({args.output})",
                file=sys.stderr,
            )
            return 1
        print(f"[render-paper-md] OK (byte-exact): {args.output} ({len(payload)} B)")
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(f"[render-paper-md] WROTE: {args.output} ({len(payload)} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
