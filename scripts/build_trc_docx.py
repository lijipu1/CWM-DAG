#!/usr/bin/env python3
"""
Build publication-grade Microsoft Word (.docx) manuscripts (both English and Chinese)
with native Word OMML (<m:oMath>) editable equations, Times New Roman typography,
three-line Booktabs academic tables, Harvard citations, and 300-DPI embedded figures.
"""
import os, re, struct, zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xesc

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"

LATEX_SYMBOLS = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\Delta": "Δ",
    r"\varepsilon": "ε", r"\epsilon": "ϵ", r"\zeta": "ζ", r"\eta": "η", r"\theta": "θ",
    r"\Theta": "Θ", r"\lambda": "λ", r"\Lambda": "Λ", r"\mu": "μ", r"\nu": "ν",
    r"\xi": "ξ", r"\Xi": "Ξ", r"\pi": "π", r"\Pi": "Π", r"\rho": "ρ", r"\sigma": "σ",
    r"\Sigma": "Σ", r"\tau": "τ", r"\phi": "ϕ", r"\Phi": "Φ", r"\psi": "ψ", r"\Psi": "Ψ",
    r"\omega": "ω", r"\Omega": "Ω",
    r"\le": "≤", r"\leq": "≤", r"\ge": "≥", r"\geq": "≥", r"\neq": "≠", r"\ne": "≠",
    r"\equiv": "≡", r"\approx": "≈", r"\sim": "∼", r"\prec": "≺", r"\succ": "≻",
    r"\in": "∈", r"\notin": "∉", r"\subset": "⊂", r"\subseteq": "⊆", r"\cup": "∪",
    r"\cap": "∩", r"\varnothing": "∅", r"\emptyset": "∅", r"\forall": "∀", r"\exists": "∃",
    r"\times": "×", r"\cdot": "·", r"\pm": "±", r"\mp": "∓", r"\to": "→", r"\rightarrow": "→",
    r"\mapsto": "↦", r"\implies": "⟹", r"\Rightarrow": "⇒", r"\infty": "∞",
    r"\dots": "…", r"\ldots": "…", r"\cdots": "⋯", r"\top": "⊤", r"\R": "ℝ", r"\dagger": "†",
    r"\{": "{", r"\}": "}", r"\%": "%", r"\_": "_", r"\&": "&",
}

ACCENTS = {
    r"\hat": "\u0302", r"\widehat": "\u0302",
    r"\tilde": "\u0303", r"\widetilde": "\u0303",
    r"\vec": "\u20d7",
}

MATHCAL_MAP = {
    "A": "𝒜", "B": "ℬ", "C": "𝒞", "D": "𝒟", "E": "ℰ", "F": "ℱ", "G": "𝒢",
    "H": "ℋ", "I": "ℐ", "J": "𝒥", "K": "𝒦", "L": "ℒ", "M": "ℳ", "N": "𝒩",
    "O": "𝒪", "P": "𝒫", "Q": "𝒬", "R": "ℛ", "S": "𝒮", "T": "𝒯", "U": "𝒰",
    "V": "𝒱", "W": "𝒲", "X": "𝒳", "Y": "𝒴", "Z": "𝒵",
}
MATHBB_MAP = {"R": "ℝ", "I": "𝕀", "E": "𝔼", "P": "ℙ", "N": "ℕ", "Z": "ℤ"}


def m_rpr(italic=True, bold=False, normal_text=False):
    if normal_text:
        mr = "<m:rPr><m:nor/></m:rPr>"
        font = "Times New Roman"
    else:
        font = "Cambria Math"
        if not italic and not bold:
            mr = '<m:rPr><m:sty m:val="p"/></m:rPr>'
        elif bold and not italic:
            mr = '<m:rPr><m:sty m:val="b"/></m:rPr>'
        elif bold and italic:
            mr = '<m:rPr><m:sty m:val="bi"/></m:rPr>'
        else:
            mr = ""
    b_w = "<w:b/>" if bold else ""
    return (
        f"{mr}"
        f'<w:rPr><w:rFonts w:ascii="{font}" w:hAnsi="{font}" '
        f'w:eastAsia="SimSun" w:cs="Times New Roman"/>{b_w}<w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>'
    )


def m_run(text, italic=True, bold=False, normal_text=False):
    if not text:
        return ""
    return f'<m:r>{m_rpr(italic=italic, bold=bold, normal_text=normal_text)}<m:t xml:space="preserve">{xesc(text)}</m:t></m:r>'


class LatexToOMML:
    def __init__(self, src, in_script=False):
        s = src.strip()
        s = re.sub(r"\\tag\{[^}]*\}", "", s)
        s = re.sub(r"\\(bigl|bigr|Bigl|Bigr|big|Big|left|right)\b", "", s)
        s = re.sub(r"\\[,;!]\s*", " ", s)
        s = s.replace(r"\quad", "   ").replace(r"\qquad", "     ")
        self.s = s
        self.i = 0
        self.n = len(s)
        self.in_script = in_script

    def skip_ws(self):
        while self.i < self.n and self.s[self.i].isspace():
            self.i += 1

    def read_group(self):
        self.skip_ws()
        if self.i >= self.n:
            return ""
        if self.s[self.i] == "{":
            depth = 0
            start = self.i + 1
            while self.i < self.n:
                if self.s[self.i] == "{" and (self.i == 0 or self.s[self.i - 1] != "\\"):
                    depth += 1
                elif self.s[self.i] == "}" and (self.i == 0 or self.s[self.i - 1] != "\\"):
                    depth -= 1
                    if depth == 0:
                        res = self.s[start:self.i]
                        self.i += 1
                        return res
                self.i += 1
            return self.s[start:]
        elif self.s[self.i] == "\\":
            start = self.i
            self.i += 1
            while self.i < self.n and self.s[self.i].isalpha():
                self.i += 1
            if self.i == start + 1 and self.i < self.n:
                self.i += 1
            return self.s[start:self.i]
        else:
            ch = self.s[self.i]
            self.i += 1
            return ch

    def parse_atom(self):
        self.skip_ws()
        if self.i >= self.n:
            return ""
        ch = self.s[self.i]
        if ch == "{":
            inner = self.read_group()
            return LatexToOMML(inner, in_script=self.in_script).parse_expr()
        if ch == "\\":
            start = self.i
            self.i += 1
            if self.i < self.n and not self.s[self.i].isalpha():
                cmd = self.s[start:self.i + 1]
                self.i += 1
                return m_run(LATEX_SYMBOLS.get(cmd, cmd[-1]), italic=False)
            while self.i < self.n and self.s[self.i].isalpha():
                self.i += 1
            cmd = self.s[start:self.i]

            if cmd == r"\begin":
                env = self.read_group()
                end_tok = f"\\end{{{env}}}"
                end_idx = self.s.find(end_tok, self.i)
                body = self.s[self.i:end_idx] if end_idx != -1 else self.s[self.i:]
                self.i = (end_idx + len(end_tok)) if end_idx != -1 else self.n
                if env == "cases":
                    rows = [r.strip() for r in re.split(r"\\\\(?:\[[^\]]*\])?", body) if r.strip()]
                    eqs = []
                    for r in rows:
                        parts = [LatexToOMML(p.strip()).parse_expr() for p in r.split("&")]
                        joined = (m_run("   ", normal_text=True)).join(parts)
                        eqs.append(f"<m:e>{joined}</m:e>")
                    return (
                        '<m:d><m:dPr><m:begChr m:val="{"/><m:endChr m:val=""/></m:dPr>'
                        f'<m:e><m:eqArr>{"".join(eqs)}</m:eqArr></m:e></m:d>'
                    )
                return LatexToOMML(body).parse_expr()

            if cmd == r"\frac":
                num = LatexToOMML(self.read_group()).parse_expr()
                den = LatexToOMML(self.read_group()).parse_expr()
                return f"<m:f><m:fPr/><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"
            if cmd == r"\sqrt":
                rad = LatexToOMML(self.read_group()).parse_expr()
                return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{rad}</m:e></m:rad>'
            if cmd in ACCENTS:
                base = LatexToOMML(self.read_group()).parse_expr()
                acc_ch = ACCENTS[cmd]
                return f'<m:acc><m:accPr><m:chr m:val="{acc_ch}"/></m:accPr><m:e>{base}</m:e></m:acc>'
            if cmd in (r"\overline", r"\bar"):
                base = LatexToOMML(self.read_group()).parse_expr()
                return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{base}</m:e></m:bar>'
            if cmd == r"\underline":
                base = LatexToOMML(self.read_group()).parse_expr()
                return f'<m:bar><m:barPr><m:pos m:val="bot"/></m:barPr><m:e>{base}</m:e></m:bar>'
            if cmd in (r"\text", r"\mathrm", r"\operatorname", r"\texttt"):
                txt = self.read_group().replace(r"\_", "_")
                return m_run(txt, italic=False, normal_text=(cmd == r"\text"))
            if cmd in (r"\mathbf", r"\boldsymbol"):
                txt = self.read_group()
                if txt.startswith("\\"):
                    txt = LATEX_SYMBOLS.get(txt, txt.lstrip("\\"))
                return m_run(txt, italic=False, bold=True)
            if cmd == r"\mathcal":
                g = self.read_group().strip()
                return m_run("".join(MATHCAL_MAP.get(c, c) for c in g), italic=True)
            if cmd == r"\mathbb":
                g = self.read_group().strip()
                return m_run("".join(MATHBB_MAP.get(c, c) for c in g), italic=False)
            if cmd in (r"\sum", r"\bigcup", r"\bigcap", r"\prod"):
                chr_map = {r"\sum": "∑", r"\bigcup": "⋃", r"\bigcap": "⋂", r"\prod": "∏"}
                sub_xml, sup_xml = "", ""
                for _ in range(2):
                    self.skip_ws()
                    if self.i < self.n and self.s[self.i] == "_":
                        self.i += 1
                        sub_xml = LatexToOMML(self.read_group(), in_script=True).parse_expr()
                    elif self.i < self.n and self.s[self.i] == "^":
                        self.i += 1
                        sup_xml = LatexToOMML(self.read_group(), in_script=True).parse_expr()
                sub_hide = '<m:subHide m:val="1"/>' if not sub_xml else ""
                sup_hide = '<m:supHide m:val="1"/>' if not sup_xml else ""
                return (
                    f'<m:nary><m:naryPr><m:chr m:val="{chr_map[cmd]}"/>'
                    f'<m:limLoc m:val="subSup"/>{sub_hide}{sup_hide}'
                    f'</m:naryPr><m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup>'
                    f'<m:e>{m_run(" ", normal_text=True)}</m:e></m:nary>'
                )
            if cmd in (r"\min", r"\max", r"\sup", r"\inf", r"\lim", r"\log", r"\exp", r"\sin", r"\cos"):
                fn_name = cmd.lstrip("\\")
                self.skip_ws()
                if self.i < self.n and self.s[self.i] == "_":
                    self.i += 1
                    lim_xml = LatexToOMML(self.read_group(), in_script=True).parse_expr()
                    return f"<m:limLow><m:limLowPr/><m:e>{m_run(fn_name, italic=False)}</m:e><m:lim>{lim_xml}</m:lim></m:limLow>"
                return m_run(fn_name, italic=False)
            if cmd in LATEX_SYMBOLS:
                sym = LATEX_SYMBOLS[cmd]
                is_greek_lower = sym in "αβγδεϵζηθλμνξπρστϕψω"
                return m_run(sym, italic=is_greek_lower)
            return m_run(cmd.lstrip("\\"), italic=False)

        # Normal character
        self.i += 1
        if self.in_script and ch in ("-", "+"):
            # Use non-unary minus/plus glyph inside isolated scripts so StarMath/Word never treats s_i^- as incomplete binary op
            return m_run("−" if ch == "-" else "+", normal_text=True)
        if ch.isdigit() or ch in "+-=()[]|.,:;<>/*′'":
            return m_run(ch, italic=False)
        return m_run(ch, italic=ch.isalpha())

    def parse_item(self):
        base = self.parse_atom()
        if not base:
            return ""
        sub_xml, sup_xml = None, None
        for _ in range(2):
            self.skip_ws()
            if self.i < self.n and self.s[self.i] == "_" and sub_xml is None:
                self.i += 1
                sub_xml = LatexToOMML(self.read_group(), in_script=True).parse_expr()
            elif self.i < self.n and self.s[self.i] == "^" and sup_xml is None:
                self.i += 1
                sup_xml = LatexToOMML(self.read_group(), in_script=True).parse_expr()
        if sub_xml is not None and sup_xml is not None:
            return f"<m:sSubSup><m:sSubSupPr/><m:e>{base}</m:e><m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup></m:sSubSup>"
        if sub_xml is not None:
            return f"<m:sSub><m:sSubPr/><m:e>{base}</m:e><m:sub>{sub_xml}</m:sub></m:sSub>"
        if sup_xml is not None:
            return f"<m:sSup><m:sSupPr/><m:e>{base}</m:e><m:sup>{sup_xml}</m:sup></m:sSup>"
        return base

    def parse_expr(self):
        out = []
        while self.i < self.n:
            self.skip_ws()
            if self.i >= self.n:
                break
            out.append(self.parse_item())
        return "".join(out)


def latex_to_omml_inline(expr):
    body = LatexToOMML(expr).parse_expr()
    return f"<m:oMath>{body}</m:oMath>"


def png_dims(path):
    with open(path, "rb") as f:
        hdr = f.read(24)
    w, h = struct.unpack(">II", hdr[16:24])
    return w, h


class DocxBuilder:
    def __init__(self, is_zh=False):
        self.is_zh = is_zh
        self.body_items = []
        self.images = []
        self.doc_pr_id = 1

    def rpr(self, sz=24, bold=False, italic=False, color="000000", zh_heading=False):
        ea_f = ("SimHei" if zh_heading else "SimSun") if self.is_zh else "Times New Roman"
        b_xml = "<w:b/><w:bCs/>" if bold else ""
        i_xml = "<w:i/><w:iCs/>" if italic else ""
        return (
            f'<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" '
            f'w:eastAsia="{ea_f}" w:cs="Times New Roman"/>'
            f'{b_xml}{i_xml}<w:color w:val="{color}"/>'
            f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
        )

    def run(self, text, sz=24, bold=False, italic=False, color="000000", zh_heading=False):
        if not text:
            return ""
        return f'<w:r>{self.rpr(sz, bold, italic, color, zh_heading)}<w:t xml:space="preserve">{xesc(text)}</w:t></w:r>'

    def render_rich_runs(self, text, sz=24, base_bold=False, base_italic=False, zh_heading=False, math_store=None):
        if math_store is None:
            math_store = []
            def _mask_math(mm):
                math_store.append(mm.group(1))
                return f"@@MATH_{len(math_store)-1}@@"
            text = re.sub(r"\$([^$]+)\$", _mask_math, text)
        pattern = re.compile(r"(@@MATH_\d+@@|\*\*(?:(?!\*\*).)+?\*\*|`[^`]+`|(?<!\*)\*(?!\s|\*)(?:(?!\*).)+?\*(?!\*))")
        out = []
        pos = 0
        for m in pattern.finditer(text):
            if m.start() > pos:
                out.append(self.run(text[pos:m.start()], sz=sz, bold=base_bold, italic=base_italic, zh_heading=zh_heading))
            tok = m.group(0)
            if tok.startswith("@@MATH_") and tok.endswith("@@"):
                midx = int(tok[7:-2])
                out.append(latex_to_omml_inline(math_store[midx]))
            elif tok.startswith("**") and tok.endswith("**"):
                inner = tok[2:-2].replace("`", "")
                out.append(self.render_rich_runs(inner, sz=sz, base_bold=True, base_italic=base_italic, zh_heading=zh_heading, math_store=math_store))
            elif tok.startswith("`") and tok.endswith("`"):
                out.append(self.run(tok[1:-1], sz=sz, bold=base_bold, italic=base_italic, zh_heading=zh_heading))
            elif tok.startswith("*") and tok.endswith("*"):
                inner = tok[1:-1].replace("`", "")
                out.append(self.render_rich_runs(inner, sz=sz, base_bold=base_bold, base_italic=True, zh_heading=zh_heading, math_store=math_store))
            pos = m.end()
        if pos < len(text):
            out.append(self.run(text[pos:], sz=sz, bold=base_bold, italic=base_italic, zh_heading=zh_heading))
        return "".join(out)

    def add_para(self, text="", align="both", sz=24, bold=False, italic=False, space_before=0, space_after=120, line=360, indent_first=0, bullet=False, zh_heading=False):
        jc = f'<w:jc w:val="{align}"/>'
        ind = ""
        if bullet:
            ind = '<w:ind w:left="420" w:hanging="240"/>'
            text = "•  " + text
        elif indent_first > 0:
            ind = f'<w:ind w:firstLine="{indent_first}"/>'
        ppr = f'<w:pPr>{jc}<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line}" w:lineRule="auto"/>{ind}</w:pPr>'
        runs = self.render_rich_runs(text, sz=sz, base_bold=bold, base_italic=italic, zh_heading=zh_heading)
        self.body_items.append(f"<w:p>{ppr}{runs}</w:p>")

    def add_equation(self, latex_expr, eq_num=None):
        omml = latex_to_omml_inline(latex_expr)
        if eq_num is None:
            self.body_items.append(
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="100" w:after="100" w:line="300" w:lineRule="auto"/></w:pPr>'
                f'{omml}</w:p>'
            )
        else:
            tbl = (
                '<w:tbl><w:tblPr><w:tblW w:w="9000" w:type="dxa"/>'
                '<w:tblBorders><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
                '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders></w:tblPr>'
                '<w:tblGrid><w:gridCol w:w="7920"/><w:gridCol w:w="1080"/></w:tblGrid>'
                '<w:tr>'
                '<w:tc><w:tcPr><w:tcW w:w="7920" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="80" w:after="80"/></w:pPr>{omml}</w:p></w:tc>'
                '<w:tc><w:tcPr><w:tcW w:w="1080" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="right"/><w:spacing w:before="80" w:after="80"/></w:pPr>{self.run(f"({eq_num})", sz=24)}</w:p></w:tc>'
                '</w:tr></w:tbl>'
            )
            self.body_items.append(tbl)

    def add_table(self, caption, headers, rows, col_weights=None):
        if caption:
            self.add_para(caption, align="left", sz=21, bold=True, space_before=160, space_after=60, line=280)
        ncols = len(headers)
        sz_cell = 18 if ncols >= 8 else (20 if ncols >= 6 else 21)
        if col_weights and len(col_weights) == ncols:
            tot = sum(col_weights)
            widths = [int(9000 * w / tot) for w in col_weights]
        else:
            w0 = int(9000 * 0.20) if ncols >= 6 else int(9000 / max(1, ncols))
            rem = (9000 - w0) // max(1, ncols - 1) if ncols > 1 else 0
            widths = [w0] + [rem] * (ncols - 1)

        tbl_pr = (
            '<w:tblPr><w:tblW w:w="9000" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblBorders>'
            '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            '</w:tblBorders>'
            '<w:tblCellMar><w:top w:w="50" w:type="dxa"/><w:bottom w:w="50" w:type="dxa"/>'
            '<w:left w:w="65" w:type="dxa"/><w:right w:w="65" w:type="dxa"/></w:tblCellMar></w:tblPr>'
        )
        grid_xml = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>"

        h_cells = []
        for idx, h in enumerate(headers):
            al = "left" if idx == 0 or ncols <= 4 else "center"
            tc_pr = f'<w:tcPr><w:tcW w:w="{widths[idx]}" w:type="dxa"/><w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders><w:vAlign w:val="center"/></w:tcPr>'
            p = f'<w:p><w:pPr><w:jc w:val="{al}"/><w:spacing w:before="30" w:after="30" w:line="240" w:lineRule="auto"/></w:pPr>{self.render_rich_runs(h, sz=sz_cell, base_bold=True)}</w:p>'
            h_cells.append(f"<w:tc>{tc_pr}{p}</w:tc>")
        tr_list = [f'<w:tr><w:trPr><w:tblHeader/></w:trPr>{"".join(h_cells)}</w:tr>']

        for r in rows:
            cells = []
            for idx in range(ncols):
                val = r[idx] if idx < len(r) else ""
                al = "left" if idx == 0 else ("left" if ncols <= 4 and not re.match(r"^[-+$0-9.]", val.strip("*`")) else "center")
                tc_pr = f'<w:tcPr><w:tcW w:w="{widths[idx]}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                p = f'<w:p><w:pPr><w:jc w:val="{al}"/><w:spacing w:before="24" w:after="24" w:line="240" w:lineRule="auto"/></w:pPr>{self.render_rich_runs(val, sz=sz_cell)}</w:p>'
                cells.append(f"<w:tc>{tc_pr}{p}</w:tc>")
            tr_list.append(f'<w:tr>{"".join(cells)}</w:tr>')

        self.body_items.append(f'<w:tbl>{tbl_pr}{grid_xml}{"".join(tr_list)}</w:tbl>')
        self.add_para("", space_before=0, space_after=80, line=120)

    def add_figure(self, img_path, caption, max_width_cm=16.0):
        img_path = Path(img_path)
        if not img_path.exists():
            self.add_para(f"[Missing figure: {img_path.name}]", align="center", bold=True, color="C00000")
            return
        r_id = f"rIdImg{len(self.images) + 1}"
        media_name = f"image{len(self.images) + 1}.png"
        self.images.append((r_id, media_name, img_path))

        w_px, h_px = png_dims(img_path)
        cx = int(max_width_cm * 360000)
        cy = int(cx * (h_px / max(1, w_px)))
        max_cy = int(19.5 * 360000)
        if cy > max_cy:
            scale = max_cy / cy
            cy = max_cy
            cx = int(cx * scale)

        pid = self.doc_pr_id
        self.doc_pr_id += 1
        drawing = (
            f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="140" w:after="60"/></w:pPr><w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{pid}" name="Picture {pid}"/>'
            f'<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="{A_NS}" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic xmlns:a="{A_NS}"><a:graphicData uri="{PIC_NS}">'
            f'<pic:pic xmlns:pic="{PIC_NS}">'
            f'<pic:nvPicPr><pic:cNvPr id="{pid}" name="{media_name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{r_id}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            f'</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
        )
        self.body_items.append(drawing)
        if caption:
            self.add_para(caption, align="center", sz=21, bold=False, space_before=20, space_after=160, line=280)

    def save(self, out_path):
        sect_pr = (
            '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>'
            '</w:sectPr>'
        )
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:document xmlns:w="{W_NS}" xmlns:m="{M_NS}" xmlns:r="{R_NS}" '
            f'xmlns:wp="{WP_NS}" xmlns:a="{A_NS}" xmlns:pic="{PIC_NS}">'
            f'<w:body>{"".join(self.body_items)}{sect_pr}</w:body></w:document>'
        )
        rels = [
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        ]
        for r_id, media_name, _ in self.images:
            rels.append(f'<Relationship Id="{r_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{media_name}"/>')
        rels.append("</Relationships>")

        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<w:styles xmlns:w="{W_NS}">'
            '<w:docDefaults><w:rPrDefault><w:rPr>'
            '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="SimSun" w:cs="Times New Roman"/>'
            '<w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:rPrDefault></w:docDefaults>'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
            '</w:styles>'
        )
        core_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/">'
            '<dc:title>Transportation Research Part C Manuscript</dc:title>'
            '<dc:creator>Anonymous Authors</dc:creator></cp:coreProperties>'
        )
        app_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
            '<Application>Microsoft Office Word</Application></Properties>'
        )
        content_types = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            '</Types>'
        )
        root_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
            '</Relationships>'
        )

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", content_types)
            z.writestr("_rels/.rels", root_rels)
            z.writestr("docProps/core.xml", core_xml)
            z.writestr("docProps/app.xml", app_xml)
            z.writestr("word/document.xml", doc_xml)
            z.writestr("word/styles.xml", styles_xml)
            z.writestr("word/_rels/document.xml.rels", "".join(rels))
            for _, media_name, src_path in self.images:
                z.write(src_path, f"word/media/{media_name}")


def extract_brace_content(s, start_brace_idx):
    depth, k = 0, start_brace_idx
    while k < len(s):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[start_brace_idx + 1:k], k + 1
        k += 1
    return s[start_brace_idx + 1:], len(s)


def parse_bib_harvard(bib_path):
    txt = Path(bib_path).read_text()
    entries = {}
    formatted = []
    pos = 0
    while True:
        m = re.search(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", txt[pos:])
        if not m:
            break
        etype, key = m.group(1).lower(), m.group(2).strip()
        brace_start = pos + m.start() + m.group(0).find("{")
        full_entry, next_pos = extract_brace_content(txt, brace_start)
        pos = next_pos
        body = full_entry[full_entry.find(",") + 1:]

        fields = {}
        fpos = 0
        while fpos < len(body):
            fm = re.search(r"(\w+)\s*=\s*\{", body[fpos:])
            if not fm:
                break
            fname = fm.group(1).lower()
            b_idx = fpos + fm.end() - 1
            fval, fnext = extract_brace_content(body, b_idx)
            fields[fname] = re.sub(r"\s+", " ", fval.replace("{", "").replace("}", "")).strip()
            fpos = fnext

        authors_raw = [a.strip() for a in fields.get("author", "Unknown").split(" and ")]
        surnames = [a.split(",")[0].strip() if "," in a else a.split()[-1] for a in authors_raw]
        yr = fields.get("year", "")
        if len(surnames) == 1:
            cite_author = surnames[0]
        elif len(surnames) == 2:
            cite_author = f"{surnames[0]} and {surnames[1]}"
        else:
            cite_author = f"{surnames[0]} et al."
        entries[key] = (cite_author, yr)

        auth_fmt = []
        for a in authors_raw:
            if "," in a:
                last, first = [x.strip() for x in a.split(",", 1)]
                inits = " ".join(w[0] + "." for w in first.split() if w)
                auth_fmt.append(f"{last}, {inits}".strip())
            else:
                parts = a.split()
                last = parts[-1]
                inits = " ".join(w[0] + "." for w in parts[:-1] if w)
                auth_fmt.append(f"{last}, {inits}".strip())
        venue = fields.get("journal") or fields.get("booktitle") or fields.get("note") or ""
        vol = fields.get("volume", "")
        num = fields.get("number", "")
        pages = fields.get("pages", "").replace("--", "–")
        doi = fields.get("doi", "")
        ref_str = f"{', '.join(auth_fmt)} ({yr}). {fields.get('title', '')}. "
        if venue:
            ref_str += f"*{venue}*"
        if vol:
            ref_str += f", {vol}" + (f"({num})" if num else "")
        if pages:
            ref_str += f", {pages}"
        ref_str += "."
        if doi:
            ref_str += f" https://doi.org/{doi}"
        formatted.append((surnames[0].lower(), yr, ref_str))
    formatted.sort(key=lambda x: (x[0], x[1]))
    return entries, [x[2] for x in formatted]


def build_zh_docx(md_path, out_docx):
    doc = DocxBuilder(is_zh=True)
    lines = Path(md_path).read_text().splitlines()
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if not line or line == "---" or line.startswith(">"):
            i += 1
            continue
        if line.startswith("# "):
            doc.add_para(line[2:].strip(), align="center", sz=32, bold=True, space_before=120, space_after=160, line=360, zh_heading=True)
            doc.add_para("匿名审稿稿（Anonymous Authors）", align="center", sz=24, space_before=0, space_after=200)
            i += 1
            continue
        if line.startswith("## "):
            doc.add_para(line[3:].strip(), align="left", sz=28, bold=True, space_before=240, space_after=120, line=320, zh_heading=True)
            i += 1
            continue
        if line.startswith("### "):
            doc.add_para(line[4:].strip(), align="left", sz=25, bold=True, space_before=180, space_after=90, line=300, zh_heading=True)
            i += 1
            continue
        if line.startswith("$$"):
            eq_lines = []
            if len(line) > 2 and line.endswith("$$"):
                eq_lines.append(line[2:-2])
            else:
                i += 1
                while i < n and not lines[i].strip().startswith("$$"):
                    eq_lines.append(lines[i])
                    i += 1
            raw_eq = " ".join(eq_lines).strip()
            m_tag = re.search(r"\\tag\{([^}]+)\}", raw_eq)
            eq_num = m_tag.group(1) if m_tag else None
            doc.add_equation(raw_eq, eq_num=eq_num)
            i += 1
            continue
        if line.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            if m:
                doc.add_figure(m.group(2), m.group(1))
            i += 1
            continue
        if line.startswith("**表 ") and i + 2 < n and lines[i + 2].strip().startswith("|"):
            cap = line.replace("**", "")
            i += 2
            headers = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            w = [18, 22, 28, 32] if len(headers) == 4 else None
            doc.add_table(cap, headers, rows, col_weights=w)
            continue
        if line.startswith("|"):
            headers = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            w = [26, 74] if len(headers) == 2 else None
            doc.add_table("", headers, rows, col_weights=w)
            continue
        if line.startswith("- "):
            doc.add_para(line[2:].strip(), align="both", sz=24, space_before=30, space_after=60, bullet=True)
            i += 1
            continue
        if re.match(r"^\d+\.\s+", line):
            is_ref = i > n - 60
            doc.add_para(line, align="both", sz=22 if is_ref else 24, space_before=20, space_after=60)
            i += 1
            continue
        doc.add_para(line, align="both", sz=24, space_before=0, space_after=110, indent_first=480 if not line.startswith("**") else 0)
        i += 1

    doc.save(out_docx)
    print(f"Saved Chinese Word manuscript: {out_docx} ({len(doc.images)} embedded figures)")


def replace_macro_balanced(s, macro, wrap_fn):
    out = []
    pos = 0
    needle = "\\" + macro + "{"
    while True:
        idx = s.find(needle, pos)
        if idx == -1:
            out.append(s[pos:])
            break
        out.append(s[pos:idx])
        b_idx = idx + len(needle) - 1
        inner, nxt = extract_brace_content(s, b_idx)
        out.append(wrap_fn(inner))
        pos = nxt
    return "".join(out)


def clean_tex_inline(s, bib_map, labels_map):
    s = s.replace("``", "“").replace("''", "”").replace("---", "—").replace("--", "–").replace("~", " ").replace(r"\%", "%").replace(r"\&", "&")

    def repl_citet(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        if len(keys) == 1 and keys[0] in bib_map:
            a, y = bib_map[keys[0]]
            return f"{a} ({y})"
        if len(keys) == 2 and keys[0] in bib_map and keys[1] in bib_map and bib_map[keys[0]][0] == bib_map[keys[1]][0]:
            return f"{bib_map[keys[0]][0]} ({bib_map[keys[0]][1]}, {bib_map[keys[1]][1]})"
        parts = [f"{bib_map[k][0]} ({bib_map[k][1]})" if k in bib_map else k for k in keys]
        return "; ".join(parts)

    def repl_citep(m):
        keys = [k.strip() for k in m.group(1).split(",")]
        parts = [f"{bib_map[k][0]}, {bib_map[k][1]}" if k in bib_map else k for k in keys]
        return "(" + "; ".join(parts) + ")"

    s = re.sub(r"\\citet\{([^}]+)\}", repl_citet, s)
    s = re.sub(r"\\citep\{([^}]+)\}", repl_citep, s)
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels_map.get(m.group(1), "??"), s)
    s = s.replace(r"\textcircled{1}", "①").replace(r"\textcircled{2}", "②").replace(r"\textcircled{3}", "③").replace(r"\textcircled{4}", "④").replace(r"\textcircled{5}", "⑤")
    for _ in range(3):
        s = replace_macro_balanced(s, "textbf", lambda x: f"**{x}**")
        s = replace_macro_balanced(s, "emph", lambda x: f"*{x}*")
        s = replace_macro_balanced(s, "texttt", lambda x: "`" + x.replace(r"\_", "_") + "`")
    s = s.replace(r"\_", "_").replace(r"\textquotesingle", "'").replace(r"\'", "")
    return re.sub(r"\s+", " ", s).strip()


def build_en_docx(tex_path, bib_path, fig_dir, out_docx):
    bib_map, ref_lines = parse_bib_harvard(bib_path)
    tex = Path(tex_path).read_text()

    labels_map = {}
    fig_idx = 0
    for m in re.finditer(r"\\begin\{figure\}[\s\S]*?\\end\{figure\}", tex):
        fig_idx += 1
        lm = re.search(r"\\label\{([^}]+)\}", m.group(0))
        if lm:
            labels_map[lm.group(1)] = str(fig_idx)
    tab_idx = 0
    app_t = 0
    in_app = tex.find(r"\appendix")
    for m in re.finditer(r"\\begin\{table\}[\s\S]*?\\end\{table\}", tex):
        if in_app != -1 and m.start() > in_app:
            app_t += 1
            lbl = f"A.{app_t}"
        else:
            tab_idx += 1
            lbl = str(tab_idx)
        lm = re.search(r"\\label\{([^}]+)\}", m.group(0))
        if lm:
            labels_map[lm.group(1)] = lbl

    doc = DocxBuilder(is_zh=False)

    title = re.search(r"\\title\{([\s\S]*?)\}", tex).group(1)
    doc.add_para(clean_tex_inline(title, bib_map, labels_map), align="center", sz=32, bold=True, space_before=80, space_after=140, line=340)
    doc.add_para("Anonymous Authors", align="center", sz=24, space_before=0, space_after=40)
    doc.add_para("*Affiliation omitted for double-blind peer review*", align="center", sz=22, space_before=0, space_after=180)

    h_sec = re.search(r"\\begin\{highlights\}([\s\S]*?)\\end\{highlights\}", tex).group(1)
    doc.add_para("Highlights", align="left", sz=26, bold=True, space_before=120, space_after=80)
    for hm in re.finditer(r"\\item\s+(.*)", h_sec):
        doc.add_para(clean_tex_inline(hm.group(1), bib_map, labels_map), sz=24, space_after=60, bullet=True)

    abs_txt = re.search(r"\\begin\{abstract\}([\s\S]*?)\\end\{abstract\}", tex).group(1)
    doc.add_para("Abstract", align="left", sz=26, bold=True, space_before=180, space_after=80)
    doc.add_para(clean_tex_inline(abs_txt, bib_map, labels_map), align="both", sz=24, space_after=120)

    kw_txt = re.search(r"\\begin\{keyword\}([\s\S]*?)\\end\{keyword\}", tex).group(1)
    kws = [clean_tex_inline(k, bib_map, labels_map) for k in kw_txt.split(r"\sep")]
    doc.add_para("**Keywords:** " + "; ".join(kws), align="both", sz=24, space_after=180)

    nom_idx = tex.find(r"\begin{longtable}")
    if nom_idx != -1:
        b_start = tex.find("{", nom_idx + len(r"\begin{longtable}"))
        _, after_cols = extract_brace_content(tex, b_start)
        end_lt = tex.find(r"\end{longtable}", after_cols)
        body = re.sub(r"\\(toprule|midrule|bottomrule)", "", tex[after_cols:end_lt])
        rows_raw = [r.strip() for r in body.split(r"\\") if "&" in r]
        headers = [clean_tex_inline(c, bib_map, labels_map) for c in rows_raw[0].split("&")]
        rows = [[clean_tex_inline(c, bib_map, labels_map) for c in r.split("&")] for r in rows_raw[1:]]
        doc.add_para("Nomenclature", align="left", sz=27, bold=True, space_before=200, space_after=80)
        doc.add_table("", headers, rows, col_weights=[25, 75])

    main_start = tex.find(r"\section{Introduction}")
    main_end = tex.find(r"\bibliographystyle")
    main_tex = tex[main_start:main_end]

    sec_num = 0
    sub_num = 0
    in_appendix = False
    fig_counter = 0
    tab_counter = 0
    app_tab_counter = 0
    eq_counter = 0

    token_re = re.compile(
        r"(\\appendix|"
        r"\\section\*?\{(?:[^{}]|\{[^{}]*\})+\}|"
        r"\\subsection\{(?:[^{}]|\{[^{}]*\})+\}|"
        r"\\begin\{figure\}[\s\S]*?\\end\{figure\}|"
        r"\\begin\{table\}[\s\S]*?\\end\{table\}|"
        r"\\begin\{equation\}[\s\S]*?\\end\{equation\}|"
        r"\\begin\{enumerate\}[\s\S]*?\\end\{enumerate\}|"
        r"\\begin\{itemize\}[\s\S]*?\\end\{itemize\})"
    )

    def render_list(list_tex, ordered=True):
        inner = re.sub(r"^\\begin\{(enumerate|itemize)\}|\\end\{(enumerate|itemize)\}$", "", list_tex.strip()).strip()
        # Mask nested \begin{itemize}...\end{itemize} before splitting top-level \item
        nested_blocks = []
        def mask_sub(sm):
            nested_blocks.append(sm.group(1))
            return f"@@SUBLIST_{len(nested_blocks)-1}@@"
        masked = re.sub(r"\\begin\{itemize\}([\s\S]*?)\\end\{itemize\}", mask_sub, inner)
        items = re.split(r"(?:^|\n)\\item\s+", masked)[1:]
        for idx, it in enumerate(items, 1):
            m_sub = re.search(r"@@SUBLIST_(\d+)@@", it)
            if m_sub:
                head = it[:m_sub.start()].strip()
                sub_body = nested_blocks[int(m_sub.group(1))]
                doc.add_para(f"{idx}. " + clean_tex_inline(head, bib_map, labels_map), sz=24, space_before=60, space_after=40)
                for sit in re.split(r"(?:^|\n)\\item\s+", sub_body)[1:]:
                    doc.add_para(clean_tex_inline(sit, bib_map, labels_map), sz=24, space_before=20, space_after=50, bullet=True)
            else:
                prefix = f"{idx}. " if ordered else ""
                doc.add_para(prefix + clean_tex_inline(it, bib_map, labels_map), sz=24, space_before=20, space_after=60, bullet=(not ordered))

    pos = 0
    for m in token_re.finditer(main_tex):
        if m.start() > pos:
            chunk = main_tex[pos:m.start()].replace(r"\clearpage", "")
            for p in re.split(r"\n\s*\n", chunk):
                p = p.strip()
                if p:
                    doc.add_para(clean_tex_inline(p, bib_map, labels_map), align="both", sz=24, space_after=120, indent_first=360 if not p.startswith(r"\textbf") else 0)
        tok = m.group(0)
        if tok == r"\appendix":
            in_appendix = True
            sec_num = 0
        elif tok.startswith(r"\section*"):
            t, _ = extract_brace_content(tok, tok.find("{"))
            doc.add_para(clean_tex_inline(t, bib_map, labels_map), align="left", sz=27, bold=True, space_before=240, space_after=100)
        elif tok.startswith(r"\section"):
            t, _ = extract_brace_content(tok, tok.find("{"))
            sub_num = 0
            if in_appendix:
                sec_lbl = "Appendix A."
            else:
                sec_num += 1
                sec_lbl = f"{sec_num}."
            doc.add_para(f"{sec_lbl} {clean_tex_inline(t, bib_map, labels_map)}", align="left", sz=27, bold=True, space_before=240, space_after=100)
        elif tok.startswith(r"\subsection"):
            t, _ = extract_brace_content(tok, tok.find("{"))
            sub_num += 1
            doc.add_para(f"{sec_num}.{sub_num}. {clean_tex_inline(t, bib_map, labels_map)}", align="left", sz=24, bold=True, italic=True, space_before=180, space_after=80)
        elif tok.startswith(r"\begin{equation}"):
            eq_counter += 1
            eq_body = re.search(r"\\begin\{equation\}([\s\S]*?)\\end\{equation\}", tok).group(1).strip()
            doc.add_equation(eq_body, eq_num=eq_counter)
        elif tok.startswith(r"\begin{figure}"):
            fig_counter += 1
            inc = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^.}]+)\.[^}]+\}", tok).group(1)
            c_b = tok.find("{", tok.find(r"\caption"))
            cap_raw, _ = extract_brace_content(tok, c_b)
            cap = f"**Fig. {fig_counter}.** " + clean_tex_inline(cap_raw, bib_map, labels_map)
            doc.add_figure(Path(fig_dir) / f"{inc}.png", cap)
        elif tok.startswith(r"\begin{table}"):
            if in_appendix:
                app_tab_counter += 1
                tlbl = f"Table A.{app_tab_counter}"
            else:
                tab_counter += 1
                tlbl = f"Table {tab_counter}"
            c_b = tok.find("{", tok.find(r"\caption"))
            cap_raw, _ = extract_brace_content(tok, c_b)
            cap = f"{tlbl}. " + clean_tex_inline(cap_raw, bib_map, labels_map)
            t_pos = tok.find(r"\begin{tabular}")
            col_b = tok.find("{", t_pos + len(r"\begin{tabular}"))
            col_spec, tb_start = extract_brace_content(tok, col_b)
            tb_end = tok.find(r"\end{tabular}", tb_start)
            tb = re.sub(r"\\(toprule|midrule|bottomrule)", "", tok[tb_start:tb_end])
            rows_raw = [r.strip() for r in tb.split(r"\\") if re.search(r"(?<!\\)&", r)]
            headers = [clean_tex_inline(c, bib_map, labels_map) for c in re.split(r"(?<!\\)&", rows_raw[0])]
            rows = [[clean_tex_inline(c, bib_map, labels_map) for c in re.split(r"(?<!\\)&", r)] for r in rows_raw[1:]]
            w = [18, 22, 28, 32] if "p{" in col_spec else None
            doc.add_table(cap, headers, rows, col_weights=w)
        elif tok.startswith(r"\begin{enumerate}"):
            render_list(tok, ordered=True)
        elif tok.startswith(r"\begin{itemize}"):
            render_list(tok, ordered=False)
        pos = m.end()

    if pos < len(main_tex):
        for p in re.split(r"\n\s*\n", main_tex[pos:].replace(r"\clearpage", "")):
            if p.strip():
                doc.add_para(clean_tex_inline(p.strip(), bib_map, labels_map), align="both", sz=24, space_after=120)

    doc.add_para("References", align="left", sz=27, bold=True, space_before=240, space_after=100)
    for r in ref_lines:
        doc.add_para(r, align="both", sz=22, space_before=0, space_after=70, line=280)

    doc.save(out_docx)
    print(f"Saved English Word manuscript: {out_docx} ({len(doc.images)} embedded figures, {eq_counter} OMML equations, {tab_counter + app_tab_counter} tables)")


if __name__ == "__main__":
    base = Path("/home/abc/.gemini/antigravity/brain/82756f2a-bd57-4946-81b5-a802d54368e1")
    scratch = base / "scratch/trc_paper"
    build_en_docx(
        scratch / "main_trc.tex",
        scratch / "references.bib",
        scratch / "figures",
        scratch / "Manuscript_TRC_EN.docx",
    )
    build_zh_docx(
        base / "trc_manuscript_zh_full.md",
        scratch / "Manuscript_TRC_ZH.docx",
    )
