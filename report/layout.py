"""IEEE-style two-column layout for the final report (US letter, 11 pt Times New Roman).

Plain reportlab platypus, the same approach as the proposal PDF: no LaTeX on this Mac. The
geometry follows the IEEE conference template (0.75 in top, 1 in bottom, 0.625 in sides, 0.25 in
column gap). Footnotes are drawn in the bottom margin of the column where their marker ends.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image,
    KeepTogether,
    PageTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus import Paragraph as _RLParagraph

FONTS = Path("/System/Library/Fonts/Supplemental")
for _name, _file in (
    ("TNR", "Times New Roman.ttf"),
    ("TNR-B", "Times New Roman Bold.ttf"),
    ("TNR-I", "Times New Roman Italic.ttf"),
    ("TNR-BI", "Times New Roman Bold Italic.ttf"),
):
    pdfmetrics.registerFont(TTFont(_name, str(FONTS / _file)))
pdfmetrics.registerFontFamily(
    "TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI"
)
# Times New Roman lacks a few math symbols; draw those from Arial Unicode.
pdfmetrics.registerFont(TTFont("AU", str(FONTS / "Arial Unicode.ttf")))
AU_GLYPHS = "∀∈⌊⌋"

W, H = letter
LM = RM = 0.625 * inch
TM, BM = 0.75 * inch, 1.0 * inch
GAP = 0.25 * inch
COL = (W - LM - RM - GAP) / 2


def Paragraph(text, style, **kw):  # noqa: N802 - smaller, higher sub/superscripts
    text = text.replace("<sub>", '<sub rise="2.4" size="7.8">').replace(
        "<super>", '<super rise="3.8" size="7.6">'
    )
    for ch in AU_GLYPHS:
        text = text.replace(ch, f'<font name="AU">{ch}</font>')
    return _RLParagraph(text, style, **kw)


body = ParagraphStyle(
    "body",
    fontName="TNR",
    fontSize=11,
    leading=12.9,
    alignment=TA_JUSTIFY,
    firstLineIndent=10,
    allowWidows=0,  # no lone last line at the top of a column
    allowOrphans=0,  # no lone first line at the foot of a column
)
body0 = ParagraphStyle("body0", parent=body, firstLineIndent=0)
bullet = ParagraphStyle("bullet", parent=body0, leftIndent=11, bulletIndent=2, spaceBefore=0.5)
sec = ParagraphStyle(
    "sec",
    fontName="TNR",
    fontSize=11,
    leading=13,
    alignment=TA_CENTER,
    spaceBefore=7,
    spaceAfter=3,
)
sub = ParagraphStyle(
    "sub",
    fontName="TNR-I",
    fontSize=11,
    leading=13,
    alignment=TA_LEFT,
    spaceBefore=4,
    spaceAfter=1,
)
title = ParagraphStyle("title", fontName="TNR", fontSize=22, leading=26, alignment=TA_CENTER)
author = ParagraphStyle("author", fontName="TNR", fontSize=11, leading=13, alignment=TA_CENTER)
abstract = ParagraphStyle(
    "abstract", fontName="TNR-B", fontSize=9.5, leading=11.2, alignment=TA_JUSTIFY
)
cap = ParagraphStyle(
    "cap",
    fontName="TNR",
    fontSize=8.5,
    leading=10,
    alignment=TA_JUSTIFY,
    spaceBefore=2,
    spaceAfter=5,
)
capc = ParagraphStyle("capc", parent=cap, alignment=TA_CENTER, spaceAfter=1, spaceBefore=4)
cell = ParagraphStyle("cell", fontName="TNR", fontSize=8, leading=9.3, alignment=TA_LEFT)
cellr = ParagraphStyle("cellr", parent=cell, alignment=2)
cellc = ParagraphStyle("cellc", parent=cell, alignment=TA_CENTER)
eqs = ParagraphStyle("eq", fontName="TNR", fontSize=11, leading=14, alignment=TA_CENTER)
ref = ParagraphStyle(
    "ref",
    fontName="TNR",
    fontSize=8.5,
    leading=9.5,
    alignment=TA_LEFT,
    leftIndent=15,
    firstLineIndent=-15,
    spaceBefore=0.4,
)
fnote = ParagraphStyle("fnote", fontName="TNR", fontSize=8, leading=9.2, alignment=TA_LEFT)

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]


class Story:
    """Collects flowables and numbers sections, figures, tables and footnotes."""

    def __init__(self) -> None:
        self.items: list = []
        self.sec = 0
        self.sub = 0
        self.fn = 0

    # headings -------------------------------------------------------------------------------
    def section(self, text: str, numbered: bool = True) -> None:
        words = " ".join(
            f'{w[0].upper()}<font size="8.8">{w[1:].upper()}</font>' for w in text.split()
        )
        if numbered:
            self.sec += 1
            self.sub = 0
            words = f"{ROMAN[self.sec - 1]}. {words}"
        self.items += [NeedSpace(13 + 10 + 4 * 12.9), Paragraph(words, sec)]

    def subsection(self, text: str, need: float = 3 * 12.9) -> None:
        """``need``: points that must fit under the heading (a table that follows, say)."""
        self.sub += 1
        self.items += [
            NeedSpace(13 + 5 + need),
            Paragraph(f"{chr(64 + self.sub)}. {text}", sub),
        ]

    # text -----------------------------------------------------------------------------------
    def p(self, text: str, indent: bool = True, notes: tuple[str, ...] = ()) -> None:
        self.items.append(Paragraph(text, body if indent else body0))
        for n in notes:
            self.items.append(FootnoteMark(n))

    def head(self, text: str) -> None:
        """A one-line run-in heading, never left alone at the foot of a column."""
        self.items += [NeedSpace(4 * 12.9), Paragraph(text, body0)]

    def bullet(self, text: str) -> None:
        self.items.append(Paragraph(text, bullet, bulletText="•"))

    def footnote(self, text: str) -> str:
        """Return the marker for the next footnote; pass the text to p(..., notes=...)."""
        self.fn += 1
        FootnoteMark.texts[self.fn] = text
        return f"<super>{self.fn}</super>"

    def eq(self, text: str, num: int) -> None:
        t = Table(
            [
                [
                    Paragraph(text, eqs),
                    Paragraph(f"({num})", ParagraphStyle("n", parent=eqs, alignment=2)),
                ]
            ],
            colWidths=[COL - 22, 22],
        )
        t.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 0.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0.5),
                ]
            )
        )
        self.items.append(t)

    # floats ---------------------------------------------------------------------------------
    def figure(self, path: Path, num: int, caption: str, width: float = COL) -> None:
        from PIL import Image as PILImage

        w, h = PILImage.open(path).size
        img = Image(str(path), width=width, height=width * h / w)
        self.items.append(
            KeepTogether([Spacer(1, 2), img, Paragraph(f"Fig. {num}.&nbsp; {caption}", cap)])
        )

    def table(
        self,
        num: str,
        caption: str,
        rows: list[list],
        widths: list[float],
        note: str | None = None,
        align: list[str] | None = None,
        size: float = 8,
    ) -> None:
        st = ParagraphStyle("c", parent=cell, fontSize=size, leading=size + 1.3)
        styles = {"l": st, "r": ParagraphStyle("cr", parent=st, alignment=2),
                  "c": ParagraphStyle("cc", parent=st, alignment=TA_CENTER)}  # fmt: skip
        align = align or ["l"] * len(widths)
        data = []
        for i, r in enumerate(rows):
            line = []
            for j, v in enumerate(r):
                txt = f"<b>{v}</b>" if False else str(v)
                line.append(Paragraph(txt, styles[align[j]] if i else styles["c" if j else "l"]))
            data.append(line)
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                    ("TOPPADDING", (0, 0), (-1, -1), 0.8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0.8),
                    ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                ]
            )
        )
        parts = [
            Paragraph(f'T<font size="6.8">ABLE</font> {num}', capc),
            Paragraph(
                f'{caption[0]}<font size="6.8">{caption[1:].upper()}</font>',
                ParagraphStyle("ct", parent=capc, spaceBefore=0, spaceAfter=2.5),
            ),
            t,
        ]
        if note:
            parts.append(
                Paragraph(note, ParagraphStyle("tn", parent=cap, fontSize=7.5, leading=8.8))
            )
        else:
            parts.append(Spacer(1, 5))
        self.items.append(KeepTogether(parts))


class NeedSpace(Flowable):
    """Zero-size guard before a heading: moves to the next column unless ``h`` points remain, so a
    heading never ends a column. Unlike keepWithNext it lets the paragraph after it split."""

    def __init__(self, h: float) -> None:
        super().__init__()
        self.h = h

    def wrap(self, aw, ah):
        return (0, 0) if ah >= self.h else (aw, ah + 1)

    def split(self, aw, ah):  # noqa: ARG002
        return []

    def draw(self) -> None:
        pass


class FootnoteMark(Flowable):
    """Zero-size marker: draws its footnote in the bottom margin under the current column."""

    texts: dict[int, str] = {}
    used: dict[tuple[int, int], float] = {}

    def __init__(self, num: str) -> None:
        super().__init__()
        self.num = (
            int(num.split("<super>")[1].split("</super>")[0]) if "<super>" in num else int(num)
        )

    def wrap(self, aw, ah):  # noqa: ARG002
        return 0, 0

    def draw(self) -> None:
        c = self.canv
        ox, oy = c.absolutePosition(0, 0)
        colno = 0 if ox < W / 2 else 1
        x0 = LM if colno == 0 else LM + COL + GAP
        key = (c.getPageNumber(), colno)
        used = FootnoteMark.used.get(key, 0.0)
        para = Paragraph(f"<super>{self.num}</super>{FootnoteMark.texts[self.num]}", fnote)
        _, h = para.wrap(COL, 200)
        top = BM - 5
        if used == 0:
            c.setLineWidth(0.4)
            c.line(x0 - ox, top - oy, x0 + 0.35 * COL - ox, top - oy)
        para.drawOn(c, x0 - ox, top - 2.5 - used - h - oy)
        FootnoteMark.used[key] = used + h + 1.5


def build(story: Story, out: Path, title_h: float, meta: dict[str, str]) -> None:
    first = PageTemplate(
        "first",
        frames=[
            Frame(LM, H - TM - title_h, W - LM - RM, title_h, id="title", leftPadding=0,
                  rightPadding=0, topPadding=0, bottomPadding=0),
            Frame(LM, BM, COL, H - TM - BM - title_h, id="c1", leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0),
            Frame(LM + COL + GAP, BM, COL, H - TM - BM - title_h, id="c2", leftPadding=0,
                  rightPadding=0, topPadding=0, bottomPadding=0),
        ],
    )  # fmt: skip
    later = PageTemplate(
        "later",
        frames=[
            Frame(LM, BM, COL, H - TM - BM, id="l1", leftPadding=0, rightPadding=0, topPadding=0,
                  bottomPadding=0),
            Frame(LM + COL + GAP, BM, COL, H - TM - BM, id="l2", leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0),
        ],
    )  # fmt: skip
    FootnoteMark.used.clear()
    doc = BaseDocTemplate(
        str(out),
        pagesize=letter,
        pageTemplates=[first, later],
        leftMargin=LM,
        rightMargin=RM,
        topMargin=TM,
        bottomMargin=BM,
        **meta,
    )
    doc.build(story.items)
