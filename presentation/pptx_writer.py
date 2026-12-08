"""A small PowerPoint (.pptx) writer on the standard library only.

It writes PresentationML directly: a theme, one blank layout, slides with text boxes, rounded
cards, pictures, tables, an embedded video, and speaker notes. Used by make_deck.py; nothing in
the project's results depends on it.
"""

from __future__ import annotations

import hashlib
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape

EMU = 914400  # per inch
SLIDE_W, SLIDE_H = 13.333, 7.5

NS = (
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
)
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
CT = "application/vnd.openxmlformats-officedocument.presentationml"
SCHEME = {
    "tx1",
    "tx2",
    "bg1",
    "bg2",
    "accent1",
    "accent2",
    "accent3",
    "accent4",
    "accent5",
    "accent6",
}


def emu(inches: float) -> int:
    return int(round(inches * EMU))


def color(c: str) -> str:
    if c in SCHEME:
        return f'<a:schemeClr val="{c}"/>'
    return f'<a:srgbClr val="{c}"/>'


def fill(c: str | None) -> str:
    return "<a:noFill/>" if c is None else f"<a:solidFill>{color(c)}</a:solidFill>"


@dataclass
class Run:
    text: str
    size: float = 16
    bold: bool = False
    italic: bool = False
    color: str = "tx1"
    font: str = "+mn-lt"
    spacing: int = 0  # character spacing, 1/100 pt
    link: str = ""  # relationship id of an external hyperlink (Slide.hyperlink), or ""


@dataclass
class Para:
    runs: list[Run]
    bullet: str | None = None  # bullet character, or None
    bullet_color: str | None = None
    align: str = "l"
    after: float = 4  # space after, pt
    before: float = 0
    line: float = 1.0  # line spacing multiple
    indent: float = 0.25  # hanging indent for bullets, inches
    bullet_font: str = "Arial"


def P(
    text: str = "",
    size: float = 16,
    *,
    bold=False,
    italic=False,
    color="tx1",
    bullet=None,
    align="l",
    after=4,
    before=0,
    font="+mn-lt",
    spacing=0,
    line=1.0,
    bullet_color=None,
) -> Para:
    return Para(
        [Run(text, size, bold, italic, color, font, spacing)],
        bullet,
        bullet_color,
        align,
        after,
        before,
        line,
    )


def hlink(rid: str) -> str:
    """Click action for an external link; the extension keeps the run's own colour (PowerPoint
    2019+), where older versions fall back to the theme's hyperlink colour."""
    if not rid:
        return ""
    return (
        f'<a:hlinkClick r:id="{rid}"><a:extLst>'
        '<a:ext uri="{A12FA001-AC4F-418D-AE19-62706E023703}">'
        '<ahyp:hlinkClr xmlns:ahyp="http://schemas.microsoft.com/office/drawing/2018/hyperlinkcolor"'
        ' val="tx"/></a:ext></a:extLst></a:hlinkClick>'
    )


def para_xml(p: Para) -> str:
    ppr = [f'<a:pPr algn="{p.align}"']
    if p.bullet:
        ppr[0] += f' marL="{emu(p.indent)}" indent="{-emu(p.indent)}"'
    else:
        ppr[0] += ' marL="0" indent="0"'
    ppr[0] += ">"
    ppr.append(f'<a:lnSpc><a:spcPct val="{int(p.line * 100000)}"/></a:lnSpc>')
    if p.before:
        ppr.append(f'<a:spcBef><a:spcPts val="{int(p.before * 100)}"/></a:spcBef>')
    ppr.append(f'<a:spcAft><a:spcPts val="{int(p.after * 100)}"/></a:spcAft>')
    if p.bullet:
        if p.bullet_color:
            ppr.append(f"<a:buClr>{color(p.bullet_color)}</a:buClr>")
        ppr.append(f'<a:buFont typeface="{p.bullet_font}"/><a:buChar char="{escape(p.bullet)}"/>')
    else:
        ppr.append("<a:buNone/>")
    ppr.append("</a:pPr>")
    runs = []
    for r in p.runs:
        attrs = (
            f'lang="en-US" sz="{int(r.size * 100)}" b="{int(r.bold)}" i="{int(r.italic)}" dirty="0"'
        )
        if r.spacing:
            attrs += f' spc="{r.spacing}"'
        runs.append(
            f'<a:r><a:rPr {attrs}>{fill(r.color)}<a:latin typeface="{r.font}"/>'
            f'<a:cs typeface="{r.font}"/>{hlink(r.link)}</a:rPr><a:t>{escape(r.text)}</a:t></a:r>'
        )
    size = int((p.runs[0].size if p.runs else 16) * 100)
    end = f'<a:endParaRPr lang="en-US" sz="{size}" dirty="0"/>'
    return f"<a:p>{''.join(ppr)}{''.join(runs)}{end}</a:p>"


SHADOW = (
    '<a:effectLst><a:outerShdw blurRad="63500" dist="19050" dir="5400000" algn="t" '
    'rotWithShape="0">'
    '<a:srgbClr val="000000"><a:alpha val="16000"/></a:srgbClr></a:outerShdw></a:effectLst>'
)


@dataclass
class Slide:
    bg: str = "FFFFFF"
    notes: str = ""
    shapes: list[str] = field(default_factory=list)
    rels: list[tuple[str, str, str]] = field(default_factory=list)  # (rId, type, target)
    media: list[tuple[str, Path]] = field(default_factory=list)  # (part name, source file)
    video_spid: int = 0  # shape id of the embedded video, if any (gets a media timing node)
    _id: int = 2

    def _next(self) -> int:
        self._id += 1
        return self._id

    def rel(self, kind: str, target: str) -> str:
        rid = f"rId{len(self.rels) + 2}"  # rId1 is the layout
        self.rels.append((rid, kind, target))
        return rid

    def hyperlink(self, url: str) -> str:
        """Relationship id for an external link, for Run(link=...)."""
        return self.rel(f"{R}/hyperlink", url)

    @staticmethod
    def _xfrm(x, y, w, h) -> str:
        off = f'<a:off x="{emu(x)}" y="{emu(y)}"/>'
        return f'<a:xfrm>{off}<a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'

    @staticmethod
    def _geom(geom: str, radius: float | None) -> str:
        av = f'<a:gd name="adj" fmla="val {int(radius * 100000)}"/>' if radius is not None else ""
        return f'<a:prstGeom prst="{geom}"><a:avLst>{av}</a:avLst></a:prstGeom>'

    def text(
        self,
        x,
        y,
        w,
        h,
        paras: list[Para] | Para,
        *,
        name="Text",
        fill_color=None,
        geom="rect",
        radius=None,
        anchor="t",
        inset=0.1,
        shadow=False,
        line_color=None,
    ) -> None:
        paras = [paras] if isinstance(paras, Para) else paras
        sid = self._next()
        ln = (
            f'<a:ln w="9525">{fill(line_color)}</a:ln>'
            if line_color
            else "<a:ln><a:noFill/></a:ln>"
        )
        # inset: one value for all four sides, or (left and right, top and bottom).
        lr, tb = (emu(inset[0]), emu(inset[1])) if isinstance(inset, tuple) else (emu(inset),) * 2
        body = "".join(para_xml(p) for p in paras) or "<a:p/>"
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)} {sid}"/><p:cNvSpPr '
            f'txBox="1"/><p:nvPr/>'
            f"</p:nvSpPr><p:spPr>"
            f"{self._xfrm(x, y, w, h)}{self._geom(geom, radius)}{fill(fill_color)}{ln}"
            f"{SHADOW if shadow else ''}</p:spPr><p:txBody>"
            f'<a:bodyPr wrap="square" lIns="{lr}" tIns="{tb}" rIns="{lr}" bIns="{tb}" '
            f'rtlCol="0" '
            f'anchor="{anchor}"><a:noAutofit/></a:bodyPr><a:lstStyle/>{body}</p:txBody></p:sp>'
        )

    def shape(self, x, y, w, h, geom: str, fill_color: str, *, name="Shape", radius=None) -> None:
        sid = self._next()
        self.shapes.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)} {sid}"/><p:cNvSpPr/>'
            f"<p:nvPr/></p:nvSpPr>"
            f"<p:spPr>{self._xfrm(x, y, w, h)}{self._geom(geom, radius)}{fill(fill_color)}"
            f'<a:ln><a:noFill/></a:ln></p:spPr><p:txBody><a:bodyPr rtlCol="0" anchor="ctr"/>'
            f"<a:lstStyle/>"
            f"<a:p/></p:txBody></p:sp>"
        )

    def _image_rel(self, path: Path) -> str:
        part = f"image_{hashlib.md5(str(path).encode()).hexdigest()[:10]}{path.suffix.lower()}"
        if part not in [m[0] for m in self.media]:
            self.media.append((part, path))
        return self.rel(f"{R}/image", f"../media/{part}")

    def image(
        self, x, y, w, h, path: Path, *, name="Picture", descr="", radius=0.03, border="D5DCE1"
    ) -> None:
        rid = self._image_rel(path)
        sid = self._next()
        ln = f'<a:ln w="9525">{fill(border)}</a:ln>' if border else "<a:ln><a:noFill/></a:ln>"
        self.shapes.append(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{sid}" name="{escape(name)} {sid}" '
            f'descr="{escape(descr)}"/>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch>'
            f"</p:blipFill>"
            f"<p:spPr>"
            f"{self._xfrm(x, y, w, h)}{self._geom('roundRect' if radius else 'rect', radius)}{ln}"
            f"</p:spPr></p:pic>"
        )

    def video(self, x, y, w, h, video: Path, poster: Path, *, name="Video", descr="") -> None:
        part = "media1" + video.suffix.lower()
        self.media.append((part, video))
        media_rid = self.rel(
            "http://schemas.microsoft.com/office/2007/relationships/media", f"../media/{part}"
        )
        video_rid = self.rel(f"{R}/video", f"../media/{part}")
        poster_rid = self._image_rel(poster)
        sid = self.video_spid = self._next()
        self.shapes.append(
            f'<p:pic><p:nvPicPr><p:cNvPr id="{sid}" name="{escape(name)} {sid}" '
            f'descr="{escape(descr)}">'
            f'<a:hlinkClick r:id="" action="ppaction://media"/></p:cNvPr>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr>'
            f'<a:videoFile r:link="{video_rid}"/><p:extLst><p:ext '
            f'uri="{{DAA4B4D4-6D71-4841-9C94-3DE7FCFB9230}}">'
            f'<p14:media xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main" '
            f'r:embed="{media_rid}"/>'
            f"</p:ext></p:extLst></p:nvPr></p:nvPicPr>"
            f'<p:blipFill><a:blip r:embed="{poster_rid}"/><a:stretch><a:fillRect/></a:stretch>'
            f"</p:blipFill>"
            f"<p:spPr>{self._xfrm(x, y, w, h)}{self._geom('rect', None)}</p:spPr></p:pic>"
        )

    def table(
        self,
        x,
        y,
        col_w: list[float],
        rows: list[list[Para | str]],
        *,
        row_h=0.32,
        name="Table",
        header_fill="tx2",
        header_color="FFFFFF",
        body_size=14,
        line="D5DCE1",
        band=None,
    ) -> None:
        sid = self._next()
        grid = "".join(f'<a:gridCol w="{emu(cw)}"/>' for cw in col_w)
        trs = []
        for i, row in enumerate(rows):
            cells = []
            for cell in row:
                head = i == 0
                p = (
                    cell
                    if isinstance(cell, Para)
                    else P(
                        str(cell),
                        body_size,
                        bold=head,
                        color=header_color if head else "tx1",
                        after=0,
                    )
                )
                cf = header_fill if head else (band if band and i % 2 == 0 else None)
                lb = f'<a:lnB w="9525">{fill(line)}</a:lnB>'
                cells.append(
                    f"<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{para_xml(p)}</a:txBody>"
                    f'<a:tcPr marL="{emu(0.08)}" marR="{emu(0.08)}" marT="{emu(0.04)}" '
                    f'marB="{emu(0.04)}" '
                    f'anchor="ctr"><a:lnL w="0"><a:noFill/></a:lnL><a:lnR w="0"><a:noFill/></a:lnR>'
                    f'<a:lnT w="0"><a:noFill/></a:lnT>{lb}{fill(cf)}</a:tcPr></a:tc>'
                )
            trs.append(f'<a:tr h="{emu(row_h)}">{"".join(cells)}</a:tr>')
        w, h = sum(col_w), row_h * len(rows)
        self.shapes.append(
            f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{sid}" name="{escape(name)} {sid}"/>'
            f'<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/>'
            f'</p:nvGraphicFramePr><p:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" '
            f'cy="{emu(h)}"/>'
            f"</p:xfrm><a:graphic><a:graphicData "
            f'uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="1" bandRow="0"/><a:tblGrid>{grid}</a:tblGrid>'
            f"{''.join(trs)}</a:tbl>"
            f"</a:graphicData></a:graphic></p:graphicFrame>"
        )

    def xml(self) -> str:
        # A video needs a media node in the slide timing (the same minimal node python-pptx writes);
        # it then plays from its control bar or when clicked in the slide show.
        timing = (
            (
                '<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" '
                'nodeType="tmRoot">'
                '<p:childTnLst><p:video><p:cMediaNode vol="80000"><p:cTn id="2" fill="hold" '
                'display="0">'
                '<p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn><p:tgtEl>'
                f'<p:spTgt spid="{self.video_spid}"/></p:tgtEl></p:cMediaNode></p:video>'
                f"</p:childTnLst></p:cTn>"
                "</p:par></p:tnLst></p:timing>"
            )
            if self.video_spid
            else ""
        )
        return (
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sld {NS}><p:cSld><p:bg>'
            f"<p:bgPr>"
            f'{fill(self.bg)}<a:effectLst/></p:bgPr></p:bg><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" '
            f'name=""/>'
            f"<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>{''.join(self.shapes)}</p:spTree>"
            f"</p:cSld>"
            f"<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>{timing}</p:sld>"
        )


def _rels(items: list[tuple[str, str, str]]) -> str:
    body = "".join(
        f'<Relationship Id="{i}" Type="{t}" Target="{escape(g)}"'
        + (' TargetMode="External"/>' if t.endswith("/hyperlink") else "/>")
        for i, t, g in items
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{body}</Relationships>"
    )


def theme_xml(name: str, colors: dict[str, str], head_font: str, body_font: str) -> str:
    order = [
        "dk1",
        "lt1",
        "dk2",
        "lt2",
        "accent1",
        "accent2",
        "accent3",
        "accent4",
        "accent5",
        "accent6",
        "hlink",
        "folHlink",
    ]
    clr = "".join(f'<a:{k}><a:srgbClr val="{colors[k]}"/></a:{k}>' for k in order)

    def font(f):
        return f'<a:latin typeface="{f}"/><a:ea typeface=""/><a:cs typeface=""/>'

    solid = '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    ln = "".join(
        f'<a:ln w="{w}" cap="flat" cmpd="sng" algn="ctr">{solid}<a:prstDash val="solid"/><a:miter '
        f'lim="800000"/></a:ln>'
        for w in (6350, 12700, 19050)
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        f'name="{escape(name)}">'
        f'<a:themeElements><a:clrScheme name="{escape(name)}">{clr}</a:clrScheme>'
        f'<a:fontScheme name="{escape(name)}"><a:majorFont>{font(head_font)}</a:majorFont>'
        f"<a:minorFont>{font(body_font)}</a:minorFont></a:fontScheme>"
        f'<a:fmtScheme name="{escape(name)}"><a:fillStyleLst>{solid * 3}</a:fillStyleLst>'
        f"<a:lnStyleLst>{ln}</a:lnStyleLst><a:effectStyleLst>"
        f"{'<a:effectStyle><a:effectLst/></a:effectStyle>' * 3}</a:effectStyleLst>"
        f"<a:bgFillStyleLst>{solid * 3}</a:bgFillStyleLst></a:fmtScheme></a:themeElements>"
        "<a:objectDefaults/><a:extraClrSchemeLst/></a:theme>"
    )


CLRMAP = (
    'bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" '
    'accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"'
)
EMPTY_TREE = (
    '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>'
)


def _lvl(size: int, font: str) -> str:
    return (
        f'<a:defRPr sz="{size}"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill>'
        f'<a:latin typeface="{font}"/><a:ea typeface="{font.replace("lt", "ea")}"/>'
        f'<a:cs typeface="{font.replace("lt", "cs")}"/></a:defRPr>'
    )


MASTER = (
    f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldMaster {NS}><p:cSld><p:bg>'
    f'<p:bgRef idx="1001">'
    f'<a:schemeClr val="bg1"/></p:bgRef></p:bg><p:spTree>{EMPTY_TREE}</p:spTree></p:cSld>'
    f'<p:clrMap {CLRMAP}/><p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/>'
    f"</p:sldLayoutIdLst>"
    f'<p:txStyles><p:titleStyle><a:lvl1pPr algn="l">{_lvl(3600, "+mj-lt")}</a:lvl1pPr>'
    f"</p:titleStyle>"
    f'<p:bodyStyle><a:lvl1pPr marL="0" indent="0"><a:buNone/>{_lvl(1800, "+mn-lt")}</a:lvl1pPr>'
    f"</p:bodyStyle>"
    f"<p:otherStyle><a:lvl1pPr>{_lvl(1800, '+mn-lt')}</a:lvl1pPr></p:otherStyle></p:txStyles>"
    f"</p:sldMaster>"
)
LAYOUT = (
    f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:sldLayout {NS} type="blank" '
    f'preserve="1">'
    f'<p:cSld name="Blank"><p:spTree>{EMPTY_TREE}</p:spTree></p:cSld>'
    f"<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>"
)


def _ph(
    sid: int, name: str, ph: str, x: int, y: int, w: int, h: int, locks: str, body: bool
) -> str:
    tx = (
        '<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody>'
        if body
        else ""
    )
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{name}"/><p:cNvSpPr><a:spLocks {locks}/>'
        f"</p:cNvSpPr>"
        f'<p:nvPr>{ph}</p:nvPr></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/>'
        f'<a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        f"</p:spPr>{tx}</p:sp>"
    )


NOTES_MASTER = (
    f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:notesMaster {NS}><p:cSld><p:bg>'
    f'<p:bgRef idx="1001">'
    f'<a:schemeClr val="bg1"/></p:bgRef></p:bg><p:spTree>{EMPTY_TREE}'
    + _ph(
        2,
        "Slide Image Placeholder 1",
        '<p:ph type="sldImg" idx="2"/>',
        685800,
        1143000,
        5486400,
        3086100,
        'noGrp="1" noRot="1" noChangeAspect="1"',
        False,
    )
    + _ph(
        3,
        "Notes Placeholder 2",
        '<p:ph type="body" sz="quarter" idx="3"/>',
        685800,
        4400550,
        5486400,
        3600450,
        'noGrp="1"',
        True,
    )
    + f'</p:spTree></p:cSld><p:clrMap {CLRMAP}/><p:notesStyle><a:lvl1pPr marL="0" algn="l">'
    + _lvl(1200, "+mn-lt")
    + "</a:lvl1pPr></p:notesStyle></p:notesMaster>"
)


def notes_xml(text: str) -> str:
    paras = "".join(
        f'<a:p><a:r><a:rPr lang="en-US" dirty="0"/><a:t>{escape(line)}</a:t></a:r></a:p>'
        if line
        else "<a:p/>"
        for line in text.split("\n")
    )
    return (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:notes {NS}><p:cSld><p:spTree>'
        f"{EMPTY_TREE}"
        '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:spLocks '
        'noGrp="1" '
        'noRot="1" noChangeAspect="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg"/></p:nvPr>'
        "</p:nvSpPr><p:spPr/></p:sp>"
        '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks '
        'noGrp="1"/></p:cNvSpPr>'
        f'<p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/>'
        f"<a:lstStyle/>{paras}"
        "</p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>"
        "</p:notes>"
    )


def write_pptx(path: Path, slides: list[Slide], *, theme: dict, title: str, author: str) -> None:
    """Write the deck. theme = {name, head, body, colors{dk1..folHlink}}."""
    n = len(slides)
    ctypes = {
        "/ppt/presentation.xml": f"{CT}.presentation.main+xml",
        "/ppt/slideMasters/slideMaster1.xml": f"{CT}.slideMaster+xml",
        "/ppt/slideLayouts/slideLayout1.xml": f"{CT}.slideLayout+xml",
        "/ppt/notesMasters/notesMaster1.xml": f"{CT}.notesMaster+xml",
        "/ppt/theme/theme1.xml": "application/vnd.openxmlformats-officedocument.theme+xml",
        "/ppt/theme/theme2.xml": "application/vnd.openxmlformats-officedocument.theme+xml",
        "/ppt/presProps.xml": f"{CT}.presProps+xml",
        "/ppt/viewProps.xml": f"{CT}.viewProps+xml",
        "/ppt/tableStyles.xml": f"{CT}.tableStyles+xml",
        "/docProps/core.xml": "application/vnd.openxmlformats-package.core-properties+xml",
        "/docProps/app.xml": (
            "application/vnd.openxmlformats-officedocument.extended-properties+xml"
        ),
    }
    for i in range(1, n + 1):
        ctypes[f"/ppt/slides/slide{i}.xml"] = f"{CT}.slide+xml"
        ctypes[f"/ppt/notesSlides/notesSlide{i}.xml"] = f"{CT}.notesSlide+xml"
    defaults = {
        "rels": "application/vnd.openxmlformats-package.relationships+xml",
        "xml": "application/xml",
        "png": "image/png",
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "mov": "video/quicktime",
        "mp4": "video/mp4",
    }
    ct = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        + "".join(f'<Default Extension="{e}" ContentType="{t}"/>' for e, t in defaults.items())
        + "".join(f'<Override PartName="{p}" ContentType="{t}"/>' for p, t in ctypes.items())
        + "</Types>"
    )
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    core = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><cp:coreProperties '
        'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f"<dc:title>{escape(title)}</dc:title><dc:creator>{escape(author)}</dc:creator>"
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
        f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified></cp:coreProperties>'
    )
    app = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Properties '
        'xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
        f"<Application>Microsoft Office PowerPoint</Application><Slides>{n}</Slides><Notes>"
        f"{n}</Notes>"
        "<PresentationFormat>Widescreen</PresentationFormat></Properties>"
    )
    pres_rels = [("rId1", f"{R}/slideMaster", "slideMasters/slideMaster1.xml")]
    pres_rels += [(f"rId{i + 1}", f"{R}/slide", f"slides/slide{i}.xml") for i in range(1, n + 1)]
    k = n + 2
    pres_rels += [
        (f"rId{k}", f"{R}/notesMaster", "notesMasters/notesMaster1.xml"),
        (f"rId{k + 1}", f"{R}/presProps", "presProps.xml"),
        (f"rId{k + 2}", f"{R}/viewProps", "viewProps.xml"),
        (f"rId{k + 3}", f"{R}/theme", "theme/theme1.xml"),
        (f"rId{k + 4}", f"{R}/tableStyles", "tableStyles.xml"),
    ]
    sld_ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>' for i in range(1, n + 1))
    pres = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentation {NS} '
        f'saveSubsetFonts="1">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        f'<p:notesMasterIdLst><p:notesMasterId r:id="rId{k}"/></p:notesMasterIdLst>'
        f'<p:sldIdLst>{sld_ids}</p:sldIdLst><p:sldSz cx="{emu(SLIDE_W)}" cy="{emu(SLIDE_H)}"/>'
        '<p:notesSz cx="6858000" cy="9144000"/></p:presentation>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ct)
        z.writestr(
            "_rels/.rels",
            _rels(
                [
                    ("rId1", f"{R}/officeDocument", "ppt/presentation.xml"),
                    (
                        "rId2",
                        "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties",
                        "docProps/core.xml",
                    ),
                    ("rId3", f"{R}/extended-properties", "docProps/app.xml"),
                ]
            ),
        )
        z.writestr("docProps/core.xml", core)
        z.writestr("docProps/app.xml", app)
        z.writestr("ppt/presentation.xml", pres)
        z.writestr("ppt/_rels/presentation.xml.rels", _rels(pres_rels))
        z.writestr(
            "ppt/presProps.xml",
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:presentationPr {NS}/>',
        )
        z.writestr(
            "ppt/viewProps.xml",
            f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:viewPr {NS}>'
            '<p:normalViewPr><p:restoredLeft sz="15620"/><p:restoredTop sz="80000"/>'
            "</p:normalViewPr>"
            '<p:gridSpacing cx="76200" cy="76200"/></p:viewPr>',
        )
        z.writestr(
            "ppt/tableStyles.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><a:tblStyleLst '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>',
        )
        # The notes master gets its own copy of the theme: PowerPoint never shares one theme part
        # between two masters, and the skill's validator rejects a shared part.
        for part in ("theme1", "theme2"):
            z.writestr(
                f"ppt/theme/{part}.xml",
                theme_xml(theme["name"], theme["colors"], theme["head"], theme["body"]),
            )
        z.writestr("ppt/slideMasters/slideMaster1.xml", MASTER)
        z.writestr(
            "ppt/slideMasters/_rels/slideMaster1.xml.rels",
            _rels(
                [
                    ("rId1", f"{R}/slideLayout", "../slideLayouts/slideLayout1.xml"),
                    ("rId2", f"{R}/theme", "../theme/theme1.xml"),
                ]
            ),
        )
        z.writestr("ppt/slideLayouts/slideLayout1.xml", LAYOUT)
        z.writestr(
            "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
            _rels([("rId1", f"{R}/slideMaster", "../slideMasters/slideMaster1.xml")]),
        )
        z.writestr("ppt/notesMasters/notesMaster1.xml", NOTES_MASTER)
        z.writestr(
            "ppt/notesMasters/_rels/notesMaster1.xml.rels",
            _rels([("rId1", f"{R}/theme", "../theme/theme2.xml")]),
        )
        written: set[str] = set()
        for i, s in enumerate(slides, 1):
            z.writestr(f"ppt/slides/slide{i}.xml", s.xml())
            rels = [("rId1", f"{R}/slideLayout", "../slideLayouts/slideLayout1.xml"), *s.rels]
            rels.append(
                (f"rId{len(rels) + 1}", f"{R}/notesSlide", f"../notesSlides/notesSlide{i}.xml")
            )
            z.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", _rels(rels))
            z.writestr(f"ppt/notesSlides/notesSlide{i}.xml", notes_xml(s.notes))
            z.writestr(
                f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels",
                _rels(
                    [
                        ("rId1", f"{R}/notesMaster", "../notesMasters/notesMaster1.xml"),
                        ("rId2", f"{R}/slide", f"../slides/slide{i}.xml"),
                    ]
                ),
            )
            for part, src in s.media:
                if part not in written:
                    stored = (
                        zipfile.ZIP_STORED
                        if src.suffix.lower() in (".mov", ".mp4", ".jpg", ".png")
                        else None
                    )
                    z.write(src, f"ppt/media/{part}", compress_type=stored)
                    written.add(part)
