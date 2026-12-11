"""Build the CSED490E final presentation (English, editable shapes, native charts).

Theme follows tools/build_csed490e_proposal.py: Arial, navy cover, the same palette.
Speaker notes are read from presentations/CSED490E_Final_Script_EN.md ("## Slide N" sections).

    uv run --locked --group reporting python tools/build_slides.py
"""

import re
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentations"
SCRIPT = OUT / "CSED490E_Final_Script_EN.md"
RED, BLUE, INK, MUTED, LINE, PALE, WHITE = (
    "A61955",
    "3456C0",
    "18243A",
    "65718A",
    "DFE5EF",
    "F4F6FA",
    "FFFFFF",
)
GREY = "9AA3B5"
L, R, C = PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.CENTER
X0, W0 = 0.65, 12.03
FOOT = "CSED490E  ·  Korean name-pattern classification"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def rgb(c):
    return RGBColor.from_string(c)


def runs(paragraph, value, size, color, bold=False):
    """`**x**` is bold, `{{x}}` is bold in the accent colour."""
    for part in re.split(r"(\*\*.+?\*\*|\{\{.+?\}\})", value):
        if not part:
            continue
        r = paragraph.add_run()
        accent = part.startswith("{{")
        strong = part.startswith("**") or accent
        r.text = part[2:-2] if strong else part
        r.font.name, r.font.size = "Arial", Pt(size)
        r.font.bold = bold or strong
        r.font.color.rgb = rgb(RED if accent else color)


def text(
    s,
    x,
    y,
    w,
    h,
    value,
    size=15,
    color=INK,
    bold=False,
    align=L,
    anchor=MSO_ANCHOR.TOP,
    space=6,
    bullet=False,
    spacing=None,
):
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    items = value if isinstance(value, list) else [value]
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        if spacing:
            p.line_spacing = spacing
        runs(p, item, size, color, bold)
        if bullet:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.2))))
            pPr.set("indent", str(-int(Inches(0.2))))
            etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
            etree.SubElement(pPr, qn("a:buChar")).set("char", "•")
    return box


def flat(shape):
    """Drop the theme shadow that python-pptx shapes and connectors inherit."""
    for ref in shape._element.xpath(".//a:effectRef"):
        ref.set("idx", "0")


def rect(s, x, y, w, h, fill=None, edge=LINE, width=0.75, oval=False):
    sh = s.shapes.add_shape(
        MSO_SHAPE.OVAL if oval else MSO_SHAPE.RECTANGLE,
        Inches(x),
        Inches(y),
        Inches(w),
        Inches(h),
    )
    if fill:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    else:
        sh.fill.background()
    if edge:
        sh.line.color.rgb = rgb(edge)
        sh.line.width = Pt(width)
    else:
        sh.line.fill.background()
    flat(sh)
    return sh


def line(s, x1, y1, x2, y2, color=GREY, width=1.0, arrow=False):
    c = s.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)
    )
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    flat(c)
    if arrow:
        end = etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"))
        end.set("type", "triangle")
        end.set("w", "med")
        end.set("len", "med")
    return c


def box(
    s,
    x,
    y,
    w,
    h,
    title,
    detail=None,
    edge=GREY,
    title_color=INK,
    size=14,
    detail_size=12,
    fill=None,
):
    rect(s, x, y, w, h, fill=fill, edge=edge, width=1.0)
    if detail:
        text(s, x + 0.15, y + 0.13, w - 0.3, 0.3, title, size, title_color, True)
        text(
            s,
            x + 0.15,
            y + 0.13 + size / 72 + 0.14,
            w - 0.3,
            h - 0.5,
            detail,
            detail_size,
            MUTED,
            space=3,
        )
    else:
        text(
            s,
            x + 0.1,
            y,
            w - 0.2,
            h,
            title,
            size,
            title_color,
            True,
            C,
            MSO_ANCHOR.MIDDLE,
            space=0,
        )


def border(cell, **sides):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for old in tcPr.findall(qn(tag)):
            tcPr.remove(old)
    for i, key in enumerate(("L", "R", "T", "B")):
        ln = etree.Element(qn("a:ln" + key))
        spec = sides.get(key)
        if spec:
            ln.set("w", str(int(Pt(spec[1]))))
            etree.SubElement(
                etree.SubElement(ln, qn("a:solidFill")), qn("a:srgbClr")
            ).set("val", spec[0])
        else:
            etree.SubElement(ln, qn("a:noFill"))
        tcPr.insert(i, ln)


def table(
    s,
    x,
    y,
    widths,
    rows,
    size=13,
    rowh=0.42,
    aligns=None,
    header=True,
    bold=(),
    color=None,
    fill=None,
    inner=True,
    header_color=MUTED,
    heights=None,
):
    """Plain table: rule above and below the header, rule at the bottom, hairlines between rows."""
    n, m = len(rows), len(widths)
    heights = heights or [rowh] * n
    frame = s.shapes.add_table(
        n, m, Inches(x), Inches(y), Inches(sum(widths)), Inches(sum(heights))
    )
    t = frame.table
    tblPr = t._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    for i in range(n):
        t.rows[i].height = Inches(heights[i])
        for j in range(m):
            c = t.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = (aligns or [L] * m)[j]
            head = header and i == 0
            runs(
                p,
                str(rows[i][j]),
                size - 1 if head else size,
                header_color if head else (color or {}).get((i, j), INK),
                head or (i, j) in bold,
            )
            if (fill or {}).get((i, j)):
                c.fill.solid()
                c.fill.fore_color.rgb = rgb(fill[(i, j)])
            else:
                c.fill.background()
            sides = {}
            if i == 0:
                sides["T"] = (INK, 1.25)
            if head:
                sides["B"] = (INK, 0.75)
            elif i == n - 1:
                sides["B"] = (INK, 1.25)
            elif inner:
                sides["B"] = (LINE, 0.75)
            border(c, **sides)
    return y + sum(heights)


def confusion(s, x, y, m, cw=1.08, ch=0.46, size=14):
    rows = [["", "pred. 0", "pred. 1", "pred. 2"]] + [
        [f"true {i}"] + [f"{v:,}" for v in m[i]] for i in range(3)
    ]
    fill, color = {}, {}
    for i in range(3):
        for j in range(3):
            if i == j:
                fill[(i + 1, j + 1)] = PALE
            elif m[i][j] >= 40:
                fill[(i + 1, j + 1)] = "F1CFDD"
                color[(i + 1, j + 1)] = RED
        color[(i + 1, 0)] = MUTED
    text(s, x, y, 5, 0.25, "Confusion matrix on the shared test set", 11, MUTED)
    return table(
        s,
        x,
        y + 0.3,
        [0.9, cw, cw, cw],
        rows,
        size,
        ch,
        [L, R, R, R],
        bold=set(color) - {(1, 0), (2, 0), (3, 0)},
        color=color,
        fill=fill,
        inner=True,
    )


def bar_chart(
    s,
    x,
    y,
    w,
    h,
    cats,
    series,
    colors,
    horizontal=True,
    stacked=False,
    legend=False,
    fmt="#,##0",
    vmax=None,
    gap=60,
    label_size=12,
    point_colors=None,
):
    data = CategoryChartData()
    data.categories = cats
    for name, values in series:
        data.add_series(name, values)
    kind = {
        (True, False): XL_CHART_TYPE.BAR_CLUSTERED,
        (True, True): XL_CHART_TYPE.BAR_STACKED,
        (False, False): XL_CHART_TYPE.COLUMN_CLUSTERED,
        (False, True): XL_CHART_TYPE.COLUMN_STACKED,
    }[(horizontal, stacked)]
    ch = s.shapes.add_chart(
        kind, Inches(x), Inches(y), Inches(w), Inches(h), data
    ).chart
    ch.font.name, ch.font.size = "Arial", Pt(label_size)
    ch.font.color.rgb = rgb(INK)
    ch.has_title = False
    space = ch._chartSpace
    spPr = space.find(qn("c:spPr"))
    if spPr is None:
        spPr = etree.SubElement(space, qn("c:spPr"))
        space.remove(spPr)
        space.find(qn("c:chart")).addnext(spPr)
    for child in list(spPr):
        spPr.remove(child)
    etree.SubElement(spPr, qn("a:noFill"))
    etree.SubElement(etree.SubElement(spPr, qn("a:ln")), qn("a:noFill"))
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(11)
        ch.legend.font.color.rgb = rgb(MUTED)
    plot = ch.plots[0]
    plot.gap_width = gap
    if stacked:
        plot.overlap = 100
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.number_format, labels.number_format_is_linked = fmt, False
    labels.font.size = Pt(label_size)
    labels.position = (
        XL_LABEL_POSITION.CENTER if stacked else XL_LABEL_POSITION.OUTSIDE_END
    )
    for i, ser in enumerate(plot.series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(colors[i])
        ser.invert_if_negative = False
        if stacked:
            ser.data_labels.font.color.rgb = rgb(
                WHITE if colors[i] in (RED, BLUE, INK, MUTED) else INK
            )
            ser.data_labels.font.size = Pt(label_size)
            ser.data_labels.number_format, ser.data_labels.number_format_is_linked = (
                fmt,
                False,
            )
            ser.data_labels.position = XL_LABEL_POSITION.CENTER
            ser.data_labels.show_value = i == len(series) - 1
    if point_colors:
        for i, c in enumerate(point_colors):
            pt = plot.series[0].points[i]
            pt.format.fill.solid()
            pt.format.fill.fore_color.rgb = rgb(c)
    va, ca = ch.value_axis, ch.category_axis
    va.visible = False
    va.has_major_gridlines = False
    va.minimum_scale = 0
    if vmax:
        va.maximum_scale = vmax
    ca.format.line.color.rgb = rgb(GREY)
    ca.tick_labels.font.size = Pt(label_size)
    ca.has_major_gridlines = False
    if horizontal:
        ca.reverse_order = True
    return ch


def notes_from_script():
    if not SCRIPT.is_file():
        return {}
    parts = re.split(
        r"^## \**Slide (\d+)[^\n]*\n", SCRIPT.read_text(encoding="utf-8"), flags=re.M
    )
    return {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts), 2)}


NOTES = notes_from_script()


def new(title=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(WHITE)
    n = len(prs.slides)
    if title:
        text(s, X0, 0.55, W0, 0.6, title, 28, INK, True)
        text(s, X0, 7.05, 8, 0.2, FOOT, 9, MUTED)
        text(s, 11.68, 7.05, 1.0, 0.2, str(n), 9, MUTED, align=R)
    if n in NOTES:
        s.notes_slide.notes_text_frame.text = NOTES[n]
    return s


# 1 ─ Cover (same treatment as the proposal deck)
s = new()
s.background.fill.fore_color.rgb = rgb(INK)
rect(s, 10, -1, 5.6, 5.6, "263756", None, oval=True)
rect(s, 11.5, -0.1, 3.3, 3.3, RED, None, oval=True)
rect(s, -1, 6.15, 2.5, 2.5, "263756", None, oval=True)
text(
    s,
    0.8,
    0.7,
    10,
    0.3,
    "POSTECH  /  CSED490E  /  FINAL PRESENTATION",
    14,
    "C2CDE0",
    True,
)
text(
    s,
    0.8,
    1.8,
    10,
    1.6,
    ["Korean Name-Pattern", "Classification"],
    42,
    WHITE,
    True,
    space=4,
)
text(s, 0.83, 3.87, 9.5, 0.5, "A 3-class dataset and three models", 22, "C2CDE0")
text(
    s,
    0.83,
    5.65,
    10,
    0.7,
    ["Introduction to Natural Language Processing", "Yojun Moon, Mose Kim, Minsu Kim"],
    15,
    "C2CDE0",
)

# 2 ─ Motivation
s = new("PCSS screens DBLP author names with an external LLM API")
iw = 6.75
ih = iw * 2310 / 3154
s.shapes.add_picture(
    str(OUT / "assets/pcss_search.png"),
    Inches(X0),
    Inches(1.55),
    Inches(iw),
    Inches(ih),
)
rect(s, X0, 1.55, iw, ih, None, LINE)
text(
    s,
    X0,
    1.55 + ih + 0.08,
    iw,
    0.2,
    "PCSS: POSTECH Computer Scientist Search (pcss.postech.ac.kr)",
    10,
    MUTED,
)
x = 8.05
text(s, x, 1.55, 4.6, 0.25, "Current workflow", 12, MUTED, True)
for i, step in enumerate(
    [
        "DBLP author names",
        "Grok API judges each name",
        "A researcher reviews the candidates",
    ]
):
    y = 1.95 + i * 0.72
    text(s, x, y, 4.6, 0.35, step, 17, INK, i == 1)
    if i < 2:
        line(s, x + 0.12, y + 0.4, x + 0.12, y + 0.66, GREY, 1.25, True)
text(s, x, 4.25, 4.6, 0.25, "What we want instead", 12, MUTED, True)
text(
    s,
    x,
    4.62,
    4.63,
    2.0,
    [
        "A local model, with no external request per name",
        "Input is the name string only",
        "{{Recall first}}: a missed name is never reviewed, while a false alarm is removed by the reviewer",
    ],
    15,
    bullet=True,
    space=8,
)
text(
    s,
    x,
    6.58,
    4.63,
    0.4,
    "Cost and accuracy of the current API workflow were not measured in this project.",
    10,
    MUTED,
)

# 3 ─ Task
s = new("Task: classify a romanized name by its naming pattern")
rows = [
    ["Name", "What the string shows", "Pattern"],
    ["Kim Minsoo", "Korean surname + Korean given name", "Korean"],
    ["Min-soo Kim", "the same kind of name, given name first", "Korean"],
    ["Wei Zhang", "Chinese surname and given name", "not Korean"],
    ["Susan Gilbert", "Western given name and surname", "not Korean"],
    ["David Kim", "Western given name + Korean surname", "?"],
]
table(
    s,
    X0,
    1.7,
    [2.2, 4.4, 1.5],
    rows,
    17,
    0.7,
    bold={(i, 0) for i in range(1, 6)} | {(5, 2)},
    color={(5, 2): RED, (5, 0): RED},
)
text(
    s,
    9.3,
    1.8,
    3.38,
    4.8,
    [
        "**The label describes the spelling pattern of the name.** It is not a verified nationality or ethnicity.",
        "**The input is the name only.** No affiliation, country or paper metadata.",
        "**David Kim is the open case.** Whether such a name should be a candidate depends on who is using the system.",
    ],
    16,
    space=18,
)

# 4 ─ Three classes, two policies
s = new("Three classes, so one model serves two screening policies")
rows = [
    ["Class", "Meaning", "Examples", "Rows in the dataset"],
    ["0", "Not Korean", "Wei Zhang, Kim Wilson", "2,753,783"],
    ["1", "Korean", "Kim Minsoo, Min-soo Kim", "2,364,035"],
    [
        "2",
        "Western given name + Korean surname (surname last)",
        "David Kim, Daniel Minsoo Kim",
        "162,930",
    ],
]
table(
    s,
    X0,
    1.6,
    [0.9, 5.4, 3.5, 2.23],
    rows,
    15,
    0.52,
    [L, L, L, R],
    bold={(1, 0), (2, 0), (3, 0)},
    color={(3, 0): RED},
)
box(s, X0, 4.35, 2.3, 1.1, "3-class model")
line(s, X0 + 2.3, 4.9, 3.75, 4.9, GREY, 1.25, True)
text(
    s,
    3.85,
    4.5,
    1.6,
    0.8,
    ["P(0)", "P(1)", "P(2)"],
    14,
    INK,
    space=1,
    anchor=MSO_ANCHOR.MIDDLE,
)
rows = [
    ["Policy", "Counted as Korean", "Score", "Decision"],
    ["Include overseas-style names", "classes 1 and 2", "P(1) + P(2)", "score ≥ 0.5"],
    ["Exclude them", "class 1 only", "P(1)", "score ≥ 0.5"],
]
table(s, 5.2, 4.2, [3.05, 1.9, 1.3, 1.23], rows, 14, 0.47, bold={(1, 2), (2, 2)})
text(
    s,
    X0,
    6.2,
    W0,
    0.5,
    "Changed since the proposal: the target moved from a continuous score to three classes, and the "
    "methods compared are now Qwen + LoRA, a character n-gram language model and a linear SVM.",
    12,
    MUTED,
)

# 5 ─ Data sources and romanization
s = new("Data: 5.28M names built around a real-person core")
rows = [
    ["Source", "Type", "Rows", "Label basis"],
    ["Wikidata", "real people", "268,974", "nationality"],
    [
        "Official athlete lists (World Aquatics, World Rowing)",
        "real people",
        "105,597",
        "nationality field",
    ],
    [
        "NVIDIA synthetic personas, by country",
        "synthetic",
        "2,406,132",
        "persona country",
    ],
    [
        "Synthetic Korean names, romanized",
        "synthetic",
        "1,859,438",
        "Korean source name",
    ],
    ["Western given name + Korean surname", "synthetic", "159,086", "combination rule"],
    [
        "Korean names in other spellings and with initials",
        "synthetic",
        "481,521",
        "spelling tables",
    ],
    ["Total", "", "5,280,748", ""],
]
yb = table(
    s,
    X0,
    1.6,
    [3.75, 1.15, 1.15, 1.6],
    rows,
    13,
    0.43,
    [L, L, R, L],
    bold={(7, 0), (7, 2)},
    color={(i, 1): MUTED for i in range(1, 7)},
    heights=[0.4, 0.4, 0.58, 0.4, 0.4, 0.4, 0.58, 0.4],
)
text(s, X0, yb + 0.33, 1.9, 0.6, "7.1%", 36, RED, True)
text(
    s,
    X0 + 1.55,
    yb + 0.38,
    6.0,
    0.9,
    [
        "of the rows are real people (374,571).",
        "Labels come from the source and from rules. No LLM labeled the data.",
    ],
    14,
    space=4,
)
x = 8.85
text(s, x, 1.6, 3.83, 0.3, "Romanization augmentation", 15, INK, True)
text(
    s,
    x,
    1.98,
    3.83,
    0.6,
    "Only about 23K real Korean names were available, so each Korean name was written in several spellings.",
    12,
    MUTED,
)
box(s, x, 2.85, 2.2, 0.48, "one Korean name", size=13)
line(s, x + 1.1, 3.33, x + 1.1, 3.72, GREY, 1.25, True)
rect(s, x, 3.75, 3.83, 1.3, None, GREY, 1.0)
text(
    s,
    x + 0.2,
    3.88,
    1.7,
    1.4,
    ["Gang Gwanho", "Kang Gwanho", "Gwan-ho Gang"],
    14,
    space=7,
)
text(
    s,
    x + 2.0,
    3.88,
    1.7,
    1.4,
    ["Gwan Ho Kang", "Kang Gwan-ho", "Gwanho Gang"],
    14,
    space=7,
)
text(
    s,
    x,
    5.25,
    3.83,
    0.9,
    [
        "surname spelling:  Gang / Kang",
        "given name:  Gwanho / Gwan-ho / Gwan Ho",
        "order:  surname first / given name first",
    ],
    12,
    MUTED,
    space=3,
)
text(
    s,
    x,
    6.1,
    3.83,
    0.7,
    [
        "**159K names × ~12 spellings ≈ 1.86M rows**",
        "0.48M more rows: older romanizations (Young, Hyun), rare surname spellings (Choy, Bahk, Namgung, Jegal), "
        "spaced syllables (Un Mee Shim), initials (S. W. Park)",
    ],
    11,
    INK,
    space=3,
)

# 6 ─ Splits and labels
s = new("Splits by name group, labels by rule")
text(
    s, X0, 1.55, 5.5, 0.3, "All spellings of a name go to the same split", 15, INK, True
)
rect(s, X0, 2.05, 2.25, 1.12, None, GREY, 1.0)
text(
    s,
    X0 + 0.18,
    2.17,
    2.0,
    1.2,
    ["Gwan-ho Gang", "Kang Gwanho", "Gwan Ho Kang"],
    13,
    space=5,
)
line(s, X0 + 2.25, 2.61, 3.5, 2.61, GREY, 1.25, True)
box(s, 3.55, 2.31, 1.35, 0.6, "one group", size=13)
line(s, 4.9, 2.61, 5.5, 2.61, GREY, 1.25, True)
text(s, 5.58, 2.31, 0.9, 0.6, "train", 15, RED, True, anchor=MSO_ANCHOR.MIDDLE)
text(
    s,
    X0,
    3.45,
    5.6,
    1.3,
    [
        "Linked by normalized string, token order, Wikidata ID and shared Korean source name.",
        "Removed: 23,978 rows in groups that touch the binary benchmark, and 1,068 groups with conflicting labels.",
    ],
    12,
    MUTED,
    space=5,
)
x = 7.0
text(
    s, x, 1.55, 5.68, 0.3, "Labels are assigned by rules, not by a model", 15, INK, True
)
text(
    s,
    x,
    2.02,
    5.68,
    2.9,
    [
        "The class comes from the source (Korean or foreign) and two dictionaries: Korean surnames and Western given names.",
        "The sources contained only 3,844 class-2 names, so 159,086 were synthesized as given name + surname.",
        "**Jacob Chang → 0.** Chang is rarely a Korean surname.",
        "**Kim Wilson → 0.** The last token is the surname.",
    ],
    14,
    bullet=True,
    space=7,
)
rows = [
    ["Split", "Total", "Class 0", "Class 1", "Class 2"],
    ["train", "4,283,816", "2,210,152", "1,936,069", "137,595"],
    ["validation", "534,030", "276,787", "240,653", "16,590"],
    ["internal test", "462,902", "266,844", "187,313", "8,745"],
]
table(
    s,
    X0,
    5.08,
    [2.83, 2.3, 2.3, 2.3, 2.3],
    rows,
    14,
    0.4,
    [L, R, R, R, R],
    color={(i, 0): MUTED for i in range(1, 4)},
)

# 7 ─ Shared test set
s = new("A shared test set of 30,000 names for every method")
rows = [
    ["Class", "Kind of row", "Rows"],
    ["0", "real people (Wikidata, athlete lists)", "5,000"],
    ["0", "synthetic personas", "5,000"],
    ["1", "real people (Wikidata)", "1,205"],
    ["1", "synthetic Korean names, romanized", "8,795"],
    ["2", "found in the existing sources", "224"],
    ["2", "synthetic given name + surname", "9,776"],
]
yb = table(
    s,
    X0,
    1.6,
    [0.9, 4.1, 1.1],
    rows,
    14,
    0.46,
    [L, L, R],
    bold={(i, 0) for i in range(1, 7)},
)
text(
    s,
    X0,
    yb + 0.25,
    6.1,
    0.6,
    "10,000 names per class. 6,216 are real people (20.7%), against 7.1% in the full dataset.",
    13,
    MUTED,
)
x = 7.55
text(s, x, 1.6, 5.13, 0.3, "How it was built", 15, INK, True)
text(
    s,
    x,
    2.07,
    5.13,
    3.0,
    [
        "Whole name groups were moved out of the test split: at most 3 spellings per group, and the other spellings were dropped from the data.",
        "Real people and source-derived class-2 names are scarce, so at most half of them were taken.",
        "The Western given names in synthetic class 2 never appear in class 2 of the training data.",
    ],
    14,
    bullet=True,
    space=9,
)
text(
    s,
    x,
    5.0,
    5.13,
    0.7,
    ["Overlap with train, validation and internal test:", "{{0 names, 0 name groups}}"],
    16,
    INK,
    True,
    space=3,
)
text(
    s,
    x,
    6.3,
    5.13,
    0.45,
    "A separate binary benchmark of 30,550 real people (Wikidata) is used on slide 19.",
    11,
    MUTED,
)

# 8 ─ Protocol
s = new("Evaluation protocol")
steps = [
    ("train", "4,283,816 names", "fit the model"),
    ("validation", "534,030 names", "choose settings and checkpoints"),
    ("shared test set", "30,000 names", "evaluate once, with settings frozen"),
]
for i, (a, b, c) in enumerate(steps):
    x = X0 + i * 4.15
    rect(s, x, 1.65, 3.5, 1.25, None, RED if i == 2 else GREY, 1.25 if i == 2 else 1.0)
    text(s, x + 0.2, 1.8, 3.1, 0.3, a, 16, RED if i == 2 else INK, True)
    text(s, x + 0.2, 2.15, 3.1, 0.3, b, 13, MUTED)
    text(s, x + 0.2, 2.47, 3.1, 0.3, c, 13, INK)
    if i < 2:
        line(s, x + 3.5, 2.27, x + 4.15, 2.27, GREY, 1.25, True)
rows = [
    ["Metric", "Definition"],
    ["Macro F1 (main metric)", "mean of the three class F1 scores"],
    ["Per-class F1 and confusion matrix", "which class is confused with which"],
    [
        "Binary precision, recall, F1: include policy",
        "classes 1 and 2 are positive; P(1) + P(2) ≥ 0.5",
    ],
    ["Binary precision, recall, F1: exclude policy", "class 1 is positive; P(1) ≥ 0.5"],
]
table(s, X0, 3.55, [5.3, 6.73], rows, 15, 0.52, bold={(1, 0)})
text(
    s,
    X0,
    6.35,
    W0,
    0.3,
    "The same files and the same rules for all three methods; results on different test files are never put in one table.",
    12,
    MUTED,
)

# 9 ─ Method overview
s = new("Three ways to read a name")
text(s, X0, 1.55, 3, 0.25, "Research question", 12, MUTED, True)
text(
    s,
    X0,
    1.9,
    W0,
    0.5,
    "How much pretrained language knowledge does a short-string classifier need?",
    22,
    INK,
)
rows = [
    ["Method", "How it reads a name", "Pretraining", "Training"],
    [
        "Qwen3-0.6B + LoRA",
        "contextual representation of subword tokens",
        "yes",
        "2 GPUs",
    ],
    [
        "Character n-gram LM",
        "one character 7-gram language model per class; the best fit decides",
        "none",
        "CPU",
    ],
    [
        "Linear SVM",
        "character n-gram TF-IDF, surname and role features, style-profile scores",
        "none",
        "CPU",
    ],
]
table(
    s,
    X0,
    3.0,
    [2.9, 6.33, 1.5, 1.3],
    rows,
    15,
    0.7,
    bold={(1, 0), (2, 0), (3, 0)},
    color={(1, 0): RED, (3, 0): BLUE, (1, 2): RED},
)
text(
    s,
    X0,
    6.1,
    W0,
    0.4,
    "A discriminative neural model, a generative model and a discriminative linear model, all trained on the same data.",
    13,
    MUTED,
)

# 10 ─ Qwen method
s = new("Qwen + LoRA: adapting a small pretrained language model")
flow = [
    ("“David Kim”", 1.6, None),
    ("subword tokens", 1.75, None),
    ("Qwen3-0.6B-Base", 3.45, "frozen weights + LoRA adapters (rank 16)"),
    ("last-token hidden state", 2.05, None),
    ("linear head", 1.95, "P(0)  P(1)  P(2)"),
]
x = X0
for i, (name, w, detail) in enumerate(flow):
    red = i in (2, 4)
    if detail:
        rect(s, x, 1.75, w, 1.05, None, RED if red else GREY, 1.25)
        text(s, x + 0.1, 1.9, w - 0.2, 0.3, name, 14, RED if red else INK, True, C)
        text(s, x + 0.1, 2.28, w - 0.2, 0.4, detail, 12, MUTED, align=C)
    else:
        box(s, x, 1.75, w, 1.05, name, size=14)
    x += w
    if i < 4:
        line(s, x, 2.275, x + 0.3, 2.275, GREY, 1.25, True)
        x += 0.3
text(
    s,
    X0,
    3.0,
    W0,
    0.3,
    "Only the LoRA matrices and the classification head are trained (red). The base model stays frozen.",
    13,
    MUTED,
)
rows = [
    ["Training", ""],
    ["Training names", "4,283,816"],
    ["Epochs", "3"],
    ["Time", "4 h 34 min on 2 A100 GPUs"],
    ["Checkpoint selection", "validation macro F1"],
]
table(
    s, X0, 3.85, [2.6, 3.0], rows, 14, 0.45, color={(i, 0): MUTED for i in range(1, 5)}
)
rows = [
    ["Epoch", "Validation macro F1", ""],
    ["1", "0.99315", ""],
    ["2", "0.99412", ""],
    ["3", "0.99476", "released"],
]
table(
    s,
    7.2,
    3.85,
    [1.2, 2.5, 1.78],
    rows,
    14,
    0.45,
    [L, R, L],
    bold={(3, 0), (3, 1), (3, 2)},
    color={(3, 1): RED, (3, 2): RED},
)
text(
    s,
    7.2,
    5.85,
    5.48,
    0.5,
    "Validation macro F1 rose at every epoch, so the released checkpoint is the last one.",
    12,
    MUTED,
)


def result_left(s, score, color, f1s, matrix, extra):
    text(s, X0, 1.5, 2.6, 0.75, score, 44, color, True)
    text(
        s,
        X0 + 2.2,
        1.68,
        3.2,
        0.6,
        ["macro F1", "on the shared test set"],
        13,
        MUTED,
        space=1,
    )
    text(
        s,
        X0,
        2.55,
        5.6,
        0.3,
        f"Class F1:  {f1s[0]}  /  {f1s[1]}  /  {f1s[2]}   (classes 0 / 1 / 2)",
        13,
        INK,
    )
    yb = confusion(s, X0, 3.15, matrix)
    text(s, X0, yb + 0.22, 5.6, 0.9, extra, 12, MUTED, space=3)


# 11 ─ Qwen results
s = new("Qwen + LoRA: 169 errors in 30,000 names")
result_left(
    s,
    "0.9944",
    RED,
    ("0.9942", "0.9964", "0.9925"),
    [[9984, 15, 1], [6, 9993, 1], [95, 51, 9854]],
    [
        "Include policy: F1 0.9971  (FP 16, FN 99)",
        "Exclude policy: F1 0.9964  (FP 65, FN 7)",
    ],
)
x = 7.1
text(
    s,
    x,
    1.55,
    5.58,
    0.9,
    [
        "**146 of the 169 errors are class 2.**",
        "Of the 128 errors on synthetic class 2, 98 come from four Western given names.",
    ],
    15,
    space=4,
)
text(
    s,
    x,
    2.75,
    5.58,
    0.25,
    "Errors on synthetic class-2 names, by given name",
    11,
    MUTED,
)
bar_chart(
    s,
    x - 0.1,
    2.95,
    5.4,
    2.6,
    ["Mirna", "Paulina", "Yessenia", "Marcelino", "9 other names"],
    [("errors", [34, 29, 24, 11, 30])],
    [RED],
    point_colors=[RED, RED, RED, RED, GREY],
    vmax=40,
    gap=45,
)
text(
    s,
    x,
    5.7,
    5.58,
    1.1,
    [
        "Mirna resembles Korean given names (Mira, Mina) and is read as Korean: Mirna Kang, Mirna Jo.",
        "Paulina, Yessenia and Marcelino are read as non-Korean: Paulina Kim, Yessenia Kang. "
        "In the training data these names occur only inside non-Korean names.",
    ],
    12,
    MUTED,
    space=4,
)

# 12 ─ Character LM method
s = new("Character n-gram LM: which model explains the name best?")
steps = [
    (
        "1  Whole-name models",
        "One character 7-gram language model (Kneser–Ney) per class gives log P(name | class). "
        "Class 0 mixes three sub-models: Chinese-sphere, Japanese, other.",
    ),
    (
        "2  Per-word scores",
        "Each word gets log P(word | Korean words) − log P(word | foreign words). "
        "Maximum, minimum, mean, first-word and last-word values become features.",
    ),
    (
        "3  Calibration",
        "2 whole-name ratios and 7 per-word features go into a multinomial logistic regression, fitted on validation.",
    ),
]
for i, (a, b) in enumerate(steps):
    x = X0 + i * 4.11
    rect(s, x, 1.6, 3.8, 1.7, None, GREY, 1.0)
    text(s, x + 0.18, 1.74, 3.44, 0.3, a, 15, INK, True)
    text(s, x + 0.18, 2.17, 3.44, 1.2, b, 12, MUTED)
    if i < 2:
        line(s, x + 3.8, 2.45, x + 4.11, 2.45, GREY, 1.25, True)
rows = [
    [
        "Name",
        "Per-word score (first / last)",
        "True class",
        "Model output",
        "Reading",
    ],
    [
        "Isaac Jang",
        "−21.6 / +6.2",
        "2",
        "class 2,  P(2) = 0.96",
        "foreign word + Korean word: the shape of class 2",
    ],
    [
        "Vladimir Park",
        "−42.4 / +6.4",
        "2",
        "class 0,  P(0) = 0.67",
        "error: the long Western word dominates",
    ],
    [
        "Ron Son",
        "−0.7 / +4.0",
        "2",
        "class 1,  P(1) = 0.97",
        "error: Ron is close to a Korean syllable",
    ],
]
table(
    s,
    X0,
    3.85,
    [2.0, 2.7, 1.2, 2.5, 3.63],
    rows,
    14,
    0.5,
    [L, L, L, L, L],
    bold={(i, 0) for i in range(1, 4)} | {(1, 1)},
    color={(1, 1): RED},
)
text(
    s,
    X0,
    6.2,
    W0,
    0.4,
    "A positive score means a Korean-like word. The whole-name model alone is pulled toward the longer Western part; "
    "the per-word view shows “one foreign word + one Korean word” directly.",
    12,
    MUTED,
)

# 13 ─ Character LM results
s = new("Character n-gram LM: macro F1 0.9892, fitted in under 3 minutes")
result_left(
    s,
    "0.9892",
    INK,
    ("0.9878", "0.9942", "0.9856"),
    [[9951, 32, 17], [7, 9988, 5], [189, 73, 9738]],
    [
        "Include policy: F1 0.9939  (FP 49, FN 196)",
        "Exclude policy: F1 0.9942  (FP 103, FN 13)",
    ],
)
x = 7.1
text(s, x, 1.55, 5.58, 0.3, "Effect of the per-word scores", 15, INK, True)
rows = [
    ["Setting", "Macro F1", "Class-2 F1"],
    ["whole-name models only", "0.9736", "0.9614"],
    ["+ per-word scores (final)", "0.9892", "0.9856"],
]
yb = table(
    s,
    x,
    1.98,
    [2.9, 1.3, 1.38],
    rows,
    14,
    0.45,
    [L, R, R],
    bold={(2, 0), (2, 1), (2, 2)},
)
text(
    s,
    x,
    yb + 0.4,
    5.58,
    3.2,
    [
        "262 of the 323 errors are class 2 (81%); 233 of those are two-word names.",
        "**Class 2 → 0 (189):** the Western word dominates. Vladimir Park, Pilar Chung, Jalen Lim.",
        "**Class 2 → 1 (73):** the given name looks like a Korean syllable. Ron Son, Lora Mun.",
        "Fitting on 4.28M names takes 165 s on a CPU. Inference runs at 3,387 names per second on one CPU process.",
    ],
    14,
    bullet=True,
    space=9,
)

# 14 ─ SVM method
s = new("Linear SVM: character n-grams plus six style-profile scores")
box(s, X0, 2.3, 1.5, 0.7, "name", size=14)
rect(s, 2.9, 1.65, 4.7, 0.85, None, GREY, 1.0)
text(
    s,
    3.05,
    1.75,
    4.4,
    0.7,
    [
        "Baseline features",
        "character n-gram TF-IDF, surname-candidate and role features  (332,772 dimensions)",
    ],
    12,
    INK,
    space=2,
)
rect(s, 2.9, 2.8, 4.7, 0.7, None, BLUE, 1.5)
text(
    s,
    3.05,
    2.9,
    4.4,
    0.6,
    ["**Six style-profile scores**", "added in this work; no external name dictionary"],
    12,
    INK,
    space=2,
)
line(s, X0 + 1.5, 2.55, 2.9, 2.1, GREY, 1.25, True)
line(s, X0 + 1.5, 2.75, 2.9, 3.15, GREY, 1.25, True)
box(s, 8.35, 2.3, 1.9, 0.7, "LinearSVC", size=14)
line(s, 7.6, 2.1, 8.35, 2.55, GREY, 1.25, True)
line(s, 7.6, 3.15, 8.35, 2.75, GREY, 1.25, True)
line(s, 10.25, 2.65, 10.95, 2.65, GREY, 1.25, True)
text(
    s, 11.05, 2.3, 1.63, 0.7, "class 0 / 1 / 2", 14, INK, True, anchor=MSO_ANCHOR.MIDDLE
)
rows = [
    ["Added score", "What it measures"],
    [
        "Korean vs Chinese-sphere contrast (2)",
        "Is the part other than the surname closer to Korean names or to Chinese-sphere names? "
        "Computed for both possible surname positions.",
    ],
    [
        "Mixed-name components (4)",
        "When the last token is a surname candidate: how Western, Korean or Chinese each given-name token looks "
        "(maximum and mean over tokens).",
    ],
]
table(
    s,
    X0,
    4.1,
    [3.4, 4.2],
    rows,
    13,
    0.9,
    bold={(1, 0), (2, 0)},
    heights=[0.4, 0.95, 0.95],
)
text(
    s,
    8.75,
    4.1,
    3.93,
    2.6,
    [
        "Each profile is a character 1–4-gram model of one group of names: Korean given names, Chinese-sphere names, Western given names in class 2.",
        "The scores depend on labels, so for training rows they are cross-fitted in 3 folds by name group. A row is never scored by a profile built from itself.",
    ],
    13,
    INK,
    space=10,
)

# 15 ─ SVM results
s = new("Linear SVM: macro F1 0.9927, 220 errors in 30,000 names")
result_left(
    s,
    "0.9927",
    BLUE,
    ("0.9971", "0.9905", "0.9904"),
    [[9971, 24, 5], [5, 9993, 2], [24, 160, 9816]],
    [
        "Include policy: F1 0.9986  (FP 29, FN 29)",
        "Exclude policy: F1 0.9905  (FP 184, FN 7)",
        "LinearSVC fit takes 194 s on a CPU. Validation macro F1 0.9933.",
    ],
)
x = 7.1
text(
    s,
    x,
    1.55,
    5.58,
    0.9,
    [
        "**184 of the 220 errors are class 2; 160 are read as Korean.**",
        "172 of the 176 errors on synthetic class 2 come from eight given names.",
    ],
    13,
    space=4,
)
rows = [
    ["Given name in class 2", "Rows", "Errors", "Mostly read as"],
    ["Autumn", "58", "48", "Korean"],
    ["Pilar", "37", "33", "Korean"],
    ["Dillon", "42", "33", "Korean"],
    ["Reina", "42", "28", "Korean"],
    ["Keri", "43", "14", "Korean"],
    ["Jalen", "55", "11", "non-Korean"],
    ["Ileana", "55", "3", "Korean"],
    ["Chelsea", "68", "2", "Korean"],
]
yb = table(
    s,
    x,
    2.5,
    [2.3, 0.9, 0.9, 1.48],
    rows,
    13,
    0.33,
    [L, R, R, L],
    bold={(i, 2) for i in range(1, 9)},
)
text(
    s,
    x,
    yb + 0.2,
    5.58,
    0.6,
    "None of these given names is in a class-2 training row. Read as Korean, such a name is still "
    "a candidate under the include policy, which is why only 29 names are missed there.",
    12,
    INK,
)
text(
    s,
    x,
    6.42,
    5.58,
    0.45,
    "The scores were designed after inspecting errors on this test set, so it is not fully blind for this model.",
    11,
    MUTED,
)

# 16 ─ Comparison
s = new("All three methods on the same 30,000 names")
rows = [
    [
        "Method",
        "Macro F1",
        "F1 class 0",
        "F1 class 1",
        "F1 class 2",
        "Errors",
        "Recall (include)",
        "Missed (FN)",
    ],
    [
        "Qwen3-0.6B + LoRA",
        "0.9944",
        "0.9942",
        "0.9964",
        "0.9925",
        "169",
        "0.9950",
        "99",
    ],
    [
        "Linear SVM + style-profile scores",
        "0.9927",
        "0.9971",
        "0.9905",
        "0.9904",
        "220",
        "0.9986*",
        "29*",
    ],
    [
        "Character n-gram LM",
        "0.9892",
        "0.9878",
        "0.9942",
        "0.9856",
        "323",
        "0.9902",
        "196",
    ],
]
table(
    s,
    X0,
    1.55,
    [3.63, 1.1, 1.2, 1.2, 1.2, 0.95, 1.55, 1.2],
    rows,
    14,
    0.46,
    [L, R, R, R, R, R, R, R],
    bold={
        (1, 0),
        (2, 0),
        (3, 0),
        (1, 1),
        (2, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (2, 6),
        (2, 7),
    },
    color={(1, 0): RED, (2, 0): BLUE},
)
text(
    s,
    X0,
    3.65,
    6.2,
    0.25,
    "Errors by true class (number shown: class-2 errors)",
    11,
    MUTED,
)
bar_chart(
    s,
    X0 - 0.1,
    3.85,
    6.5,
    2.85,
    ["Qwen + LoRA", "Linear SVM", "Character LM"],
    [("class 0", [16, 29, 49]), ("class 1", [7, 7, 12]), ("class 2", [146, 184, 262])],
    ["C9CFDB", GREY, RED],
    stacked=True,
    legend=True,
    gap=55,
)
text(
    s,
    7.5,
    3.7,
    5.18,
    2.6,
    [
        "Qwen makes the fewest errors: 169, against 220 for the SVM and 323 for the character LM. No significance test was run.",
        "Under the include policy the SVM misses the fewest names: 29, against 99 and 196. Its class-2 errors stay on the Korean side.",
        "Class-2 errors go in different directions: the SVM calls them Korean (160 of 184); the character LM (189 of 262) and Qwen (95 of 146) call them non-Korean.",
    ],
    14,
    bullet=True,
    space=9,
)
text(
    s,
    7.5,
    6.42,
    5.18,
    0.45,
    "* From the predicted class (argmax). The SVM outputs margins, not probabilities.",
    10,
    MUTED,
)

# 17 ─ Accuracy versus cost
s = new("Accuracy versus cost: training time and inference speed")
ax0, ax1, ay0, ay1 = 1.75, 9.3, 4.45, 1.95  # plot area: x left/right, y bottom/top


def px(log_seconds):
    return ax0 + (log_seconds - 1) / (4.5563 - 1) * (ax1 - ax0)


def py(f1):
    return ay0 - (f1 - 0.988) / (0.997 - 0.988) * (ay0 - ay1)


line(s, ax0, ay0, ax1 + 0.2, ay0, INK, 1.0)
line(s, ax0, ay0, ax0, ay1 - 0.15, INK, 1.0)
for label, v in [
    ("10 s", 1),
    ("1 min", 1.7782),
    ("10 min", 2.7782),
    ("1 h", 3.5563),
    ("10 h", 4.5563),
]:
    line(s, px(v), ay0, px(v), ay0 + 0.07, INK, 1.0)
    text(s, px(v) - 0.5, ay0 + 0.12, 1.0, 0.22, label, 11, MUTED, align=C)
for v in (0.990, 0.992, 0.994, 0.996):
    line(s, ax0 - 0.07, py(v), ax0, py(v), INK, 1.0)
    line(s, ax0, py(v), ax1 + 0.2, py(v), LINE, 0.5)
    text(s, ax0 - 0.75, py(v) - 0.11, 0.62, 0.22, f"{v:.3f}", 11, MUTED, align=R)
text(
    s, ax0, ay0 + 0.38, ax1 - ax0, 0.22, "training time (log scale)", 11, MUTED, align=C
)
text(s, X0, ay1 - 0.42, 1.6, 0.22, "macro F1", 11, MUTED)
points = [
    (2.2175, 0.9892, INK, "Character n-gram LM", "0.9892  ·  165 s  ·  CPU", 0.2, -0.2),
    (2.2878, 0.9927, BLUE, "Linear SVM", "0.9927  ·  194 s  ·  CPU", 0.2, -0.2),
    (
        4.2153,
        0.9944,
        RED,
        "Qwen + LoRA",
        "0.9944  ·  4 h 34 min  ·  2 GPUs",
        -1.2,
        -0.6,
    ),
]
for v, f, c, name, detail, dx, dy in points:
    rect(s, px(v) - 0.09, py(f) - 0.09, 0.18, 0.18, c, None, oval=True)
    text(
        s,
        px(v) + dx,
        py(f) + dy,
        3.2,
        0.5,
        [f"**{name}**", detail],
        12,
        c if c != INK else INK,
        space=1,
    )
text(
    s,
    9.95,
    1.6,
    2.73,
    3.3,
    [
        "Qwen is the most accurate and by far the most expensive to train.",
        "Without pretraining and on a CPU, the linear SVM is **0.17 points** behind and the character LM **0.52 points** behind.",
        "Both CPU models are fitted in about three minutes.",
    ],
    14,
    INK,
    space=10,
)
rows = [
    [
        "Inference on 4,112,253 PCSS author names",
        "Hardware",
        "Names per second",
        "Whole list",
    ],
    ["Qwen3-0.6B + LoRA", "2 × A100 80GB, in parallel", "13,590", "303 s"],
    ["Linear SVM", "one CPU process", "15,213", "270 s"],
    ["Character n-gram LM", "one CPU process", "3,387", "1,214 s"],
]
table(
    s,
    X0,
    5.22,
    [4.4, 3.6, 2.2, 1.83],
    rows,
    13,
    0.31,
    [L, L, R, R],
    bold={(1, 0), (2, 0), (3, 0), (2, 2), (2, 3)},
    color={(1, 0): RED, (2, 0): BLUE},
)
text(
    s,
    X0,
    6.56,
    W0,
    0.4,
    "Training time is the fit of the final model only: building the SVM features and cross-fitted scores takes another 510 s, "
    "and the whole final stage of the character LM about 8 minutes. Qwen inference: 6,795 names per second per GPU.",
    10,
    MUTED,
)

# 18 ─ Shared failure modes
s = new("Errors concentrate in class 2, on different names per method")
text(
    s,
    X0,
    1.58,
    6.4,
    0.3,
    "Share of errors in class 2:  **Qwen 86%,  SVM 84%,  character LM 81%**",
    13,
    INK,
)
rows = [
    ["Given name in class 2", "Qwen", "SVM", "Char LM"],
    ["Mirna", "34", "0", "0"],
    ["Paulina", "29", "0", "0"],
    ["Yessenia", "24", "0", "0"],
    ["Autumn", "6", "48", "25"],
    ["Pilar", "0", "33", "8"],
    ["Ron", "0", "0", "35"],
    ["Vladimir", "0", "1", "22"],
]
hot = {(1, 1), (2, 1), (3, 1), (4, 2), (4, 3), (5, 2), (6, 3), (7, 3)}
yb = table(
    s,
    X0,
    2.15,
    [2.9, 1.1, 1.1, 1.2],
    rows,
    14,
    0.44,
    [L, R, R, R],
    bold=hot,
    color={k: RED for k in hot},
)
text(
    s,
    X0,
    yb + 0.15,
    6.3,
    0.5,
    "Errors on synthetic class-2 names containing each given name. "
    "600 names are wrong for at least one method; only 18 are wrong for all three.",
    11,
    MUTED,
)
x = 7.55
text(s, x, 1.55, 5.13, 0.3, "Why these names are hard", 15, INK, True)
text(
    s,
    x,
    2.05,
    5.13,
    3.9,
    [
        "**Unseen Western given names.** Names that look like Korean syllables (Mirna, Ron) or are not English (Paulina, Vladimir, Pilar).",
        "**Short surnames shared across cultures.** Thomas Ye is class 0 and Vladimir Park is class 2. The structure is identical; only the surname decides.",
        "**Label errors.** Cuc Lim, Socheata Lim and Kalpeshkumar Baik are labeled class 2. All three models say class 0, and the models are right.",
    ],
    14,
    INK,
    space=14,
)
text(
    s,
    x,
    6.05,
    5.13,
    0.6,
    "The methods mostly fail on different names, which is the argument for combining them.",
    14,
    INK,
    True,
)

# 19 ─ Real people
s = new("Results on real people only")
rows = [
    [
        "Subset of the shared test set",
        "Rows",
        "Qwen + LoRA",
        "Linear SVM",
        "Character LM",
    ],
    ["All real people: errors", "6,216", "13", "20", "38"],
    ["Class 0, real people: accuracy", "5,000", "0.9978", "0.9960", "0.9930"],
    ["Class 1, real people: accuracy", "1,205", "0.9992", "1.0000", "0.9983"],
    ["Chinese-sphere sources (CN, HK, TW, MO): errors", "756", "8", "14", "23"],
]
yb = table(
    s,
    X0,
    1.6,
    [5.33, 1.3, 1.8, 1.8, 1.8],
    rows,
    15,
    0.52,
    [L, R, R, R, R],
    color={(i, 1): MUTED for i in range(1, 5)},
)
text(
    s,
    X0,
    yb + 0.12,
    W0,
    0.25,
    "Almost all of these errors are non-Korean names read as Korean, most of them from Chinese-sphere sources.",
    11,
    MUTED,
)
text(
    s,
    X0,
    4.85,
    5.6,
    1.6,
    [
        "**Only 11 real people are in class 2.**",
        "Performance on real overseas-Korean names cannot be judged from this test set.",
    ],
    14,
    INK,
    space=5,
)
text(
    s,
    6.95,
    4.85,
    5.73,
    1.9,
    [
        "**Binary benchmark: 30,550 real people (Wikidata)**",
        "Character LM: precision 0.9327, recall 0.9933, F1 0.9620. 183 of its 202 false positives are Chinese-sphere names.",
        "Linear SVM (exclude policy): precision 0.9410, recall 0.9957, F1 0.9676, with 176 false positives.",
        "Qwen + LoRA was not run on it.",
    ],
    14,
    INK,
    space=5,
)

# 20 ─ Full PCSS run of the three models
s = new("PCSS: all 4.1 million author names, classified by each model")
text(
    s,
    X0,
    1.45,
    W0,
    0.25,
    "4,112,253 PCSS author names (DBLP)  ·  Korean = include policy  ·  "
    "API columns: the 616,508 names that have an external-API (Grok) score",
    11,
    MUTED,
)
rows = [
    [
        "Method",
        "Predicted class 0 / 1 / 2",
        "Called Korean",
        "Same as API",
        "API only",
        "Model only",
        "Names / s",
        "Whole list",
    ],
    [
        "Qwen3-0.6B + LoRA",
        "96.57 / 3.18 / 0.25%",
        "141,104",
        "99.33%",
        "1,027",
        "3,092",
        "13,590",
        "303 s",
    ],
    [
        "Linear SVM",
        "96.42 / 3.29 / 0.29%",
        "147,399",
        "99.12%",
        "966",
        "4,468",
        "15,213",
        "270 s",
    ],
    [
        "Character n-gram LM",
        "96.09 / 3.44 / 0.47%",
        "161,354",
        "98.75%",
        "832",
        "6,880",
        "3,387",
        "1,214 s",
    ],
]
yb = table(
    s,
    X0,
    1.8,
    [2.6, 2.5, 1.35, 1.3, 1.0, 1.15, 1.05, 1.08],
    rows,
    13,
    0.4,
    [L, L, R, R, R, R, R, R],
    bold={(1, 0), (2, 0), (3, 0), (1, 3), (2, 3), (3, 3)},
    color={(1, 0): RED, (2, 0): BLUE, (1, 3): RED},
)
text(
    s,
    X0,
    yb + 0.08,
    W0,
    0.25,
    "Speed: Qwen on 2 × A100 80GB used in parallel; SVM and character LM on one CPU process each. No external request.",
    11,
    MUTED,
)
y = yb + 0.5
w = 5.5
text(s, X0, y, w, 0.3, "The three models against each other", 15, INK, True)
text(s, X0, y + 0.4, 2.2, 0.6, "133,925", 30, RED, True)
text(
    s,
    X0 + 2.15,
    y + 0.42,
    w - 2.15,
    0.6,
    "names are called Korean by all three models; 10,908 by two of them and 26,266 by only one",
    12,
    INK,
)
table(
    s,
    X0,
    y + 1.22,
    [3.5, 2.0],
    [
        ["Pair of models", "Same decision"],
        ["Qwen + LoRA  /  linear SVM", "99.61%"],
        ["Qwen + LoRA  /  character LM", "99.27%"],
        ["Linear SVM  /  character LM", "99.32%"],
    ],
    13,
    0.3,
    [L, R],
)
x, w = 6.75, 5.93
line(s, x - 0.25, y, x - 0.25, 6.3, LINE, 0.75)
text(s, x, y, w, 0.3, "Where model and API disagree", 15, INK, True)
text(
    s,
    x,
    y + 0.45,
    w,
    2.2,
    [
        "**Model only** (Korean for the model, not for the API): Rachel Lee and Theodore Park are class 2, "
        "with an API score of 0.4; Joong Chae Na and Chunhong Pan are read as class 1.",
        "**API only** (Korean for the API, not for the model): Kim Bruce, Lee Spector, Young June Sah.",
        "**The API scores are not ground truth, so agreement is not accuracy.** "
        "The disagreements were not reviewed by a person.",
    ],
    12,
    INK,
    space=7,
)
text(
    s,
    X0,
    6.58,
    W0,
    0.3,
    "The API says Korean at score ≥ 0.5 (27,135 of the 616,508 names); 3,495,745 names have no API score. "
    "Examples picked by hand; each is a disagreement for all three models.",
    10,
    MUTED,
)

# 21 ─ Limitations
s = new("Limitations")
rows = [
    [
        "Mostly synthetic test data",
        "79% of the shared test set is synthetic, and its labels come from the same rules as the training data.",
    ],
    [
        "Balanced classes",
        "The test set is 1:1:1. DBLP has far more non-Korean names, so precision will be lower in use.",
    ],
    [
        "No human-labeled reference",
        "The 3-class labels were not compared with human annotation, and the Western given-name dictionary contains names from other cultures.",
    ],
    [
        "One name order for class 2",
        "Only “given name + surname” is covered. Lee Vicki is out of scope.",
    ],
    [
        "Not fully blind",
        "Some SVM features were designed after looking at shared-test errors, so the shared test set is not a blind test for that model.",
    ],
    [
        "No human-labeled evaluation on real names",
        "On the PCSS author names only agreement with the API scores was measured. The API is not ground truth, and no disagreement was reviewed by a person.",
    ],
]
table(
    s,
    X0,
    1.6,
    [3.6, 8.43],
    rows,
    15,
    0.8,
    header=False,
    bold={(i, 0) for i in range(6)},
    heights=[0.78, 0.78, 0.95, 0.72, 0.78, 0.9],
)

# 22 ─ Conclusions
s = new("Conclusions")
items = [
    (
        "5.28M + 30,000 names",
        INK,
        "A 3-class dataset built from 375K real people, romanization augmentation and rule-based labels, "
        "and a shared test set with no name or name-group overlap, used by all three methods.",
    ),
    (
        "0.9944  /  0.9927  /  0.9892",
        RED,
        "Macro F1 of Qwen + LoRA, the linear SVM and the character LM. The pretrained model is the most accurate "
        "(169, 220 and 323 errors); the two CPU models come within 0.17 and 0.52 points after about three minutes of fitting.",
    ),
    (
        "0.9614 → 0.9856",
        RED,
        "Reading the name word by word matters more than that gap. Class-2 F1 of the character LM without and with "
        "per-word scores; its macro F1 is 0.9736 without them and 0.9892 with them.",
    ),
    (
        "99.33  /  99.12  /  98.75%",
        RED,
        "Same decision as the external API on 616,508 real PCSS author names. All 4.1M names are classified in "
        "303 s (Qwen, 2 GPUs), 270 s (SVM, CPU) and 1,214 s (character LM, CPU). Agreement is not accuracy.",
    ),
]
y = 1.6
for big, c, body in items:
    text(s, X0, y, 4.3, 0.5, big, 21, c, True)
    text(s, 5.2, y + 0.02, 7.48, 1.0, body, 14, INK)
    y += 1.12
    line(s, X0, y - 0.17, X0 + W0, y - 0.17, LINE, 0.75)
text(
    s,
    X0,
    y + 0.02,
    W0,
    0.8,
    [
        "The remaining errors come from the task rather than the method: unseen given names, surnames shared "
        "across cultures, and label errors.",
    ],
    14,
    INK,
    True,
)
text(
    s,
    X0,
    6.7,
    W0,
    0.25,
    "All three models: huggingface.co/yojun313/korean-name-pattern-classification",
    11,
    MUTED,
)

# 23 ─ Closing (same treatment as the cover)
s = new()
s.background.fill.fore_color.rgb = rgb(INK)
rect(s, 10, -1, 5.6, 5.6, "263756", None, oval=True)
rect(s, 11.5, -0.1, 3.3, 3.3, RED, None, oval=True)
rect(s, -1, 6.15, 2.5, 2.5, "263756", None, oval=True)
text(s, 0.8, 2.6, 10, 0.9, "Thank you for listening", 42, WHITE, True)
text(s, 0.83, 3.75, 9.5, 0.5, "We are happy to take questions.", 22, "C2CDE0")
text(
    s,
    0.83,
    4.6,
    10,
    0.6,
    [
        "All three models are in one repository on the Hugging Face Hub (qwen3_lora/, svm/, charlm/):",
        "huggingface.co/yojun313/korean-name-pattern-classification",
    ],
    13,
    "C2CDE0",
    space=3,
)
text(
    s,
    0.83,
    5.65,
    10,
    0.7,
    ["Korean Name-Pattern Classification", "Yojun Moon, Mose Kim, Minsu Kim"],
    15,
    "C2CDE0",
)

OUT.mkdir(parents=True, exist_ok=True)
target = OUT / "CSED490E_NameClassifier_Final.pptx"
prs.save(target)
print(target, len(prs.slides), "slides; notes on", len(NOTES))
