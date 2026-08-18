#!/usr/bin/env python3
"""Generate the Spanish technical guide for the exact MLP-to-KAN project."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from reportlab.graphics.shapes import (
    Circle,
    Drawing,
    Line,
    Polygon,
    PolyLine,
    Rect,
    String,
)
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Flowable,
    Frame,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = (
    PROJECT_ROOT
    / "artifacts/openxai-gaussian-pilot-v0.2.1/report.json"
)
OUTPUT_PATH = (
    PROJECT_ROOT
    / "output/pdf/guia-tecnica-mlp-kan-ig-exactos.pdf"
)

FONT_DIR = Path("/System/Library/Fonts/Supplemental")
FONT_REGULAR = FONT_DIR / "Arial.ttf"
FONT_BOLD = FONT_DIR / "Arial Bold.ttf"
FONT_ITALIC = FONT_DIR / "Arial Italic.ttf"
FONT_BOLD_ITALIC = FONT_DIR / "Arial Bold Italic.ttf"

NAVY = HexColor("#17324D")
BLUE = HexColor("#276FBF")
TEAL = HexColor("#268C82")
ORANGE = HexColor("#E58A35")
RED = HexColor("#B84848")
PURPLE = HexColor("#7257A8")
INK = HexColor("#1E2933")
MUTED = HexColor("#5D6A75")
LINE_COLOR = HexColor("#CED7DF")
LIGHT = HexColor("#F3F6F9")
PALE_BLUE = HexColor("#EAF2FA")
PALE_TEAL = HexColor("#E8F5F2")
PALE_ORANGE = HexColor("#FFF2E3")
PALE_RED = HexColor("#FBECEC")
WHITE = colors.white


def register_fonts() -> None:
    for path in (
        FONT_REGULAR,
        FONT_BOLD,
        FONT_ITALIC,
        FONT_BOLD_ITALIC,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required font not found: {path}")
    pdfmetrics.registerFont(TTFont("GuideSans", str(FONT_REGULAR)))
    pdfmetrics.registerFont(TTFont("GuideSans-Bold", str(FONT_BOLD)))
    pdfmetrics.registerFont(TTFont("GuideSans-Italic", str(FONT_ITALIC)))
    pdfmetrics.registerFont(
        TTFont("GuideSans-BoldItalic", str(FONT_BOLD_ITALIC))
    )
    pdfmetrics.registerFontFamily(
        "GuideSans",
        normal="GuideSans",
        bold="GuideSans-Bold",
        italic="GuideSans-Italic",
        boldItalic="GuideSans-BoldItalic",
    )


def make_styles() -> dict[str, ParagraphStyle]:
    sample = getSampleStyleSheet()
    body = ParagraphStyle(
        "GuideBody",
        parent=sample["BodyText"],
        fontName="GuideSans",
        fontSize=9.35,
        leading=13.25,
        textColor=INK,
        alignment=TA_LEFT,
        spaceAfter=6,
        allowWidows=0,
        allowOrphans=0,
    )
    return {
        "body": body,
        "body_compact": ParagraphStyle(
            "GuideBodyCompact",
            parent=body,
            fontSize=8.65,
            leading=11.7,
            spaceAfter=4,
        ),
        "small": ParagraphStyle(
            "GuideSmall",
            parent=body,
            fontSize=7.7,
            leading=10.2,
            textColor=MUTED,
            spaceAfter=3,
        ),
        "cover_kicker": ParagraphStyle(
            "CoverKicker",
            parent=body,
            fontSize=10,
            leading=13,
            textColor=TEAL,
            alignment=TA_CENTER,
            spaceAfter=7,
        ),
        "cover_title": ParagraphStyle(
            "CoverTitle",
            parent=body,
            fontName="GuideSans-Bold",
            fontSize=27,
            leading=31,
            textColor=NAVY,
            alignment=TA_CENTER,
            spaceAfter=12,
        ),
        "cover_subtitle": ParagraphStyle(
            "CoverSubtitle",
            parent=body,
            fontSize=12,
            leading=17,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=14,
        ),
        "cover_author": ParagraphStyle(
            "CoverAuthor",
            parent=body,
            fontName="GuideSans-Bold",
            fontSize=10.5,
            leading=14,
            textColor=INK,
            alignment=TA_CENTER,
            spaceAfter=3,
        ),
        "cover_meta": ParagraphStyle(
            "CoverMeta",
            parent=body,
            fontSize=8.5,
            leading=12,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=2,
        ),
        "h1": ParagraphStyle(
            "GuideH1",
            parent=sample["Heading1"],
            fontName="GuideSans-Bold",
            fontSize=19,
            leading=23,
            textColor=NAVY,
            spaceBefore=0,
            spaceAfter=10,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "GuideH2",
            parent=sample["Heading2"],
            fontName="GuideSans-Bold",
            fontSize=13,
            leading=16,
            textColor=BLUE,
            spaceBefore=10,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "GuideH3",
            parent=sample["Heading3"],
            fontName="GuideSans-Bold",
            fontSize=10.4,
            leading=13,
            textColor=NAVY,
            spaceBefore=7,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "equation": ParagraphStyle(
            "GuideEquation",
            parent=body,
            fontSize=10.1,
            leading=15.2,
            alignment=TA_CENTER,
            textColor=NAVY,
            spaceAfter=0,
        ),
        "callout": ParagraphStyle(
            "GuideCallout",
            parent=body,
            fontSize=8.8,
            leading=12.2,
            spaceAfter=0,
        ),
        "table_header": ParagraphStyle(
            "GuideTableHeader",
            parent=body,
            fontName="GuideSans-Bold",
            fontSize=8.2,
            leading=10.5,
            textColor=WHITE,
            alignment=TA_LEFT,
            spaceAfter=0,
        ),
        "table_cell": ParagraphStyle(
            "GuideTableCell",
            parent=body,
            fontSize=7.9,
            leading=10.5,
            spaceAfter=0,
        ),
        "table_cell_right": ParagraphStyle(
            "GuideTableCellRight",
            parent=body,
            fontSize=7.9,
            leading=10.5,
            alignment=TA_RIGHT,
            spaceAfter=0,
        ),
        "caption": ParagraphStyle(
            "GuideCaption",
            parent=body,
            fontSize=7.5,
            leading=10,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=7,
        ),
        "code": ParagraphStyle(
            "GuideCode",
            parent=body,
            fontName="Courier",
            fontSize=7.55,
            leading=10.2,
            leftIndent=5,
            rightIndent=5,
            spaceAfter=0,
        ),
        "toc_title": ParagraphStyle(
            "TocTitle",
            parent=body,
            fontName="GuideSans-Bold",
            fontSize=19,
            leading=23,
            textColor=NAVY,
            spaceAfter=12,
        ),
    }


class GuideDocTemplate(BaseDocTemplate):
    """Document template with TOC entries, bookmarks, and polished pages."""

    def __init__(self, filename: str, styles: dict[str, ParagraphStyle]):
        self.guide_styles = styles
        super().__init__(
            filename,
            pagesize=A4,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=17 * mm,
            title=(
                "Guía técnica: equivalencia algebraica de MLP ReLU "
                "compatibles y KAN"
            ),
            author="Rafael Asorey Cacheda",
            subject=(
                "Introducción técnica autocontenida a MLP, KAN, "
                "demostración de equivalencia, explicaciones locales e "
                "Integrated Gradients analíticos"
            ),
        )
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            id="main",
        )
        self.addPageTemplates(
            PageTemplate(id="content", frames=[frame], onPage=self._on_page)
        )

    def beforeDocument(self) -> None:
        self._heading_counter = 0

    def afterFlowable(self, flowable: Flowable) -> None:
        if not isinstance(flowable, Paragraph):
            return
        style_name = flowable.style.name
        if style_name not in {"GuideH1", "GuideH2"}:
            return
        level = 0 if style_name == "GuideH1" else 1
        text = flowable.getPlainText()
        key = f"heading-{self._heading_counter}"
        self._heading_counter += 1
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=False)
        if level == 0:
            self.notify("TOCEntry", (level, text, self.page, key))

    def _on_page(self, canvas, doc) -> None:
        canvas.saveState()
        canvas.setTitle(self.title)
        canvas.setAuthor(self.author)
        if doc.page > 1:
            canvas.setStrokeColor(LINE_COLOR)
            canvas.setLineWidth(0.5)
            canvas.line(
                doc.leftMargin,
                A4[1] - 11.5 * mm,
                A4[0] - doc.rightMargin,
                A4[1] - 11.5 * mm,
            )
            canvas.setFont("GuideSans", 7.3)
            canvas.setFillColor(MUTED)
            canvas.drawString(
                doc.leftMargin,
                A4[1] - 9.2 * mm,
                "Guía técnica MLP - KAN - equivalencia algebraica",
            )
            canvas.line(
                doc.leftMargin,
                11.5 * mm,
                A4[0] - doc.rightMargin,
                11.5 * mm,
            )
            canvas.drawString(
                doc.leftMargin,
                8.3 * mm,
                "Rafael Asorey Cacheda",
            )
            canvas.drawRightString(
                A4[0] - doc.rightMargin,
                8.3 * mm,
                f"Página {doc.page}",
            )
        canvas.restoreState()


def P(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def bullet_list(
    items: Iterable[str],
    styles: dict[str, ParagraphStyle],
    *,
    level: int = 0,
) -> ListFlowable:
    return ListFlowable(
        [
            ListItem(
                P(item, styles["body_compact"]),
                leftIndent=10,
            )
            for item in items
        ],
        bulletType="bullet",
        bulletFontName="GuideSans",
        bulletFontSize=7,
        leftIndent=14 + 8 * level,
        bulletIndent=2 + 8 * level,
        spaceAfter=5,
    )


def equation(
    text: str,
    styles: dict[str, ParagraphStyle],
    *,
    background=PALE_BLUE,
) -> Table:
    table = Table(
        [[P(text, styles["equation"])]],
        colWidths=[166 * mm],
        hAlign="CENTER",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), background),
                ("BOX", (0, 0), (-1, -1), 0.6, LINE_COLOR),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return table


def callout(
    title: str,
    text: str,
    styles: dict[str, ParagraphStyle],
    *,
    kind: str = "idea",
) -> Table:
    palette = {
        "idea": (TEAL, PALE_TEAL),
        "warning": (RED, PALE_RED),
        "detail": (BLUE, PALE_BLUE),
        "example": (ORANGE, PALE_ORANGE),
    }
    accent, background = palette[kind]
    content = P(
        f"<b>{title}</b><br/>{text}",
        styles["callout"],
    )
    table = Table([["", content]], colWidths=[3 * mm, 163 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), background),
                ("BACKGROUND", (0, 0), (0, 0), accent),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE_COLOR),
                ("LEFTPADDING", (0, 0), (0, 0), 0),
                ("RIGHTPADDING", (0, 0), (0, 0), 0),
                ("TOPPADDING", (0, 0), (0, 0), 0),
                ("BOTTOMPADDING", (0, 0), (0, 0), 0),
                ("LEFTPADDING", (1, 0), (1, 0), 8),
                ("RIGHTPADDING", (1, 0), (1, 0), 8),
                ("TOPPADDING", (1, 0), (1, 0), 7),
                ("BOTTOMPADDING", (1, 0), (1, 0), 7),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return table


def data_table(
    rows: Sequence[Sequence[str]],
    widths: Sequence[float],
    styles: dict[str, ParagraphStyle],
    *,
    right_columns: Sequence[int] = (),
) -> Table:
    materialized: list[list[Paragraph]] = []
    for row_index, row in enumerate(rows):
        converted = []
        for column_index, value in enumerate(row):
            if row_index == 0:
                style = styles["table_header"]
            elif column_index in right_columns:
                style = styles["table_cell_right"]
            else:
                style = styles["table_cell"]
            converted.append(P(str(value), style))
        materialized.append(converted)
    table = Table(
        materialized,
        colWidths=list(widths),
        repeatRows=1,
        hAlign="LEFT",
    )
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE_COLOR),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]
    for row_index in range(1, len(rows)):
        if row_index % 2 == 0:
            commands.append(
                ("BACKGROUND", (0, row_index), (-1, row_index), LIGHT)
            )
    table.setStyle(TableStyle(commands))
    return table


def code_box(code: str, styles: dict[str, ParagraphStyle]) -> Table:
    paragraph = P(code.replace("\n", "<br/>"), styles["code"])
    table = Table([[paragraph]], colWidths=[166 * mm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F6F7F8")),
                ("BOX", (0, 0), (-1, -1), 0.6, LINE_COLOR),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return table


def caption(
    text: str, styles: dict[str, ParagraphStyle]
) -> Paragraph:
    return P(text, styles["caption"])


def concept_map_drawing(width: float = 478, height: float = 152) -> Drawing:
    drawing = Drawing(width, height)
    boxes = [
        (8, 92, 93, 38, "Red entrenada", "MLP ReLU"),
        (128, 92, 93, 38, "Compilación", "sin ajuste"),
        (248, 92, 93, 38, "KAN canónica", "misma función"),
        (368, 92, 102, 38, "Explicaciones", "auditables"),
    ]
    for index, (x, y, w, h, top, bottom) in enumerate(boxes):
        fill = [PALE_BLUE, PALE_ORANGE, PALE_TEAL, LIGHT][index]
        stroke = [BLUE, ORANGE, TEAL, NAVY][index]
        drawing.add(Rect(x, y, w, h, 6, 6, fillColor=fill, strokeColor=stroke))
        drawing.add(
            String(
                x + w / 2,
                y + 23,
                top,
                fontName="GuideSans-Bold",
                fontSize=8.6,
                fillColor=INK,
                textAnchor="middle",
            )
        )
        drawing.add(
            String(
                x + w / 2,
                y + 9,
                bottom,
                fontName="GuideSans",
                fontSize=7.3,
                fillColor=MUTED,
                textAnchor="middle",
            )
        )
    for left, right in ((101, 128), (221, 248), (341, 368)):
        drawing.add(Line(left, 111, right - 5, 111, strokeColor=NAVY))
        drawing.add(
            Polygon(
                [right - 5, 111, right - 11, 115, right - 11, 107],
                fillColor=NAVY,
                strokeColor=NAVY,
            )
        )
    lower = [
        (35, 25, "Equivalencia", BLUE),
        (150, 25, "Jacobiano local", TEAL),
        (275, 25, "Región certificada", PURPLE),
        (400, 25, "IG analíticos", ORANGE),
    ]
    for x, y, label, color in lower:
        drawing.add(Circle(x, y + 8, 6, fillColor=color, strokeColor=color))
        drawing.add(
            String(
                x + 11,
                y + 4,
                label,
                fontName="GuideSans",
                fontSize=7.4,
                fillColor=INK,
            )
        )
    drawing.add(
        String(
            width / 2,
            4,
            "La exactitud funcional y la interpretabilidad son preguntas distintas.",
            fontName="GuideSans-Italic",
            fontSize=7.2,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return drawing


def relu_drawing(width: float = 230, height: float = 145) -> Drawing:
    d = Drawing(width, height)
    ox, oy = 50, 48
    d.add(Line(18, oy, width - 14, oy, strokeColor=MUTED))
    d.add(Line(ox, 16, ox, height - 12, strokeColor=MUTED))
    d.add(
        Polygon(
            [width - 14, oy, width - 21, oy + 3, width - 21, oy - 3],
            fillColor=MUTED,
        )
    )
    d.add(
        Polygon(
            [ox, height - 12, ox - 3, height - 19, ox + 3, height - 19],
            fillColor=MUTED,
        )
    )
    d.add(Line(23, oy, ox, oy, strokeColor=BLUE, strokeWidth=2.5))
    d.add(
        Line(
            ox,
            oy,
            width - 27,
            height - 29,
            strokeColor=BLUE,
            strokeWidth=2.5,
        )
    )
    d.add(Circle(ox, oy, 3.2, fillColor=WHITE, strokeColor=RED))
    d.add(
        String(
            width - 13,
            oy - 13,
            "t",
            fontName="GuideSans-Italic",
            fontSize=8,
            fillColor=INK,
        )
    )
    d.add(
        String(
            ox + 7,
            height - 17,
            "ReLU(t)",
            fontName="GuideSans-Italic",
            fontSize=8,
            fillColor=INK,
        )
    )
    d.add(
        String(
            ox - 14,
            oy - 15,
            "0",
            fontName="GuideSans",
            fontSize=7,
            fillColor=MUTED,
        )
    )
    d.add(
        String(
            width / 2,
            3,
            "Pendiente 0 a la izquierda, 1 a la derecha; quiebro en 0.",
            fontName="GuideSans",
            fontSize=6.9,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return d


def relu_absorption_drawing(
    width: float = 478, height: float = 205
) -> Drawing:
    """Show the exact regrouping of a ReLU and its outgoing weight."""

    d = Drawing(width, height)
    left_x, panel_y, panel_w, panel_h = 5, 55, 213, 132
    right_x = 260
    d.add(
        Rect(
            left_x,
            panel_y,
            panel_w,
            panel_h,
            6,
            6,
            fillColor=PALE_BLUE,
            strokeColor=BLUE,
        )
    )
    d.add(
        Rect(
            right_x,
            panel_y,
            panel_w,
            panel_h,
            6,
            6,
            fillColor=PALE_TEAL,
            strokeColor=TEAL,
        )
    )
    d.add(
        String(
            left_x + panel_w / 2,
            170,
            "MLP: activación en el nodo",
            fontName="GuideSans-Bold",
            fontSize=9,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            right_x + panel_w / 2,
            170,
            "KAN: función en la arista",
            fontName="GuideSans-Bold",
            fontSize=9,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )

    # Left panel: t -> ReLU -> multiply by w.
    d.add(Circle(25, 116, 11, fillColor=WHITE, strokeColor=BLUE))
    d.add(
        String(
            25,
            113,
            "t",
            fontName="GuideSans-Italic",
            fontSize=9,
            fillColor=INK,
            textAnchor="middle",
        )
    )
    d.add(Line(36, 116, 62, 116, strokeColor=NAVY, strokeWidth=1.2))
    d.add(
        Polygon(
            [62, 116, 56, 120, 56, 112],
            fillColor=NAVY,
            strokeColor=NAVY,
        )
    )
    d.add(
        Rect(
            62,
            98,
            59,
            36,
            4,
            4,
            fillColor=PALE_ORANGE,
            strokeColor=ORANGE,
        )
    )
    d.add(
        String(
            91.5,
            112,
            "ReLU",
            fontName="GuideSans-Bold",
            fontSize=8.5,
            fillColor=INK,
            textAnchor="middle",
        )
    )
    d.add(Line(121, 116, 144, 116, strokeColor=NAVY, strokeWidth=1.2))
    d.add(
        Polygon(
            [144, 116, 138, 120, 138, 112],
            fillColor=NAVY,
            strokeColor=NAVY,
        )
    )
    d.add(
        Rect(
            144,
            98,
            51,
            36,
            4,
            4,
            fillColor=WHITE,
            strokeColor=BLUE,
        )
    )
    d.add(
        String(
            169.5,
            112,
            "× w_ji",
            fontName="GuideSans-Bold",
            fontSize=8,
            fillColor=INK,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            left_x + panel_w / 2,
            73,
            "contribución = w_ji ReLU(t)",
            fontName="GuideSans",
            fontSize=8.2,
            fillColor=INK,
            textAnchor="middle",
        )
    )

    # Equivalence marker between panels.
    d.add(
        String(
            239,
            112,
            "=",
            fontName="GuideSans-Bold",
            fontSize=18,
            fillColor=ORANGE,
            textAnchor="middle",
        )
    )

    # Right panel: t -> one KAN edge function.
    d.add(Circle(281, 116, 11, fillColor=WHITE, strokeColor=TEAL))
    d.add(
        String(
            281,
            113,
            "t",
            fontName="GuideSans-Italic",
            fontSize=9,
            fillColor=INK,
            textAnchor="middle",
        )
    )
    d.add(Line(292, 116, 317, 116, strokeColor=NAVY, strokeWidth=1.2))
    d.add(
        Polygon(
            [317, 116, 311, 120, 311, 112],
            fillColor=NAVY,
            strokeColor=NAVY,
        )
    )
    d.add(
        Rect(
            317,
            94,
            133,
            44,
            4,
            4,
            fillColor=WHITE,
            strokeColor=TEAL,
        )
    )
    d.add(
        String(
            383.5,
            120,
            "φ_ji(t)",
            fontName="GuideSans-BoldItalic",
            fontSize=8.5,
            fillColor=TEAL,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            383.5,
            104,
            "= w_ji ReLU(t)",
            fontName="GuideSans",
            fontSize=8,
            fillColor=INK,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            right_x + panel_w / 2,
            73,
            "la misma contribución para todo t",
            fontName="GuideSans",
            fontSize=8.2,
            fillColor=INK,
            textAnchor="middle",
        )
    )

    d.add(
        Rect(
            5,
            9,
            468,
            33,
            4,
            4,
            fillColor=LIGHT,
            strokeColor=LINE_COLOR,
        )
    )
    d.add(
        String(
            239,
            28,
            "t < 0: ambas dan 0     |     t = 0: ambas dan 0     |     "
            "t > 0: ambas dan w_ji t",
            fontName="GuideSans-Bold",
            fontSize=7.8,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            239,
            2,
            "La identidad se aplica a cada arista saliente de cada nodo oculto.",
            fontName="GuideSans-Italic",
            fontSize=7.2,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return d


def architecture_drawing(
    width: float = 478, height: float = 205
) -> Drawing:
    d = Drawing(width, height)
    d.add(
        String(
            90,
            187,
            "MLP ReLU",
            fontName="GuideSans-Bold",
            fontSize=11,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            385,
            187,
            "KAN canónica",
            fontName="GuideSans-Bold",
            fontSize=11,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    mlp_xs = [24, 91, 158]
    mlp_counts = [3, 4, 2]
    mlp_nodes: list[list[tuple[float, float]]] = []
    for x, count in zip(mlp_xs, mlp_counts):
        ys = [
            45 + index * (104 / max(1, count - 1))
            for index in range(count)
        ]
        nodes = [(x, y) for y in ys]
        mlp_nodes.append(nodes)
    for left, right in zip(mlp_nodes, mlp_nodes[1:]):
        for x1, y1 in left:
            for x2, y2 in right:
                d.add(
                    Line(
                        x1 + 6,
                        y1,
                        x2 - 6,
                        y2,
                        strokeColor=LINE_COLOR,
                        strokeWidth=0.7,
                    )
                )
    for layer_index, nodes in enumerate(mlp_nodes):
        fill = [PALE_BLUE, PALE_ORANGE, PALE_TEAL][layer_index]
        stroke = [BLUE, ORANGE, TEAL][layer_index]
        for node_index, (x, y) in enumerate(nodes):
            d.add(Circle(x, y, 6, fillColor=fill, strokeColor=stroke))
            label = (
                f"x{node_index + 1}"
                if layer_index == 0
                else f"z{layer_index},{node_index + 1}"
            )
            d.add(
                String(
                    x,
                    y - 2.4,
                    label,
                    fontName="GuideSans",
                    fontSize=5.2,
                    fillColor=INK,
                    textAnchor="middle",
                )
            )
    d.add(
        String(
            91,
            24,
            "W, b en capas; ReLU en nodos ocultos",
            fontName="GuideSans",
            fontSize=6.8,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    d.add(
        Line(190, 103, 273, 103, strokeColor=NAVY, strokeWidth=1.3)
    )
    d.add(
        Polygon(
            [273, 103, 265, 108, 265, 98],
            fillColor=NAVY,
            strokeColor=NAVY,
        )
    )
    d.add(
        Line(273, 91, 190, 91, strokeColor=NAVY, strokeWidth=1.3)
    )
    d.add(
        Polygon(
            [190, 91, 198, 96, 198, 86],
            fillColor=NAVY,
            strokeColor=NAVY,
        )
    )
    d.add(
        String(
            231.5,
            114,
            "compilar",
            fontName="GuideSans-Bold",
            fontSize=7.2,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            231.5,
            73,
            "round-trip",
            fontName="GuideSans-Bold",
            fontSize=7.2,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    kan_left = [(314, 52), (314, 98), (314, 144)]
    kan_right = [(456, 70), (456, 128)]
    for node_index, (x, y) in enumerate(kan_left):
        d.add(Circle(x, y, 7, fillColor=PALE_BLUE, strokeColor=BLUE))
        d.add(
            String(
                x,
                y - 2.4,
                f"u{node_index + 1}",
                fontName="GuideSans",
                fontSize=5.5,
                fillColor=INK,
                textAnchor="middle",
            )
        )
    for node_index, (x, y) in enumerate(kan_right):
        d.add(Circle(x, y, 7, fillColor=PALE_TEAL, strokeColor=TEAL))
        d.add(
            String(
                x,
                y - 2.4,
                f"v{node_index + 1}",
                fontName="GuideSans",
                fontSize=5.5,
                fillColor=INK,
                textAnchor="middle",
            )
        )
    edge_index = 0
    for x1, y1 in kan_left:
        for x2, y2 in kan_right:
            d.add(
                Line(
                    x1 + 7,
                    y1,
                    x2 - 7,
                    y2,
                    strokeColor=[BLUE, TEAL, PURPLE][edge_index % 3],
                    strokeWidth=1.1,
                )
            )
            midpoint_x = (x1 + x2) / 2
            midpoint_y = (y1 + y2) / 2
            d.add(
                String(
                    midpoint_x,
                    midpoint_y + 2,
                    "φji(t)",
                    fontName="GuideSans-Italic",
                    fontSize=5.8,
                    fillColor=INK,
                    textAnchor="middle",
                )
            )
            edge_index += 1
    d.add(
        String(
            385,
            24,
            "Funciones univariantes en aristas; suma en nodos",
            fontName="GuideSans",
            fontSize=6.8,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return d


def region_drawing(width: float = 250, height: float = 180) -> Drawing:
    d = Drawing(width, height)
    polygon = [
        34,
        45,
        75,
        22,
        194,
        33,
        224,
        97,
        180,
        151,
        68,
        148,
        27,
        101,
    ]
    d.add(
        Polygon(
            polygon,
            fillColor=PALE_BLUE,
            strokeColor=BLUE,
            strokeWidth=1.2,
        )
    )
    d.add(
        Circle(
            126,
            88,
            42,
            fillColor=PALE_TEAL,
            strokeColor=TEAL,
            strokeWidth=1.2,
        )
    )
    d.add(Circle(126, 88, 4.5, fillColor=NAVY, strokeColor=NAVY))
    d.add(
        Line(
            126,
            88,
            159,
            62,
            strokeColor=RED,
            strokeWidth=1.5,
        )
    )
    d.add(
        String(
            119,
            95,
            "x",
            fontName="GuideSans-Italic",
            fontSize=8,
            fillColor=INK,
        )
    )
    d.add(
        String(
            146,
            83,
            "ρ",
            fontName="GuideSans-Italic",
            fontSize=8,
            fillColor=RED,
        )
    )
    d.add(
        String(
            125,
            163,
            "Poliedro de patrón ReLU fijo",
            fontName="GuideSans-Bold",
            fontSize=8,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            125,
            4,
            "El balón certificado queda completamente dentro de la región.",
            fontName="GuideSans",
            fontSize=6.8,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return d


def exactline_drawing(width: float = 478, height: float = 220) -> Drawing:
    d = Drawing(width, height)
    left, right = 35, width - 25
    axis_y = 55
    breaks = [0.0, 0.16, 0.34, 0.53, 0.76, 1.0]
    colors_by_interval = [BLUE, TEAL, ORANGE, PURPLE, RED]
    for index, (a, b) in enumerate(zip(breaks, breaks[1:])):
        x1 = left + (right - left) * a
        x2 = left + (right - left) * b
        d.add(
            Rect(
                x1,
                axis_y - 8,
                x2 - x1,
                16,
                fillColor=colors_by_interval[index],
                fillOpacity=0.35,
                strokeColor=WHITE,
            )
        )
        d.add(
            String(
                (x1 + x2) / 2,
                axis_y - 2.5,
                f"I{index + 1}",
                fontName="GuideSans-Bold",
                fontSize=6.4,
                fillColor=INK,
                textAnchor="middle",
            )
        )
    d.add(Line(left, axis_y, right, axis_y, strokeColor=NAVY))
    for index, value in enumerate(breaks):
        x = left + (right - left) * value
        d.add(Line(x, axis_y - 13, x, axis_y + 13, strokeColor=NAVY))
        label = "0" if index == 0 else ("1" if index == len(breaks) - 1 else f"t{index}")
        d.add(
            String(
                x,
                axis_y - 25,
                label,
                fontName="GuideSans",
                fontSize=6.7,
                fillColor=INK,
                textAnchor="middle",
            )
        )
    d.add(
        String(
            left - 18,
            axis_y - 2,
            "t",
            fontName="GuideSans-Italic",
            fontSize=8,
            fillColor=INK,
        )
    )
    top_base = 137
    levels = [0.25, 0.74, 0.44, 0.88, 0.58]
    points: list[float] = []
    for index, (a, b) in enumerate(zip(breaks, breaks[1:])):
        x1 = left + (right - left) * a
        x2 = left + (right - left) * b
        y = top_base + 55 * (levels[index] - 0.5)
        points.extend([x1, y, x2, y])
        if index + 1 < len(levels):
            next_y = top_base + 55 * (levels[index + 1] - 0.5)
            d.add(
                Line(
                    x2,
                    y,
                    x2,
                    next_y,
                    strokeColor=LINE_COLOR,
                    strokeDashArray=[2, 2],
                )
            )
    for index in range(0, len(points), 4):
        d.add(
            Line(
                points[index],
                points[index + 1],
                points[index + 2],
                points[index + 3],
                strokeColor=colors_by_interval[index // 4],
                strokeWidth=2.4,
            )
        )
    d.add(
        String(
            left - 22,
            top_base + 6,
            "J(t)",
            fontName="GuideSans-Italic",
            fontSize=8,
            fillColor=INK,
        )
    )
    d.add(
        String(
            width / 2,
            202,
            "El Jacobiano es constante en cada intervalo afín",
            fontName="GuideSans-Bold",
            fontSize=9,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            width / 2,
            6,
            "J medio = Σs |Is| Js      e      IG_i = (x_i - x0_i) · J medio_i",
            fontName="GuideSans-Bold",
            fontSize=9,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    return d


def deep_crossing_drawing(
    width: float = 478, height: float = 205
) -> Drawing:
    d = Drawing(width, height)
    left, right, bottom, top = 38, width - 22, 38, height - 28
    d.add(Line(left, bottom, right, bottom, strokeColor=MUTED))
    zero_y = (bottom + top) / 2
    d.add(Line(left, zero_y, right, zero_y, strokeColor=LINE_COLOR))
    d.add(Line(left, bottom, left, top, strokeColor=MUTED))
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = left + (right - left) * tick
        d.add(Line(x, bottom - 3, x, bottom + 3, strokeColor=MUTED))
        d.add(
            String(
                x,
                bottom - 15,
                f"{tick:g}",
                fontName="GuideSans",
                fontSize=6.5,
                fillColor=MUTED,
                textAnchor="middle",
            )
        )
    samples = []
    for index in range(201):
        t = index / 200
        value = (
            -0.125
            + t
            - 2 * max(0.0, t - 0.25)
            + 2 * max(0.0, t - 0.5)
            - 2 * max(0.0, t - 0.75)
        )
        x = left + (right - left) * t
        y = zero_y + value * (top - bottom) * 2.1
        samples.extend([x, y])
    d.add(
        PolyLine(
            samples,
            strokeColor=BLUE,
            strokeWidth=2.2,
            fillColor=None,
        )
    )
    for root in (0.125, 0.375, 0.625, 0.875):
        x = left + (right - left) * root
        d.add(Line(x, bottom, x, top, strokeColor=RED, strokeDashArray=[3, 2]))
        d.add(Circle(x, zero_y, 3.3, fillColor=WHITE, strokeColor=RED))
    d.add(
        String(
            width / 2,
            height - 15,
            "Una neurona profunda puede cruzar cuatro veces",
            fontName="GuideSans-Bold",
            fontSize=9,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            width / 2,
            4,
            "g(0) = g(1) = -1/8, pero hay raíces en 1/8, 3/8, 5/8 y 7/8.",
            fontName="GuideSans",
            fontSize=7,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return d


def exactness_chart(
    report: dict[str, Any], width: float = 478, height: float = 215
) -> Drawing:
    d = Drawing(width, height)
    equiv = report["equivalence"]
    path = report["exact_path_integrated_gradients"]
    rows = [
        (
            "Logits MLP-KAN",
            equiv["logits_mlp_vs_kan_float64"]["normalized_inf"] / 1e-10,
            BLUE,
        ),
        (
            "Jacobiano MLP-KAN",
            equiv["jacobian_mlp_vs_kan_local_float64"]["normalized_inf"]
            / 1e-9,
            TEAL,
        ),
        (
            "IG MLP-KAN",
            path["implementation_invariance"][
                "integrated_gradients_mlp_vs_kan"
            ]["normalized_inf"]
            / 1e-9,
            ORANGE,
        ),
        (
            "Completitud MLP",
            path["completeness_against_independent_forward_values"]["mlp"][
                "max_abs"
            ]
            / 1e-10,
            PURPLE,
        ),
        (
            "Completitud KAN",
            path["completeness_against_independent_forward_values"]["kan"][
                "max_abs"
            ]
            / 1e-10,
            RED,
        ),
    ]
    plot_left, plot_right = 173, width - 20
    min_log = -7.0
    for exponent in (-7, -5, -3, 0):
        x = plot_left + (plot_right - plot_left) * (
            (exponent - min_log) / (0 - min_log)
        )
        d.add(Line(x, 28, x, height - 28, strokeColor=LINE_COLOR))
        label = "1" if exponent == 0 else f"10^{exponent}"
        d.add(
            String(
                x,
                14,
                label,
                fontName="GuideSans",
                fontSize=6.5,
                fillColor=MUTED,
                textAnchor="middle",
            )
        )
    d.add(
        Line(
            plot_right,
            28,
            plot_right,
            height - 28,
            strokeColor=RED,
            strokeWidth=1.5,
            strokeDashArray=[4, 3],
        )
    )
    for index, (label, ratio, color) in enumerate(rows):
        y = height - 45 - 31 * index
        d.add(
            String(
                3,
                y - 2,
                label,
                fontName="GuideSans",
                fontSize=7.3,
                fillColor=INK,
            )
        )
        if ratio == 0:
            x = plot_left
            value_label = "0 observado"
            d.add(
                Circle(
                    x,
                    y,
                    4.5,
                    fillColor=WHITE,
                    strokeColor=color,
                    strokeWidth=1.8,
                )
            )
        else:
            exponent = max(min_log, math.log10(ratio))
            x = plot_left + (plot_right - plot_left) * (
                (exponent - min_log) / (0 - min_log)
            )
            value_label = f"{ratio:.2e}"
            d.add(Circle(x, y, 4.5, fillColor=color, strokeColor=color))
        d.add(
            String(
                min(x + 8, plot_right - 39),
                y - 2,
                value_label,
                fontName="GuideSans",
                fontSize=6.5,
                fillColor=INK,
            )
        )
    d.add(
        String(
            width / 2,
            height - 12,
            "Error dividido por su umbral: todo valor debe quedar por debajo de 1",
            fontName="GuideSans-Bold",
            fontSize=8.3,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    return d


def interval_histogram(
    report: dict[str, Any], width: float = 478, height: float = 205
) -> Drawing:
    d = Drawing(width, height)
    frequency = report["exact_path_integrated_gradients"][
        "partition_complexity"
    ]["interval_count_frequency"]
    bins = [
        (18, 27),
        (28, 37),
        (38, 47),
        (48, 57),
        (58, 67),
        (68, 77),
        (78, 87),
        (88, 97),
    ]
    counts = [
        sum(
            item["count"]
            for item in frequency
            if lower <= item["value"] <= upper
        )
        for lower, upper in bins
    ]
    left, right, bottom, top = 35, width - 17, 36, height - 28
    max_count = 400
    d.add(Line(left, bottom, right, bottom, strokeColor=MUTED))
    for level in (0, 200, 400):
        y = bottom + (top - bottom) * level / max_count
        d.add(Line(left, y, right, y, strokeColor=LINE_COLOR))
        d.add(
            String(
                left - 6,
                y - 2,
                str(level),
                fontName="GuideSans",
                fontSize=6.2,
                fillColor=MUTED,
                textAnchor="end",
            )
        )
    span = (right - left) / len(bins)
    for index, ((lower, upper), count) in enumerate(zip(bins, counts)):
        x = left + index * span + 4
        bar_width = span - 8
        bar_height = (top - bottom) * count / max_count
        d.add(
            Rect(
                x,
                bottom,
                bar_width,
                bar_height,
                fillColor=TEAL,
                fillOpacity=0.72,
                strokeColor=TEAL,
            )
        )
        d.add(
            String(
                x + bar_width / 2,
                bottom + bar_height + 6,
                str(count),
                fontName="GuideSans",
                fontSize=6.3,
                fillColor=INK,
                textAnchor="middle",
            )
        )
        d.add(
            String(
                x + bar_width / 2,
                bottom - 13,
                f"{lower}-{upper}",
                fontName="GuideSans",
                fontSize=5.8,
                fillColor=MUTED,
                textAnchor="middle",
            )
        )
    d.add(
        String(
            width / 2,
            height - 12,
            "Intervalos afines integrados por cada entrada",
            fontName="GuideSans-Bold",
            fontSize=8.5,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            width / 2,
            4,
            "Mediana 56; percentil 95 = 71; rango 18-97",
            fontName="GuideSans",
            fontSize=6.8,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return d


def feature_agreement_chart(
    report: dict[str, Any], width: float = 478, height: float = 205
) -> Drawing:
    d = Drawing(width, height)
    recovery = report["feature_recovery"]
    rows = [
        ("Coeficiente local", recovery["local_fa_at_k"], BLUE),
        ("Media de camino IG", recovery["path_average_ig_fa_at_k"], TEAL),
        ("Control aleatorio", recovery["random_control_fa_at_k"], MUTED),
    ]
    left, right = 147, width - 26
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        x = left + (right - left) * tick
        d.add(Line(x, 30, x, height - 35, strokeColor=LINE_COLOR))
        d.add(
            String(
                x,
                17,
                f"{tick:.2f}".replace(".", ","),
                fontName="GuideSans",
                fontSize=6.2,
                fillColor=MUTED,
                textAnchor="middle",
            )
        )
    for index, (label, data, color) in enumerate(rows):
        y = height - 58 - index * 46
        interval = data[
            "hierarchical_cluster_and_row_bootstrap_95_ci_for_macro_mean"
        ]
        estimate = interval["estimate"]
        low, high = interval["lower"], interval["upper"]
        d.add(
            String(
                3,
                y - 2,
                label,
                fontName="GuideSans",
                fontSize=7.2,
                fillColor=INK,
            )
        )
        d.add(
            Rect(
                left,
                y - 6,
                (right - left) * estimate,
                12,
                fillColor=color,
                fillOpacity=0.55,
                strokeColor=None,
            )
        )
        x_low = left + (right - left) * low
        x_high = left + (right - left) * high
        x_estimate = left + (right - left) * estimate
        d.add(Line(x_low, y, x_high, y, strokeColor=color, strokeWidth=2))
        d.add(Line(x_low, y - 5, x_low, y + 5, strokeColor=color))
        d.add(Line(x_high, y - 5, x_high, y + 5, strokeColor=color))
        d.add(Circle(x_estimate, y, 4, fillColor=color, strokeColor=color))
        d.add(
            String(
                min(x_estimate + 7, right - 28),
                y - 2,
                f"{estimate:.3f}".replace(".", ","),
                fontName="GuideSans-Bold",
                fontSize=6.5,
                fillColor=INK,
            )
        )
    d.add(
        String(
            width / 2,
            height - 12,
            "FA@5 macro por clúster con IC bootstrap del 95 %",
            fontName="GuideSans-Bold",
            fontSize=8.5,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    return d


def h3b_chart(
    report: dict[str, Any], width: float = 478, height: float = 150
) -> Drawing:
    d = Drawing(width, height)
    h3b = report["feature_recovery"]["h3b"]
    left, right = 55, width - 35
    minimum, maximum = -0.15, 0.15

    def map_x(value: float) -> float:
        return left + (right - left) * (
            (value - minimum) / (maximum - minimum)
        )

    axis_y = 64
    d.add(Line(left, axis_y, right, axis_y, strokeColor=MUTED))
    for tick in (-0.15, -0.05, 0.0, 0.05, 0.15):
        x = map_x(tick)
        color = RED if tick == -0.05 else LINE_COLOR
        width_value = 1.5 if tick == -0.05 else 0.7
        d.add(
            Line(
                x,
                34,
                x,
                height - 35,
                strokeColor=color,
                strokeWidth=width_value,
                strokeDashArray=[3, 2] if tick == -0.05 else None,
            )
        )
        d.add(
            String(
                x,
                19,
                f"{tick:+.2f}".replace(".", ","),
                fontName="GuideSans",
                fontSize=6.4,
                fillColor=MUTED,
                textAnchor="middle",
            )
        )
    low_x = map_x(h3b["lower"])
    high_x = map_x(h3b["upper"])
    estimate_x = map_x(h3b["estimate"])
    d.add(Line(low_x, axis_y, high_x, axis_y, strokeColor=TEAL, strokeWidth=3))
    d.add(Line(low_x, axis_y - 8, low_x, axis_y + 8, strokeColor=TEAL))
    d.add(Line(high_x, axis_y - 8, high_x, axis_y + 8, strokeColor=TEAL))
    d.add(Circle(estimate_x, axis_y, 6, fillColor=TEAL, strokeColor=TEAL))
    d.add(
        String(
            width / 2,
            height - 17,
            "H3b: FA@5 local - FA@5 de camino",
            fontName="GuideSans-Bold",
            fontSize=8.5,
            fillColor=NAVY,
            textAnchor="middle",
        )
    )
    d.add(
        String(
            width / 2,
            4,
            "Estimación +0,0186; IC [-0,0327; +0,0649]; margen -0,05",
            fontName="GuideSans",
            fontSize=6.8,
            fillColor=MUTED,
            textAnchor="middle",
        )
    )
    return d


def chapter(
    story: list[Flowable],
    title: str,
    styles: dict[str, ParagraphStyle],
) -> None:
    story.append(PageBreak())
    story.append(P(title, styles["h1"]))


def section(
    story: list[Flowable],
    title: str,
    styles: dict[str, ParagraphStyle],
) -> None:
    story.append(CondPageBreak(35 * mm))
    story.append(P(title, styles["h2"]))


def build_story(
    report: dict[str, Any],
    styles: dict[str, ParagraphStyle],
    report_sha256: str,
) -> list[Flowable]:
    story: list[Flowable] = []
    body = styles["body"]

    # Cover
    cover_band = Drawing(478, 40)
    cover_band.add(Rect(0, 0, 478, 40, fillColor=NAVY, strokeColor=NAVY))
    cover_band.add(Rect(0, 0, 118, 6, fillColor=TEAL, strokeColor=TEAL))
    cover_band.add(Rect(118, 0, 118, 6, fillColor=BLUE, strokeColor=BLUE))
    cover_band.add(Rect(236, 0, 118, 6, fillColor=ORANGE, strokeColor=ORANGE))
    cover_band.add(Rect(354, 0, 124, 6, fillColor=PURPLE, strokeColor=PURPLE))
    cover_band.add(
        String(
            239,
            20,
            "EXACTKAN EXPLAINBENCH - DOCUMENTO TÉCNICO",
            fontName="GuideSans-Bold",
            fontSize=9,
            fillColor=WHITE,
            textAnchor="middle",
        )
    )
    story.extend(
        [
            cover_band,
            Spacer(1, 27 * mm),
            P(
                "GUÍA TÉCNICA AUTOCONTENIDA",
                styles["cover_kicker"],
            ),
            P(
                "De una red MLP ReLU entrenada a una KAN equivalente",
                styles["cover_title"],
            ),
            P(
                "Equivalencia algebraica global para redes secuenciales "
                "Linear-ReLU-...-Linear, regiones afines certificadas e "
                "Integrated Gradients sin cuadratura",
                styles["cover_subtitle"],
            ),
            Spacer(1, 5 * mm),
            P("Rafael Asorey Cacheda", styles["cover_author"]),
            P(
                "Universidad Politécnica de Cartagena (UPCT)",
                styles["cover_meta"],
            ),
            P(
                "People Oriented Smart Technologies - "
                "European University of Technology (EUt+)",
                styles["cover_meta"],
            ),
            P(
                "rafael.asorey@upct.es",
                styles["cover_meta"],
            ),
            Spacer(1, 12 * mm),
            callout(
                "Propósito",
                "Explicar desde los fundamentos qué representa cada objeto "
                "matemático y demostrar por construcción que una MLP ReLU "
                "compatible admite una KAN exactamente equivalente en "
                "aritmética real. También se explica cómo obtener una "
                "explicación local o de camino y cómo leer los resultados "
                "experimentales sin confundir teoremas con observaciones.",
                styles,
                kind="detail",
            ),
            Spacer(1, 12 * mm),
            P(
                "Versión de trabajo 0.2.1 - 27 de julio de 2026",
                styles["cover_meta"],
            ),
            P(
                f"Informe experimental asociado: SHA-256 {report_sha256}",
                styles["cover_meta"],
            ),
        ]
    )

    # TOC
    story.append(PageBreak())
    story.append(P("Contenido", styles["toc_title"]))
    story.append(
        P(
            "La guía avanza desde la notación mínima hasta la lectura crítica "
            "del piloto. Los recuadros azules introducen detalles técnicos; "
            "los verdes condensan intuiciones; los naranjas contienen "
            "ejemplos y los rojos señalan límites. Este índice muestra los "
            "capítulos; los marcadores del PDF permiten navegar también por "
            "todas las secciones.",
            body,
        )
    )
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle(
            "TOCLevel1",
            fontName="GuideSans-Bold",
            fontSize=9,
            leading=13,
            textColor=NAVY,
            leftIndent=0,
            firstLineIndent=0,
            spaceBefore=5,
        ),
    ]
    story.append(toc)

    chapter(story, "0. Mapa conceptual y forma de leer la guía", styles)
    story.append(concept_map_drawing())
    story.append(
        caption(
            "Figura 1. Flujo completo: una red ya entrenada se compila, no "
            "se vuelve a entrenar. Después se auditan función y explicaciones.",
            styles,
        )
    )
    story.append(
        P(
            "La pregunta central no es si una KAN puede <i>aproximar</i> a una "
            "red convencional, sino si una clase concreta de redes ReLU puede "
            "reescribirse sin cambiar la función. La respuesta es afirmativa "
            "para la arquitectura soportada. Esta equivalencia permite separar "
            "tres niveles que a menudo se mezclan:",
            body,
        )
    )
    story.append(
        bullet_list(
            [
                "<b>Función:</b> qué salida produce el modelo para cualquier "
                "entrada.",
                "<b>Derivadas y atribuciones:</b> cómo cambia esa salida al "
                "mover las características de entrada.",
                "<b>Representación interna:</b> qué neuronas, aristas o "
                "parámetros se usan para implementar la función.",
            ],
            styles,
        )
    )
    story.append(
        callout(
            "Regla de lectura",
            "La igualdad funcional es la base. Una explicación puede ser "
            "fiel a la función y aun así no ser causal, semántica o única. "
            "Exactitud matemática no significa automáticamente "
            "interpretabilidad humana.",
            styles,
            kind="idea",
        )
    )
    story.append(
        callout(
            "Alcance exacto de esta implementación",
            "La conversión directa demostrada aquí acepta redes densas "
            "secuenciales de la forma Linear-ReLU-...-Linear. No cubre todavía "
            "convoluciones, conexiones residuales, atención, normalización ni "
            "activaciones como GELU o sigmoid. Extender el compilador a esos "
            "bloques requiere demostraciones y pruebas adicionales.",
            styles,
            kind="warning",
        )
    )
    section(story, "Objetivos de aprendizaje", styles)
    story.append(
        bullet_list(
            [
                "Entender pesos, sesgos, ReLU, logits, margen y Jacobiano.",
                "Distinguir una MLP y una KAN, y comprender qué conserva la "
                "conversión.",
                "Seguir la demostración de equivalencia MLP-KAN.",
                "Diferenciar una explicación local de Integrated Gradients.",
                "Entender cómo se enumeran los intervalos afines de una red "
                "profunda para integrar sin cuadratura.",
                "Interpretar FA@5, bootstrap, intervalos de confianza y no "
                "inferioridad.",
                "Leer los resultados del piloto y reconocer sus límites.",
            ],
            styles,
        )
    )

    chapter(story, "1. Lenguaje mínimo: escalares, vectores y funciones", styles)
    story.append(
        P(
            "Una red neuronal es una función parametrizada. Recibe números, "
            "realiza operaciones deterministas y devuelve otros números. "
            "Durante el entrenamiento se ajustan los parámetros; durante este "
            "proyecto la red está <b>congelada</b>: solo se transforma y se "
            "evalúa.",
            body,
        )
    )
    story.append(
        data_table(
            [
                ["Objeto", "Notación", "Interpretación"],
                ["Escalar", "x", "Un único número, por ejemplo una edad."],
                [
                    "Vector",
                    "x en R<super>d</super>",
                    "Una entrada con d características.",
                ],
                [
                    "Matriz",
                    "W en R<super>m×d</super>",
                    "Pesos que combinan d entradas para producir m salidas.",
                ],
                [
                    "Tensor",
                    "X en R<super>n×d</super>",
                    "Lote de n entradas; en PyTorch incluye dtype y dispositivo.",
                ],
                [
                    "Función",
                    "f: R<super>d</super> → R<super>m</super>",
                    "Regla que asigna una salida a cada entrada.",
                ],
            ],
            [31 * mm, 38 * mm, 97 * mm],
            styles,
        )
    )
    section(story, "Coordenadas y preprocesado", styles)
    story.append(
        P(
            "Los valores originales pueden tener escalas muy diferentes. El "
            "piloto usa min-max ajustado únicamente con train:",
            body,
        )
    )
    story.append(
        equation(
            "u<sub>i</sub> = "
            "(x<sub>i</sub> - min<sub>train,i</sub>) / "
            "(max<sub>train,i</sub> - min<sub>train,i</sub>)",
            styles,
        )
    )
    story.append(
        P(
            "Una derivada respecto a u no tiene las mismas unidades que una "
            "derivada respecto a x. Si β<super>(x)</super> es un coeficiente "
            "en coordenadas originales, su transporte al espacio normalizado "
            "es:",
            body,
        )
    )
    story.append(
        equation(
            "β<super>(u)</super><sub>i</sub> = "
            "β<super>(x)</super><sub>i</sub> "
            "(max<sub>train,i</sub> - min<sub>train,i</sub>)",
            styles,
            background=PALE_TEAL,
        )
    )
    story.append(
        callout(
            "Por qué importa",
            "Comparar coeficientes expresados en coordenadas distintas puede "
            "cambiar el ranking de características. Antes de interpretar, "
            "todas las magnitudes deben estar en el mismo sistema.",
            styles,
            kind="warning",
        )
    )

    chapter(story, "2. La red convencional: MLP, ReLU y margen", styles)
    section(story, "Capa lineal, pesos y sesgos", styles)
    story.append(
        P(
            "Una MLP (multilayer perceptron) encadena capas afines y "
            "activaciones. Una capa lineal de PyTorch calcula en realidad una "
            "transformación afín:",
            body,
        )
    )
    story.append(
        equation(
            "z = W x + b,     z<sub>j</sub> = "
            "b<sub>j</sub> + Σ<sub>i</sub> W<sub>ji</sub>x<sub>i</sub>",
            styles,
        )
    )
    story.append(
        P(
            "W<sub>ji</sub> indica cuánto participa la entrada i en la salida "
            "j; b<sub>j</sub> desplaza esa salida. Sin una activación no "
            "lineal, varias capas lineales colapsarían en una sola.",
            body,
        )
    )
    section(story, "ReLU y linealidad a trozos", styles)
    relu_text = [
        [
            relu_drawing(),
            P(
                "<b>Definición</b><br/>ReLU(t) = max(0,t). Su derivada vale "
                "0 cuando t&lt;0 y 1 cuando t&gt;0. En t=0 no existe una "
                "derivada ordinaria única; PyTorch usa el valor 0.<br/><br/>"
                "La función es continua, pero cambia de pendiente en el "
                "quiebro.",
                styles["body_compact"],
            ),
        ]
    ]
    relu_table = Table(relu_text, colWidths=[84 * mm, 82 * mm])
    relu_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(relu_table)
    story.append(
        P(
            "Cuando se fija qué neuronas están activas, cada ReLU se sustituye "
            "por 0 o por la identidad. Por eso una MLP ReLU completa es "
            "<b>afín a trozos</b>: el espacio se divide en regiones y dentro "
            "de cada región la red tiene la forma A x + c.",
            body,
        )
    )
    section(story, "Arquitectura profunda", styles)
    story.append(
        equation(
            "z<super>1</super> = W<super>1</super>x + b<super>1</super><br/>"
            "z<super>ℓ</super> = W<super>ℓ</super>"
            " ReLU(z<super>ℓ-1</super>) + b<super>ℓ</super>,  ℓ ≥ 2",
            styles,
        )
    )
    story.append(
        P(
            "La activación de una capa altera la entrada de la siguiente. "
            "Por ello una preactivación profunda, restringida a una línea, "
            "puede cambiar de pendiente y cruzar cero varias veces.",
            body,
        )
    )
    section(story, "Logits, softmax, clase y margen", styles)
    story.append(
        P(
            "En clasificación binaria la red devuelve dos logits z<sub>0</sub> "
            "y z<sub>1</sub>. Son puntuaciones sin normalizar. Softmax las "
            "convierte en probabilidades, pero la clase se determina con el "
            "mayor logit. El escalar explicado en el piloto es el margen:",
            body,
        )
    )
    story.append(
        equation(
            "g(x) = z<sub>1</sub>(x) - z<sub>0</sub>(x);     "
            "la clase es 1 si y solo si g(x)&gt;0",
            styles,
            background=PALE_TEAL,
        )
    )
    story.append(
        callout(
            "Por qué no se explica softmax",
            "El margen conserva exactamente la decisión binaria y sigue "
            "siendo lineal a trozos. Softmax introduciría exponenciales y "
            "rompería la estructura afín usada por los certificados y por "
            "la integración exacta.",
            styles,
            kind="idea",
        )
    )

    chapter(story, "3. Qué es una KAN y cómo se obtiene la equivalencia", styles)
    story.append(
        callout(
            "Resultado principal",
            "Sí es posible construir una equivalencia exacta. Toda MLP "
            "secuencial de la forma Linear-ReLU-...-Linear admite una KAN de "
            "aristas con las mismas anchuras y la misma función para toda "
            "entrada. La construcción es algebraica: no usa datos, ajuste ni "
            "reentrenamiento.",
            styles,
            kind="idea",
        )
    )
    section(story, "Capa KAN lineal a trozos", styles)
    story.append(
        P(
            "KAN significa Kolmogorov-Arnold Network. En una capa KAN, cada "
            "arista aplica su propia función escalar "
            "φ<sub>ji</sub> a la entrada i. El nodo destino suma esas "
            "funciones y añade un sesgo:",
            body,
        )
    )
    story.append(
        equation(
            "y<sub>j</sub> = b<sub>j</sub> + "
            "Σ<sub>i</sub> φ<sub>ji</sub>(x<sub>i</sub>)",
            styles,
        )
    )
    story.append(
        P(
            "El prototipo usa funciones de arista en forma de bisagras "
            "(hinges). Salvo la constante almacenada en el sesgo, esta forma "
            "representa cualquier función unidimensional continua, lineal a "
            "trozos y con un número finito de quiebros:",
            body,
        )
    )
    story.append(
        equation(
            "φ(t) = s t + Σ<sub>r</sub> "
            "c<sub>r</sub> ReLU(t - τ<sub>r</sub>)",
            styles,
            background=PALE_ORANGE,
        )
    )
    story.append(
        P(
            "s es la pendiente base, τ<sub>r</sub> son quiebros y "
            "c<sub>r</sub> son cambios de pendiente. Las constantes se "
            "guardan como sesgos de nodo porque repartirlas entre aristas no "
            "es identificable: solo importa su suma.",
            body,
        )
    )
    story.append(
        callout(
            "La arista necesaria ya pertenece a esta familia",
            "Tomando s=0, un único quiebro τ=0 y c=w se obtiene "
            "φ(t)=w ReLU(t). El peso w puede ser positivo, negativo o cero. "
            "Por tanto, la función requerida por la conversión es una arista "
            "KAN válida de la clase implementada.",
            styles,
            kind="detail",
        )
    )
    section(story, "La identidad local que absorbe la ReLU", styles)
    story.append(
        P(
            "Considérese una preactivación oculta t y una arista saliente de "
            "peso w<sub>ji</sub>. En la MLP, el nodo calcula ReLU(t) y la "
            "arista multiplica después por w<sub>ji</sub>. La contribución que "
            "llega al siguiente nodo es:",
            body,
        )
    )
    story.append(
        equation(
            "w<sub>ji</sub> ReLU(t) = "
            "φ<sub>ji</sub>(t),     "
            "donde φ<sub>ji</sub>(t)=w<sub>ji</sub> ReLU(t)",
            styles,
            background=PALE_TEAL,
        )
    )
    story.append(relu_absorption_drawing())
    story.append(
        caption(
            "Figura 2. La operación nodal ReLU seguida de una multiplicación "
            "se reagrupa en una única función de arista. La igualdad vale "
            "para todo valor real de t.",
            styles,
        )
    )
    story.append(
        P(
            "La ReLU no desaparece y tampoco se aplica antes de calcular la "
            "preactivación. El nodo KAN entrega t sin activar y la misma ReLU "
            "se incorpora a cada arista saliente. Si hay varios destinos, se "
            "define una función "
            "φ<sub>ji</sub>(t)=w<sub>ji</sub>ReLU(t) para cada uno.",
            body,
        )
    )
    story.append(
        callout(
            "Error que debe evitarse",
            "La función correcta es w ReLU(t), no ReLU(wt). No coinciden en "
            "general: si w=-2 y t=1, la primera vale -2 y la segunda vale 0. "
            "Una arista KAN puede producir valores negativos.",
            styles,
            kind="warning",
        )
    )

    section(story, "Construcción general capa a capa", styles)
    story.append(
        P(
            "Sean n<sub>0</sub>,...,n<sub>L</sub> las anchuras y L el número "
            "de capas afines. Para cada capa ℓ, "
            "W<super>ℓ</super> tiene forma "
            "n<sub>ℓ</sub>×n<sub>ℓ-1</sub> y "
            "b<super>ℓ</super> tiene n<sub>ℓ</sub> componentes. El primer "
            "índice W<super>ℓ</super><sub>ji</sub> es el destino j y el "
            "segundo es la fuente i. La MLP se escribe usando sus "
            "preactivaciones:",
            body,
        )
    )
    story.append(
        equation(
            "z<super>1</super>(x)=W<super>1</super>x+b<super>1</super><br/>"
            "z<super>ℓ</super>(x)=W<super>ℓ</super>"
            "ReLU(z<super>ℓ-1</super>(x))+b<super>ℓ</super>, "
            "2 ≤ ℓ ≤ L<br/>"
            "f(x)=z<super>L</super>(x)",
            styles,
        )
    )
    story.append(
        P(
            "La KAN conserva esos estados intermedios, pero cada capa solo "
            "suma funciones de arista. Se define "
            "k<super>0</super>=x y:",
            body,
        )
    )
    story.append(
        equation(
            "k<super>ℓ</super><sub>j</sub> = "
            "b<super>ℓ</super><sub>j</sub> + "
            "Σ<sub>i=1</sub><super>n(ℓ-1)</super> "
            "φ<super>ℓ</super><sub>ji</sub>"
            "(k<super>ℓ-1</super><sub>i</sub>)",
            styles,
            background=PALE_TEAL,
        )
    )
    story.append(
        P(
            "Para la primera capa las aristas son lineales. A partir de la "
            "segunda, cada arista absorbe la ReLU que precedía a su peso:",
            body,
        )
    )
    story.append(
        equation(
            "φ<super>1</super><sub>ji</sub>(t) = "
            "W<super>1</super><sub>ji</sub> t<br/>"
            "φ<super>ℓ</super><sub>ji</sub>(t) = "
            "W<super>ℓ</super><sub>ji</sub> ReLU(t),  ℓ ≥ 2",
            styles,
            background=PALE_TEAL,
        )
    )
    story.append(
        data_table(
            [
                ["Elemento de la MLP", "Representación en la KAN"],
                [
                    "Peso W<super>1</super><sub>ji</sub>",
                    "Pendiente de la arista lineal de la primera capa.",
                ],
                [
                    "ReLU oculta seguida de "
                    "W<super>ℓ</super><sub>ji</sub>",
                    "Bisagra en t=0 con coeficiente "
                    "W<super>ℓ</super><sub>ji</sub>, para ℓ≥2.",
                ],
                [
                    "Sesgo b<super>ℓ</super><sub>j</sub>",
                    "El mismo sesgo en el nodo destino.",
                ],
                [
                    "Estado intermedio",
                    "k<super>ℓ</super> conserva la preactivación "
                    "z<super>ℓ</super>.",
                ],
            ],
            [70 * mm, 96 * mm],
            styles,
        )
    )
    story.append(
        callout(
            "Punto decisivo",
            "La salida k<super>ℓ</super> de la capa KAN es la preactivación "
            "z<super>ℓ</super> de la MLP, no el vector ya activado "
            "ReLU(z<super>ℓ</super>). La capa KAN siguiente aplica esa ReLU "
            "dentro de sus aristas. La capa final absorbe la última ReLU "
            "oculta; no se añade una activación después de la salida.",
            styles,
            kind="warning",
        )
    )

    section(story, "Teorema de equivalencia exacta", styles)
    story.append(
        callout(
            "Teorema",
            "Para toda MLP definida por las ecuaciones anteriores, la KAN "
            "construida satisface "
            "k<super>ℓ</super>(x)=z<super>ℓ</super>(x) en cada capa y, por "
            "tanto, k<super>L</super>(x)=f(x) para todo "
            "x en R<super>n0</super>.",
            styles,
            kind="idea",
        )
    )
    story.append(
        P(
            "<b>Demostración por inducción.</b> En la primera capa, para cada "
            "unidad destino j:",
            body,
        )
    )
    story.append(
        equation(
            "k<super>1</super><sub>j</sub>(x) = "
            "b<super>1</super><sub>j</sub> + "
            "Σ<sub>i</sub>W<super>1</super><sub>ji</sub>x<sub>i</sub> "
            "= z<super>1</super><sub>j</sub>(x)",
            styles,
        )
    )
    story.append(
        P(
            "Supóngase ahora que "
            "k<super>ℓ-1</super>(x)=z<super>ℓ-1</super>(x). Para cada "
            "unidad j de la capa siguiente:",
            body,
        )
    )
    story.append(
        equation(
            "k<super>ℓ</super><sub>j</sub>(x) = "
            "b<super>ℓ</super><sub>j</sub> + "
            "Σ<sub>i</sub>W<super>ℓ</super><sub>ji</sub>"
            "ReLU(k<super>ℓ-1</super><sub>i</sub>(x))<br/>"
            "= b<super>ℓ</super><sub>j</sub> + "
            "Σ<sub>i</sub>W<super>ℓ</super><sub>ji</sub>"
            "ReLU(z<super>ℓ-1</super><sub>i</sub>(x)) "
            "= z<super>ℓ</super><sub>j</sub>(x)",
            styles,
            background=PALE_TEAL,
        )
    )
    story.append(
        KeepTogether(
            [
                P(
                    "El caso base y el paso inductivo prueban la igualdad en "
                    "todas las capas. Tomando ℓ=L se obtiene:",
                    body,
                ),
                equation(
                    "K(x) = k<super>L</super>(x) = "
                    "z<super>L</super>(x) = f(x)     para todo x",
                    styles,
                    background=PALE_ORANGE,
                ),
                callout(
                    "Qué demuestra y qué auditan los experimentos",
                    "La igualdad global se demuestra para todas las entradas "
                    "en aritmética real; no se deduce de un conjunto finito "
                    "de pruebas. Los experimentos auditan que el software "
                    "implementa la construcción y miden la discrepancia "
                    "causada por el dtype y el orden de las operaciones.",
                    styles,
                    kind="detail",
                ),
            ]
        )
    )

    section(story, "Ejemplo numérico completo: 2 entradas, 2 nodos y 2 salidas", styles)
    story.append(
        equation(
            "W<super>1</super>=[[1, 2], [-1, 1]],     "
            "b<super>1</super>=(-1, 1)<br/>"
            "W<super>2</super>=[[3, -2], [-1, 4]],     "
            "b<super>2</super>=(0,5; -1)",
            styles,
            background=PALE_ORANGE,
        )
    )
    story.append(
        P(
            "La primera capa produce "
            "z<sub>1</sub>=x<sub>1</sub>+2x<sub>2</sub>-1 y "
            "z<sub>2</sub>=-x<sub>1</sub>+x<sub>2</sub>+1. "
            "Para x=(2; 0,5), se obtiene z=(2; -0,5), por lo que "
            "ReLU(z)=(2; 0). Las cuatro aristas de salida KAN son:",
            body,
        )
    )
    story.append(
        data_table(
            [
                ["Arista", "Función KAN", "Entrada", "Valor transmitido"],
                [
                    "z<sub>1</sub> a y<sub>1</sub>",
                    "3 ReLU(t)",
                    "2",
                    "6",
                ],
                [
                    "z<sub>2</sub> a y<sub>1</sub>",
                    "-2 ReLU(t)",
                    "-0,5",
                    "0",
                ],
                [
                    "z<sub>1</sub> a y<sub>2</sub>",
                    "-ReLU(t)",
                    "2",
                    "-2",
                ],
                [
                    "z<sub>2</sub> a y<sub>2</sub>",
                    "4 ReLU(t)",
                    "-0,5",
                    "0",
                ],
            ],
            [43 * mm, 49 * mm, 31 * mm, 43 * mm],
            styles,
            right_columns=(2, 3),
        )
    )
    story.append(
        equation(
            "MLP: y=(6+0+0,5; -2+0-1)=(6,5; -3)<br/>"
            "KAN: k<super>2</super>=(6+0+0,5; -2+0-1)=(6,5; -3)",
            styles,
            background=PALE_TEAL,
        )
    )
    story.append(
        P(
            "La tabla comprueba una entrada concreta; el teorema anterior "
            "prueba la igualdad para todas las entradas posibles y para "
            "cualquier número de capas.",
            body,
        )
    )

    section(story, "Codificación canónica y round-trip", styles)
    story.append(
        P(
            "En la forma de bisagras, la primera capa guarda "
            "s<super>1</super><sub>ji</sub>=W<super>1</super><sub>ji</sub> "
            "sin quiebros. Para ℓ≥2 guarda pendiente base s=0, una bisagra "
            "τ=0 y coeficiente "
            "c<super>ℓ</super><sub>ji</sub>=W<super>ℓ</super><sub>ji</sub>. "
            "Los sesgos se copian sin cambio. El compilador inverso recupera "
            "entonces pesos y sesgos tensor a tensor.",
            body,
        )
    )
    story.append(
        callout(
            "Qué significa canónica",
            "La representación está determinada respecto a la MLP fuente y a "
            "estas reglas de codificación. No es una forma normal única ni "
            "mínima de la función. Para recuperar también si una capa fue "
            "creada con bias=False se conserva un indicador estructural, pues "
            "un sesgo ausente y un sesgo presente igual a cero calculan lo "
            "mismo.",
            styles,
            kind="warning",
        )
    )
    story.append(
        callout(
            "Alcance de la palabra exacta",
            "El teorema cubre cadenas secuenciales Linear-ReLU-...-Linear, "
            "incluido el caso de una sola capa lineal. La igualdad puede "
            "perderse si después se entrenan libremente los quiebros o las "
            "pendientes de la KAN. En coma flotante pueden aparecer pequeñas "
            "diferencias de redondeo aunque la identidad algebraica sea exacta.",
            styles,
            kind="detail",
        )
    )
    section(story, "Qué gana y qué no gana la interpretación", styles)
    story.append(
        bullet_list(
            [
                "Se pueden inspeccionar valores y pendientes de cada arista.",
                "La forma canónica conserva un linaje determinista hasta la "
                "MLP de origen.",
                "La equivalencia funcional sí queda demostrada; la utilidad "
                "interpretativa debe evaluarse por separado.",
                "No se obtiene automáticamente una red pequeña ni una "
                "explicación causal.",
                "Permutar, reescalar, duplicar o cancelar caminos puede "
                "cambiar descripciones internas sin cambiar la función.",
            ],
            styles,
        )
    )

    chapter(story, "4. Explicación local, Jacobiano y región certificada", styles)
    section(story, "Derivada parcial y Jacobiano", styles)
    story.append(
        P(
            "Para un escalar g(x), el Jacobiano seleccionado es el vector de "
            "derivadas parciales. Cada componente responde a una pregunta "
            "local: cuánto cambia g si se mueve ligeramente una característica "
            "y se mantienen las demás fijas.",
            body,
        )
    )
    story.append(
        equation(
            "J(x) = ∂g/∂x = "
            "[∂g/∂x<sub>1</sub>, ..., ∂g/∂x<sub>d</sub>]",
            styles,
        )
    )
    story.append(
        P(
            "En el interior de una región ReLU, g(x)=A x+c y J(x)=A. "
            "En aritmética real, la KAN equivalente propaga las mismas "
            "pendientes mediante la regla de la cadena. En un quiebro, la "
            "derivada ordinaria puede no ser única.",
            body,
        )
    )
    section(story, "Coeficiente, contribución centrada y residual", styles)
    story.append(
        P(
            "Dado un baseline x<sub>0</sub>, la explicación local usa el "
            "coeficiente J<sub>i</sub>(x) y forma la contribución centrada "
            "J<sub>i</sub>(x)(x<sub>i</sub>-x<sub>0,i</sub>). El residual se "
            "define para reconstruir la salida por identidad:",
            body,
        )
    )
    story.append(
        equation(
            "g(x) = r<sub>x</sub> + Σ<sub>i</sub> "
            "J<sub>i</sub>(x)(x<sub>i</sub>-x<sub>0,i</sub>)",
            styles,
            background=PALE_TEAL,
        )
    )
    story.append(
        callout(
            "No confundir",
            "El residual local r<sub>x</sub> no tiene por qué ser "
            "g(x<sub>0</sub>). "
            "Si el camino cruza quiebros, prolongar el mapa afín activo en x "
            "hasta el baseline no reproduce la red fuera de su región. En el "
            "ejemplo escalar, f(1)=4,5 y J(1)=6: la contribución local es 6, "
            "el residual es -1,5 e IG vale 4. El residual reconstruye el valor, "
            "pero no convierte la explicación local en una explicación del "
            "camino completo.",
            styles,
            kind="warning",
        )
    )
    section(story, "Patrón de activación y poliedro", styles)
    region_text = Table(
        [
            [
                region_drawing(),
                P(
                    "Un patrón fija para cada ReLU si su preactivación es "
                    "positiva o negativa. Dentro de ese patrón, todas las "
                    "preactivaciones profundas son afines en x. Sus signos "
                    "se expresan como desigualdades lineales; la intersección "
                    "es un poliedro.<br/><br/>El radio certificado ρ es el "
                    "mayor balón, para una norma elegida, garantizado dentro "
                    "de ese poliedro.",
                    styles["body_compact"],
                ),
            ]
        ],
        colWidths=[87 * mm, 79 * mm],
    )
    region_text.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(region_text)
    story.append(
        P(
            "Si una restricción tiene margen m<sub>k</sub>&gt;0 y normal "
            "n<sub>k</sub>, la distancia bajo norma p usa la norma dual q:",
            body,
        )
    )
    story.append(
        equation(
            "ρ<sub>p</sub> = min<sub>k</sub> "
            "m<sub>k</sub> / ||n<sub>k</sub>||<sub>q</sub>,     "
            "1/p + 1/q = 1",
            styles,
        )
    )
    story.append(
        data_table(
            [
                ["Norma de perturbación", "Norma dual", "Lectura"],
                ["L<sub>1</sub>", "L<sub>∞</sub>", "Presupuesto total de cambio absoluto."],
                ["L<sub>2</sub>", "L<sub>2</sub>", "Distancia euclídea."],
                ["L<sub>∞</sub>", "L<sub>1</sub>", "Máximo cambio por característica."],
            ],
            [48 * mm, 35 * mm, 83 * mm],
            styles,
        )
    )
    story.append(
        P(
            "<b>Qué certifica.</b> Dentro del radio ρ, la misma matriz A "
            "reconstruye la red. Esto no demuestra causalidad, robustez global "
            "de clase ni cambio en toda dirección al alcanzar ρ.",
            styles["body_compact"],
        )
    )

    chapter(story, "5. Explicaciones de camino e Integrated Gradients", styles)
    section(story, "Baseline y camino recto", styles)
    story.append(
        P(
            "Integrated Gradients (IG) compara la entrada x con una referencia "
            "x<sub>0</sub>. El baseline no es un detalle decorativo: responde "
            "a la pregunta «¿respecto a qué estado atribuimos el cambio?». "
            "El camino estándar es:",
            body,
        )
    )
    story.append(
        equation(
            "γ(t) = x<sub>0</sub> + t(x-x<sub>0</sub>),     0 ≤ t ≤ 1",
            styles,
        )
    )
    story.append(
        P(
            "En el piloto, x<sub>0</sub> es la media de las filas de "
            "calibración después del escalado ajustado con train. No se usa "
            "test para elegirla.",
            body,
        )
    )
    section(story, "Definición de IG y coeficiente medio de camino", styles)
    story.append(
        equation(
            "IG<sub>i</sub>(x;x<sub>0</sub>) = "
            "(x<sub>i</sub>-x<sub>0,i</sub>) "
            "∫<super>1</super><sub>0</sub> "
            "∂g(γ(t))/∂x<sub>i</sub> dt",
            styles,
            background=PALE_TEAL,
        )
    )
    story.append(
        P(
            "Conviene separar dos objetos:",
            body,
        )
    )
    story.append(
        bullet_list(
            [
                "<b>Coeficiente medio de camino</b> "
                "J̄<sub>i</sub>=∫J<sub>i</sub>(γ(t))dt. Tiene las mismas "
                "unidades que un coeficiente local.",
                "<b>Atribución IG</b> "
                "IG<sub>i</sub>=(x<sub>i</sub>-x<sub>0,i</sub>)J̄<sub>i</sub>. "
                "Mide la parte del cambio total asignada a la característica.",
            ],
            styles,
        )
    )
    section(story, "Completitud", styles)
    story.append(
        P(
            "Aplicando la regla de la cadena a g(γ(t)), la suma de IG se "
            "telescopa:",
            body,
        )
    )
    story.append(
        equation(
            "Σ<sub>i</sub> IG<sub>i</sub> = "
            "∫<super>1</super><sub>0</sub> "
            "d g(γ(t))/dt dt = g(x)-g(x<sub>0</sub>)",
            styles,
        )
    )
    story.append(
        callout(
            "Completitud no es corrección posterior",
            "La implementación calcula IG y después compara su suma con dos "
            "evaluaciones forward independientes. No redistribuye el error "
            "para forzar la igualdad.",
            styles,
            kind="detail",
        )
    )
    section(story, "Ejemplo escalar completo", styles)
    story.append(
        P(
            "Retomemos f(x)=2ReLU(3x-1)+0,5, con x<sub>0</sub>=0 y x=1. "
            "El quiebro se alcanza en t=1/3. El gradiente vale 0 durante el "
            "primer tercio y 6 durante los dos tercios restantes:",
            body,
        )
    )
    story.append(
        equation(
            "J̄ = (1/3)·0 + (2/3)·6 = 4<br/>"
            "IG = (1-0)·4 = 4 = f(1)-f(0) = 4,5-0,5",
            styles,
            background=PALE_ORANGE,
        )
    )
    story.append(
        P(
            "En x=1 el coeficiente local es 6, no 4. El local describe la "
            "pendiente en el punto final; IG promedia todas las regiones "
            "atravesadas. Ninguno es «el correcto» en abstracto: responden a "
            "preguntas diferentes.",
            body,
        )
    )
    section(story, "Invariancia de implementación", styles)
    story.append(
        P(
            "Si dos redes representan exactamente la misma función y se usa "
            "el mismo escalar, baseline y camino, IG debe coincidir donde el "
            "gradiente ordinario está bien definido casi en todas partes. "
            "Esta propiedad permite comparar la MLP y la KAN.",
            body,
        )
    )
    story.append(
        callout(
            "Excepción importante",
            "Si el camino permanece sobre una frontera ReLU durante un "
            "intervalo de longitud positiva, el gradiente ambiental no es "
            "único. Dos implementaciones equivalentes pueden elegir "
            "subgradientes distintos. La completitud por sí sola no resuelve "
            "esa ambigüedad. Por ejemplo, para "
            "g(x<sub>1</sub>,x<sub>2</sub>)=ReLU(x<sub>1</sub>-x<sub>2</sub>) "
            "el camino (0,0) a (1,1) permanece en la frontera: atribuciones "
            "(s,-s) suman cero para cualquier subgradiente admisible s. Todas "
            "son completas, pero no son una explicación única.",
            styles,
            kind="warning",
        )
    )

    chapter(story, "6. IG analíticos en una red ReLU profunda", styles)
    section(story, "Por qué una cuadratura fija es solo aproximada", styles)
    story.append(
        P(
            "Una aproximación habitual evalúa el gradiente en N puntos y hace "
            "una suma. Puede ser precisa, pero desconoce la posición exacta de "
            "los saltos del Jacobiano. Aumentar N puede reducir el error, pero "
            "no convierte la suma en una integración por tramos demostrada.",
            body,
        )
    )
    story.append(
        P(
            "El método implementado sigue el precedente ExactLine: primero "
            "enumera los quiebros de la partición representable calculada en "
            "el dtype de trabajo para la red restringida a γ(t); después "
            "integra analíticamente cada tramo.",
            body,
        )
    )
    section(story, "Estado afín que se propaga", styles)
    story.append(
        P(
            "En cada intervalo se conserva la activación como función afín del "
            "parámetro t y su Jacobiano respecto a la entrada original:",
            body,
        )
    )
    story.append(
        equation(
            "h(γ(t)) = p t + q,     G = ∂h/∂x<br/>"
            "inicio: p=x-x<sub>0</sub>, q=x<sub>0</sub>, G=I",
            styles,
        )
    )
    story.append(
        P(
            "Una capa z=Wh+b se propaga mediante la identidad algebraica "
            "siguiente; la implementación sigue sujeta al redondeo del dtype:",
            body,
        )
    )
    story.append(
        equation(
            "p<sub>z</sub>=Wp,     q<sub>z</sub>=Wq+b,     "
            "G<sub>z</sub>=WG",
            styles,
            background=PALE_TEAL,
        )
    )
    section(story, "Encontrar raíces y dividir intervalos", styles)
    story.append(
        P(
            "Para cada neurona j, la preactivación restringida es "
            "p<sub>z,j</sub>t+q<sub>z,j</sub>. Si "
            "p<sub>z,j</sub>≠0, su raíz candidata es "
            "r=-q<sub>z,j</sub>/p<sub>z,j</sub>. Solo una raíz estrictamente "
            "interior divide el intervalo. Las raíces coincidentes se agrupan "
            "cuando tienen la misma representación en el dtype; las raíces "
            "cercanas pero distintas se conservan.",
            body,
        )
    )
    story.append(
        P(
            "En cada nuevo subintervalo se evalúa un punto interior y se fija "
            "una máscara diagonal D de neuronas activas. La ReLU actualiza:",
            body,
        )
    )
    story.append(
        equation(
            "p' = Dp<sub>z</sub>,     q' = Dq<sub>z</sub>,     "
            "G' = DG<sub>z</sub>",
            styles,
        )
    )
    story.append(exactline_drawing())
    story.append(
        caption(
            "Figura 3. ExactLine convierte la integral en una suma finita de "
            "Jacobianos constantes ponderados por longitudes.",
            styles,
        )
    )
    section(story, "Demostración de completitud por intervalos", styles)
    story.append(
        P(
            "Se mantiene el invariante p=G(x-x<sub>0</sub>). En cada intervalo "
            "I<sub>s</sub>=[t<sub>s-1</sub>,t<sub>s</sub>], "
            "J<sub>s</sub>(x-x<sub>0</sub>) es la pendiente de g respecto a t:",
            body,
        )
    )
    story.append(
        equation(
            "Σ<sub>i</sub>IG<sub>i</sub> = "
            "Σ<sub>s</sub>|I<sub>s</sub>|J<sub>s</sub>"
            "(x-x<sub>0</sub>)<br/>"
            "= Σ<sub>s</sub>[g(γ(t<sub>s</sub>)) - "
            "g(γ(t<sub>s-1</sub>))] = g(x)-g(x<sub>0</sub>)",
            styles,
            background=PALE_TEAL,
        )
    )
    section(story, "Por qué los signos de los extremos no bastan", styles)
    story.append(deep_crossing_drawing())
    story.append(
        caption(
            "Figura 4. Ejemplo de prueba: una neurona profunda empieza y "
            "termina negativa, pero cruza cero cuatro veces.",
            styles,
        )
    )
    story.append(
        equation(
            "g(t) = -1/8 + t - 2R(t-1/4) + 2R(t-1/2) - 2R(t-3/4)",
            styles,
            background=PALE_ORANGE,
        )
    )
    story.append(
        P(
            "Este caso invalida cualquier algoritmo que solo compare la "
            "activación en x<sub>0</sub> y x. La partición debe propagarse "
            "capa a capa.",
            body,
        )
    )
    section(story, "Casos frontera y política explícita", styles)
    story.append(
        data_table(
            [
                ["Caso", "Tratamiento"],
                [
                    "Cruce aislado o en un extremo",
                    "Tiene medida cero; no cambia la integral.",
                ],
                [
                    "Cruces coincidentes",
                    "Un único corte, con multiplicidad diagnóstica.",
                ],
                [
                    "Raíces próximas pero distintas",
                    "Se conservan; no se fusionan con tolerancia arbitraria.",
                ],
                [
                    "x=x<sub>0</sub>",
                    "IG exactamente cero; se informa si el punto es un quiebro.",
                ],
                [
                    "Preaktivación cero en un intervalo",
                    "Modo raise: abortar. Modo zero: convención ReLU'(0)=0 y diagnóstico.",
                ],
                [
                    "Explosión de intervalos",
                    "max_intervals detiene la ejecución; no se sustituye por cuadratura.",
                ],
            ],
            [62 * mm, 104 * mm],
            styles,
        )
    )
    section(story, "Qué significa exacto en coma flotante", styles)
    story.append(
        callout(
            "Alcance de la palabra exacto",
            "Se integra analíticamente la partición calculada en float64. No "
            "hay error de cuadratura, pero sí redondeo al propagar coeficientes "
            "y clasificar raíces. No es aritmética simbólica sobre los números "
            "reales. Por eso se reportan errores de completitud del orden de "
            "10^-14.",
            styles,
            kind="detail",
        )
    )
    story.append(
        P(
            "Si S<sub>ℓ</sub> es el número de intervalos tras una capa oculta "
            "de anchura n<sub>ℓ</sub>, el peor caso cumple "
            "S<sub>ℓ</sub>≤S<sub>ℓ-1</sub>(n<sub>ℓ</sub>+1). El crecimiento "
            "puede ser multiplicativo; por eso se procesa cada camino con una "
            "partición irregular y se impone un límite explícito.",
            body,
        )
    )

    chapter(story, "7. Métricas explicativas y estadística", styles)
    section(story, "FA@k: acuerdo de características", styles)
    story.append(
        P(
            "Feature Agreement at k compara los índices de las k magnitudes "
            "absolutas mayores de dos vectores. Si T<sub>k</sub>(a) es el "
            "top-k estable de a:",
            body,
        )
    )
    story.append(
        equation(
            "FA@k(a,b) = |T<sub>k</sub>(|a|) ∩ "
            "T<sub>k</sub>(|b|)| / k",
            styles,
        )
    )
    story.append(
        P(
            "En Gaussian hay d=20 características y k=5. Dos rankings "
            "aleatorios tienen acuerdo esperado k/d=0,25. El desempate se "
            "realiza por índice para que el resultado sea determinista.",
            body,
        )
    )
    story.append(
        callout(
            "Por qué se compara J̄ y no IG",
            "Los coeficientes del generador son pendientes. Se comparan con "
            "el coeficiente local J o con la media de camino J̄. Multiplicar "
            "por x-x<sub>0</sub> introduciría la distancia al baseline y mezclaría "
            "unidades diferentes.",
            styles,
            kind="idea",
        )
    )
    section(story, "Media micro, media macro y clústeres", styles)
    story.append(
        P(
            "La media micro pondera cada fila por igual. La media macro calcula "
            "primero una media dentro de cada clúster del generador y después "
            "promedia los clústeres por igual. El informe usa la macro para "
            "evitar que un clúster grande domine la conclusión.",
            body,
        )
    )
    section(story, "Bootstrap jerárquico e intervalo de confianza", styles)
    story.append(
        P(
            "El bootstrap aproxima la variabilidad remuestreando los datos. "
            "La versión jerárquica respeta la estructura: remuestrea clústeres "
            "y, dentro de cada clúster seleccionado, remuestrea filas. Se "
            "repiten 10.000 réplicas y se toman los percentiles 2,5 y 97,5.",
            body,
        )
    )
    story.append(
        callout(
            "Interpretación del IC",
            "El IC cuantifica la variabilidad asociada a filas y clústeres "
            "observados. No convierte un único checkpoint en una muestra de "
            "todas las redes neuronales posibles.",
            styles,
            kind="warning",
        )
    )
    section(story, "No inferioridad", styles)
    story.append(
        P(
            "H3b no pregunta si el local es superior, sino si no es "
            "materialmente peor que el coeficiente de camino. Se define el "
            "contraste Δ=FA@5(local)-FA@5(camino) y un margen -0,05. La regla "
            "es:",
            body,
        )
    )
    story.append(
        equation(
            "aceptar el patrón de no inferioridad si "
            "límite inferior del IC<sub>95%</sub>(Δ) &gt; -0,05",
            styles,
            background=PALE_ORANGE,
        )
    )
    story.append(
        P(
            "Que el IC incluya cero impide afirmar superioridad. Ambas "
            "afirmaciones son lógicamente distintas.",
            body,
        )
    )
    section(story, "Errores numéricos y métricas predictivas", styles)
    story.append(
        P(
            "<b>Definición usada:</b> "
            "E<sub>∞</sub>(a,b) = ||a-b||<sub>∞</sub> / "
            "max(1, ||a||<sub>∞</sub>, ||b||<sub>∞</sub>).",
            styles["body_compact"],
        )
    )
    story.append(
        data_table(
            [
                ["Métrica", "Qué resume"],
                ["Máximo absoluto", "La discrepancia individual más grande."],
                [
                    "E<sub>∞</sub> normalizado",
                    "Máximo absoluto dividido por una escala global al menos 1.",
                ],
                ["RMSE", "Raíz de la discrepancia cuadrática media."],
                ["Accuracy", "Fracción de clases correctas al umbral elegido."],
                ["Balanced accuracy", "Promedio del recall de ambas clases."],
                ["AUROC", "Probabilidad de ordenar un positivo por encima de un negativo."],
            ],
            [51 * mm, 115 * mm],
            styles,
        )
    )

    chapter(story, "8. Diseño del piloto OpenXAI Gaussian", styles)
    section(story, "Red, datos y escalar explicado", styles)
    story.append(
        bullet_list(
            [
                "Checkpoint público ya entrenado: arquitectura "
                "20 → 100 → 100 → 2, con dos capas ReLU.",
                "1.250 filas de evaluación y 20 características.",
                "Escalar explicado: margen binario z<sub>1</sub>-z<sub>0</sub>.",
                "Ruta primaria: CPU y float64.",
                "Baseline: media del subconjunto de calibración de train "
                "seleccionado mediante una regla SHA-256 sin targets.",
            ],
            styles,
        )
    )
    section(story, "Leakage y por qué limita las conclusiones", styles)
    story.append(
        P(
            "El código upstream ajustaba un MinMaxScaler separado sobre test "
            "y consultó test durante el entrenamiento para retener el mejor "
            "checkpoint. El piloto corrige el primer problema usando solo el "
            "escalador de train, pero no puede deshacer la selección histórica "
            "del checkpoint.",
            body,
        )
    )
    story.append(
        callout(
            "Consecuencia metodológica",
            "Los resultados caracterizan rigurosamente este checkpoint, pero "
            "el test publicado no puede presentarse como un holdout "
            "independiente. Todo el estudio se etiqueta como exploratorio.",
            styles,
            kind="warning",
        )
    )
    section(story, "Controles ejecutados", styles)
    story.append(
        bullet_list(
            [
                "Equivalencia de logits, margen, clases y Jacobianos.",
                "Round-trip KAN-MLP con igualdad tensor a tensor.",
                "IG analíticos en MLP y KAN con el mismo baseline y camino.",
                "Completitud contra forward independiente.",
                "Cuadratura Gauss-Legendre de orden 512 como diagnóstico.",
                "Certificados de región y pruebas dentro y fuera del radio.",
                "Recuperación de señal generativa y control aleatorio.",
                "Transformaciones metamórficas de permutación y reescalado "
                "positivo.",
            ],
            styles,
        )
    )

    chapter(story, "9. Resultados: cómo leerlos", styles)
    section(story, "Caracterización predictiva", styles)
    predictive = report["predictive_characterization"]
    primary = predictive["primary_train_fitted_scaler"]
    upstream = predictive["upstream_test_fitted_scaler_leakage_ablation"]
    story.append(
        data_table(
            [
                ["Ruta", "Accuracy", "Balanced acc.", "AUROC"],
                [
                    "Primaria: scaler de train",
                    f"{primary['accuracy']:.4f}",
                    f"{primary['balanced_accuracy']:.4f}",
                    f"{primary['auroc']:.4f}",
                ],
                [
                    "Reproducción upstream con leakage",
                    f"{upstream['accuracy']:.4f}",
                    f"{upstream['balanced_accuracy']:.4f}",
                    f"{upstream['auroc']:.4f}",
                ],
            ],
            [70 * mm, 32 * mm, 32 * mm, 32 * mm],
            styles,
            right_columns=(1, 2, 3),
        )
    )
    story.append(
        P(
            "La accuracy primaria de 0,9136 describe el comportamiento del "
            "checkpoint con preprocesado corregido. No mide la calidad de la "
            "conversión: esa se evalúa comparando MLP y KAN entrada a entrada.",
            body,
        )
    )
    section(story, "Equivalencia y puertas numéricas", styles)
    story.append(exactness_chart(report))
    story.append(
        caption(
            "Figura 5. El eje muestra error/umbral. La diferencia de IG "
            "MLP-KAN registrada fue 0 en esta ejecución float64.",
            styles,
        )
    )
    equiv = report["equivalence"]
    path_report = report["exact_path_integrated_gradients"]
    story.append(
        data_table(
            [
                ["Comparación", "Máximo absoluto", "E<sub>∞</sub>"],
                [
                    "Logits MLP-KAN float64",
                    f"{equiv['logits_mlp_vs_kan_float64']['max_abs']:.3e}",
                    f"{equiv['logits_mlp_vs_kan_float64']['normalized_inf']:.3e}",
                ],
                [
                    "Margen MLP-KAN float64",
                    f"{equiv['margin_mlp_vs_kan_float64']['max_abs']:.3e}",
                    f"{equiv['margin_mlp_vs_kan_float64']['normalized_inf']:.3e}",
                ],
                [
                    "Jacobiano MLP-KAN",
                    f"{equiv['jacobian_mlp_vs_kan_local_float64']['max_abs']:.3e}",
                    f"{equiv['jacobian_mlp_vs_kan_local_float64']['normalized_inf']:.3e}",
                ],
                [
                    "IG analíticos MLP-KAN, mismo motor",
                    "0",
                    "0",
                ],
                [
                    "Completitud MLP",
                    f"{path_report['completeness_against_independent_forward_values']['mlp']['max_abs']:.3e}",
                    f"{path_report['completeness_against_independent_forward_values']['mlp']['normalized_inf']:.3e}",
                ],
                [
                    "Completitud KAN",
                    f"{path_report['completeness_against_independent_forward_values']['kan']['max_abs']:.3e}",
                    f"{path_report['completeness_against_independent_forward_values']['kan']['normalized_inf']:.3e}",
                ],
            ],
            [76 * mm, 45 * mm, 45 * mm],
            styles,
            right_columns=(1, 2),
        )
    )
    story.append(
        P(
            "En las 1.250 rutas, la clase coincidió en el 100 % de las filas "
            "y las particiones almacenadas en float64 coincidieron. En el "
            "round-trip canónico sin edición, todos los tensores del "
            "state_dict cumplieron torch.equal. Ese 100 % mide acuerdo entre "
            "implementaciones, no accuracy frente a las etiquetas verdaderas.",
            body,
        )
    )
    story.append(
        callout(
            "Cómo interpretar el cero de IG",
            "MLP y KAN usan los mismos W y b decodificados y el mismo motor "
            "ExactLine; por ello la coincidencia numérica observada de IG es "
            "un control interno muy fuerte, pero no una réplica totalmente "
            "independiente. La evidencia adicional procede del forward "
            "separado, la fórmula cerrada para una capa oculta, la cuadratura "
            "con autograd y las pruebas de completitud y casos frontera.",
            styles,
            kind="detail",
        )
    )
    section(story, "Complejidad de las rutas exactas", styles)
    story.append(interval_histogram(report))
    story.append(
        caption(
            "Figura 6. La segunda capa profunda crea quiebros adicionales; "
            "el algoritmo integró todos los intervalos sin cuadratura.",
            styles,
        )
    )
    story.append(
        P(
            "La primera capa oculta añadió una mediana de 22 quiebros y la "
            "segunda una mediana de 35. No apareció ningún tramo de longitud "
            "positiva sobre una frontera ReLU.",
            body,
        )
    )
    section(story, "Contraste con cuadratura numérica", styles)
    quadrature = path_report["independent_numerical_quadrature_diagnostic"]
    story.append(
        data_table(
            [
                ["Comparación exacto-numérico", "Máx. abs.", "E<sub>∞</sub>", "RMSE"],
                [
                    "Coeficiente medio de camino",
                    f"{quadrature['path_average_coefficients_exact_vs_numerical']['max_abs']:.4f}",
                    f"{quadrature['path_average_coefficients_exact_vs_numerical']['normalized_inf']:.3e}",
                    f"{quadrature['path_average_coefficients_exact_vs_numerical']['rmse']:.4f}",
                ],
                [
                    "Atribución IG",
                    f"{quadrature['integrated_gradients_exact_vs_numerical']['max_abs']:.4f}",
                    f"{quadrature['integrated_gradients_exact_vs_numerical']['normalized_inf']:.3e}",
                    f"{quadrature['integrated_gradients_exact_vs_numerical']['rmse']:.4f}",
                ],
            ],
            [73 * mm, 31 * mm, 31 * mm, 31 * mm],
            styles,
            right_columns=(1, 2, 3),
        )
    )
    story.append(
        P(
            "Gauss-Legendre de orden 512 se aplicó a 128 filas elegidas por "
            "hash. La discrepancia es compatible con que los nodos fijos no "
            "coincidan con los quiebros. Este diagnóstico, por sí solo, ni "
            "valida ni invalida la enumeración; se interpreta junto con la "
            "completitud, los casos construidos y la equivalencia algebraica.",
            body,
        )
    )
    section(story, "Regiones afines certificadas", styles)
    radii = report["affine_region_certificates"]["radius_by_norm"]
    story.append(
        data_table(
            [
                ["Norma", "Mediana", "Media", "Mínimo", "p95"],
                [
                    "L<sub>1</sub>",
                    f"{radii['l1']['median']:.6f}",
                    f"{radii['l1']['mean']:.6f}",
                    f"{radii['l1']['minimum']:.3e}",
                    f"{radii['l1']['q95']:.6f}",
                ],
                [
                    "L<sub>2</sub>",
                    f"{radii['l2']['median']:.6f}",
                    f"{radii['l2']['mean']:.6f}",
                    f"{radii['l2']['minimum']:.3e}",
                    f"{radii['l2']['q95']:.6f}",
                ],
                [
                    "L<sub>∞</sub>",
                    f"{radii['linf']['median']:.6f}",
                    f"{radii['linf']['mean']:.6f}",
                    f"{radii['linf']['minimum']:.3e}",
                    f"{radii['linf']['q95']:.6f}",
                ],
            ],
            [32 * mm, 34 * mm, 34 * mm, 34 * mm, 32 * mm],
            styles,
            right_columns=(1, 2, 3, 4),
        )
    )
    story.append(
        P(
            "Todas las perturbaciones interiores probadas conservaron la "
            "reconstrucción afín. En la dirección de la frontera más cercana, "
            "0,9ρ permaneció dentro y 1,1ρ violó la restricción elegida en el "
            "100 % de los casos. Esto valida el certificado geométrico, no una "
            "afirmación de estabilidad global.",
            body,
        )
    )
    section(story, "Recuperación de características y H3b", styles)
    story.append(feature_agreement_chart(report))
    story.append(
        caption(
            "Figura 7. Tanto el coeficiente local como el de camino superan "
            "claramente el acuerdo esperado del ranking aleatorio.",
            styles,
        )
    )
    story.append(h3b_chart(report))
    story.append(
        caption(
            "Figura 8. El límite inferior del IC queda por encima de -0,05; "
            "se cumple el patrón exploratorio de no inferioridad.",
            styles,
        )
    )
    recovery = report["feature_recovery"]
    local_ci = recovery["local_fa_at_k"][
        "hierarchical_cluster_and_row_bootstrap_95_ci_for_macro_mean"
    ]
    path_ci = recovery["path_average_ig_fa_at_k"][
        "hierarchical_cluster_and_row_bootstrap_95_ci_for_macro_mean"
    ]
    random_ci = recovery["random_control_fa_at_k"][
        "hierarchical_cluster_and_row_bootstrap_95_ci_for_macro_mean"
    ]
    h3b = recovery["h3b"]
    story.append(
        data_table(
            [
                ["Resultado macro", "Estimación", "IC 95 %"],
                [
                    "FA@5 local",
                    f"{local_ci['estimate']:.4f}",
                    f"[{local_ci['lower']:.4f}; {local_ci['upper']:.4f}]",
                ],
                [
                    "FA@5 camino",
                    f"{path_ci['estimate']:.4f}",
                    f"[{path_ci['lower']:.4f}; {path_ci['upper']:.4f}]",
                ],
                [
                    "FA@5 aleatorio",
                    f"{random_ci['estimate']:.4f}",
                    f"[{random_ci['lower']:.4f}; {random_ci['upper']:.4f}]",
                ],
                [
                    "Local - camino",
                    f"{h3b['estimate']:.4f}",
                    f"[{h3b['lower']:.4f}; {h3b['upper']:.4f}]",
                ],
            ],
            [75 * mm, 35 * mm, 56 * mm],
            styles,
            right_columns=(1, 2),
        )
    )
    story.append(
        callout(
            "Lectura correcta de H3b",
            "El límite inferior -0,0327 supera el margen -0,05. El patrón de "
            "no inferioridad se cumple. Como el IC incluye cero, no se puede "
            "afirmar superioridad del coeficiente local.",
            styles,
            kind="idea",
        )
    )
    section(story, "Controles metamórficos", styles)
    story.append(
        P(
            "Permutar neuronas o reescalarlas positivamente puede conservar la "
            "función. En el piloto, alinear la permutación eliminó el cambio "
            "aparente. El reescalado alteró materialmente el perfil interno "
            "bruto, mientras que la salida, el Jacobiano de entrada y un "
            "perfil ponderado por el adjunto permanecieron invariantes.",
            body,
        )
    )
    story.append(
        callout(
            "Qué detecta este control",
            "Una visualización interna puede cambiar porque cambia la "
            "parametrización, no porque cambie el comportamiento de la red. "
            "Antes de interpretar aristas o neuronas debe declararse la "
            "representación y probar su estabilidad.",
            styles,
            kind="warning",
        )
    )

    chapter(story, "10. Conclusiones válidas, límites y siguientes pasos", styles)
    section(story, "Demostrado algebraicamente", styles)
    story.append(
        bullet_list(
            [
                "Para toda cadena compatible Linear-ReLU-...-Linear, la "
                "construcción canónica representa la misma función en "
                "aritmética real y para toda entrada.",
                "Cada estado KAN coincide con la preactivación MLP "
                "correspondiente; la prueba vale para profundidad arbitraria.",
                "El inverso canónico recupera pesos y sesgos de la "
                "representación sin editar.",
            ],
            styles,
        )
    )
    section(story, "Observado numéricamente en el piloto", styles)
    story.append(
        bullet_list(
            [
                "La implementación float64 satisface todas las puertas "
                "numéricas en las 1.250 entradas evaluadas.",
                "La discrepancia registrada de IG y particiones fue cero "
                "usando el mismo motor de integración.",
                "La completitud se verifica con error de redondeo de orden "
                "10^-14.",
                "El round-trip canónico cumplió torch.equal tensor a tensor.",
            ],
            styles,
        )
    )
    section(story, "Patrones exploratorios", styles)
    story.append(
        bullet_list(
            [
                "Los coeficientes locales y de camino recuperan señal "
                "generativa por encima del control aleatorio.",
                "H3b cumple la regla candidata de no inferioridad, sin "
                "demostrar superioridad.",
            ],
            styles,
        )
    )
    section(story, "Qué no se puede concluir", styles)
    story.append(
        bullet_list(
            [
                "Que toda KAN sea interpretable o más sencilla que toda MLP.",
                "Que la conversión ya cubra arquitecturas convolucionales, "
                "redes residuales, atención, normalización u otras "
                "activaciones distintas de ReLU.",
                "Que los coeficientes del generador sean la explicación "
                "verdadera de un modelo imperfecto.",
                "Que las asociaciones sean causales.",
                "Que un único checkpoint represente la población de redes.",
                "Que H3b demuestre superioridad del método local.",
                "Que el piloto sea confirmatorio: el checkpoint tuvo leakage "
                "histórico de selección.",
            ],
            styles,
        )
    )
    section(story, "Aportación defendible", styles)
    story.append(
        P(
            "La restricción lineal de redes y su uso para IG tienen precedente "
            "en ExactLine; la relación entre KAN lineales a trozos y redes ReLU "
            "también tiene literatura reciente. La aportación defendible es "
            "la integración auditable de estos elementos en un compilador "
            "bidireccional para la clase finita lineal a trozos implementada, "
            "con casos frontera explícitos, certificados, controles de "
            "parametrización y evaluación sobre redes públicas.",
            body,
        )
    )
    section(story, "Trabajo pendiente antes de un estudio confirmatorio", styles)
    story.append(
        bullet_list(
            [
                "Añadir duplicación, unidades muertas y caminos cancelados a "
                "los controles metamórficos.",
                "Completar la canonización y probarla frente a todas las "
                "familias.",
                "Implementar H4b con una escala absoluta fijada solo en "
                "calibración.",
                "Congelar commit, manifiestos y protocolo antes de volver a "
                "abrir evaluación.",
                "Reproducir offline desde un entorno limpio y publicar "
                "también fallos y resultados no evaluables.",
            ],
            styles,
        )
    )

    chapter(story, "11. Uso práctico de la implementación", styles)
    section(story, "API principal", styles)
    story.append(
        code_box(
            "from exact_kan import (\n"
            "    mlp_to_kan,\n"
            "    explain_relu_mlp_paths_exact,\n"
            "    explain_relu_kan_paths_exact,\n"
            ")\n"
            "\n"
            "kan = mlp_to_kan(trained_mlp)\n"
            "mlp_exp = explain_relu_mlp_paths_exact(\n"
            "    trained_mlp, inputs, [output_index], baseline=baseline\n"
            ")\n"
            "kan_exp = explain_relu_kan_paths_exact(\n"
            "    kan, inputs, [output_index], baseline=baseline\n"
            ")\n"
            "assert mlp_exp.max_path_completeness_error < 1e-10",
            styles,
        )
    )
    story.append(
        P(
            "Los resultados contienen coeficientes locales, contribuciones "
            "centradas, coeficientes medios de camino, IG, quiebros, número de "
            "intervalos, cruces por capa, eventos coincidentes y diagnósticos "
            "de frontera.",
            body,
        )
    )
    section(story, "Política de frontera", styles)
    story.append(
        code_box(
            "# Ruta científica estricta: aborta si el camino sigue un quiebro\n"
            "exp = explain_relu_mlp_paths_exact(\n"
            "    model, inputs, [0], baseline=baseline,\n"
            "    boundary_policy=\"raise\", max_intervals=100_000,\n"
            ")\n"
            "\n"
            "# Convención explícita de PyTorch; conserva el diagnóstico\n"
            "exp_zero = explain_relu_mlp_paths_exact(\n"
            "    model, inputs, [0], baseline=baseline,\n"
            "    boundary_policy=\"zero\",\n"
            ")",
            styles,
        )
    )
    section(story, "Pruebas y reproducibilidad", styles)
    story.append(
        P(
            "La suite actual ejecuta 83 pruebas. Incluye redes lineales, una "
            "fórmula cerrada independiente para una capa oculta, múltiples "
            "cruces profundos, raíces coincidentes y próximas, caminos "
            "invertidos, baseline igual a la entrada, fronteras de longitud "
            "positiva, MLP frente a KAN y cuadratura autograd independiente.",
            body,
        )
    )
    story.append(
        data_table(
            [
                ["Elemento", "Ubicación"],
                [
                    "Implementación de IG",
                    "src/exact_kan/path_explain.py",
                ],
                [
                    "Piloto OpenXAI",
                    "src/exact_kan/openxai_pilot.py",
                ],
                [
                    "Pruebas",
                    "tests/test_path_explain.py",
                ],
                [
                    "Informe completo",
                    "artifacts/openxai-gaussian-pilot-v0.2.1/report.json",
                ],
                [
                    "Teoría ampliada",
                    "docs/THEORY.md",
                ],
            ],
            [57 * mm, 109 * mm],
            styles,
        )
    )
    story.append(
        P(
            f"El informe usado por esta guía tiene SHA-256 "
            f"<font name='Courier'>{report_sha256}</font>. El propio JSON "
            "incluye hashes de los archivos de implementación ejecutados.",
            styles["small"],
        )
    )

    chapter(story, "12. Glosario", styles)
    glossary_rows = [
        ["Término", "Definición breve"],
        ["Activación", "Salida de una neurona o capa después de aplicar su función."],
        ["Baseline", "Entrada de referencia desde la que se atribuye el cambio."],
        ["Bisagra / hinge", "ReLU desplazada que introduce un cambio de pendiente."],
        [
            "Completitud",
            "La suma de atribuciones coincide con "
            "g(x)-g(x<sub>0</sub>).",
        ],
        ["Coeficiente local", "Derivada J<sub>i</sub>(x) en el punto explicado."],
        ["Coeficiente de camino", "Promedio de J<sub>i</sub> a lo largo del camino."],
        ["Dtype", "Formato numérico; float64 usa más precisión que float32."],
        ["FA@k", "Fracción compartida entre dos conjuntos top-k de características."],
        ["IG", "Atribución que integra el gradiente desde baseline hasta entrada."],
        ["Invariancia", "Una explicación funcional no cambia al reparametrizar la misma función."],
        ["Jacobiano", "Matriz o vector de derivadas de salidas respecto a entradas."],
        ["KAN", "Red que coloca funciones univariantes aprendibles en las aristas."],
        ["Logit", "Puntuación de clase antes de softmax."],
        [
            "Margen",
            "Diferencia z<sub>1</sub>-z<sub>0</sub>; determina la clase "
            "binaria por su signo.",
        ],
        ["MLP", "Perceptrón multicapa: secuencia de capas afines y activaciones."],
        ["No inferioridad", "Prueba de que una pérdida no supera un margen material fijado."],
        ["Patrón ReLU", "Conjunto de neuronas activas e inactivas en una región."],
        ["Quiebro", "Punto donde cambia la pendiente de una función lineal a trozos."],
        ["Región afín", "Zona donde la red completa equivale a A x+c."],
        ["Round-trip", "Conversión MLP→KAN→MLP y comparación con el origen."],
        ["Softmax", "Transformación de logits en probabilidades que suman uno."],
    ]
    story.append(
        data_table(
            glossary_rows,
            [48 * mm, 118 * mm],
            styles,
        )
    )

    chapter(story, "13. Referencias y lectura recomendada", styles)
    references = [
        (
            "Sundararajan, M., Taly, A. y Yan, Q. (2017). "
            "<i>Axiomatic Attribution for Deep Networks.</i> ICML. "
            "<link href='https://proceedings.mlr.press/v70/sundararajan17a.html'>"
            "https://proceedings.mlr.press/v70/sundararajan17a.html</link>"
        ),
        (
            "Sotoudeh, M. y Thakur, A. V. (2019). "
            "<i>Computing Linear Restrictions of Neural Networks.</i> "
            "NeurIPS. "
            "<link href='https://proceedings.neurips.cc/paper/2019/hash/908075ea2c025c335f4865f7db427062-Abstract.html'>"
            "Página del artículo en NeurIPS</link>"
        ),
        (
            "Schoots, N., Villani, M. J. y uit de Bos, N. (2025). "
            "<i>Relating Piecewise Linear Kolmogorov Arnold Networks to ReLU "
            "Networks.</i> AISTATS. "
            "<link href='https://proceedings.mlr.press/v258/schoots25a.html'>"
            "https://proceedings.mlr.press/v258/schoots25a.html</link>"
        ),
        (
            "Liu, Z. et al. (2024). <i>KAN: Kolmogorov-Arnold Networks.</i> "
            "arXiv:2404.19756. "
            "<link href='https://arxiv.org/abs/2404.19756'>"
            "https://arxiv.org/abs/2404.19756</link>"
        ),
        (
            "Agarwal, C. et al. (2022). "
            "<i>OpenXAI: Towards a Transparent Evaluation of Model "
            "Explanations.</i> NeurIPS Datasets and Benchmarks. "
            "<link href='https://papers.nips.cc/paper/2022/hash/65398a0eba88c9b4a1c38ae405b125ef-Abstract-Datasets_and_Benchmarks.html'>"
            "Página del artículo en NeurIPS</link>"
        ),
        (
            "ExactKAN ExplainBench v0.1.0. Zenodo. "
            "<link href='https://doi.org/10.5281/zenodo.21533619'>"
            "https://doi.org/10.5281/zenodo.21533619</link>"
        ),
    ]
    for index, reference in enumerate(references, start=1):
        story.append(
            P(
                f"<b>{index}.</b> {reference}",
                body,
            )
        )
    story.append(Spacer(1, 7 * mm))
    story.append(
        callout(
            "Resumen final",
            "Para una MLP secuencial ReLU compatible, la construcción "
            "canónica conserva algebraicamente la función para toda entrada. "
            "El Jacobiano describe el entorno local; el certificado delimita "
            "dónde sigue siendo válido; IG integra los tramos atravesados "
            "desde un baseline sin cuadratura sobre la partición calculada. "
            "La interpretación final sigue requiriendo contexto, estabilidad "
            "de representación y límites estadísticos explícitos.",
            styles,
            kind="idea",
        )
    )
    return story


def generate() -> Path:
    register_fonts()
    if not REPORT_PATH.is_file():
        raise FileNotFoundError(f"Pilot report not found: {REPORT_PATH}")
    report_bytes = REPORT_PATH.read_bytes()
    report_sha256 = hashlib.sha256(report_bytes).hexdigest()
    report = json.loads(report_bytes)
    if report.get("schema_version") != "0.2.1-exploratory-pilot":
        raise ValueError("Unexpected pilot report schema")
    if not report["gates"]["all_numerical_gates_pass"]:
        raise ValueError("Refusing to present the run as numerically passing")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    styles = make_styles()
    document = GuideDocTemplate(str(OUTPUT_PATH), styles)
    story = build_story(report, styles, report_sha256)
    document.multiBuild(story)
    return OUTPUT_PATH


if __name__ == "__main__":
    destination = generate()
    print(destination)
