"""Small, fixed-section PDF layout. Fonts ship with matplotlib."""
from pathlib import Path
from xml.sax.saxutils import escape
from io import BytesIO

import matplotlib
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

NAVY, TEAL, INK, GRAY = "#153354", "#00786e", "#223b51", "#4b6479"
PALE, RULE = "#e9f5f2", "#c7d8e0"
X, W, H = 44, 524, 792


def fonts():
    folder = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for name, face in [("Sans", "DejaVuSans"), ("Bold", "DejaVuSans-Bold"),
                       ("Mono", "DejaVuSansMono"), ("Serif", "DejaVuSerif")]:
        pdfmetrics.registerFont(TTFont(name, str(folder / (face + ".ttf"))))
    pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Bold")


class Document:
    def __init__(self, title, *, label="AMAZON CUSTOMER REVIEWS", fixture=False):
        fonts()
        self.data = BytesIO()
        self.c = Canvas(self.data, pagesize=(612, H))
        self.c.setTitle(title)
        self.c.setAuthor("Andrew Huang")
        self.label, self.fixture = label, fixture
        self.pages = []

    def page(self, section, title):
        self.parts = []
        self.pages.append((section, title, self.parts))

    def _line(self, x, y, text, color=INK, font="Sans", size=10, right=False):
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        writer = self.c.drawRightString if right else self.c.drawString
        writer(x, y, str(text))

    def gap(self, height=6):
        self.parts.append((height, None))

    def p(self, text, size=10.5, *, color=INK, pad=10, bold=False, raw=False):
        body = text if raw else escape(text)
        style = ParagraphStyle("p", fontName="Bold" if bold else "Sans", fontSize=size,
                               leading=1.44 * size, textColor=HexColor(color))
        para = Paragraph(body, style)
        h = para.wrap(W, 1000)[1]
        self.parts.append((h + pad, lambda y: para.drawOn(self.c, 0, y - h)))

    def h(self, text):
        self.gap(6)
        self.p(text, 12.6, color=TEAL, bold=True, pad=5)

    def note(self, text):
        style = ParagraphStyle("n", fontName="Sans", fontSize=10.3, leading=15,
                               textColor=HexColor(NAVY))
        para = Paragraph(escape(text), style)
        h = para.wrap(W - 28, 1000)[1] + 20

        def draw(y):
            self.c.setFillColor(HexColor(PALE))
            self.c.rect(0, y-h, W, h, stroke=0, fill=1)
            self.c.setFillColor(HexColor(TEAL))
            self.c.rect(0, y-h, 3, h, stroke=0, fill=1)
            para.drawOn(self.c, 14, y-h+10)
        self.parts.append((h + 12, draw))

    def table(self, header, rows, widths=None, emphasize=None, size=9.3, rh=23):
        rows = [list(map(str, row)) for row in rows]
        widths = widths or [1] * len(header)
        widths = [v * W / sum(widths) for v in widths]

        def draw(y):
            for i, row in enumerate([header] + rows):
                assert len(row) == len(widths)
                hit = bool(i and row[0] == emphasize)
                fill = NAVY if i == 0 else PALE if hit else "#f0f5f8" if i % 2 else "#ffffff"
                self.c.setFillColor(HexColor(fill))
                self.c.rect(0, y-rh, W, rh, stroke=0, fill=1)
                x = 0
                for j, (val, width) in enumerate(zip(row, widths)):
                    font = "Bold" if i == 0 or hit else "Sans"
                    color = "#ffffff" if i == 0 else TEAL if hit else INK
                    pt = min(size if i else size - .45, (width-12) /
                             max(.1, pdfmetrics.stringWidth(str(val), font, 1)))
                    self._line(x+width-7 if j else x+7, y-rh/2-.35*pt,
                               val, color, font, pt, right=bool(j))
                    x += width
                y -= rh
            self.c.setStrokeColor(HexColor(RULE))
            self.c.setLineWidth(.5)
            self.c.line(0, y, W, y)
        self.parts.append(((len(rows)+1)*rh + 12, draw))

    def image(self, path, max_height=350):
        image = ImageReader(str(path))
        iw, ih = image.getSize()
        scale = min(W/iw, max_height/ih)
        w, h = iw*scale, ih*scale
        self.parts.append((h+9, lambda y: self.c.drawImage(image, (W-w)/2, y-h, w, h, mask="auto")))

    def code(self, text, size=9.0):
        lines = text.strip().splitlines()
        size = min(size, (W-22)/max(pdfmetrics.stringWidth(s, "Mono", 1) for s in lines))
        h = (len(lines) * 1.44 + 2) * size

        def draw(y):
            self.c.setFillColor(HexColor("#edf3f7"))
            self.c.rect(0, y-h, W, h, stroke=0, fill=1)
            for j, line in enumerate(lines):
                self._line(11, y - (2 + j*1.44)*size, line, NAVY, "Mono", size)
        self.parts.append((h + 11, draw))

    def save(self, path):
        for number, (section, title, parts) in enumerate(self.pages, 1):
            self._line(X, 753, "STAT 5293    /    " + self.label, TEAL, "Bold", 8.3)
            self._line(612-X, 753, section.upper(), NAVY, "Bold", 8.3, True)
            self.c.setStrokeColor(HexColor(RULE))
            self.c.setLineWidth(.7)
            self.c.line(X, 741, 612-X, 741)
            self._line(X, 705, title, NAVY, "Serif", min(23, W/pdfmetrics.stringWidth(title, "Serif", 1)))
            scale = min(1, 633/sum(h for h, _ in parts))
            self.c.saveState()
            self.c.translate(X + W*(1-scale)/2, 682)
            self.c.scale(scale, scale)
            y = 0
            for h, draw in parts:
                if draw:
                    draw(y)
                y -= h
            self.c.restoreState()
            self.c.setStrokeColor(HexColor(RULE))
            self.c.line(X, 46, 612-X, 46)
            who = "SYNTHETIC TEST DATA  /  NOT FOR SUBMISSION" if self.fixture else "Andrew Huang    /    Fall 2026    /    Professor Slavov"
            self._line(X, 28, who, GRAY, "Sans", 8.5)
            self._line(612-X, 28, f"{number:02}   /   {len(self.pages):02}", TEAL, "Bold", 8.5, True)
            self.c.showPage()
        self.c.save()
        path.write_bytes(self.data.getvalue())
