"""Regenerate the sample files in samples/ (already committed, so you rarely need this).

    uv run make_samples.py

Both files are drawn from code, so they are reproducible and contain no real data.
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

SAMPLES = Path(__file__).parent / "samples"

RECEIPT_LINES = [
    ("ORBIT COFFEE CO.", None),
    ("MG Road, Bengaluru", None),
    ("Date: 2026-12-14   Bill #4471", None),
    ("-" * 30, None),
    ("2 x Nebula Latte", "440.00"),
    ("1 x Comet Cold Brew", "260.00"),
    ("3 x Almond Croissant", "450.00"),
    ("-" * 30, None),
    ("Subtotal", "1150.00"),
    ("GST 5%", "57.50"),
    ("TOTAL (INR)", "1207.50"),
    ("Paid by UPI. Thank you!", None),
]


def make_receipt(path: Path) -> None:
    font = ImageFont.load_default(size=22)
    image = Image.new("RGB", (520, 60 + 38 * len(RECEIPT_LINES)), "white")
    draw = ImageDraw.Draw(image)
    for row, (left, right) in enumerate(RECEIPT_LINES):
        y = 30 + row * 38
        draw.text((30, y), left, fill="black", font=font)
        if right:
            draw.text((490, y), right, fill="black", font=font, anchor="ra")
    image.save(path)


REPORT_PAGES = [
    ["Orbit Coffee Co. - Q3 2026 Store Report (fictional)", "",
     "Revenue: 1.82 crore INR, up 14% on Q2.",
     "Best seller: Nebula Latte (31% of drink sales).",
     "New stores opened: Pune (July) and Kochi (September)."],
    ["Risks and next steps", "",
     "Coffee bean prices rose 9%; a price review is planned for January.",
     "Barista attrition was 18%; a latte-art training programme starts in March.",
     "Target for Q4: 2.1 crore INR revenue and 2 more stores."],
]


def make_report(path: Path) -> None:
    pdf = canvas.Canvas(str(path), pagesize=A4, invariant=1)  # invariant=1 -> byte-identical output
    for lines in REPORT_PAGES:
        text = pdf.beginText(60, 780)
        text.setFont("Helvetica", 13)
        for line in lines:
            text.textLine(line)
        pdf.drawText(text)
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    SAMPLES.mkdir(exist_ok=True)
    make_receipt(SAMPLES / "receipt.png")
    make_report(SAMPLES / "store_report.pdf")
    print("wrote", *sorted(p.name for p in SAMPLES.iterdir()))
