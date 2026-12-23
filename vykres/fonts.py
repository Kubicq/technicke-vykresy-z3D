"""Písmo výkresu: Bahnschrift (DIN 1451, součást Windows), jinak přiložené Barlow."""
from functools import lru_cache
import os
from pathlib import Path
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

FAMILY, FILE = "Bahnschrift", "C:/Windows/Fonts/bahnschrift.ttf"
if not Path(FILE).exists() or os.environ.get("VYKRES_PISMO") == "barlow":
    FAMILY, FILE = "Barlow", str(Path(__file__).parent / "pismo" / "Barlow-Regular.ttf")
pdfmetrics.registerFont(TTFont("Vykres", FILE))
CAP = 0.71                       # výška verzálek vůči velikosti písma


@lru_cache(20000)
def text_width(t, h):
    return pdfmetrics.stringWidth(t, "Vykres", h / CAP)
