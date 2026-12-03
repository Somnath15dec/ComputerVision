"""Prepare images for the short deck (reports/final/Stubble_Burn_Audit_Short.pptx).

Usage: python scripts/prep_short_deck_assets.py <palette-b-screenshots dir>
"""
import sys
from pathlib import Path

import qrcode
from PIL import Image, ImageFilter

SRC = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[1] / "reports/final/short_deck_assets"
OUT.mkdir(parents=True, exist_ok=True)
BG = (0xF7, 0xF3, 0xEA)
LIVE = "https://sangrur-burn-audit.streamlit.app"

hero = Image.open(SRC / "after_desktop_hero.png").convert("RGB")
mapshot = Image.open(SRC / "after_desktop_map.png").convert("RGB")

# Title background: hero, blurred (so its own text cannot be read) and faded toward the slide background.
Image.blend(hero.filter(ImageFilter.GaussianBlur(14)), Image.new("RGB", hero.size, BG), 0.80).save(OUT / "hero_dim.jpg", quality=90)
hero.save(OUT / "hero.jpg", quality=90)
# Map panel only (district + context) and a tight district crop.
mapshot.crop((80, 488, 1360, 1108)).save(OUT / "map_panel.jpg", quality=90)
mapshot.crop((420, 488, 1020, 1108)).save(OUT / "map_district.jpg", quality=92)

qr = qrcode.QRCode(border=2, box_size=16, error_correction=qrcode.constants.ERROR_CORRECT_M)
qr.add_data(LIVE)
qr.make(fit=True)
qr.make_image(fill_color="#2B2A26", back_color="#FFFFFF").save(OUT / "qr_live.png")
print("wrote", sorted(p.name for p in OUT.iterdir()))
