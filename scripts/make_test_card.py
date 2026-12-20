"""Draw vm/assets/test_card.png, the 1280x720 image `vm check` sends the reader.

What it shows must match CARD_SHAPES and CARD_TEXT in vm/check.py.
"""

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
OUT = Path(__file__).resolve().parent.parent / "vm" / "assets" / "test_card.png"


def main() -> None:
    im = Image.new("RGB", (1280, 720), (244, 242, 236))
    d = ImageDraw.Draw(im)
    d.ellipse((130, 150, 430, 450), fill=(214, 40, 40))                   # red circle
    d.rectangle((500, 150, 800, 450), fill=(36, 84, 214))                 # blue square
    d.polygon([(1020, 150), (870, 450), (1170, 450)], fill=(34, 150, 64))  # green triangle
    font = ImageFont.truetype(FONT, 88)
    d.text((640, 580), "KESTREL 47", font=font, fill=(20, 20, 20), anchor="mm")
    im.save(OUT, optimize=True)
    print(OUT, file=sys.stderr)


if __name__ == "__main__":
    main()
