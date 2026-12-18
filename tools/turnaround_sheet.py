"""Compose a presentation-quality character turnaround sheet from a gen_views run.

    python tools/turnaround_sheet.py <run_dir> <out.png> "<TITLE>" ["subtitle"]

Uses views_norm/ (background removed, exposure matched). All views share one scale and one
ground line, as orthographic turnarounds should, so heights can be compared across angles.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 2400, 1256  # 1.91:1, LinkedIn landscape
BG_TOP, BG_BOT = (14, 17, 24), (4, 6, 10)
ACCENT = (64, 224, 255)
TEXT = (232, 238, 245)
MUTED = (128, 140, 158)
LABELS = {0: "FRONT", 45: "FRONT 3/4", 90: "SIDE", 180: "BACK", 270: "SIDE", 315: "FRONT 3/4"}


def font(size: int, bold: bool = False, symbols: bool = False) -> ImageFont.FreeTypeFont:
    # Bahnschrift looks technical but lacks arrows; Segoe UI has them.
    names = ["segoeuib.ttf" if bold else "segoeui.ttf"] if (bold or symbols) else ["bahnschrift.ttf", "segoeui.ttf"]
    for name in names + ["arial.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def background() -> Image.Image:
    t = np.linspace(0, 1, H)[:, None, None]
    top, bot = np.array(BG_TOP), np.array(BG_BOT)
    img = (top * (1 - t) + bot * t).repeat(W, axis=1).astype(np.uint8)
    bg = Image.fromarray(img, "RGB")
    # faint blueprint grid
    d = ImageDraw.Draw(bg)
    for x in range(0, W, 60):
        d.line([(x, 0), (x, H)], fill=(22, 27, 37), width=1)
    for y in range(0, H, 60):
        d.line([(0, y), (W, y)], fill=(22, 27, 37), width=1)
    return bg


def main() -> None:
    run, out, title = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    subtitle = sys.argv[4] if len(sys.argv) > 4 else ""
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    views = {int(p.stem.split("_")[1]): Image.open(p).convert("RGBA")
             for p in sorted((run / "views_norm").glob("view_*.png"))}
    order = [0, 45, 90, 180, 270, 315]

    # one shared vertical extent (top of tallest view .. lowest foot) -> one scale for all
    boxes = {a: views[a].getchannel("A").point(lambda v: 255 if v > 24 else 0).getbbox() for a in order}
    top = min(b[1] for b in boxes.values())
    bottom = max(b[3] for b in boxes.values())
    col_w = (W - 300) / len(order)
    max_fig_h = 860
    widest = max(b[2] - b[0] for b in boxes.values())
    scale = min(max_fig_h / (bottom - top), col_w * 1.4 / widest)
    ground_y = H - 220

    sheet = background()
    d = ImageDraw.Draw(sheet)

    # header
    d.text((80, 58), title, font=font(64, bold=True), fill=TEXT)
    d.rectangle([80, 148, 200, 153], fill=ACCENT)
    if subtitle:
        d.text((80, 172), subtitle, font=font(26), fill=MUTED)
    d.text((W - 80, 70), "CHARACTER TURNAROUND", font=font(26), fill=ACCENT, anchor="ra")
    d.text((W - 80, 106), "ORTHOGRAPHIC  ·  6 VIEWS  ·  ELEVATION 0°", font=font(22), fill=MUTED, anchor="ra")

    # height guides
    fig_top = ground_y - (bottom - top) * scale
    for y, lab in ((fig_top, "TOP"), (ground_y, "GROUND")):
        for x in range(80, W - 80, 24):
            d.line([(x, y), (x + 12, y)], fill=(48, 58, 74), width=2)
        d.text((W - 80, y - 30), lab, font=font(18), fill=(78, 90, 110), anchor="ra")

    for i, a in enumerate(order):
        cx = 150 + col_w * (i + 0.5)
        b = boxes[a]
        crop = views[a].crop((b[0], top, b[2], bottom))
        fig = crop.resize((max(1, round(crop.width * scale)), round(crop.height * scale)), Image.LANCZOS)

        # soft floor glow + contact shadow
        glow = Image.new("L", (W, H), 0)
        gd = ImageDraw.Draw(glow)
        gd.ellipse([cx - 150, ground_y - 22, cx + 150, ground_y + 22], fill=150)
        glow = glow.filter(ImageFilter.GaussianBlur(22))
        sheet.paste(Image.new("RGB", (W, H), (24, 120, 150)), (0, 0), glow.point(lambda v: v // 2))
        shadow = Image.new("L", (W, H), 0)
        ImageDraw.Draw(shadow).ellipse([cx - 95, ground_y - 9, cx + 95, ground_y + 9], fill=210)
        sheet.paste((0, 0, 0), (0, 0), shadow.filter(ImageFilter.GaussianBlur(7)))

        bx = (b[0] + b[2]) / 2 - b[0]  # keep the figure's own centre on the column centre
        sheet.paste(fig, (round(cx - bx * scale), round(ground_y - fig.height)), fig)

        d = ImageDraw.Draw(sheet)
        d.text((cx, ground_y + 46), LABELS.get(a, ""), font=font(30, bold=True), fill=TEXT, anchor="mm")
        d.text((cx, ground_y + 84), f"{a:03d}°", font=font(24), fill=ACCENT, anchor="mm")

    # footer: provenance + QC numbers
    qc = report.get("multiview_qc", {})
    iou = qc.get("mirror_iou", {})
    left = ("Stable Diffusion XL 1.0  →  BiRefNet  →  MV-Adapter (I2MV-SDXL)  →  BiRefNet  →  "
            "consistency QC  →  exposure match")
    right = (f"height ratio {qc.get('height_ratio', 0):.3f}   ·   mirror IoU "
             + "  /  ".join(f"{v:.3f}" for v in iou.values()))
    d.line([(80, H - 70), (W - 80, H - 70)], fill=(36, 44, 58), width=2)
    d.text((80, H - 44), left, font=font(22, symbols=True), fill=MUTED, anchor="lm")
    d.text((W - 80, H - 44), right, font=font(22), fill=ACCENT, anchor="rm")

    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, optimize=True)
    print(f"saved {out} ({W}x{H}), scale {scale:.3f}")


if __name__ == "__main__":
    main()
