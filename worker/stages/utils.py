"""Shared helpers: GPU memory management, timing, image layout."""

import gc
import time
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image


def free_gpu() -> None:
    """Return freed VRAM to the driver. Call *after* `del model` in the caller:
    a function can't drop the caller's reference, and memory is only released
    once no references remain."""
    gc.collect()
    torch.cuda.empty_cache()


@contextmanager
def stage(name: str, log: dict):
    """Time a stage and record its peak VRAM into `log[name]`."""
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    yield
    torch.cuda.synchronize()
    log[name] = {
        "seconds": round(time.perf_counter() - t0, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        # Reserved = what PyTorch holds from the driver (allocated + cache). If this nears the
        # card's size, Windows' sysmem fallback may be spilling to system RAM (huge slowdown).
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
    }
    print(f"[{name}] {log[name]['seconds']}s, peak {log[name]['peak_vram_gib']} GiB "
          f"(reserved {log[name]['peak_reserved_gib']} GiB)")


def on_background(rgba: Image.Image, color=(128, 128, 128)) -> Image.Image:
    bg = Image.new("RGB", rgba.size, color)
    bg.paste(rgba, mask=rgba.getchannel("A"))
    return bg


def fit_on_canvas(rgba: Image.Image, size: int, fill: float = 0.9, gray: float = 0.5) -> Image.Image:
    """Crop to the alpha bounding box, scale the longer side to `fill * size`,
    center it on a square gray canvas (MV-Adapter's expected reference format)."""
    a = np.array(rgba.getchannel("A"))
    ys, xs = np.nonzero(a > 10)
    crop = rgba.crop((max(xs.min() - 1, 0), max(ys.min() - 1, 0), xs.max() + 2, ys.max() + 2))
    scale = fill * size / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    canvas.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    g = round(255 * gray)
    return on_background(canvas, (g, g, g))


def grid(images: list[Image.Image], cols: int, cell: int = 384, labels: list[str] | None = None) -> Image.Image:
    """Contact sheet for quick visual review."""
    from PIL import ImageDraw

    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell), (40, 40, 40))
    draw = ImageDraw.Draw(sheet)
    for i, im in enumerate(images):
        im = on_background(im) if im.mode == "RGBA" else im
        im = im.resize((cell, cell))
        x, y = (i % cols) * cell, (i // cols) * cell
        sheet.paste(im, (x, y))
        if labels:
            draw.rectangle((x, y, x + cell, y + 22), fill=(0, 0, 0))
            draw.text((x + 6, y + 5), labels[i], fill=(255, 255, 255))
    return sheet
