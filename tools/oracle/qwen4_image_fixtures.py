#!/usr/bin/env python3
"""the image preprocessing fixtures for tests/vision/image_test.cc, from transformers 5.26.

    qwen4_image_fixtures.py <Qwen4 snapshot dir> [tests/vision/fixtures]

Run once with a venv that has transformers 5.26.x, torch, torchvision and pillow (the Qwen4 reference venv; the
b70-oracle image carries 5.24, which has no Qwen4); the output is committed. <snapshot dir> holds the checkpoint's
preprocessor_config.json (Qwen2VLImageProcessorFast: patch 16, temporal patch 2, merge 2, mean/std 0.5, size
shortest_edge 65536 / longest_edge 16777216), which is copied beside the fixtures.

Every expected number is the image processor's own, on the picture transformers' `load_image` returns for the encoded
bytes (PIL open, exif_transpose, convert("RGB"): what the processor reads when it is given a base64 string or a data
URL). Two pictures are the server's instead of load_image's: a 16-bit gray PNG, which PIL opens as I;16 and clips at
255 on the way to RGB (a white page), keeps each sample's high byte, as PIL does for every other 16-bit PNG; and a
picture PIL opens as RGBA is composited onto white, as vLLM's loader does, where convert("RGB") drops its alpha (see
`load`).

  smart_resize.csv   transformers' smart_resize on a sweep of sizes and pixel limits, near the factor's rounding halves
                     and the limits, plus random sizes: `height width factor min max -> height width`, or `-> error`
  cases.json         one entry per image: the input file (PNG in every colour type and bit depth PIL reads, interlaced,
                     with tRNS, with an eXIf orientation; JPEG as 4:4:4 / 4:2:2 / 4:2:0, gray, progressive, CMYK and
                     with each EXIF orientation; WebP lossy and lossless, with alpha and with an EXIF orientation; GIF;
                     BMP), the processor config it ran under (the real one, or small
                     pixel limits so the arrays stay small), image_grid_thw, the sha256 of the float32 pixel_values and of
                     their bf16 rounding (what the model's `pixel_values.type(bfloat16)` gives), the image digest the
                     engine keys its prefix cache with, and the sha256 of the decoded RGB bytes
  <name>.bf16        the bf16 patches [grid_h * grid_w][1536] as little-endian words (every patch up to 16
                     patches), or <name>.rows: every 16th patch and the last, listed in cases.json
  <name>.rgb         the decoded RGB bytes (JPEG, where the engine's decode differs from libjpeg-turbo's by a few levels
                     and the test compares within a stated tolerance)
  webp_animated.webp two frames, which the engine refuses (not a case)
"""
import base64
import hashlib
import io
import json
import os
import random
import shutil
import struct
import sys
import warnings
import zlib

_HERE = os.path.dirname(os.path.abspath(__file__))
# this directory's tokenize.py would shadow the standard library's
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import numpy as np  # noqa: E402
import PIL  # noqa: E402
import PIL.Image as Image  # noqa: E402
import PIL.ImageDraw as ImageDraw  # noqa: E402
import PIL.ImageOps as ImageOps  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoImageProcessor  # noqa: E402
from transformers.image_transforms import convert_to_rgb  # noqa: E402
from transformers.image_utils import load_image  # noqa: E402
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize  # noqa: E402

if not transformers.__version__.startswith("5.26."):
    sys.exit(f"transformers {transformers.__version__}: these fixtures are from the 5.26 release line (the first with Qwen4)")
warnings.filterwarnings("ignore")

if len(sys.argv) < 2:
    sys.exit(__doc__)
SNAPSHOT = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_HERE, "../../tests/vision/fixtures")
os.makedirs(OUT, exist_ok=True)
for name in os.listdir(OUT):
    os.remove(os.path.join(OUT, name))
shutil.copy(os.path.join(SNAPSHOT, "preprocessor_config.json"), os.path.join(OUT, "preprocessor_config.json"))
processor = AutoImageProcessor.from_pretrained(SNAPSHOT)
assert type(processor).__name__ == "Qwen2VLImageProcessor" and processor.backend == "torchvision", type(processor)
FACTOR = processor.patch_size * processor.merge_size
DEFAULT = {"min_pixels": 65536, "max_pixels": 16777216}


# ---------------------------------------------------------------------------------------------------------------- PNG
# PIL cannot write 16-bit colour, interlaced or low-depth gray/palette PNG, so these are written here.
def _chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def write_png(samples, ctype, depth, plte=None, trns=None, interlace=False, exif=None):
    """samples: [h][w][channels] ints (uint8 or uint16 values; for depth < 8 the raw 0..2^depth-1 index/gray value).
    Every row uses the filter type row % 5 (none, sub, up, average, paeth)."""
    h, w, nc = samples.shape
    bpp = max(1, nc * depth // 8)

    def pack(row):
        if depth == 16:
            return row.astype(">u2").tobytes()
        if depth == 8:
            return row.astype(np.uint8).tobytes()
        flat = row.reshape(-1)
        per = 8 // depth
        flat = np.concatenate([flat, np.zeros((-len(flat)) % per, flat.dtype)]).astype(np.uint8).reshape(-1, per)
        out = np.zeros(len(flat), np.uint8)
        for i in range(per):
            out |= flat[:, i] << (8 - depth * (i + 1))
        return out.tobytes()

    def filtered(sub):
        out, prev = bytearray(), None
        for y in range(sub.shape[0]):
            cur = np.frombuffer(pack(sub[y]), np.uint8).astype(np.int32)
            up_row = np.zeros_like(cur) if prev is None else prev
            f = y % 5
            enc = np.zeros_like(cur)
            for i in range(len(cur)):
                left = cur[i - bpp] if i >= bpp else 0
                up = up_row[i]
                ul = up_row[i - bpp] if i >= bpp else 0
                if f == 0:
                    pred = 0
                elif f == 1:
                    pred = left
                elif f == 2:
                    pred = up
                elif f == 3:
                    pred = (left + up) // 2
                else:
                    p = left + up - ul
                    pa, pb, pc = abs(p - left), abs(p - up), abs(p - ul)
                    pred = left if pa <= pb and pa <= pc else (up if pb <= pc else ul)
                enc[i] = (cur[i] - pred) & 255
            out.append(f)
            out += enc.astype(np.uint8).tobytes()
            prev = cur
        return bytes(out)

    if interlace:
        raw = b""
        for x0, y0, dx, dy in [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]:
            sub = samples[y0::dy, x0::dx]
            if sub.shape[0] and sub.shape[1]:
                raw += filtered(sub)
    else:
        raw = filtered(samples)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, int(interlace)))
    if exif:
        png += _chunk(b"eXIf", exif)
    if plte is not None:
        png += _chunk(b"PLTE", bytes(plte))
    if trns is not None:
        png += _chunk(b"tRNS", bytes(trns))
    return png + _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b"")


# ---------------------------------------------------------------------------------------------------------------- pictures
def scene(w, h, seed):
    """A smooth colour field with shapes, text and a little noise: edges and flat areas, like a screenshot or a photo."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    field = np.stack([xx * 255 // max(w - 1, 1), yy * 255 // max(h - 1, 1), (xx * 3 + yy * 2) % 256], -1)
    im = Image.fromarray(np.clip(field + rng.integers(-6, 7, field.shape), 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(im)
    for _ in range(6):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = x0 + int(rng.integers(4, max(5, w // 2))), y0 + int(rng.integers(4, max(5, h // 2)))
        draw.rectangle([x0, y0, x1, y1], fill=tuple(int(v) for v in rng.integers(0, 256, 3)))
        draw.ellipse([x0, y0, x1, y1], outline=tuple(int(v) for v in rng.integers(0, 256, 3)), width=2)
    draw.text((3, 3), "b70 vision", fill=(255, 255, 255))
    return im


def samples(w, h, channels, depth, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << depth, (h, w, channels)).astype(np.uint16 if depth == 16 else np.uint8)


def smooth_samples(w, h, channels, depth, seed):
    """Gradients with a little noise, so the pictures resample into something that is not noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    planes = [((xx * (c + 2) + yy * (c + 1)) * ((1 << depth) - 1) // (w * (c + 2) + h * (c + 1))) for c in range(channels)]
    s = np.stack(planes, -1) + rng.integers(-2, 3, (h, w, channels))
    return np.clip(s, 0, (1 << depth) - 1).astype(np.uint16 if depth == 16 else np.uint8)


def jpeg(im, **kw):
    b = io.BytesIO()
    im.save(b, "JPEG", **kw)
    return b.getvalue()


def exif_bytes(orientation):
    ex = Image.Exif()
    ex[0x0112] = orientation
    return ex


def webp(im, **kw):
    b = io.BytesIO()
    im.save(b, "WEBP", **kw)
    return b.getvalue()


def exif_prefixed(data):
    """The WebP with its EXIF chunk's body behind the "Exif\\0\\0" prefix some writers keep (PIL's writer drops it)."""
    o = data.index(b"EXIF")
    n = struct.unpack("<I", data[o + 4:o + 8])[0]
    body = b"Exif\x00\x00" + data[o + 8:o + 8 + n]
    chunk = b"EXIF" + struct.pack("<I", len(body)) + body + b"\x00" * (len(body) & 1)
    out = data[:o] + chunk + data[o + 8 + n + (n & 1):]
    return out[:4] + struct.pack("<I", len(out) - 8) + out[8:]


# (name, format, bytes, config key, jpeg flag). The default config is the checkpoint's; "small" keeps the arrays
# small: SMALL is 1024..4096 pixels (4 to 16 patches), TINY up to 8 patches, MICRO exactly 32 x 32 (4 patches).
SMALL = {"min_pixels": 1024, "max_pixels": 4096}
TINY = {"min_pixels": 1024, "max_pixels": 2048}
MICRO = {"min_pixels": 1024, "max_pixels": 1024}
cases = []


def add(name, fmt, data, config=TINY):
    cases.append((name, fmt, data, config))


rgb = scene(90, 60, 1)
b = io.BytesIO(); rgb.save(b, "PNG"); add("rgb_up_default_limits", "png", b.getvalue(), DEFAULT)
b = io.BytesIO(); scene(20, 30, 2).save(b, "PNG"); add("rgb_up_to_min", "png", b.getvalue(), {"min_pixels": 4096, "max_pixels": 16384})
b = io.BytesIO(); scene(200, 120, 3).save(b, "PNG"); add("rgb_down_past_max", "png", b.getvalue(), SMALL)
b = io.BytesIO(); scene(77, 45, 4).save(b, "PNG"); add("rgb_77x45", "png", b.getvalue(), SMALL)
b = io.BytesIO(); scene(64, 64, 5).save(b, "PNG"); add("rgb_64x64_no_resize", "png", b.getvalue(), SMALL)
b = io.BytesIO(); scene(64, 100, 6).save(b, "PNG"); add("rgb_64x100_height_only", "png", b.getvalue(), SMALL)
# a small picture under --vision-min-pixels 524288 (vLLM's mm-processor-kwargs min_pixels): 2,048 patches, 512 tokens
b = io.BytesIO(); scene(512, 208, 7).save(b, "PNG"); add("rgb_512x208_min_524288", "png", b.getvalue(), {"min_pixels": 524288, "max_pixels": 4194304})
b = io.BytesIO(); scene(100, 64, 7).save(b, "PNG"); add("rgb_100x64_width_only", "png", b.getvalue(), SMALL)
b = io.BytesIO(); scene(400, 3, 8).save(b, "PNG"); add("rgb_400x3_extreme_aspect", "png", b.getvalue(), SMALL)
b = io.BytesIO(); scene(3, 600, 9).save(b, "PNG"); add("rgb_3x600_extreme_aspect", "png", b.getvalue(), SMALL)
b = io.BytesIO(); scene(3, 601, 10).save(b, "PNG"); add("rgb_3x601_over_200", "png", b.getvalue(), SMALL)
b = io.BytesIO(); Image.fromarray(samples(70, 50, 3, 8, 11)).save(b, "PNG"); add("rgb_noise", "png", b.getvalue(), MICRO)
b = io.BytesIO(); Image.fromarray(smooth_samples(80, 48, 4, 8, 12), "RGBA").save(b, "PNG")
add("rgba_alpha_ramp", "png", b.getvalue(), MICRO)
alpha = np.zeros((48, 80, 4), np.uint8); alpha[..., :3] = np.asarray(scene(80, 48, 13)); alpha[..., 3] = (np.arange(80) * 255 // 79)[None]
alpha[:12, :, 3] = 0
b = io.BytesIO(); Image.fromarray(alpha, "RGBA").save(b, "PNG"); add("rgba_transparent_band", "png", b.getvalue(), MICRO)
add("gray8", "png", write_png(smooth_samples(70, 50, 1, 8, 14), 0, 8), MICRO)
add("gray_alpha8", "png", write_png(smooth_samples(70, 50, 2, 8, 15), 4, 8), MICRO)
pal = np.random.default_rng(16).integers(0, 256, 48, dtype=np.uint8)
idx = (np.arange(70)[None, :] // 5 + np.arange(50)[:, None] // 4) % 16
add("palette8", "png", write_png(idx[..., None].astype(np.uint8), 3, 8, plte=pal), MICRO)
add("palette8_trns", "png", write_png(idx[..., None].astype(np.uint8), 3, 8, plte=pal, trns=[0, 255, 128, 0, 77]), MICRO)
# A transparency key (tRNS of gray / RGB / a one-entry palette, a GIF's transparent index) survives load_image's
# convert("RGB") as an RGB colour, and the processor then paints every pixel of that colour white.
add("gray_trns", "png", write_png(smooth_samples(70, 50, 1, 8, 17), 0, 8, trns=[0, 5]), MICRO)
keyed = smooth_samples(70, 50, 3, 8, 18)
keyed[10:30, 20:50] = (30, 60, 90)
add("rgb_trns", "png", write_png(keyed, 2, 8, trns=[0, 30, 0, 60, 0, 90]), MICRO)
keyed16 = smooth_samples(70, 50, 3, 16, 32)
keyed16[10:30, 20:50] = (0x4D00 + 7, 0x4D00 + 9, 0x4D00 + 200)
add("rgb16_trns_low_byte_key", "png", write_png(keyed16, 2, 16, trns=[0, 0x4D, 0, 0x4D, 0, 0x4D]), MICRO)
add("rgb16_trns_no_match", "png", write_png(keyed16, 2, 16, trns=[0x4D, 0, 0x4D, 0, 0x4D, 0]), MICRO)
add("gray16_trns", "png", write_png(smooth_samples(70, 50, 1, 16, 33), 0, 16, trns=[0, 5]), MICRO)
add("gray2_trns_zero", "png", write_png(samples(70, 50, 1, 2, 34), 0, 2, trns=[0, 0]), MICRO)
add("gray4_trns_zero", "png", write_png(samples(70, 50, 1, 4, 35), 0, 4, trns=[0, 0]), MICRO)
simple_pal = [200, 10, 10, 10, 200, 10, 10, 10, 200, 200, 10, 10, 90, 90, 90, 250, 250, 20, 5, 5, 5, 128, 128, 128]
sp_idx = ((np.arange(70)[None, :] // 6 + np.arange(50)[:, None] // 5) % 8)[..., None].astype(np.uint8)
add("palette_one_transparent_index", "png", write_png(sp_idx, 3, 8, plte=simple_pal, trns=[255, 255, 0, 255]), MICRO)
add("palette_one_transparent_index_twin_colour", "png", write_png(sp_idx, 3, 8, plte=simple_pal, trns=[0]), MICRO)
# 16-bit gray keeps its high byte (load_image's picture would be white past 255): a gradient, and samples under 256,
# which come out black
add("gray16", "png", write_png(smooth_samples(70, 50, 1, 16, 19), 0, 16), MICRO)
add("gray16_small_values", "png", write_png(samples(70, 50, 1, 8, 20).astype(np.uint16), 0, 16), MICRO)
add("gray_alpha16", "png", write_png(smooth_samples(70, 50, 2, 16, 21), 4, 16), MICRO)
add("rgb16", "png", write_png(smooth_samples(70, 50, 3, 16, 22), 2, 16), MICRO)
add("rgba16", "png", write_png(smooth_samples(70, 50, 4, 16, 23), 6, 16), MICRO)
add("gray1", "png", write_png(samples(70, 50, 1, 1, 24), 0, 1), MICRO)
add("gray2", "png", write_png(samples(70, 50, 1, 2, 25), 0, 2), MICRO)
add("gray4", "png", write_png(samples(70, 50, 1, 4, 26), 0, 4), MICRO)
add("palette1", "png", write_png(samples(70, 50, 1, 1, 27), 3, 1, plte=[255, 0, 0, 0, 0, 255]), MICRO)
add("palette4", "png", write_png((idx % 16)[..., None].astype(np.uint8), 3, 4, plte=pal), MICRO)
add("rgb_interlaced", "png", write_png(smooth_samples(70, 50, 3, 8, 28), 2, 8, interlace=True), MICRO)
add("rgb16_interlaced", "png", write_png(smooth_samples(33, 21, 3, 16, 29), 2, 16, interlace=True), MICRO)
add("rgba_interlaced", "png", write_png(smooth_samples(37, 29, 4, 8, 30), 6, 8, interlace=True), MICRO)
for o in (3, 6, 8):
    b = io.BytesIO(); scene(64, 32, 31).save(b, "PNG", exif=exif_bytes(o)); add(f"png_exif_orientation_{o}", "png", b.getvalue(), TINY)

s = scene(96, 64, 40)
add("jpeg_420", "jpeg", jpeg(s, quality=85, subsampling=2), SMALL)
add("jpeg_444", "jpeg", jpeg(s, quality=85, subsampling=0), MICRO)
add("jpeg_422", "jpeg", jpeg(s, quality=85, subsampling=1), MICRO)
add("jpeg_progressive_420", "jpeg", jpeg(scene(97, 65, 41), quality=90, progressive=True, subsampling=2), SMALL)
add("jpeg_gray", "jpeg", jpeg(s.convert("L"), quality=85), MICRO)
add("jpeg_cmyk", "jpeg", jpeg(s.convert("CMYK"), quality=85), MICRO)
add("jpeg_optimized_q30", "jpeg", jpeg(s, quality=30, optimize=True), MICRO)
for o in range(1, 9):
    add(f"jpeg_exif_orientation_{o}", "jpeg", jpeg(scene(64, 32, 42), quality=92, exif=exif_bytes(o).tobytes()), TINY)
# WebP: lossy (odd sizes reach the chroma upsampler's last row and column), lossless, each with an alpha channel that
# convert("RGB") drops (lossless keeps the colour under transparent pixels: exact), and EXIF orientations
add("webp_lossy", "webp", webp(s, quality=80), SMALL)
add("webp_lossy_77x45", "webp", webp(scene(77, 45, 43), quality=90), MICRO)
add("webp_lossy_alpha", "webp", webp(Image.fromarray(alpha, "RGBA"), quality=80), MICRO)
add("webp_lossless", "webp", webp(s, lossless=True), SMALL)
add("webp_lossless_alpha", "webp", webp(Image.fromarray(alpha, "RGBA"), lossless=True, exact=True), MICRO)
add("webp_exif_orientation_6", "webp", webp(scene(64, 32, 44), quality=90, exif=exif_bytes(6)), TINY)
add("webp_exif_prefixed_orientation_8", "webp",
    exif_prefixed(webp(scene(64, 32, 45), quality=90, exif=exif_bytes(8))), TINY)
b = io.BytesIO(); s.save(b, "GIF"); add("gif", "gif", b.getvalue(), MICRO)
q = s.quantize(16)
b = io.BytesIO(); q.save(b, "GIF", transparency=3); add("gif_transparent_index", "gif", b.getvalue(), MICRO)
twin = q.copy(); pal16 = twin.getpalette(); pal16[3 * 5:3 * 5 + 3] = pal16[3 * 3:3 * 3 + 3]; twin.putpalette(pal16)
b = io.BytesIO(); twin.save(b, "GIF", transparency=3); add("gif_transparent_index_twin_colour", "gif", b.getvalue(), MICRO)
b = io.BytesIO(); s.save(b, "BMP"); add("bmp24", "bmp", b.getvalue(), MICRO)
b = io.BytesIO(); s.convert("RGBA").save(b, "BMP"); add("bmp32", "bmp", b.getvalue(), MICRO)
b = io.BytesIO(); s.quantize(16).save(b, "BMP"); add("bmp_palette8", "bmp", b.getvalue(), MICRO)


# ---------------------------------------------------------------------------------------------------------------- run
def sha(b):
    return hashlib.sha256(b).hexdigest()


def load(data):
    """load_image's picture of the encoded bytes, but a 16-bit gray PNG keeps each sample's high byte, and a picture PIL
    opens as RGBA is composited onto white as vLLM's loader does (its rgba_to_rgb) before the processor reads it."""
    picture = load_image(base64.b64encode(data).decode())
    with Image.open(io.BytesIO(data)) as raw:
        if raw.mode.startswith("I;16"):
            high = np.asarray(ImageOps.exif_transpose(raw)).astype(np.uint16) >> 8
            picture = Image.fromarray(high.astype(np.uint8), "L").convert("RGB")
        if raw.mode == "RGBA":
            rgba = ImageOps.exif_transpose(raw)
            picture = Image.new("RGB", rgba.size, (255, 255, 255))
            picture.paste(rgba, mask=rgba.split()[3])
    return picture


def digest(grid, bf16_bytes):
    """The grid, then the sha256 of each 1 MiB chunk of the bf16 patches."""
    chunks = [hashlib.sha256(bf16_bytes[i:i + (1 << 20)]).digest() for i in range(0, len(bf16_bytes), 1 << 20)]
    return sha(struct.pack("<3I", *grid) + b"".join(chunks))


EXT = {"png": "png", "jpeg": "jpg", "gif": "gif", "bmp": "bmp", "webp": "webp"}
out_cases = []
for name, fmt, data, config in cases:
    with open(os.path.join(OUT, f"{name}.{EXT[fmt]}"), "wb") as f:
        f.write(data)
    entry = {"name": name, "file": f"{name}.{EXT[fmt]}", "format": fmt, "config": config}
    picture = load(data)
    # what the processor reads: load_image's picture through its own convert_to_rgb (which paints a transparency key white)
    rgb_bytes = convert_to_rgb(picture, return_numpy=True).tobytes()
    entry.update(width=picture.width, height=picture.height, rgb_sha256=sha(rgb_bytes))
    size = {"shortest_edge": config["min_pixels"], "longest_edge": config["max_pixels"]}
    try:
        out = processor(images=picture, size=size, return_tensors="pt")
    except ValueError as e:
        assert "aspect ratio" in str(e), e
        entry["error"] = "aspect ratio"
        out_cases.append(entry)
        continue
    pv = out["pixel_values"]
    assert pv.dtype == torch.float32
    grid = out["image_grid_thw"][0].tolist()
    assert pv.shape == (grid[0] * grid[1] * grid[2], 1536), pv.shape
    bf = pv.to(torch.bfloat16).view(torch.int16).numpy().view("<u2")
    f32 = pv.contiguous().numpy()
    bf_bytes = bf.tobytes()
    entry.update(grid_thw=grid, tokens=grid[0] * grid[1] * grid[2] // 4, f32_sha256=sha(f32.tobytes()),
                 bf16_sha256=sha(bf_bytes), digest=digest(grid, bf_bytes))
    patches = bf.reshape(-1, 1536)
    if len(patches) <= 16:
        with open(os.path.join(OUT, f"{name}.bf16"), "wb") as f:
            f.write(bf_bytes)
        entry["bf16_file"] = f"{name}.bf16"
    else:
        rows = sorted(set(range(0, len(patches), 16)) | {len(patches) - 1})
        with open(os.path.join(OUT, f"{name}.rows"), "wb") as f:
            f.write(patches[rows].tobytes())
        entry["rows_file"] = f"{name}.rows"
        entry["rows"] = rows
    if fmt == "jpeg":
        with open(os.path.join(OUT, f"{name}.rgb"), "wb") as f:
            f.write(rgb_bytes)
        entry["rgb_file"] = f"{name}.rgb"
    out_cases.append(entry)

frames = [scene(48, 32, 46), scene(48, 32, 47)]
b = io.BytesIO(); frames[0].save(b, "WEBP", save_all=True, append_images=frames[1:], duration=100)
with open(os.path.join(OUT, "webp_animated.webp"), "wb") as f:
    f.write(b.getvalue())

with open(os.path.join(OUT, "cases.json"), "w") as f:
    json.dump({"transformers": transformers.__version__, "torch": torch.__version__, "pillow": PIL.__version__,
               "cases": out_cases}, f, indent=1)
    f.write("\n")


# ---------------------------------------------------------------------------------------------------------------- smart_resize
def halves(limit_edge):
    """Sizes where height / 32 sits at a rounding half or just beside it, and around a limit's square root."""
    return [32 * k + d for k in (0, 1, 2, 3, 7, 31, limit_edge // 32) for d in (-17, -16, -15, -1, 0, 1, 15, 16, 17) if 32 * k + d >= 1]


random.seed(7)
rows = []
limits = [(65536, 16777216), (1024, 4096), (1024, 2048), (4096, 16384), (16384, 16384), (65536, 65536),
          (524288, 4194304), (524288, 524288)]   # the last two: --vision-min-pixels 524288 at the default max, and at it
for mn, mx in limits:
    edges = sorted(set(halves(int(mx ** 0.5)) + halves(int(mn ** 0.5)) + [1, 2, 3, 31, 33, 4095, 4096, 4097]))
    for h in edges:
        for w in edges[::5] + [h, h + 1, 2 * h]:
            rows.append((h, w, FACTOR, mn, mx))
    for _ in range(120):
        h, w = random.randint(1, 9000), random.randint(1, 9000)
        rows.append((h, w, FACTOR, mn, mx))
    for _ in range(40):  # pixel counts right at a limit
        h = random.randint(8, 3000)
        w = max(1, mx // h + random.randint(-2, 2))
        rows.append((h, w, FACTOR, mn, mx))
        w = max(1, mn // h + random.randint(-2, 2))
        rows.append((h, w, FACTOR, mn, mx))
rows = sorted(set(rows))
with open(os.path.join(OUT, "smart_resize.csv"), "w") as f:
    for h, w, fac, mn, mx in rows:
        try:
            r = smart_resize(h, w, factor=fac, min_pixels=mn, max_pixels=mx)
            f.write(f"{h} {w} {fac} {mn} {mx} -> {r[0]} {r[1]}\n")
        except ValueError:
            f.write(f"{h} {w} {fac} {mn} {mx} -> error\n")
total = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
print(f"{len(out_cases)} images, {len(rows)} smart_resize rows, {total / 1024:.0f} KiB in {OUT}")
