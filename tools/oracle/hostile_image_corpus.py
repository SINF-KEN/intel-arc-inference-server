#!/usr/bin/env python3
"""the hostile image corpus for tests/vision/hostile_image_test.cc.

    hostile_image_corpus.py [tests/vision/hostile]

Every file is made here, from nothing (no photograph, nothing downloaded): PIL (any recent release) writes the JPEG,
GIF and WebP files, and the PNG and BMP files are written byte by byte so a header can lie. The output is committed.

  cases.json   one entry per file: `expect` is "ok" (decodes) or a phrase the refusal holds; `peak` marks the large
               pictures whose decode the test runs in a child process to read its peak resident memory against what the
               server charges for it (vision::ImageInfo::peak_bytes)
  <name>.*     the files: truncated and lying headers, huge dimensions, a deflate bomb, CMYK, 16-bit, palette,
               animated GIF and WebP, EXIF orientations and the large flat pictures of every decode path
"""
import io
import json
import os
import struct
import sys
import zlib

from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                           "../../tests/vision/hostile")
os.makedirs(OUT, exist_ok=True)
for name in os.listdir(OUT):
    os.remove(os.path.join(OUT, name))
cases = []


def add(name, ext, data, expect, peak=False, about=""):
    with open(os.path.join(OUT, f"{name}.{ext}"), "wb") as f:
        f.write(data)
    entry = {"file": f"{name}.{ext}", "expect": expect, "about": about}
    if peak:
        entry["peak"] = True
    cases.append(entry)


# ---------------------------------------------------------------------------------------------------------------- PNG
def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def png(w, h, depth, color, raw, plte=b"", trns=b""):
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, color, 0, 0, 0))
    if plte:
        out += chunk(b"PLTE", plte)
    if trns:
        out += chunk(b"tRNS", trns)
    return out + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def flat_rows(w, h, bytes_per_pixel):
    """h rows of filter byte 0 and w zero pixels: a flat picture, the raw stream its header implies"""
    return (b"\0" + b"\0" * (w * bytes_per_pixel)) * h


BIG = 2048   # the large pictures: 4.2 MP, enough that the decode's own buffers dwarf the process's noise

add("png_deflate_bomb", "png", png(1, 1, 8, 2, b"\0" * 2_000_000), "output buffer limit",
    about="1x1 RGB whose IDAT inflates to 2 MB of zeros: the 4 bytes its header implies and 1,999,996 more")
add("png_surplus_row", "png", png(16, 16, 8, 2, flat_rows(16, 17, 3)), "output buffer limit",
    about="16x16 RGB whose stream holds a 17th row")
add("png_short_stream", "png", png(16, 16, 8, 2, flat_rows(16, 15, 3)), "PNG image cannot be decoded",
    about="16x16 RGB whose stream holds 15 rows")
add("png_ok_rgb", "png", png(16, 16, 8, 2, flat_rows(16, 16, 3)), "ok", about="the two above, whole")
full = png(64, 64, 8, 2, b"".join(b"\0" + bytes((x * 7 + y * 13) % 256 for x in range(192)) for y in range(64)))
add("png_truncated", "png", full[: len(full) // 2], "PNG image cannot be decoded", about="cut inside its IDAT")
add("png_lying_size", "png", png(9000, 9000, 8, 2, flat_rows(4, 4, 3))[:400], "truncated or corrupt",
    about="IHDR claims 9000x9000 in a 400-byte file")
add("png_huge_dims", "png", png(100000, 100000, 1, 0, b"")[:60], "megapixels", about="IHDR claims 100000x100000")
add("png_zero_width", "png", png(0, 16, 8, 2, b""), "PNG image cannot be decoded", about="IHDR width 0")
add("png_bad_depth", "png", png(16, 16, 7, 2, flat_rows(16, 16, 3)), "PNG image cannot be decoded",
    about="bit depth 7")
add("png_palette", "png", png(16, 16, 8, 3, flat_rows(16, 16, 1), plte=b"\x10\x20\x30" * 4), "ok",
    about="8-bit palette")
add("png_palette_index_past_plte", "png", png(16, 16, 8, 3, (b"\0" + b"\x09" * 16) * 16, plte=b"\x10\x20\x30" * 4),
    "ok", about="indices past a 4-colour palette (stb reads them as black, as PIL does)")
add("png_rgb16", "png", png(BIG, BIG, 16, 2, flat_rows(BIG, BIG, 6)), "ok", peak=True, about="16-bit RGB")
add("png_rgba16", "png", png(BIG, BIG, 16, 6, flat_rows(BIG, BIG, 8)), "ok", peak=True,
    about="16-bit RGBA: the largest PNG decode, 8 bytes a pixel inflated and 8 expanded")
add("png_gray16", "png", png(BIG, BIG, 16, 0, flat_rows(BIG, BIG, 2)), "ok", peak=True, about="16-bit gray")
add("png_rgba8", "png", png(BIG, BIG, 8, 6, flat_rows(BIG, BIG, 4)), "ok", peak=True, about="8-bit RGBA")
add("png_rgb8", "png", png(BIG, BIG, 8, 2, flat_rows(BIG, BIG, 3)), "ok", peak=True, about="8-bit RGB")
add("png_palette_trns", "png",
    png(BIG, BIG, 8, 3, flat_rows(BIG, BIG, 1), plte=b"\x10\x20\x30\x40\x50\x60", trns=b"\x00\xff"), "ok", peak=True,
    about="8-bit palette with a transparent index")
exif6 = b"MM\0\x2a\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0"   # TIFF, IFD0: orientation 6
rotated = png(BIG, BIG // 2, 8, 2, flat_rows(BIG, BIG // 2, 3))
rotated = rotated[:33] + chunk(b"eXIf", exif6) + rotated[33:]
add("png_rgb8_exif6", "png", rotated, "ok", peak=True, about="8-bit RGB with EXIF orientation 6: the rotation's copy")


# ---------------------------------------------------------------------------------------------------------------- JPEG
def jpeg(im, **kw):
    b = io.BytesIO()
    im.save(b, "JPEG", **kw)
    return b.getvalue()


gray_big = Image.new("RGB", (BIG, BIG), (90, 120, 150))
add("jpeg_baseline", "jpg", jpeg(gray_big, quality=90), "ok", peak=True, about="baseline 4:2:0")
add("jpeg_baseline_444", "jpg", jpeg(gray_big, quality=90, subsampling=0), "ok", peak=True, about="baseline 4:4:4")
add("jpeg_progressive", "jpg", jpeg(gray_big, quality=90, progressive=True), "ok", peak=True,
    about="progressive 4:2:0: every coefficient kept until the last scan")
add("jpeg_progressive_444", "jpg", jpeg(gray_big, quality=90, progressive=True, subsampling=0), "ok", peak=True,
    about="progressive 4:4:4: the most coefficients a JPEG keeps")
add("jpeg_cmyk", "jpg", jpeg(Image.new("CMYK", (BIG, BIG), (10, 20, 30, 40)), quality=90), "ok", peak=True,
    about="CMYK (Adobe)")
add("jpeg_exif6", "jpg", jpeg(Image.new("RGB", (BIG, BIG // 2), (90, 120, 150)), quality=90,
                              exif=b"Exif\0\0" + exif6), "ok", peak=True, about="EXIF orientation 6")
small = jpeg(Image.new("RGB", (64, 64), (90, 120, 150)), quality=90)
add("jpeg_truncated", "jpg", small[: len(small) - 40], "truncated", about="cut before its end-of-image marker")
sof = small.index(b"\xff\xc0")
add("jpeg_lying_size", "jpg", small[: sof + 5] + struct.pack(">HH", 60000, 60000) + small[sof + 9:],
    "megapixels", about="SOF claims 60000x60000")
add("jpeg_lying_size_small", "jpg", small[: sof + 5] + struct.pack(">HH", 4000, 4000) + small[sof + 9:],
    "truncated or corrupt", about="SOF claims 4000x4000 in a 700-byte file")
add("jpeg_no_sof", "jpg", small[:2] + b"\xff\xd9", "JPEG image cannot be decoded", about="SOI then EOI")


# ---------------------------------------------------------------------------------------------------------------- GIF
def gif(frames, **kw):
    b = io.BytesIO()
    frames[0].save(b, "GIF", save_all=len(frames) > 1, append_images=frames[1:], **kw)
    return b.getvalue()


pal = Image.new("P", (BIG, BIG), 1)
pal.putpalette([0, 0, 0, 200, 100, 50] + [0] * 762)
add("gif_big", "gif", gif([pal]), "ok", peak=True, about="one flat frame")
add("gif_big_transparent", "gif", gif([pal], transparency=0), "ok", peak=True,
    about="a transparent index: the second decode for the transparent pixels")
frames = [Image.new("P", (64, 48), i) for i in (1, 2, 3)]
for f in frames:
    f.putpalette([0, 0, 0, 200, 100, 50, 10, 20, 30, 40, 50, 60] + [0] * 756)
add("gif_animated", "gif", gif(frames, duration=100, loop=0), "ok", about="three frames: the first is read")
g = gif([frames[0]])
add("gif_truncated", "gif", g[: len(g) // 2], "GIF image is truncated", about="cut inside its image data")
add("gif_lying_size", "gif", g[:6] + struct.pack("<HH", 9000, 9000) + g[10:], "truncated or corrupt",
    about="the screen descriptor claims 9000x9000")
add("gif_huge_dims", "gif", g[:6] + struct.pack("<HH", 65535, 65535) + g[10:], "megapixels",
    about="the screen descriptor claims 65535x65535")


# ---------------------------------------------------------------------------------------------------------------- WebP
def webp(frames, **kw):
    b = io.BytesIO()
    frames[0].save(b, "WEBP", save_all=len(frames) > 1, append_images=frames[1:], **kw)
    return b.getvalue()


rgb_frames = [Image.new("RGB", (64, 48), c) for c in ((10, 20, 30), (200, 100, 50))]
add("webp_animated", "webp", webp(rgb_frames, duration=100), "animated", about="two frames")
w = webp([rgb_frames[0]], lossless=True)
add("webp_truncated", "webp", w[: len(w) // 2], "WebP image cannot be decoded", about="cut inside its bitstream")
# a picture libwebp cannot code as one colour: its decode keeps what a real picture's does
fractal = Image.effect_mandelbrot((BIG, BIG), (-2, -1.5, 1, 1.5), 100).convert("RGB")
fractal_alpha = fractal.convert("RGBA")
fractal_alpha.putalpha(fractal.convert("L"))
add("webp_lossy", "webp", webp([fractal], quality=80), "ok", peak=True, about="lossy")
add("webp_lossy_alpha", "webp", webp([fractal_alpha.resize((BIG // 2, BIG // 2))], quality=80), "ok", peak=True,
    about="lossy with alpha")
add("webp_lossless", "webp", webp([fractal], lossless=True), "ok", peak=True, about="lossless")
add("webp_lossless_alpha", "webp", webp([fractal_alpha], lossless=True), "ok", peak=True, about="lossless with alpha")


# ---------------------------------------------------------------------------------------------------------------- BMP
def bmp(w, h, bpp, pixels):
    stride = (w * bpp // 8 + 3) & ~3
    head = b"BM" + struct.pack("<IHHI", 54 + len(pixels), 0, 0, 54)
    return head + struct.pack("<IiiHHIIiiII", 40, w, h, 1, bpp, 0, (stride * abs(h)) & 0xFFFFFFFF, 2835, 2835, 0, 0) + pixels


add("bmp_lying_size", "bmp", bmp(9000, 9000, 24, b"\0" * 64), "truncated or corrupt",
    about="claims 9000x9000 in 118 bytes")
add("bmp_huge_dims", "bmp", bmp(200000, 200000, 24, b"\0" * 64), "megapixels", about="claims 200000x200000")
add("bmp_top_down", "bmp", bmp(16, -16, 24, b"\x40" * (48 * 16)), "BMP image has no pixels",
    about="a negative height (rows top down), which stb_image reads as no pixels")

with open(os.path.join(OUT, "cases.json"), "w") as f:
    json.dump({"cases": cases}, f, indent=1)
    f.write("\n")
total = sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT))
print(f"{len(cases)} files, {total / 1024:.0f} KiB in {OUT}")
