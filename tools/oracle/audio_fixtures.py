# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The host fixtures of src/audio (tests/audio/audio_decode_test.cc), small and synthetic (seeded tones, nothing
downloaded), committed under tests/audio/fixtures.

    python -m tools.oracle.audio_fixtures make [OUT]                 the clips (standard library and ffmpeg)
    python -m tools.oracle.audio_fixtures reference SNAPSHOT [OUT]   what d1's own code makes of them

`make` writes the WAV clips the reference reads: `mono3_16k.wav` (3 channels, 16 kHz) and `stereo_44k.wav` (44.1 kHz),
16-bit PCM, 0.05 s each; and the compressed clips with ffmpeg's encoders (libmp3lame, flac) from seeded tones:
MP3 at 44.1 kHz stereo CBR (an Info / LAME tag), 16 kHz mono VBR (MPEG-2, a Xing / LAME tag), 8 kHz mono (MPEG-2.5)
and 44.1 kHz mono without a tag; FLAC 16-bit mono and 24-bit stereo beside the WAV each was encoded from.
`codecs.json` holds each compressed clip's rate, channels and the frame count ffmpeg decodes (its gapless trim
applied), its source WAV (FLAC: the samples are those), and for one MP3 ffmpeg's decoded samples (`*.ffmpeg.f32`,
little-endian fp32, interleaved) for the largest difference.

`reference` (d1-Omni-2B's snapshot: its pinned d1 package, d1_ref.d1_package, needs torch and numpy) writes
`resample.json`: for each case its input - a clip of `make` read by d1's `media.read_audio`, or seeded fp32 samples
given as d1's decoded waveform ([channels][samples]) - and d1's `media.resampled` output at 16 kHz: mono at 44.1,
48, 22.05 and 8 kHz, stereo at 44.1 kHz, and 2, 3 and 5 channels at 16 kHz (the channel mean alone, bitwise);
and `mel.json`: d1's feature extractor's mel filters ([201][128], fp32 as it applies them), and for clips of 1, 399,
400, 401, 559, 560 and 4,800 seeded samples its frame and encoder token counts and its fp32 log-mel ([frames][128]).
"""

import argparse
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import wave

OUT = Path(__file__).resolve().parents[2] / "tests" / "audio" / "fixtures"


def f32(x):
    """`x` rounded to float32, as a Python float."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def tone(seconds, rate, channels, seed):
    """Interleaved samples in [-1, 1): a seeded tone a channel plus a little noise."""
    rng = random.Random(seed)
    n = round(seconds * rate)
    freqs = [rng.uniform(150, 3000) for _ in range(channels)]
    return [0.4 * math.sin(2 * math.pi * freqs[c] * i / rate) + 0.03 * rng.uniform(-1, 1)
            for i in range(n) for c in range(channels)]


def write_wav(path, samples, rate, channels, bits=16):
    scale = 2 ** (bits - 1)
    ints = [max(-scale, min(scale - 1, round(s * (scale - 1)))) for s in samples]
    pcm = b"".join(struct.pack("<h", v) if bits == 16 else struct.pack("<i", v)[:3] for v in ints)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(bits // 8)
        f.setframerate(rate)
        f.writeframes(pcm)


WAVS = {"mono3_16k.wav": (0.05, 16000, 3, 11), "stereo_44k.wav": (0.05, 44100, 2, 12)}


# compressed clip -> (source WAV: seconds, rate, channels, bits, seed), ffmpeg's encoder arguments
CODECS = {
    "tone_44k_stereo.mp3": (("tone_44k_stereo.wav", 1.0, 44100, 2, 16, 21), ["-c:a", "libmp3lame", "-b:a", "128k"]),
    "tone_16k_vbr.mp3": (("tone_16k.wav", 0.3, 16000, 1, 16, 22), ["-c:a", "libmp3lame", "-q:a", "4"]),
    "tone_8k.mp3": (("tone_8k.wav", 0.7, 8000, 1, 16, 23), ["-c:a", "libmp3lame", "-b:a", "16k"]),
    "tone_44k_no_tag.mp3": (("tone_44k.wav", 0.5, 44100, 1, 16, 24),
                            ["-c:a", "libmp3lame", "-b:a", "96k", "-write_xing", "0"]),
    "tone_16k.flac": (("tone_16k.wav", 0.3, 16000, 1, 16, 22), ["-c:a", "flac"]),
    "tone_48k_24bit.flac": (("tone_48k_24bit.wav", 0.25, 48000, 2, 24, 25), ["-c:a", "flac"]),
}
FFMPEG_SAMPLES = "tone_16k_vbr.mp3"   # its decoded samples are kept: the largest difference to dr_mp3's


def ffmpeg(*args, capture=False):
    run = subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, capture_output=capture)
    return run.stdout


def make(out):
    out.mkdir(parents=True, exist_ok=True)
    for name, (seconds, rate, channels, seed) in WAVS.items():
        write_wav(out / name, tone(seconds, rate, channels, seed), rate, channels)
        print(f"{name}: {seconds} s, {rate} Hz, {channels} channels")
    index = {}
    sources = set()
    with tempfile.TemporaryDirectory() as tmp:
        for name, ((source, seconds, rate, channels, bits, seed), encoder) in CODECS.items():
            flac = name.endswith(".flac")
            src = (out if flac else Path(tmp)) / source
            write_wav(src, tone(seconds, rate, channels, seed), rate, channels, bits)
            if flac:
                sources.add(source)
            ffmpeg("-i", str(src), *encoder, "-map_metadata", "-1", "-id3v2_version", "0", str(out / name))
            decoded = ffmpeg("-i", str(out / name), "-f", "f32le", "-c:a", "pcm_f32le", "-", capture=True)
            entry = {"rate": rate, "channels": channels, "frames": len(decoded) // (4 * channels),
                     "source_frames": round(seconds * rate)}
            if flac:
                entry["source"] = source
            if name == FFMPEG_SAMPLES:
                entry["ffmpeg"] = name + ".ffmpeg.f32"
                (out / entry["ffmpeg"]).write_bytes(decoded)
            index[name] = entry
            print(f"{name}: {rate} Hz x {channels}, {entry['frames']} frames as ffmpeg decodes it "
                  f"({entry['source_frames']} encoded)")
    (out / "codecs.json").write_text(json.dumps(index, indent=1) + "\n")


def waveform(seconds, rate, channels, seed):
    """Seeded fp32 samples as d1's decoded waveform: [channels][samples]."""
    rng = random.Random(seed)
    return [[f32(rng.uniform(-0.8, 0.8)) for _ in range(round(seconds * rate))] for _ in range(channels)]


def reference(snapshot, out):
    import numpy as np

    from tools.oracle.d1_ref import d1_package, model_of

    media = d1_package(model_of(snapshot)).media
    cases = []
    for name in WAVS:
        wave_, rate = media.read_audio(str(out / name), 16000)
        cases.append({"name": name, "wav": name, "rate": rate,
                      "output": media.resampled(wave_, rate, 16000).tolist()})
    for rate, channels, seed in ((44100, 1, 1), (48000, 1, 2), (22050, 1, 3), (8000, 1, 4), (44100, 2, 5),
                                 (16000, 2, 6), (16000, 3, 7), (16000, 5, 8)):
        samples = waveform(0.02, rate, channels, seed)
        given = np.asarray(samples, dtype=np.float32)
        cases.append({"name": f"{rate} Hz x {channels}", "rate": rate, "input": samples,
                      "output": media.resampled(given if channels > 1 else given[0], rate, 16000).tolist()})
    (out / "resample.json").write_text(json.dumps({"cases": cases}) + "\n")
    print(f"resample.json: {len(cases)} cases")

    from tools.oracle.d1_ref import feature_extractor

    fe = feature_extractor(d1_package(model_of(snapshot)))
    clips = []
    for n, seed in ((1, 31), (399, 32), (400, 33), (401, 34), (559, 35), (560, 36), (4800, 37)):
        samples = waveform(n / 16000, 16000, 1, seed)[0]
        frames = fe.num_frames(n)
        clips.append({"samples": samples, "frames": frames, "tokens": fe.num_encoder_tokens(frames),
                      "log_mel": fe(samples, sampling_rate=16000)["input_features"][0].T.tolist()})
    filters = np.asarray(fe.mel_filters, dtype=np.float32)
    (out / "mel.json").write_text(json.dumps({"filters": filters.tolist(), "clips": clips}) + "\n")
    print(f"mel.json: filters {list(filters.shape)}, {len(clips)} clips")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make")
    m.add_argument("out", type=Path, nargs="?", default=OUT)
    r = sub.add_parser("reference")
    r.add_argument("snapshot", type=Path)
    r.add_argument("out", type=Path, nargs="?", default=OUT)
    args = p.parse_args()
    if args.command == "make":
        make(args.out)
    else:
        reference(args.snapshot, args.out)


if __name__ == "__main__":
    main()
