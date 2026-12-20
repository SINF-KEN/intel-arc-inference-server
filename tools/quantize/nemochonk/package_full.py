#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The sidecar plus the release -> one self-contained checkpoint.

    package_full.py <release snapshot> <sidecar dir> <out dir>

- every release shard is copied byte for byte, less the bf16 `.weight` of each linear the sidecar quantises
  (refused, exit 1: a sidecar linear the release does not have, or one whose qweight / scales / qzeros set is
  not complete);
- sidecar.safetensors becomes the last shard, its bytes unchanged; the shards are renumbered
  `consolidated-0000i-of-0000n.safetensors` and the index lists every tensor once;
- params.json gets the sidecar's quantization_config (with its input rotation); tekken.json, LICENSE.md and
  nemochonk_gdn_recipe.json are copied;
- the check at the end reads every written header back: the tensor count is the release's less the dropped
  weights plus the sidecar's, every data range is the one copied, no name appears twice.
No torch: tensors are copied as raw bytes, so the FP8 and MXFP4 tensors keep their exact encoding.
"""
import json
import os
import shutil
import struct
import sys

INT4 = (".qweight", ".scales", ".qzeros")
CHUNK = 64 << 20


def header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def write_shard(src: str, dst: str, keep: list[str]) -> int:
    h, base = header(src)
    out, off = {}, 0
    for k in keep:
        a, b = h[k]["data_offsets"]
        out[k] = dict(h[k], data_offsets=[off, off + b - a])
        off += b - a
    if "__metadata__" in h:
        out["__metadata__"] = h["__metadata__"]
    blob = json.dumps(out, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(struct.pack("<Q", len(blob)) + blob)
        for k in keep:
            a, b = h[k]["data_offsets"]
            fi.seek(base + a)
            left = b - a
            while left:
                buf = fi.read(min(CHUNK, left))
                fo.write(buf)
                left -= len(buf)
    return off


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    rel, side, out = sys.argv[1:]
    if os.path.exists(out):
        sys.exit(f"package_full: {out} exists")
    idx = json.load(open(os.path.join(rel, "consolidated.safetensors.index.json")))
    wm = idx["weight_map"]
    sh, _ = header(os.path.join(side, "sidecar.safetensors"))
    sh.pop("__metadata__", None)
    bases = {k[: -len(s)] for k in sh for s in INT4 if k.endswith(s)}
    if len(bases) * 3 != len(sh):
        sys.exit(f"package_full: {len(sh)} sidecar tensors are not {len(bases)} complete int4 sets")
    drop = {b + ".weight" for b in bases}
    missing = sorted(d for d in drop if d not in wm)
    if missing:
        sys.exit(f"package_full: not in the release: {missing[:4]}")
    shards = sorted(set(wm.values()))
    n = len(shards) + 1
    os.makedirs(out)
    new_map, total = {}, 0
    for i, s in enumerate(shards, 1):
        name = f"consolidated-{i:05d}-of-{n:05d}.safetensors"
        h, _ = header(os.path.join(rel, s))
        keep = [k for k in h if k != "__metadata__" and k not in drop]
        total += write_shard(os.path.join(rel, s), os.path.join(out, name), keep)
        new_map.update({k: name for k in keep})
        print(f"{s} -> {name}: {len(keep)} tensors", flush=True)
    last = f"consolidated-{n:05d}-of-{n:05d}.safetensors"
    shutil.copyfile(os.path.join(side, "sidecar.safetensors"), os.path.join(out, last))
    total += sum(v["data_offsets"][1] - v["data_offsets"][0] for v in sh.values())
    new_map.update({k: last for k in sh})
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))},
              open(os.path.join(out, "consolidated.safetensors.index.json"), "w"), indent=2)

    params = json.load(open(os.path.join(rel, "params.json")))
    cfg = json.load(open(os.path.join(side, "config.json")))
    params["quantization_config"] = cfg["quantization_config"]
    json.dump(params, open(os.path.join(out, "params.json"), "w"), indent=2)
    for f, d in (("tekken.json", rel), ("LICENSE.md", rel), ("nemochonk_gdn_recipe.json", side)):
        shutil.copyfile(os.path.join(d, f), os.path.join(out, f))

    seen = {}
    for f in sorted(os.listdir(out)):
        if f.endswith(".safetensors"):
            h, base = header(os.path.join(out, f))
            h.pop("__metadata__", None)
            end = max(v["data_offsets"][1] for v in h.values())
            if base + end != os.path.getsize(os.path.join(out, f)):
                sys.exit(f"package_full: {f} size does not match its header")
            for k in h:
                if k in seen:
                    sys.exit(f"package_full: {k} in {seen[k]} and {f}")
                seen[k] = f
    want = len(wm) - len(drop) + len(sh)
    if len(seen) != want or set(seen) != set(new_map):
        sys.exit(f"package_full: {len(seen)} tensors written, {want} expected")
    print(f"ok: {len(seen)} tensors ({len(wm)} released - {len(drop)} bf16 weights + {len(sh)} int4), "
          f"{total / 1e9:.2f} GB in {n} shards")


if __name__ == "__main__":
    main()
