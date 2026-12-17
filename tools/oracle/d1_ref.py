# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""CPU reference for LiquidAI d1-Omni-2B and d1-2B, text model only (`model.language_model.*`).

    python -m tools.oracle.d1_ref facts SNAPSHOT
    python -m tools.oracle.d1_ref run SNAPSHOT --request REQ.json --out NAME.d1.safetensors [--dtype bf16|fp32]
    python -m tools.oracle.d1_ref hfcheck SNAPSHOT --request REQ.json [--dtype bf16|fp32]

d1 decodes nothing: one forward pass a request, answers read at the slot rows. A request (REQ.json) is the API's
`{"state": ..., "questions": {name: question}}`. The prompts, the `set` packing (`attention.pack_set`, up to
`d1_set_size` questions after one state), the batches, the readouts, the pointer reads and the calibration are d1's
own host code from the pinned revision, imported from the Hugging Face cache (`d1_package`); only the backbone's
forward is ours (`D1Text.forward`), restated op by op from the vendored LFM3 classes and d1's attention function
with every rounding point of theirs. `test_d1_ref.py` holds it bitwise to the vendored classes on a tiny LFM3.
The model - its repository, pinned revision and code - is the one the snapshot's config.json `model_type` names
(`MODELS`, `model_of`): the two checkpoints share the text model, d1's runner code and the LFM3 classes, and differ
in their media parts, tokenizer, chat template and calibration.

`run` writes NAME.d1.safetensors - per sequence `seq.N.ids`, `seq.N.question` (each token's question, -1 on the
state), `seq.N.state_len`, `seq.N.state_hidden` (the state rows' final hidden); per slot, in the runner's order,
`slot.seq`, `slot.pos`, `slot.code` (1: read through the LM head, 0: a pointer read), `slot.hidden`, and for the
code slots `slot.lse` (the fp32 logsumexp over the vocabulary of the head's logits) and the logits at the ids the
readout asks (`slot.ids` / `slot.logits`, `slot.ids_offsets` a code slot's run), the revision (and, for d1-2B, the
repository) as metadata - and NAME.d1.json: the request, each slot's question and kind, and the runner's calibrated
answers.

`hfcheck` loads the checkpoint through its own class (`AutoModel.from_pretrained(trust_remote_code=True)`: the
vendored LFM3-Omni or LFM3-VL with d1's attention and convolution) and answers the request with d1's `system_one`,
then with this reference: the slot log-probabilities compared bit for bit, the pointer logits likewise, the answers
for equality.

Off a GPU d1 runs the short convolution as torch's `F.conv1d` (`lfm3.lfm3_conv`), not the GPU kernel's taps summed
in order (`integrations_lfm3._prefill`, `depthwise.shifted_sum` on ROCm); the two differ in the last bf16 bit, so
this reference, bitwise to d1 on the CPU, takes `F.conv1d` too.
"""

import argparse
import importlib
import json
import math
from pathlib import Path
import sys
import time
import types
from typing import NamedTuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


class Model(NamedTuple):
    name: str
    repo: str
    revision: str
    package: str   # the module name the pinned d1 package is imported under
    native: str    # its LFM3 classes' registration module (imports the picture processor, torchvision and pillow)


MODELS = {  # config.json model_type -> the checkpoint
    "lfm3_omni": Model("d1-Omni-2B", "LiquidAI/d1-Omni-2B", "a0b7ef8eb06a45718a171cf08ac774a5d34432b8", "d1_omni",
                       "native_lfm3_omni"),
    "lfm3_vl": Model("d1-2B", "LiquidAI/d1-2B", "8d1a2371d74692795ed438fef5c425f2978c80f0", "d1_2b", "native_lfm3_vl"),
}
TRANSFORMERS = "5.19.0"
ROOT = "model.language_model."
SKIPPED = ("model.vision_tower.", "model.multi_modal_projector.", "model.audio_encoder.", "model.audio_projector.",
           "model.codebook_embedding.", "model.depth_decoder.")
CHUNK = 4096          # queries a full layer attends at once off a GPU (d1's `attention.CHUNK`)
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def model_of(snapshot):
    """The d1 checkpoint a snapshot holds, by its config.json `model_type`."""
    kind = json.loads((Path(snapshot) / "config.json").read_text()).get("model_type")
    if kind not in MODELS:
        raise SystemExit(f"{snapshot}: model_type {kind!r} is not a d1 checkpoint's "
                         f"({', '.join(f'{k}: {m.name}' for k, m in MODELS.items())})")
    return MODELS[kind]


def d1_code(model):
    """The pinned revision's code, tokenizer and calibration: the Hugging Face cache's copy (fetched without the
    weights when missing)."""
    from huggingface_hub import snapshot_download

    files = ["*.py", "*.json", "*.jinja"]
    try:
        return Path(snapshot_download(model.repo, revision=model.revision, allow_patterns=files,
                                      local_files_only=True))
    except Exception:
        return Path(snapshot_download(model.repo, revision=model.revision, allow_patterns=files))


def d1_package(model):
    """d1's package from `model`'s pinned snapshot, read in place (no bytecode written into the cache); `.model` is
    `model`."""
    import transformers

    if transformers.__version__ != TRANSFORMERS:
        raise SystemExit(f"d1_ref needs transformers {TRANSFORMERS} (the version {model.name}'s config names), "
                         f"not {transformers.__version__}: tools/oracle/d1_requirements.txt")
    if model.package not in sys.modules:
        sys.dont_write_bytecode = True
        package = types.ModuleType(model.package)
        package.__path__ = [str(d1_code(model))]
        sys.modules[model.package] = package
    names = (model.native, "native_lfm3", "configuration_lfm3", "lfm3", "runner", "prompt", "attention", "slots",
             "pointer", "calibration")
    return types.SimpleNamespace(model=model,
                                 **{n: importlib.import_module(f"{model.package}.{n}") for n in names})


def checkpoint_names(snapshot):
    """Every tensor name of the checkpoint and the file holding it."""
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        return json.loads(index.read_text())["weight_map"]
    with safe_open(snapshot / "model.safetensors", framework="pt", device="cpu") as f:
        return dict.fromkeys(f.keys(), "model.safetensors")


def rms(x, w, eps):
    """`Lfm3RMSNorm`: fp32 mean of squares, rounded to the input's dtype, times the plain weight in that dtype."""
    z = x.to(torch.float32)
    z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)
    return w * z.to(x.dtype)


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def inv_freq(theta, partial, dim):
    """Zero-tail RoPE: the first `partial * dim // 2` frequencies of the full head's progression, the rest 0."""
    angles = int(partial * dim) // 2
    rotated = 1.0 / (theta ** (torch.arange(0, 2 * angles, 2, dtype=torch.float) / dim))
    return torch.cat((rotated, torch.zeros(dim // 2 - angles, dtype=torch.float)))


def set_mask(start, width, state, question, real):
    """Which keys queries `start` .. `start + width` see on a full layer under `set`, [B, 1, width, T]: a state
    token every token, every token the state, a question token its own question; padding never."""
    q = torch.arange(start, start + width, device=real.device)[None, :, None]
    s = state[:, None, None]
    m = (q < s) | (torch.arange(real.shape[1], device=real.device)[None, None, :] < s) | (question[:, start:start + width, None] ==
                                                                      question[:, None, :])
    return (m & real[:, None, :])[:, None]


def windowed(q, k, v, window, scale):
    """Causal attention within `window` keys (the query's own included), as d1 computes it off a GPU past the
    window: blocks of `window` queries over their own block and the one before."""
    b, h, t, d = q.shape
    blocks = -(-t // window)

    def split(x):
        x = F.pad(x, (0, 0, 0, blocks * window - t))
        return x.reshape(b, x.shape[1], blocks, window, d).transpose(1, 2)

    def with_previous(x):
        return torch.cat((F.pad(x, (0, 0, 0, 0, 0, 0, 1, 0))[:, :-1], x), dim=3)

    qb, kb, vb = split(q), with_previous(split(k)), with_previous(split(v))
    qpos = torch.arange(window, device=q.device)[:, None] + window
    kpos = torch.arange(2 * window, device=q.device)[None, :]
    block = torch.arange(blocks, device=q.device)[:, None, None]
    mask = ((kpos <= qpos) & (kpos > qpos - window) & ((block > 0) | (kpos >= window)))[:, None].repeat(b, 1, 1, 1)
    out = F.scaled_dot_product_attention(qb.flatten(0, 1), kb.flatten(0, 1), vb.flatten(0, 1), attn_mask=mask,
                                         scale=scale, enable_gqa=True)
    return out.reshape(b, blocks, h, window, d).transpose(1, 2).reshape(b, h, blocks * window, d)[:, :, :t]


class D1Text:
    """The LFM3 text model of a d1 checkpoint: weights from `model.language_model.*`, the linears on one input fused
    as d1 serves them (q||k||v||gate, w1||w3: `lfm3.fuse_projections`)."""

    def __init__(self, snapshot, dtype=torch.bfloat16, package=None, device=torch.device("cpu")):
        self.model = model_of(snapshot)
        package = package or d1_package(self.model)
        if package.model != self.model:
            raise ValueError(f"{snapshot} holds {self.model.name}, the d1 package is {package.model.name}'s")
        self.snapshot, self.dtype, self.device = Path(snapshot), dtype, device
        self.config = json.loads((self.snapshot / "config.json").read_text())
        self.c = c = package.configuration_lfm3.Lfm3Config.from_dict(self.config["text_config"])
        self.kinds = list(c.layer_types)
        self.heads, self.kv, self.hidden = c.num_attention_heads, c.num_key_value_heads, c.hidden_size
        self.head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        self.eps, self.window, self.sandwich = c.norm_eps, c.sliding_window, c.use_sandwich_norm
        self.rope = {kind: inv_freq(p["rope_theta"], p.get("partial_rotary_factor", 1.0), self.head_dim)
                     for kind, p in c.rope_parameters.items() if kind in self.kinds}

        names = checkpoint_names(self.snapshot)
        text = sorted(n for n in names if n.startswith(ROOT))
        unknown = [n for n in names if not n.startswith((ROOT, *SKIPPED))]
        if unknown:
            raise ValueError(f"tensors outside the text model and the skipped media parts: {unknown[:8]}")
        self.w = {}
        for file in sorted({names[n] for n in text}):
            with safe_open(self.snapshot / file, framework="pt", device="cpu") as f:
                for n in text:
                    if names[n] == file:
                        self.w[n[len(ROOT):]] = f.get_tensor(n).to(device=device, dtype=dtype)
        for i, kind in enumerate(self.kinds):
            p = f"layers.{i}."
            if kind == "conv":
                continue
            a = p + "self_attn."
            self.w[a + "qkvg"] = torch.cat([self.w.pop(a + n + ".weight") for n in ("q_proj", "k_proj", "v_proj",
                                                                                     "gate_proj")])
        for i in range(len(self.kinds)):
            m = f"layers.{i}.feed_forward."
            self.w[m + "w13"] = torch.cat([self.w.pop(m + "w1.weight"), self.w.pop(m + "w3.weight")])
        self.head = self.w["embed_tokens.weight"]   # tied

    def tables(self, t):
        """cos and sin a layer kind, [1, T, head_dim], rounded to the run's dtype."""
        out = {}
        for kind, freq in self.rope.items():
            emb = torch.arange(t, device=self.device)[None, :, None].float() * freq.to(self.device)
            emb = torch.cat((emb, emb), dim=-1)
            out[kind] = ((emb.cos() * 1.0).to(self.dtype), (emb.sin() * 1.0).to(self.dtype))
        return out

    def conv(self, x, i, pad):
        p = f"layers.{i}.conv."
        if pad is not None:
            x = (x * pad[:, :, None]).to(x.dtype)
        bcx = F.linear(x, self.w[p + "in_proj.weight"]).transpose(-1, -2)
        b, c, x = bcx.chunk(3, dim=-2)
        y = b * x
        if pad is not None:
            y = y * pad[:, None, :].to(y.dtype)
        taps = self.w[p + "conv.weight"][:, 0]
        y = F.conv1d(F.pad(y.to(taps.dtype), (taps.shape[-1] - 1, 0)), taps[:, None], groups=y.shape[1]).to(y.dtype)
        y = (c * y).transpose(-1, -2).contiguous()
        return F.linear(y, self.w[p + "out_proj.weight"])

    def attention(self, x, i, rope, state, question, real):
        p = f"layers.{i}.self_attn."
        b, t, _ = x.shape
        q, k, v, gate = F.linear(x, self.w[p + "qkvg"]).split(
            [self.heads * self.head_dim, self.kv * self.head_dim, self.kv * self.head_dim, self.heads], dim=-1)
        q = rms(q.view(b, t, -1, self.head_dim), self.w[p + "q_norm.weight"], self.eps).transpose(1, 2)
        k = rms(k.view(b, t, -1, self.head_dim), self.w[p + "k_norm.weight"], self.eps).transpose(1, 2)
        v = v.view(b, t, -1, self.head_dim).transpose(1, 2)
        cos, sin = (r[:, None].float() for r in rope)
        q = ((q.float() * cos) + (rotate_half(q.float()) * sin)).to(q.dtype)
        k = ((k.float() * cos) + (rotate_half(k.float()) * sin)).to(k.dtype)
        scale = self.head_dim ** -0.5
        if self.kinds[i] == "sliding_attention":
            if t <= self.window:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
            else:
                o = windowed(q, k, v, self.window, scale)
        else:
            starts = range(0, t, CHUNK) if t > CHUNK else (0,)
            o = torch.cat([F.scaled_dot_product_attention(q[:, :, s:s + CHUNK], k, v, scale=scale, enable_gqa=True,
                                                          attn_mask=set_mask(s, min(CHUNK, t - s), state, question, real))
                           for s in starts], dim=2)
        o = (o.transpose(1, 2) * torch.sigmoid(gate).unsqueeze(-1)).reshape(b, t, -1).contiguous()
        return F.linear(o, self.w[p + "o_proj.weight"])

    def forward(self, ids, mask, state, question):
        """The final-normed hidden states [B, T, D] of right-padded rows: `mask` [B, T] 1 on real tokens, `state`
        [B] each row's state length, `question` [B, T] each token's question (1..N, -1 on the state)."""
        real = mask.bool()
        pad = None if real.all() else mask
        x = F.embedding(ids, self.w["embed_tokens.weight"])
        tables = self.tables(ids.shape[1])
        for i, kind in enumerate(self.kinds):
            p = f"layers.{i}."
            h = rms(x, self.w[p + "operator_norm.weight"], self.eps)
            if kind == "conv":
                h = self.conv(h, i, pad)
            else:
                h = self.attention(h, i, tables[kind], state, question, real)
            if self.sandwich:
                h = rms(h, self.w[p + "post_operator_norm.weight"], self.eps)
            x = h + x
            gate, up = F.linear(rms(x, self.w[p + "ffn_norm.weight"], self.eps),
                                self.w[p + "feed_forward.w13"]).split(self.c.intermediate_size, dim=-1)
            f = F.linear(F.silu(gate) * up, self.w[p + "feed_forward.w2.weight"])
            if self.sandwich:
                f = rms(f, self.w[p + "post_ffn_norm.weight"], self.eps)
            x = x + f
        return rms(x, self.w["embedding_norm.weight"], self.eps)


def reader(package):
    """d1's runner (`runner.SystemOne`: prompts, packing, batches, readouts, pointer, calibration) over `D1Text`."""

    class D1Ref(package.runner.SystemOne):
        def __init__(self, snapshot, dtype=torch.bfloat16, device=torch.device("cpu")):
            from transformers import AutoTokenizer

            code = d1_code(package.model)
            self.text = D1Text(snapshot, dtype, package, device)
            self.model, self.device = None, device
            self.tokenizer = AutoTokenizer.from_pretrained(code)
            self.bos = self.tokenizer.bos_token if isinstance(self.tokenizer.bos_token, str) else ""
            self.lead = package.prompt.default_lead(self.text.config["model_type"], self.tokenizer)
            self.calibration = package.calibration.Calibration.load(code / "calibration.json")
            self.state_style, self.system = package.prompt.DEFAULT_STATE_STYLE, package.prompt.DEFAULT_SYSTEM
            self.option_style = "desc"
            self._serve(types.SimpleNamespace(**self.text.config))
            if self.attention != "set":
                raise ValueError(f"d1_attention {self.attention!r}: this reference runs `set` only")
            self.token_budget, self.processor, self.revision = 65536, None, package.model.revision
            self.records = []

        def _pass(self, seqs, batch, slots, pointer):
            """The backbone and the head over a batch: each row's state hidden [state_len, D], the slots' hidden
            [S, D] and their `SlotLogits` (on the CPU)."""
            ids, lengths, _ = self._rows(seqs, batch)
            width = ids.shape[1]
            mask = (torch.arange(width) < torch.tensor(lengths)[:, None]).long()
            state = torch.tensor([seqs[b][3] for b in batch], device=self.device)
            question = torch.tensor([seqs[b][4] + [-1] * (width - len(seqs[b][4])) for b in batch], device=self.device)
            hidden = self.text.forward(ids.to(self.device), mask.to(self.device), state, question).cpu()
            row, last = torch.tensor([s[0] for s in slots]), torch.tensor([s[3] for s in slots])
            at = hidden[row, last]
            states = hidden[pointer["rows"], : pointer["width"]] if pointer is not None else None
            head = self.text.head
            rows = package.slots.split(at.to(self.device), None if states is None else states.to(self.device), pointer,
                                       lambda h: F.linear(h, head))
            rows = package.slots.SlotLogits(rows.codes.cpu(), None if rows.positions is None else rows.positions.cpu())
            return [hidden[r, : seqs[b][3]] for r, b in enumerate(batch)], at, rows

        def _slot_logits(self, seqs, batch, slots, pointer):
            """`SystemOne._slot_logits` over `_pass` (`D1Text.forward`), every row and slot recorded."""
            state_rows, at, rows = self._pass(seqs, batch, slots, pointer)
            codes = rows.codes.float()
            lse = torch.logsumexp(codes, dim=-1, keepdim=True)
            code_slots = pointer["code_slots"].tolist() if pointer is not None else list(range(len(slots)))
            asked = [package.prompt.readout_table(self.tokenizer, slots[j][2])[0] for j in code_slots]
            self.records.append({
                "seqs": [(b, seqs[b][2], seqs[b][3], seqs[b][4], state_rows[r].clone()) for r, b in enumerate(batch)],
                "slots": [(batch[s[0]], s[1], s[3], j in code_slots, at[j].clone()) for j, s in enumerate(slots)],
                "lse": lse[:, 0].clone(),
                "asked": [(list(tokens), codes[n, list(tokens)].clone()) for n, tokens in enumerate(asked)],
            })
            self.records[-1]["out"] = (codes - lse, rows.positions)
            return self.records[-1]["out"]

    return D1Ref


def load_request(path):
    request = json.loads(Path(path).read_text())
    return request["state"], request["questions"]


def write_run(ref, request, answer, out):
    """NAME.d1.safetensors and NAME.d1.json (module docstring) from `ref.records` of one request."""
    state, questions = request
    names = list(questions)
    tensors, slot_meta = {}, []
    seq, pos, code, hidden, offsets, ids, logits, lse = [], [], [], [], [0], [], [], []
    for record in ref.records:
        for b, sids, state_len, question, rows in record["seqs"]:
            tensors[f"seq.{b}.ids"] = torch.tensor(sids, dtype=torch.int32)
            tensors[f"seq.{b}.question"] = torch.tensor(question, dtype=torch.int32)
            tensors[f"seq.{b}.state_len"] = torch.tensor([state_len], dtype=torch.int32)
            tensors[f"seq.{b}.state_hidden"] = rows
        asked = iter(record["asked"])
        for n, (b, key, at, is_code, row) in enumerate(record["slots"]):
            seq.append(b)
            pos.append(at)
            code.append(int(is_code))
            hidden.append(row)
            slot_meta.append({"question": names[key[1]], "seq": b, "pos": at, "code": is_code})
            if is_code:
                tokens, values = next(asked)
                ids.extend(tokens)
                logits.append(values)
                offsets.append(len(ids))
        lse.append(record["lse"])
    tensors.update({
        "slot.seq": torch.tensor(seq, dtype=torch.int32), "slot.pos": torch.tensor(pos, dtype=torch.int32),
        "slot.code": torch.tensor(code, dtype=torch.int8), "slot.hidden": torch.stack(hidden),
        "slot.lse": torch.cat(lse), "slot.ids": torch.tensor(ids, dtype=torch.int32),
        "slot.logits": torch.cat(logits) if logits else torch.zeros(0, dtype=torch.float32), "slot.ids_offsets": torch.tensor(offsets, dtype=torch.int32),
    })
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = ref.text.model
    meta = {"revision": model.revision, "dtype": str(ref.text.dtype)}
    if model.repo != MODELS["lfm3_omni"].repo:   # d1-Omni-2B's reference files carry the revision alone
        meta["repo"] = model.repo
    save_file({k: v.contiguous() for k, v in tensors.items()}, out, metadata=meta)
    out.with_suffix(".json").write_text(json.dumps({"state": state, "questions": questions, "slots": slot_meta,
                                                    **answer}, indent=1) + "\n")


def facts(snapshot, package):
    text = D1Text(snapshot, torch.bfloat16, package)
    c = text.c
    print(f"{text.model.repo} revision {text.model.revision}  transformers {TRANSFORMERS}")
    print(f"hidden {c.hidden_size}  layers {c.num_hidden_layers}  vocab {c.vocab_size}  heads {text.heads} x "
          f"{text.head_dim}  kv {text.kv}  mlp {c.intermediate_size}  conv taps {c.conv_L_cache}  conv bias "
          f"{c.conv_bias}  eps {text.eps}  window {text.window}  sandwich {text.sandwich}  tied "
          f"{c.tie_word_embeddings}  max positions {c.max_position_embeddings}")
    print(f"bos {c.bos_token_id}  eos {c.eos_token_id}  pad {c.pad_token_id}")
    print("d1: " + "  ".join(f"{k} {v}" for k, v in text.config.items() if k.startswith("d1_")))
    for kind in ("conv", "full_attention", "sliding_attention"):
        print(f"{kind}: {[i for i, k in enumerate(text.kinds) if k == kind]}")
    names = checkpoint_names(text.snapshot)
    with safe_open(text.snapshot / "model.safetensors", framework="pt", device="cpu") as f:
        shapes = {n: f.get_slice(n).get_shape() for n in names}
    for n in sorted(n for n in names if n.startswith(ROOT) and (".layers." not in n or ".layers.0." in n
                                                                or ".layers.2." in n or ".layers.4." in n)):
        print(f"  {n} {shapes[n]}")
    total = sum(math.prod(shapes[n]) for n in names if n.startswith(ROOT))
    print(f"text parameters {total:,}")
    for prefix in SKIPPED:
        print(f"skipped {prefix} {sum(math.prod(shapes[n]) for n in names if n.startswith(prefix)):,}")
    for kind, freq in text.rope.items():
        p = c.rope_parameters[kind]
        print(f"rope {kind}: theta {p['rope_theta']} partial {p.get('partial_rotary_factor', 1.0)}, "
              f"{int((freq > 0).sum())} of {len(freq)} frequencies rotate")
        print("  inv_freq " + " ".join(f"{x:.6e}" for x in freq.tolist()))
        cos, sin = text.tables(258)[kind]
        for at in (1, 255, 257):
            print(f"  pos {at} cos[:4] {cos[0, at, :4].float().tolist()} sin[:4] {sin[0, at, :4].float().tolist()}")


def hfcheck(snapshot, request, dtype, package):
    from transformers import AutoModel

    state, questions = request
    model = AutoModel.from_pretrained(snapshot, trust_remote_code=True, dtype=dtype)
    engine = model.engine
    theirs = []
    original = engine._slot_logits

    def recorded(*args):
        out = original(*args)
        theirs.append(out)
        return out

    engine._slot_logits = recorded
    rotary = engine.model.model.language_model.rotary_emb
    print("their rope inv_freq dtypes: " + ", ".join(f"{k} {getattr(rotary, k + '_inv_freq').dtype}"
                                                     for k in rotary.layer_types))
    t0 = time.time()
    answer = model.system_one(state, questions)
    print(f"d1 runner: {time.time() - t0:.1f} s, {answer['usage']}")
    ref = reader(package)(snapshot, dtype)
    t0 = time.time()
    mine = ref.system_one(state, questions)
    print(f"d1_ref: {time.time() - t0:.1f} s, {mine['usage']}")
    ok = len(theirs) == len(ref.records)
    for n, ((logz, positions), record) in enumerate(zip(theirs, ref.records)):
        mine_logz, mine_positions = record["out"]
        same = torch.equal(logz, mine_logz)
        diff = (logz - mine_logz).abs().max().item()
        print(f"batch {n}: logz {list(logz.shape)} bitwise {same} (max |diff| {diff:.3e})")
        ok &= same
        if positions is not None:
            same = torch.equal(positions, mine_positions)
            print(f"batch {n}: pointer logits {list(positions.shape)} bitwise {same}")
            ok &= same
    for name in questions:
        a, b = answer["answers"][name], mine["answers"][name]
        print(f"{name}: {'same' if a == b else 'DIFFERENT'}  d1 {json.dumps(a)}" + ("" if a == b else
                                                                                   f"  ref {json.dumps(b)}"))
        ok &= a == b
    print("hfcheck " + ("PASS" if ok else "FAIL"))
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("facts", "run", "hfcheck"):
        q = sub.add_parser(name)
        q.add_argument("snapshot", type=Path)
        q.add_argument("--threads", type=int, default=8)
        if name == "facts":
            continue
        q.add_argument("--request", type=Path, required=True, help='{"state": ..., "questions": {name: question}}')
        q.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
        q.add_argument("--set-size", type=int, help="questions a pass (the checkpoint's d1_set_size by default)")
        if name == "run":
            q.add_argument("--out", type=Path, required=True, help="NAME.d1.safetensors (and NAME.d1.json beside)")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    package = d1_package(model_of(args.snapshot))
    if args.command == "facts":
        facts(args.snapshot, package)
        return
    request = load_request(args.request)
    if args.command == "hfcheck":
        sys.exit(0 if hfcheck(args.snapshot, request, DTYPES[args.dtype], package) else 1)
    ref = reader(package)(args.snapshot, DTYPES[args.dtype])
    t0 = time.time()
    answer = ref.system_one(*request, set_size=args.set_size)
    print(f"{time.time() - t0:.1f} s, {answer['usage']}")
    write_run(ref, request, answer, args.out)
    print(json.dumps(answer["answers"], indent=1))


if __name__ == "__main__":
    main()
