"""CPU parity of d1_ref's forward and d1's runner over the vendored LFM3 classes, bitwise, on a tiny LFM3 served by
each d1 checkpoint's code (d1-Omni-2B's and d1-2B's: their tokenizers, templates and calibrations differ); and of
d1_ref's audio taps and its runs with media (clips heading a state, a spoken question) against the vendored
LFM3-Omni class (`modeling_d1_lfm3_omni.D1Model`) on the tiny omni checkpoint's audio encoder (`-k audio`)."""

import importlib
import json
import wave

import numpy as np
import pytest
import torch
import transformers
from safetensors.torch import load_file

from tools.oracle.d1_make_tiny import make_tiny
from tools.oracle.d1_ref import ROOT, audio_taps, d1_code, d1_package, model_of, reader

FILLER = ("The parcel left the Leipzig depot on Monday and was scanned twice in Dresden. The customer wrote again on "
          "Wednesday because the tracking page still showed the old address. Support offered a voucher of 15 euros. ")
QUESTIONS = {
    "refund": {"type": "noul", "instructions": "Does the customer ask for a refund?"},
    "topic": {"type": "choice", "instructions": "What is the message about?",
              "criteria": {"billing": "Charges and refunds", "shipping": "Delivery", "account": "Login"}},
    "urgency": {"type": "score", "instructions": "How urgent is it?", "criteria": ["Can wait", "Today", "Now"]},
    "order": {"type": "text", "instructions": "What is the order number?"},
}
REQUESTS = [  # 1 question inside the window; 4 and 1 questions past it
    ({"message": "Where is my parcel? Order 7731."}, {"refund": QUESTIONS["refund"]}),
    ({"message": FILLER * 4 + "My order number is A-58213 and I want my money back."}, QUESTIONS),
    ({"message": FILLER * 7 + "Order B-1102."}, {"order": QUESTIONS["order"]}),
]


@pytest.fixture(scope="module", params=["lfm3_omni", "lfm3_vl"])
def tiny(tmp_path_factory, request):
    torch.set_num_threads(8)
    path = tmp_path_factory.mktemp("d1")
    make_tiny(path, model_type=request.param)
    try:
        package = d1_package(model_of(path))
    except (SystemExit, OSError) as e:
        pytest.skip(f"the pinned d1 package is not available: {e}")
    return path, package


def official(path, package, dtype, tokenizer, calibration):
    """d1's runner over the vendored LFM3 text classes with d1's attention and convolution - the text model a
    d1 checkpoint's own class builds (`Lfm3SystemOne` over `Lfm3ForCausalLM`)."""

    class Tiny(package.lfm3.Lfm3SystemOne, package.native_lfm3.Lfm3ForCausalLM):
        pass

    text = json.loads((path / "config.json").read_text())["text_config"]
    model = Tiny._from_config(package.configuration_lfm3.Lfm3Config.from_dict(text), dtype=dtype,
                              attn_implementation="d1")
    weights = {"model." + k[len(ROOT):]: v for k, v in load_file(path / "model.safetensors").items()
               if k.startswith(ROOT)}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    rotary = model.model.rotary_emb
    assert all(getattr(rotary, k + "_inv_freq").dtype == torch.float32 for k in rotary.layer_types)
    return package.runner.SystemOne(model=model, tokenizer=tokenizer, calibration=calibration, attention="set",
                                    set_size=16, codes=2, numbers=True)


def same(a, b, what):
    assert a.shape == b.shape and a.dtype == b.dtype, (what, a.shape, b.shape, a.dtype, b.dtype)
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), (
        what, (a.float() - b.float()).abs().max().item())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_runner_parity(tiny, dtype):
    path, package = tiny
    ref = reader(package)(path, dtype)
    engine = official(path, package, dtype, ref.tokenizer, ref.calibration)
    theirs = {"hidden": [], "slots": []}
    engine.model.model.register_forward_hook(lambda _m, _a, out: theirs["hidden"].append(out.last_hidden_state))
    original = engine._slot_logits

    def recorded(*args):
        theirs["slots"].append(original(*args))
        return theirs["slots"][-1]

    engine._slot_logits = recorded
    mine = []
    forward = ref.text.forward
    ref.text.forward = lambda *args: mine.append(forward(*args)) or mine[-1]

    seqs = ref._sequences([(s, [ref.ask(q) for q in qs.values()], []) for s, qs in REQUESTS])
    lengths = [len(s[2]) for s in seqs]
    assert lengths[0] < 256 < min(lengths[1:]), lengths
    assert max(seqs[1][4]) == 4 and seqs[1][3] == seqs[1][4].count(-1)

    with torch.inference_mode():
        for batch in (REQUESTS, REQUESTS[1:2]):   # three right-padded rows in one batch, then one row alone
            a = engine.system_one_batch(batch)
            b = ref.system_one_batch(batch)
            assert a == b
    assert len(theirs["hidden"]) == len(mine) == len(theirs["slots"]) == len(ref.records) == 2
    for n, (h, mh) in enumerate(zip(theirs["hidden"], mine)):
        same(mh, h, f"final hidden, batch {n}")
    for n, ((logz, positions), record) in enumerate(zip(theirs["slots"], ref.records)):
        mine_logz, mine_positions = record["out"]
        same(mine_logz, logz, f"slot log-probabilities, batch {n}")
        same(mine_positions, positions, f"pointer logits, batch {n}")


def test_run_files(tiny, tmp_path):
    from tools.oracle.d1_ref import write_run

    path, package = tiny
    ref = reader(package)(path, torch.float32)
    state, questions = REQUESTS[1]
    answer = ref.system_one(state, questions)
    out = tmp_path / "tiny.d1.safetensors"
    write_run(ref, (state, questions), answer, out)
    got = load_file(out)
    meta = json.loads(out.with_suffix(".json").read_text())
    n = len(got["seq.0.ids"])
    state_len = int(got["seq.0.state_len"])
    assert got["seq.0.question"].tolist().count(-1) == state_len and got["seq.0.state_hidden"].shape == (state_len, 64)
    code = got["slot.code"].bool()
    assert code.tolist() == [True, True, True, False, False]   # noul, choice, score, then the read's start and end
    assert [s["question"] for s in meta["slots"]] == ["refund", "topic", "urgency", "order", "order"]
    assert int(got["slot.pos"].max()) == n - 1 and got["slot.hidden"].shape == (5, 64)
    offsets = got["slot.ids_offsets"].tolist()
    assert len(offsets) == 4 and offsets[-1] == len(got["slot.ids"]) == len(got["slot.logits"])
    record = ref.records[0]
    logz = record["out"][0]
    for k in range(3):
        ids = got["slot.ids"][offsets[k]:offsets[k + 1]].long()
        same(got["slot.logits"][offsets[k]:offsets[k + 1]] - got["slot.lse"][k], logz[k, ids], f"slot {k}")
    assert meta["answers"].keys() == questions.keys()


# --------------------------------------------------------------------------------------------------------------- audio

def write_wav(path, samples, rate=16000, channels=1):
    """16-bit PCM WAV of `samples` (fp32 in [-1, 1), interleaved when `channels` > 1)."""
    pcm = np.clip(np.round(samples * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())
    return str(path)


def tone(seconds, rate, seed, channels=1):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * rate)) / rate
    mono = 0.3 * np.sin(2 * np.pi * rng.uniform(200, 900) * t) + 0.05 * rng.standard_normal(t.size)
    if channels == 1:
        return mono.astype(np.float32)
    return np.stack([mono * (0.5 + 0.5 * c / channels) for c in range(channels)], axis=1).reshape(-1).astype(np.float32)


@pytest.fixture(scope="module")
def omni(tmp_path_factory):
    torch.set_num_threads(8)
    path = tmp_path_factory.mktemp("d1omni")
    make_tiny(path, model_type="lfm3_omni")
    try:
        package = d1_package(model_of(path))
    except (SystemExit, OSError) as e:
        pytest.skip(f"the pinned d1 package is not available: {e}")
    clips = tmp_path_factory.mktemp("clips")
    return path, package, {
        "short": write_wav(clips / "short.wav", tone(1.3, 16000, 1)),
        "long": write_wav(clips / "long.wav", tone(4.37, 16000, 2)),
        "stereo": write_wav(clips / "stereo.wav", tone(2.05, 44100, 3, channels=2), rate=44100, channels=2),
        "spoken": write_wav(clips / "spoken.wav", tone(0.9, 16000, 4)),
    }


def official_omni(path, package, dtype, tokenizer, calibration):
    """d1's runner over the checkpoint's own class (`D1Model`: the vendored LFM3-Omni with d1's attention and
    convolution), loaded from the tiny checkpoint as `from_pretrained` would; its processor from the pinned code."""
    # the d1-2B package (the lfm3_vl checkpoints) registers the same names on import: the omni's own back in place, as
    # its process alone would hold them (its "d1" attention reads its own `Sees`, its text config builds its classes)
    attention = importlib.import_module(f"{package.model.package}.attention")
    native = importlib.import_module(f"{package.model.package}.native_lfm3")
    transformers.AttentionInterface.register("d1", attention.d1_attention)
    transformers.AutoConfig.register(native.Lfm3Config.model_type, native.Lfm3Config, exist_ok=True)
    transformers.AutoModel.register(native.Lfm3Config, native.Lfm3Model, exist_ok=True)
    module = importlib.import_module(f"{package.model.package}.modeling_d1_lfm3_omni")
    conf = importlib.import_module(f"{package.model.package}.configuration_lfm3_omni")
    config = conf.Lfm3OmniConfig.from_dict(json.loads((path / "config.json").read_text()))
    model = module.D1Model._from_config(config, dtype=dtype, attn_implementation="d1")
    missing, unexpected = model.load_state_dict(load_file(path / "model.safetensors"), strict=False)
    never_read = ("model.vision_tower.", "model.multi_modal_projector.", "model.codebook_embedding.",
                  "model.depth_decoder.", "lm_head.")
    assert not unexpected and all(m.startswith(never_read) for m in missing), (unexpected, missing)
    model.config._name_or_path = str(d1_code(package.model))
    return package.runner.SystemOne(model=model, tokenizer=tokenizer, calibration=calibration, attention="set",
                                    set_size=16, codes=2, numbers=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_audio_taps(omni, dtype):
    """`audio`'s taps of one clip: its rows are the official class's `get_audio_features`, its layer taps the
    official encoder's, its samples d1's read and resampled clip, bit for bit."""
    path, package, clips = omni
    ref = reader(package)(path, dtype)
    engine = official_omni(path, package, dtype, ref.tokenizer, ref.calibration)
    body = engine.model.model
    for name in ("short", "stereo"):
        taps, meta = audio_taps(path, clips[name], dtype, package)
        samples = package.media.resampled(*package.media.read_audio(clips[name], 16000), 16000)
        same(taps["samples"], torch.from_numpy(samples.copy()), "samples")
        fe = engine.media.processor.feature_extractor
        batch = fe(samples, sampling_rate=16000, return_tensors="pt")
        same(taps["mel"], batch["input_features"][0].transpose(0, 1).contiguous(), "mel")
        theirs = {}
        hooks = [layer.register_forward_hook(lambda _m, _a, out, i=i: theirs.__setitem__(i, out[0].clone()))
                 for i, layer in enumerate(body.audio_encoder.lfm.layers)]
        with torch.inference_mode():
            rows = body.get_audio_features(batch["input_features"], batch["feature_attention_mask"])
        for h in hooks:
            h.remove()
        frames = batch["input_features"].shape[-1]
        assert taps["features"].shape == (frames, 128) and taps["features"].dtype == dtype
        assert int(meta["frames"]) == frames and int(meta["rows"]) == -(-frames // 8) == rows.shape[0]
        same(taps["rows"], rows, f"{name}: projected rows")
        for i, layer in theirs.items():
            same(taps[f"layer.{i}"], layer, f"{name}: layer {i}")
        assert taps["downsample"].shape == taps["norm"].shape == (rows.shape[0], 64)


AUDIO_REQUESTS = [  # (state, questions, media): clips heading a text state; a null state, two clips, a spoken question
    ({"message": "Order 7731 arrived broken."}, {"refund": QUESTIONS["refund"], "order": QUESTIONS["order"]},
     ["short"]),
    (None, {"topic": QUESTIONS["topic"], "said": {"type": "noul", "instructions": "spoken"},
            "urgency": QUESTIONS["urgency"]}, ["long", "stereo"]),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_audio_runner_parity(omni, dtype):
    """`run` with media: d1's runner over the official class and d1_ref's runner give the same answers, final
    hidden states and slot log-probabilities bit for bit, every batch's clips encoded together as d1 encodes them."""
    path, package, clips = omni
    requests = []
    for state, questions, media in AUDIO_REQUESTS:
        questions = {k: ({**q, "instructions": {"type": "audio", "path": clips["spoken"]}}
                         if q["instructions"] == "spoken" else q) for k, q in questions.items()}
        requests.append((state, questions, [{"type": "audio", "path": clips[m]} for m in media]))
    ref = reader(package)(path, dtype)
    engine = official_omni(path, package, dtype, ref.tokenizer, ref.calibration)
    theirs = {"hidden": [], "slots": []}
    engine.model.model.language_model.register_forward_hook(
        lambda _m, _a, out: theirs["hidden"].append(out.last_hidden_state))
    original = engine._slot_logits

    def recorded(*args):
        theirs["slots"].append(original(*args))
        return theirs["slots"][-1]

    engine._slot_logits = recorded
    mine = []
    forward = ref.text.forward
    ref.text.forward = lambda *args: mine.append(forward(*args)) or mine[-1]
    with torch.inference_mode():
        a = engine.system_one_batch(requests)
        b = ref.system_one_batch(requests)
    assert a == b
    assert len(theirs["hidden"]) == len(mine) == len(ref.records) >= 1
    for n, (h, mh) in enumerate(zip(theirs["hidden"], mine)):
        same(mh, h, f"final hidden, batch {n}")
    for n, ((logz, positions), record) in enumerate(zip(theirs["slots"], ref.records)):
        same(record["out"][0], logz, f"slot log-probabilities, batch {n}")
        if positions is not None:
            same(record["out"][1], positions, f"pointer logits, batch {n}")
        assert record["audio"] is not None
    fe = engine.media.processor.feature_extractor

    def rows(name):
        samples = package.media.resampled(*package.media.read_audio(clips[name], 16000), 16000)
        return fe.num_encoder_tokens(fe.num_frames(len(samples)))

    def runs(ids):
        out, n = [], 0
        for t in ids + [-1]:
            if t == 125031:
                n += 1
            elif n:
                out, n = out + [n], 0
        return out

    seqs = ref._sequences([(s, [ref.ask(q) for q in qs.values()], m) for s, qs, m in requests])
    assert [runs(s[2]) for s in seqs] == [[rows("short")], [rows("long"), rows("stereo"), rows("spoken")]]


def test_audio_run_files(omni, tmp_path):
    """`load_request` resolves a request's clip paths against its folder; `write_run` keeps its media and each batch's
    projected rows."""
    from tools.oracle.d1_ref import load_request, write_run

    path, package, clips = omni
    req = tmp_path / "req.json"
    (tmp_path / "c.wav").write_bytes(open(clips["short"], "rb").read())
    req.write_text(json.dumps({"state": None, "questions": {"refund": QUESTIONS["refund"]},
                               "media": [{"type": "audio", "path": "c.wav"}]}))
    request = load_request(req)
    assert request[2] == [{"type": "audio", "path": str(tmp_path / "c.wav")}]
    ref = reader(package)(path, torch.float32)
    answer = ref.system_one(*request)
    out = tmp_path / "a.d1.safetensors"
    write_run(ref, request, answer, out)
    got = load_file(out)
    ids = got["seq.0.ids"].tolist()
    n = ids.count(125031)
    assert got["batch.0.audio_rows"].shape == (n, 64) and n > 0
    first = ids.index(125031)
    assert ids[first - 1] == 125009 and ids[first + n] == 125010 and ids[first:first + n] == [125031] * n
    assert json.loads(out.with_suffix(".json").read_text())["media"] == request[2]
