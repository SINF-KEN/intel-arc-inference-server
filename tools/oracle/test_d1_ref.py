"""CPU parity of d1_ref's forward and d1's runner over the vendored LFM3 classes, bitwise, on a tiny LFM3 served by
each d1 checkpoint's code (d1-Omni-2B's and d1-2B's: their tokenizers, templates and calibrations differ)."""

import json

import pytest
import torch
from safetensors.torch import load_file

from tools.oracle.d1_make_tiny import make_tiny
from tools.oracle.d1_ref import ROOT, d1_package, model_of, reader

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
    weights = {"model." + k[len(ROOT):]: v for k, v in load_file(path / "model.safetensors").items()}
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
