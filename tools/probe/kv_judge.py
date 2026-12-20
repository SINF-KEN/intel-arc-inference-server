# kv_judge.py REF.golden.safetensors VOCAB_USED ARM=ROWS.f32 [...]: each arm's rows against the f32 reference's logits
import sys, numpy as np
from safetensors import safe_open
with safe_open(sys.argv[1], framework="numpy") as f:   # the logits only: a long context's golden holds ~30 GB more
    ref = f.get_tensor("logits").astype(np.float32)
U = int(sys.argv[2]); R = ref.shape[0]; V = ref.shape[1]
ref = ref[:, :U]
rt = ref.argmax(1)
def ulp(v):
    e = np.frexp(np.abs(v))[1]
    return np.ldexp(1.0, e - 8)
arms = {}
for a in sys.argv[3:]:
    name, path = a.split("=", 1)
    x = np.fromfile(path, dtype=np.float32)
    x = x.reshape(-1, x.size // R)[:, :U] if x.size % R == 0 else None
    arms[name] = x
for name, x in arms.items():
    at = x.argmax(1)
    cos = (ref * x).sum(1) / np.sqrt((ref * ref).sum(1) * (x * x).sum(1))
    top = ref[np.arange(R), rt]
    gap = (top - ref[np.arange(R), at]) / ulp(top)
    miss = np.nonzero(at != rt)[0]
    w = int(cos.argmin())
    print(f"{name}: {R} rows, cos median {np.median(cos):.6f} worst {cos.min():.6f} (row {w}), argmax misses {len(miss)}"
          f", worst miss {gap.max():.2f} ulp (row {int(gap.argmax())}), misses over 20 ulp {int((gap > 20).sum())}"
          f", over 10 {int((gap > 10).sum())}")
    print(f"  misses (row: f32 id -> {name} id, ulp): " + ", ".join(f"{r}: {rt[r]}->{at[r]} {gap[r]:.1f}" for r in miss[:40]))
names = list(arms)
if len(names) == 2:
    a, b = arms[names[0]], arms[names[1]]
    c = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    print(f"{names[0]} vs {names[1]}: cos median {np.median(c):.6f} worst {c.min():.6f}, argmax equal {(a.argmax(1) == b.argmax(1)).sum()} of {R}")
