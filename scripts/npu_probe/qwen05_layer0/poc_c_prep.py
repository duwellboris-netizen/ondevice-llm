import json, struct, sys
import numpy as np

PATH = sys.argv[1] if len(sys.argv) > 1 else "model.safetensors"
OUT = sys.argv[2] if len(sys.argv) > 2 else "poc_c_weights.bin"
H, NH, NKV, HD, INTER, CTX, POS = 896, 14, 2, 64, 4864, 8, 5
EPS = 1e-6; THETA = 1e6

f = open(PATH, "rb")
if True:
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hlen))
    base = 8 + hlen
    def get(name, dtype_hint=None):
        meta = hdr[name]
        dt = meta["dtype"]; shape = meta["shape"]; s, e = meta["data_offsets"]
        f.seek(base + s); raw = f.read(e - s)
        if dt == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape)
        elif dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape)
        raise ValueError(dt)

L = "model.layers.0."
ln1 = get(L + "input_layernorm.weight")
Wq = get(L + "self_attn.q_proj.weight"); bq = get(L + "self_attn.q_proj.bias")
Wk = get(L + "self_attn.k_proj.weight"); bk = get(L + "self_attn.k_proj.bias")
Wv = get(L + "self_attn.v_proj.weight"); bv = get(L + "self_attn.v_proj.bias")
Wo = get(L + "self_attn.o_proj.weight")
ln2 = get(L + "post_attention_layernorm.weight")
Wg = get(L + "mlp.gate_proj.weight"); Wu = get(L + "mlp.up_proj.weight"); Wd = get(L + "mlp.down_proj.weight")
emb = get("model.embed_tokens.weight")
print("shapes:", ln1.shape, Wq.shape, Wk.shape, Wv.shape, Wo.shape, Wg.shape, Wu.shape, Wd.shape, emb.shape)

rng = np.random.default_rng(7)
tok = 151644
x = emb[tok].astype(np.float32).copy()                      # [H]
kc = rng.normal(0, 0.3, (CTX, NKV, HD)).astype(np.float32)
vc = rng.normal(0, 0.3, (CTX, NKV, HD)).astype(np.float32)

def rmsnorm(x, w): return x / np.sqrt(np.mean(x*x) + EPS) * w
def rope(vec, pos):                                          # vec: [..., HD]
    i = np.arange(0, HD, 2, dtype=np.float32)
    inv = 1.0 / (THETA ** (i / HD))
    f = pos * inv
    cos = np.concatenate([np.cos(f), np.cos(f)]).astype(np.float32)
    sin = np.concatenate([np.sin(f), np.sin(f)]).astype(np.float32)
    x1 = vec[..., :HD//2]; x2 = vec[..., HD//2:]
    rot = np.concatenate([-x2, x1], axis=-1)
    return vec * cos + rot * sin, cos, sin

# reference forward (layer 0, single token pos=POS)
h = rmsnorm(x, ln1)
q = (h @ Wq.T + bq).reshape(NH, 1, HD)
k_new = (h @ Wk.T + bk).reshape(NKV, 1, HD)
v_new = (h @ Wv.T + bv).reshape(NKV, 1, HD)
q, cos, sin = rope(q, POS)
k_new, _, _ = rope(k_new, POS)
kcT = np.transpose(kc, (1, 0, 2))   # [NKV,CTX,HD]
vcT = np.transpose(vc, (1, 0, 2))
Kall = np.concatenate([kcT, k_new], axis=1)  # [NKV,CTX+1,HD]
Vall = np.concatenate([vcT, v_new], axis=1)
K14 = np.repeat(Kall, NH // NKV, axis=0)     # heads0..6=kv0, 7..13=kv1
V14 = np.repeat(Vall, NH // NKV, axis=0)
scores = (q @ np.transpose(K14, (0, 2, 1))) * (1.0 / np.sqrt(HD))   # [NH,1,CTX+1]
print("scores per head min/max:", [(round(float(scores[h].min()),2), round(float(scores[h].max()),2)) for h in range(NH)])
scores -= scores.max(axis=-1, keepdims=True)
probs = np.exp(scores); probs /= probs.sum(axis=-1, keepdims=True)
ctx = probs @ V14                            # [NH,1,HD]
attn = ctx.reshape(1, H)
x1 = x + attn @ Wo.T
h2 = rmsnorm(x1, ln2)
gate = h2 @ Wg.T; up = h2 @ Wu.T
silu = gate / (1.0 + np.exp(-gate))
out = x1 + (silu * up) @ Wd.T
ref_out = out.astype(np.float32)

# 导出固定顺序 fp32 权重（与 C 程序约定一致）
parts = [x, kc.reshape(-1), vc.reshape(-1), cos, sin, ln1, Wq.reshape(-1), bq, Wk.reshape(-1), bk,
         Wv.reshape(-1), bv, Wo.reshape(-1), ln2, Wg.reshape(-1), Wu.reshape(-1), Wd.reshape(-1), ref_out]
blob = b"".join(np.asarray(p, dtype=np.float32).tobytes() for p in parts)
open(OUT, "wb").write(blob)
# 导出中间参考值（attn, probs）
open("ref_taps.bin","wb").write(b"".join(np.asarray(p,dtype=np.float32).tobytes() for p in [attn.reshape(-1), probs.reshape(-1)]))
print("ref attn[:4]=", attn.reshape(-1)[:4], " probs[:4]=", probs.reshape(-1)[:4])
print("probs head2:", np.round(probs[2].reshape(-1), 6))
# 额外导出 FC Wo 单算子测试数据
vo_exp = (attn @ Wo.T).astype(np.float32)
wo_blob = b"".join(np.asarray(p, dtype=np.float32).tobytes() for p in [Wo.reshape(-1), np.zeros(H, np.float32), attn.reshape(-1), vo_exp.reshape(-1)])
open("wo_test.bin", "wb").write(wo_blob)
print("wrote", OUT, len(blob), "bytes; ref_out[:4]=", ref_out[:4])
