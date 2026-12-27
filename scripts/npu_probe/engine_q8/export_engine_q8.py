import json, struct, time
import numpy as np
from tokenizers import Tokenizer

NL, H, NH, NKV, HD, INTER, VOCAB = 24, 896, 14, 2, 64, 4864, 151936
EPS, THETA = 1e-6, 1e6
CTX_MAX = 128

f = open("model.safetensors", "rb")
hlen = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(hlen)); base = 8 + hlen
def get(name):
    m = hdr[name]; dt = m["dtype"]; s, e = m["data_offsets"]
    f.seek(base + s); raw = f.read(e - s)
    if dt == "BF16":
        return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(m["shape"]).copy()
    return np.frombuffer(raw, dtype=np.float32).reshape(m["shape"]).copy()

def rmsnorm(x, w): return (x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + EPS) * w).astype(np.float32)
def sigmoid(x): return (1.0/(1.0+np.exp(-x))).astype(np.float32)

# RoPE tables for positions 0..CTX_MAX-1: cos/sin [pos, 64]
i = np.arange(0, HD, 2, dtype=np.float64)
inv = 1.0/(THETA**(i/HD))
freq = np.arange(CTX_MAX, dtype=np.float64)[:,None]*inv[None,:]
rope_cos = np.cos(freq).astype(np.float32); rope_sin = np.sin(freq).astype(np.float32)
rope_cos2 = np.concatenate([rope_cos, rope_cos], axis=1)  # [CTX_MAX, 64]
rope_sin2 = np.concatenate([rope_sin, rope_sin], axis=1)
def rope_apply(x, pos, T):  # x: [NH or NKV, T, HD], positions pos..pos+T-1
    c = rope_cos2[pos:pos+T][None,:,:]  # [1,T,HD]
    s = rope_sin2[pos:pos+T][None,:,:]
    x1 = x[..., :HD//2]; x2 = x[..., HD//2:]
    rot = np.concatenate([-x2, x1], axis=-1)
    return (x*c + rot*s).astype(np.float32)

def load_layer(l):
    L = f"model.layers.{l}."
    d = {}
    d["ln1"]=get(L+"input_layernorm.weight"); d["ln2"]=get(L+"post_attention_layernorm.weight")
    d["Wq"]=get(L+"self_attn.q_proj.weight"); d["bq"]=get(L+"self_attn.q_proj.bias")
    d["Wk"]=get(L+"self_attn.k_proj.weight"); d["bk"]=get(L+"self_attn.k_proj.bias")
    d["Wv"]=get(L+"self_attn.v_proj.weight"); d["bv"]=get(L+"self_attn.v_proj.bias")
    d["Wo"]=get(L+"self_attn.o_proj.weight")
    d["Wg"]=get(L+"mlp.gate_proj.weight"); d["Wu"]=get(L+"mlp.up_proj.weight"); d["Wd"]=get(L+"mlp.down_proj.weight")
    return d
embed = get("model.embed_tokens.weight")
final_norm = get("model.norm.weight")
print("loaded embed/final_norm", embed.shape, final_norm.shape)

tok = Tokenizer.from_file("tokenizer.json").compile()
cal_text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nPlease describe the following image in one or two sentences: a cat sits on a windowsill watching birds outside.<|im_end|>\n<|im_start|>assistant\nThe cat is sitting on a windowsill." 
cal_ids = tok.encode(cal_text).ids
T_cal = len(cal_ids)
print("calib tokens:", T_cal, cal_ids[:10])

def qa_scale(a): return float(np.max(np.abs(a))/127.0) + 1e-12
stats_max = [dict() for _ in range(NL)]
wscales = []
# ---- calibration forward (fp32, full sequence) ----
X = embed[cal_ids].astype(np.float32)  # [T,H]
for l in range(NL):
    d = load_layer(l)
    h = rmsnorm(X, d["ln1"]); stats_max[l]["h1"] = float(np.max(np.abs(h)))
    vq_pre = (h @ d["Wq"].T + d["bq"]).astype(np.float32)
    vkn_pre = (h @ d["Wk"].T + d["bk"]).astype(np.float32)
    vn = (h @ d["Wv"].T + d["bv"]).astype(np.float32)
    stats_max[l]["vq"] = float(np.max(np.abs(vq_pre))); stats_max[l]["vkn"] = float(np.max(np.abs(vkn_pre))); stats_max[l]["vn"] = float(np.max(np.abs(vn)))
    q = rope_apply(vq_pre.reshape(T_cal,NH,HD).transpose(1,0,2), 0, T_cal)   # [NH,T,HD]
    k = rope_apply(vkn_pre.reshape(T_cal,NKV,HD).transpose(1,0,2), 0, T_cal) # [NKV,T,HD]
    v = vn.reshape(T_cal,NKV,HD).transpose(1,0,2)
    K14 = np.repeat(k, NH//NKV, axis=0); V14 = np.repeat(v, NH//NKV, axis=0)
    sc = (q @ np.transpose(K14,(0,2,1))).astype(np.float32) / np.sqrt(HD)
    mask = np.triu(np.full((T_cal,T_cal), -1e30, dtype=np.float32), 1)
    sc = sc + mask[None,:,:]
    sc = sc - sc.max(axis=-1, keepdims=True)
    p = np.exp(sc); p = (p / p.sum(axis=-1, keepdims=True)).astype(np.float32)
    ctx = (p @ V14).transpose(1,0,2).reshape(T_cal, H).astype(np.float32)  # [T,H]
    stats_max[l]["attn"] = float(np.max(np.abs(ctx)))
    vo = (ctx @ d["Wo"].T).astype(np.float32); stats_max[l]["vo"] = float(np.max(np.abs(vo)))
    X1 = X + vo
    h2 = rmsnorm(X1, d["ln2"]); stats_max[l]["h2"] = float(np.max(np.abs(h2)))
    gate = (h2 @ d["Wg"].T).astype(np.float32); up = (h2 @ d["Wu"].T).astype(np.float32)
    stats_max[l]["gate"] = float(np.max(np.abs(gate))); stats_max[l]["up"] = float(np.max(np.abs(up)))
    prod = (gate * sigmoid(gate) * up).astype(np.float32); stats_max[l]["prod"] = float(np.max(np.abs(prod)))
    down = (prod @ d["Wd"].T).astype(np.float32); stats_max[l]["down"] = float(np.max(np.abs(down)))
    X = X1 + down
    ws = [float(np.max(np.abs(d[k]))/127.0) for k in ["Wq","Wk","Wv","Wo","Wg","Wu","Wd"]]
    wscales.append(ws)
    if l % 6 == 5: print("calibrated layer", l, flush=True)
Xf = rmsnorm(X, final_norm)
s_final = qa_scale(Xf)
logits_fp = (Xf @ embed.T).astype(np.float32)
s_logits = qa_scale(logits_fp)
print("s_final", s_final, "s_logits", s_logits, "logits max", float(np.max(np.abs(logits_fp))))

# ---- export binary ----
out = open("q8_full.bin", "wb")
magic = b"Q85ENG\x00\x01"
out.write(magic)
out.write(struct.pack("<iiiiiii", NL, H, NH, NKV, HD, INTER, VOCAB))
out.write(struct.pack("<iii", CTX_MAX, 0, 0))
# embed fp16 [VOCAB,H]
out.write(embed.astype(np.float16).tobytes())
# final norm + lm scales
out.write(final_norm.astype(np.float32).tobytes())
out.write(np.array([s_final, s_logits], dtype=np.float32).tobytes())
# lm_head int8 (tied embed)
sw_lm = float(np.max(np.abs(embed))/127.0)
Wlm = np.clip(np.round(embed/sw_lm), -127, 127).astype(np.int8)
out.write(np.array([sw_lm], dtype=np.float32).tobytes())
out.write(Wlm.tobytes())
# layers
for l in range(NL):
    d = load_layer(l)
    st = stats_max[l]
    s_h1 = qa_scale(np.array(st["h1"]))
    # max abs -> scale: we stored maxima
    s_h1 = st["h1"]/127.0 + 1e-12
    s_q = st["vq"]/127.0 + 1e-12; s_k = st["vkn"]/127.0 + 1e-12; s_v = st["vn"]/127.0 + 1e-12
    s_attn = st["attn"]/127.0 + 1e-12; s_vo = st["vo"]/127.0 + 1e-12; s_h2 = st["h2"]/127.0 + 1e-12
    s_gate = st["gate"]/127.0 + 1e-12; s_up = st["up"]/127.0 + 1e-12; s_prod = st["prod"]/127.0 + 1e-12; s_down = st["down"]/127.0 + 1e-12
    sw_q, sw_k, sw_v, sw_o, sw_g, sw_u, sw_d = wscales[l]
    scales = np.array([s_h1,s_q,s_k,s_v,s_attn,s_vo,s_h2,s_gate,s_up,s_prod,s_down,sw_q,sw_k,sw_v,sw_o,sw_g,sw_u,sw_d], dtype=np.float32)
    out.write(scales.tobytes())
    out.write(d["ln1"].astype(np.float32).tobytes()); out.write(d["ln2"].astype(np.float32).tobytes())
    bq_i = np.round(d["bq"]/(scales[0]*sw_q)).astype(np.int32)
    bk_i = np.round(d["bk"]/(scales[0]*sw_k)).astype(np.int32)
    bv_i = np.round(d["bv"]/(scales[0]*sw_v)).astype(np.int32)
    out.write(bq_i.tobytes()); out.write(bk_i.tobytes()); out.write(bv_i.tobytes())
    for k, ws in [("Wq",sw_q),("Wk",sw_k),("Wv",sw_v),("Wo",sw_o),("Wg",sw_g),("Wu",sw_u),("Wd",sw_d)]:
        out.write(np.clip(np.round(d[k]/ws), -127, 127).astype(np.int8).tobytes())
    if l % 6 == 5: print("exported layer", l, flush=True)
out.close()
import os
print("q8_full.bin size:", os.path.getsize("q8_full.bin"))

# ---- save prompt & fp16-embed etc for validation ----
np.save("embed_fp32.npy", embed)  # 272MB? fp32 544MB — skip? 151936*896*4=544MB too big to keep maybe fine on PC
