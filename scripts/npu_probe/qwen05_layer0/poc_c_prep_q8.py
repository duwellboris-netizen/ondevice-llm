import json, struct, sys
import numpy as np
PATH = "model.safetensors"
H, NH, NKV, HD, INTER, CTX, POS = 896, 14, 2, 64, 4864, 8, 5
EPS = 1e-6; THETA = 1e6
f = open(PATH, "rb")
hlen = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(hlen)); base = 8 + hlen
def get(name):
    meta = hdr[name]; dt = meta["dtype"]; shape = meta["shape"]; s, e = meta["data_offsets"]
    f.seek(base + s); raw = f.read(e - s)
    if dt == "BF16":
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape)
    return np.frombuffer(raw, dtype=np.float32).reshape(shape)
L = "model.layers.0."
ln1 = get(L+"input_layernorm.weight")
Wq=get(L+"self_attn.q_proj.weight"); bq=get(L+"self_attn.q_proj.bias")
Wk=get(L+"self_attn.k_proj.weight"); bk=get(L+"self_attn.k_proj.bias")
Wv=get(L+"self_attn.v_proj.weight"); bv=get(L+"self_attn.v_proj.bias")
Wo=get(L+"self_attn.o_proj.weight")
ln2=get(L+"post_attention_layernorm.weight")
Wg=get(L+"mlp.gate_proj.weight"); Wu=get(L+"mlp.up_proj.weight"); Wd=get(L+"mlp.down_proj.weight")
emb=get("model.embed_tokens.weight")
rng=np.random.default_rng(7)
tok=151644; x=emb[tok].astype(np.float32).copy()
kc=rng.normal(0,0.3,(CTX,NKV,HD)).astype(np.float32); vc=rng.normal(0,0.3,(CTX,NKV,HD)).astype(np.float32)
def rmsnorm(x,w): return x/np.sqrt(np.mean(x*x)+EPS)*w
def rope(vec,pos):
    i=np.arange(0,HD,2,dtype=np.float32); inv=1.0/(THETA**(i/HD)); fr=pos*inv
    cos=np.concatenate([np.cos(fr),np.cos(fr)]).astype(np.float32); sin=np.concatenate([np.sin(fr),np.sin(fr)]).astype(np.float32)
    x1=vec[...,:HD//2]; x2=vec[...,HD//2:]; rot=np.concatenate([-x2,x1],axis=-1)
    return vec*cos+rot*sin, cos, sin
h=rmsnorm(x,ln1)
q=(h@Wq.T+bq).reshape(NH,1,HD); kn=(h@Wk.T+bk).reshape(NKV,1,HD); vn=(h@Wv.T+bv).reshape(NKV,1,HD)
q,cos,sin=rope(q,POS); kn,_,_=rope(kn,POS)
kcT=np.transpose(kc,(1,0,2)); vcT=np.transpose(vc,(1,0,2))
Kall=np.concatenate([kcT,kn],axis=1); Vall=np.concatenate([vcT,vn],axis=1)
K14=np.repeat(Kall,NH//NKV,axis=0); V14=np.repeat(Vall,NH//NKV,axis=0)
scores=(q@np.transpose(K14,(0,2,1)))*(1.0/np.sqrt(HD)); scores-=scores.max(axis=-1,keepdims=True)
probs=np.exp(scores); probs/=probs.sum(axis=-1,keepdims=True)
ctx=probs@V14; attn=ctx.reshape(1,H)
x1=x+attn@Wo.T; h2=rmsnorm(x1,ln2)
gate=h2@Wg.T; up=h2@Wu.T; silu=gate/(1.0+np.exp(-gate)); prod=silu*up
down=prod@Wd.T; out=(x1+down).astype(np.float32)
ref_attn=attn.reshape(-1).astype(np.float32)
# 量化工具: per-tensor symmetric int8
def qw(W):
    s=float(np.max(np.abs(W))/127.0); q=np.clip(np.round(W/s),-127,127).astype(np.int8); return q, s
def qs(a): return float(np.max(np.abs(a))/127.0 + 1e-12)
def qb(b, s_in, s_w):
    return np.round(b/(s_in*s_w)).astype(np.int32)
# scales
sw_q,sw_k,sw_v,sw_o,sw_g,sw_u,sw_d = [s for _,s in [qw(Wq),qw(Wk),qw(Wv),qw(Wo),qw(Wg),qw(Wu),qw(Wd)]]
def q8w(W):
    s=float(np.max(np.abs(W))/127.0); q=np.clip(np.round(W/s),-127,127).astype(np.int8); return q,s
Qq,sw_q=q8w(Wq); Qk,sw_k=q8w(Wk); Qv,sw_v=q8w(Wv); Qo,sw_o=q8w(Wo); Qg,sw_g=q8w(Wg); Qu,sw_u=q8w(Wu); Qd,sw_d=q8w(Wd)
s_h1=qs(h); s_q=qs(q); s_k=qs(kn); s_v=qs(vn); s_attn=qs(attn); s_vo=qs(attn@Wo.T)
s_h2=qs(h2); s_gate=qs(gate); s_up=qs(up); s_prod=qs(prod); s_down=qs(down)
bq_i=qb(bq, s_h1, sw_q); bk_i=qb(bk, s_h1, sw_k); bv_i=qb(bv, s_h1, sw_v)
scales=np.array([s_h1,s_q,s_k,s_v,s_attn,s_vo,s_h2,s_gate,s_up,s_prod,s_down,sw_q,sw_k,sw_v,sw_o,sw_g,sw_u,sw_d], dtype=np.float32)
parts_f=[x,kc.reshape(-1),vc.reshape(-1),cos,sin,ln1,ln2,out]
blob=b"".join(np.asarray(p,dtype=np.float32).tobytes() for p in parts_f)
blob+=scales.tobytes()
for q in [Qq,Qk,Qv,Qo,Qg,Qu,Qd]: blob+=q.tobytes()
for b in [bq_i,bk_i,bv_i]: blob+=b.tobytes()
open("poc_c_q8.bin","wb").write(blob)
# attn 参考（供 part1n 对比）
open("ref_attn.bin","wb").write(ref_attn.tobytes())
print("wrote poc_c_q8.bin", len(blob), "bytes")
print("scales:", [round(float(v),5) for v in scales])
print("max|Wq|=", float(np.max(np.abs(Wq))), "max|h1|=", float(np.max(np.abs(h))), "max|attn|=", float(np.max(np.abs(attn))))
