
// 最小 int8 NNAPI 推理引擎（Qwen2.5-0.5B 文本，greedy 生成验证）
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <android/NeuralNetworks.h>

#define NL 24
#define H 896
#define NH 14
#define NKV 2
#define HD 64
#define INTER 4864
#define VOCAB 151936
#define CTXM 128
#define THETA 1e6

typedef struct {
    float scales[18];
    float *ln1, *ln2;
    int32_t *bq, *bk, *bv;
    int8_t *Wq,*Wk,*Wv,*Wo,*Wg,*Wu,*Wd;
} Layer;
static Layer layers[NL];
static float *g_final_norm; static float g_s_final, g_s_logits, g_sw_lm; static int8_t *g_Wlm; static uint16_t *g_embed;
static ANeuralNetworksDevice* g_neuron;

static ANeuralNetworksModel* m; static int32_t gi;
static int32_t addT(int32_t type, uint32_t rank, const uint32_t* dims, float sc){ ANeuralNetworksOperandType t={type,rank,dims,sc,0}; ANeuralNetworksModel_addOperand(m,&t); return gi++; }
static int32_t addF(uint32_t rank, const uint32_t* dims){ return addT(ANEURALNETWORKS_TENSOR_FLOAT32, rank, dims, 0); }
static int32_t addQ(uint32_t rank, const uint32_t* dims, float sc){ return addT(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED, rank, dims, sc); }
static int32_t addC(int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes, float sc){
    int32_t i=addT(type,rank,dims,sc);
    if (ANeuralNetworksModel_setOperandValue(m,i,d,bytes)!=0) { printf("setOperandValue fail idx=%d bytes=%u\n", i, bytes); exit(1); }
    return i;
}
static int32_t addFc(uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes){ return addC(ANEURALNETWORKS_TENSOR_FLOAT32, rank, dims, d, bytes, 0); }
static int32_t addQc(uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes, float sc){ return addC(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED, rank, dims, d, bytes, sc); }
static int32_t addI32c(uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes, float sc){ return addC(ANEURALNETWORKS_TENSOR_INT32, rank, dims, d, bytes, sc); }
static int32_t ADDS(int32_t v){ static int32_t buf; buf=v; return addC(ANEURALNETWORKS_INT32,0,NULL,&buf,4,0); }
static int32_t ADDB(int v){ static uint8_t b; b=(uint8_t)v; return addC(ANEURALNETWORKS_BOOL,0,NULL,&b,1,0); }
static int32_t ADDVEC(int32_t* v, int n){ static uint32_t d; d=(uint32_t)n; return addC(ANEURALNETWORKS_TENSOR_INT32,1,&d,v,4*n,0); }
static void op(int32_t opcode, int ni, const int32_t* in, int no, const int32_t* out){
    uint32_t ii[8], oo[4];
    for(int i=0;i<ni;i++) ii[i]=(uint32_t)in[i];
    for(int i=0;i<no;i++) oo[i]=(uint32_t)out[i];
    int rc=ANeuralNetworksModel_addOperation(m,opcode,ni,ii,no,oo);
    if (rc) printf("addOp fail op=%d rc=%d\n", opcode, rc);
}
#define MUL3(a,b,o)   op(ANEURALNETWORKS_MUL,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define ADD3(a,b,o)   op(ANEURALNETWORKS_ADD,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define SUB3(a,b,o)   op(ANEURALNETWORKS_SUB,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define DIV3(a,b,o)   op(ANEURALNETWORKS_DIV,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define MEAN3(a,ax,kd,o) op(ANEURALNETWORKS_MEAN,3,(int32_t[]){a,ax,kd},1,(int32_t[]){o})
#define FC(a,w,bias,o) op(ANEURALNETWORKS_FULLY_CONNECTED,4,(int32_t[]){a,w,bias,cAct},1,(int32_t[]){o})
#define CAT(a,b,axis,o) op(ANEURALNETWORKS_CONCATENATION,3,(int32_t[]){a,b,axis},1,(int32_t[]){o})
#define SL(a,st,sz,o) op(ANEURALNETWORKS_SLICE,3,(int32_t[]){a,st,sz},1,(int32_t[]){o})
#define RS(a,sh,o) op(ANEURALNETWORKS_RESHAPE,2,(int32_t[]){a,sh},1,(int32_t[]){o})

static int32_t cAct;
static int g_cache=0; static const char* g_cache_dir="/data/local/tmp/nn_cache";
static ANeuralNetworksCompilation* compile_neuron(const char* tag, int layer){
    int rc=ANeuralNetworksModel_finish(m);
    if (rc){ printf("finish %s L%d rc=%d\n", tag, layer, rc); return NULL; }
    ANeuralNetworksCompilation* comp=NULL;
    rc=ANeuralNetworksCompilation_createForDevices(m,&g_neuron,1,&comp);
    if(!rc && g_cache){
        uint8_t tok[32]={0};
        tok[0]=tag[0]; tok[1]=tag[1]; tok[2]=(uint8_t)layer; tok[3]=(uint8_t)(layer>>8);
        int sr=ANeuralNetworksCompilation_setCaching(comp, g_cache_dir, tok);
        if(sr) printf("setCaching rc=%d\n", sr);
    }
    if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
    ANeuralNetworksModel_free(m); m=NULL;
    if (rc){ printf("compile %s L%d rc=%d\n", tag, layer, rc); return NULL; }
    return comp;
}

// ---------- Model 1: prefix (x, kc, vc, cos, sin -> qR, K14, V14) ----------
static ANeuralNetworksCompilation* build_m1(const Layer* w, int li){
    ANeuralNetworksModel_create(&m); gi=0;
    float s_h1=w->scales[0], s_q=w->scales[1], s_k=w->scales[2], s_v=w->scales[3];
    float sw_q=w->scales[11], sw_k=w->scales[12], sw_v=w->scales[13];
    uint32_t dH[2]={1,H}, d11[2]={1,1}, dWq[2]={H,H}, dWkO[2]={NKV*HD,H}, dWkb[1]={NKV*HD}, dN1[2]={1,NKV*HD}, dHc[1]={H};
    uint32_t dQh[3]={NH,1,HD}, dKh[3]={NKV,1,HD}, dQhalf[3]={NH,1,HD/2}, dKhalf[3]={NKV,1,HD/2};
    uint32_t dKC0[3]={CTXM,NKV,HD}, dKCT[3]={NKV,CTXM,HD}, dBuf[3]={NKV,CTXM+1,HD};
    uint32_t dHd1[3]={1,CTXM+1,HD}, dHd2[3]={2,CTXM+1,HD}, dHd4[3]={4,CTXM+1,HD}, dHd8[3]={8,CTXM+1,HD}, dHd7[3]={7,CTXM+1,HD}, dHd14[3]={NH,CTXM+1,HD};
    uint32_t dCS[3]={1,1,HD}, dS1[3]={1,1,1}, dR1[1]={1};
    float neg1=-1.0f, scalev=1.0f/sqrtf((float)HD), beta=1.0f, epsv=1e-6f; int32_t ax1v=1;
    int32_t cNeg1=addFc(3,dS1,&neg1,4);
    int32_t cScale=addFc(3,dS1,&scalev,4);
    int32_t cEps=addFc(2,d11,&epsv,4);
    cAct=ADDS(0); int32_t cAxis0=ADDS(0), cAxis1=ADDS(1), cAxis2=ADDS(2);
    int32_t cBeta=addC(ANEURALNETWORKS_FLOAT32,0,NULL,&beta,4,0);
    int32_t cAdjT=ADDB(1), cAdjN=ADDB(0);
    int32_t cAxes1=addI32c(1,dR1,&ax1v,4,0);
    int32_t cLn1=addFc(2,dH,w->ln1,4*H);
    int32_t cBq=addI32c(1,dHc,w->bq,4*H,s_h1*sw_q);
    int32_t cBk=addI32c(1,dWkb,w->bk,4*NKV*HD,s_h1*sw_k);
    int32_t cBv=addI32c(1,dWkb,w->bv,4*NKV*HD,s_h1*sw_v);
    int32_t cWq=addQc(2,dWq,w->Wq,(uint32_t)((size_t)H*H),sw_q);
    int32_t cWk=addQc(2,dWkO,w->Wk,(uint32_t)((size_t)NKV*HD*H),sw_k);
    int32_t cWv=addQc(2,dWkO,w->Wv,(uint32_t)((size_t)NKV*HD*H),sw_v);
    int32_t st0[3]={0,0,0}, stHD2[3]={0,0,HD/2}, st1[3]={1,0,0};
    int32_t szQ[3]={NH,1,HD/2}, szK[3]={NKV,1,HD/2}, sz1K[3]={1,CTXM+1,HD}, sz7[3]={7,CTXM+1,HD};
    int32_t cSt0=ADDVEC(st0,3), cStHD2=ADDVEC(stHD2,3), cSt1=ADDVEC(st1,3);
    int32_t cSzQ=ADDVEC(szQ,3), cSzK=ADDVEC(szK,3), cSz1K=ADDVEC(sz1K,3), cSz7=ADDVEC(sz7,3);
    int32_t perm[3]={1,0,2}; int32_t cPerm=ADDVEC(perm,3);
    int32_t rsq[3]={NH,1,HD}, rsk[3]={NKV,1,HD};
    int32_t cShq=ADDVEC(rsq,3), cShk=ADDVEC(rsk,3);

    int32_t vx=addF(2,dH), vkc=addF(3,dKC0), vvc=addF(3,dKC0), vcos=addF(3,dCS), vsin=addF(3,dCS);
    int32_t mean1=addF(2,d11), diff1=addF(2,dH), sq1=addF(2,dH), var1=addF(2,d11), varE1=addF(2,d11), rstd1=addF(2,d11), norm1=addF(2,dH), h1=addF(2,dH);
    int32_t h1q=addQ(2,dH,s_h1), vq_q=addQ(2,dH,s_q), vkn_q=addQ(2,dN1,s_k), vvn_q=addQ(2,dN1,s_v);
    int32_t vq=addF(2,dH), vkn=addF(2,dN1), vvn=addF(2,dN1);
    int32_t q3=addF(3,dQh), kn3=addF(3,dKh), vn3=addF(3,dKh);
    int32_t q1=addF(3,dQhalf), q2=addF(3,dQhalf), nq2=addF(3,dQhalf), rotq=addF(3,dQh), qc=addF(3,dQh), qs=addF(3,dQh), qR=addF(3,dQh);
    int32_t k1s=addF(3,dKhalf), k2s=addF(3,dKhalf), nk2=addF(3,dKhalf), rotk=addF(3,dKh), kcc=addF(3,dKh), ks=addF(3,dKh), kR=addF(3,dKh);
    int32_t kcTT=addF(3,dKCT), vcTT=addF(3,dKCT), Kall=addF(3,dBuf), Vall=addF(3,dBuf);
    int32_t kA=addF(3,dHd1), kB=addF(3,dHd1), ka2=addF(3,dHd2), ka4=addF(3,dHd4), ka8=addF(3,dHd8), ka7=addF(3,dHd7);
    int32_t kb2=addF(3,dHd2), kb4=addF(3,dHd4), kb8=addF(3,dHd8), kb7=addF(3,dHd7), K14=addF(3,dHd14);
    int32_t vA=addF(3,dHd1), vB=addF(3,dHd1), va2=addF(3,dHd2), va4=addF(3,dHd4), va8=addF(3,dHd8), va7=addF(3,dHd7);
    int32_t vb2=addF(3,dHd2), vb4=addF(3,dHd4), vb8=addF(3,dHd8), vb7=addF(3,dHd7), V14=addF(3,dHd14);

    MEAN3(vx,cAxes1,cAxis1,mean1); SUB3(vx,mean1,diff1); MUL3(diff1,diff1,sq1); MEAN3(sq1,cAxes1,cAxis1,var1);
    ADD3(var1,cEps,varE1); op(ANEURALNETWORKS_SQRT,1,(int32_t[]){varE1},1,(int32_t[]){rstd1}); DIV3(diff1,rstd1,norm1); MUL3(norm1,cLn1,h1);
    op(ANEURALNETWORKS_QUANTIZE,1,(int32_t[]){h1},1,(int32_t[]){h1q});
    FC(h1q,cWq,cBq,vq_q); FC(h1q,cWk,cBk,vkn_q); FC(h1q,cWv,cBv,vvn_q);
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){vq_q},1,(int32_t[]){vq});
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){vkn_q},1,(int32_t[]){vkn});
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){vvn_q},1,(int32_t[]){vvn});
    RS(vq,cShq,q3); RS(vkn,cShk,kn3); RS(vvn,cShk,vn3);
    // RoPE q (cos/sin 模型输入)
    SL(q3,cSt0,cSzQ,q1); SL(q3,cStHD2,cSzQ,q2); MUL3(q2,cNeg1,nq2); CAT(nq2,q1,cAxis2,rotq);
    MUL3(q3,vcos,qc); MUL3(rotq,vsin,qs); ADD3(qc,qs,qR);
    // RoPE k
    SL(kn3,cSt0,cSzK,k1s); SL(kn3,cStHD2,cSzK,k2s); MUL3(k2s,cNeg1,nk2); CAT(nk2,k1s,cAxis2,rotk);
    MUL3(kn3,vcos,kcc); MUL3(rotk,vsin,ks); ADD3(kcc,ks,kR);
    // KV concat & GQA
    op(ANEURALNETWORKS_TRANSPOSE,2,(int32_t[]){vkc,cPerm},1,(int32_t[]){kcTT});
    op(ANEURALNETWORKS_TRANSPOSE,2,(int32_t[]){vvc,cPerm},1,(int32_t[]){vcTT});
    CAT(kcTT,kR,cAxis1,Kall); CAT(vcTT,vn3,cAxis1,Vall);
    SL(Kall,cSt0,cSz1K,kA); SL(Kall,cSt1,cSz1K,kB);
    CAT(kA,kA,cAxis0,ka2); CAT(ka2,ka2,cAxis0,ka4); CAT(ka4,ka4,cAxis0,ka8); SL(ka8,cSt0,cSz7,ka7);
    CAT(kB,kB,cAxis0,kb2); CAT(kb2,kb2,cAxis0,kb4); CAT(kb4,kb4,cAxis0,kb8); SL(kb8,cSt0,cSz7,kb7);
    CAT(ka7,kb7,cAxis0,K14);
    SL(Vall,cSt0,cSz1K,vA); SL(Vall,cSt1,cSz1K,vB);
    CAT(vA,vA,cAxis0,va2); CAT(va2,va2,cAxis0,va4); CAT(va4,va4,cAxis0,va8); SL(va8,cSt0,cSz7,va7);
    CAT(vB,vB,cAxis0,vb2); CAT(vb2,vb2,cAxis0,vb4); CAT(vb4,vb4,cAxis0,vb8); SL(vb8,cSt0,cSz7,vb7);
    CAT(va7,vb7,cAxis0,V14);

    uint32_t ids[5]={(uint32_t)vx,(uint32_t)vkc,(uint32_t)vvc,(uint32_t)vcos,(uint32_t)vsin};
    uint32_t outs[3]={(uint32_t)qR,(uint32_t)K14,(uint32_t)V14};
    ANeuralNetworksModel_identifyInputsAndOutputs(m,5,ids,3,outs);
    return compile_neuron("m1", li);
}

// ---------- Model 2: tail (x, attn -> out) ----------
static ANeuralNetworksCompilation* build_m2(const Layer* w, int li){
    ANeuralNetworksModel_create(&m); gi=0;
    float s_attn=w->scales[4], s_vo=w->scales[5], s_h2=w->scales[6], s_gate=w->scales[7], s_up=w->scales[8], s_prod=w->scales[9], s_down=w->scales[10];
    float sw_o=w->scales[14], sw_g=w->scales[15], sw_u=w->scales[16], sw_d=w->scales[17];
    uint32_t dH[2]={1,H}, dI[2]={1,INTER}, d11[2]={1,1}, dQ[2]={H,H}, dWg[2]={INTER,H}, dWd[2]={H,INTER}, dH1[1]={H}, dI1[1]={INTER}, d1[1]={1};
    int32_t zv=0, ax1v=1; float epsv=1e-6f;
    cAct=ADDS(0); int32_t cOne=ADDS(1);
    int32_t cAxes=addI32c(1,d1,&ax1v,4,0);
    int32_t cEps=addFc(2,d11,&epsv,4);
    int32_t cLn2=addFc(2,dH,w->ln2,4*H);
    int32_t* zbH_i=calloc(H,4); int32_t* zbI_i=calloc(INTER,4);
    int32_t cWo=addQc(2,dQ,w->Wo,(uint32_t)((size_t)H*H),sw_o);
    int32_t cZbH=addI32c(1,dH1,zbH_i,4*H,s_attn*sw_o);
    int32_t cWg=addQc(2,dWg,w->Wg,(uint32_t)((size_t)INTER*H),sw_g);
    int32_t cWu=addQc(2,dWg,w->Wu,(uint32_t)((size_t)INTER*H),sw_u);
    int32_t cZbIg=addI32c(1,dI1,zbI_i,4*INTER,s_h2*sw_g);
    int32_t cZbIu=addI32c(1,dI1,zbI_i,4*INTER,s_h2*sw_u);
    int32_t cWd=addQc(2,dWd,w->Wd,(uint32_t)((size_t)INTER*H),sw_d);
    int32_t cZbHd=addI32c(1,dH1,zbH_i,4*H,s_prod*sw_d);
    int32_t vx=addF(2,dH), vattn=addF(2,dH);
    int32_t vattnq=addQ(2,dH,s_attn), vo_q=addQ(2,dH,s_vo), h2q=addQ(2,dH,s_h2);
    int32_t gate_q=addQ(2,dI,s_gate), up_q=addQ(2,dI,s_up), prod_q=addQ(2,dI,s_prod), down_q=addQ(2,dH,s_down);
    int32_t vo=addF(2,dH), x1=addF(2,dH);
    int32_t mean2=addF(2,d11), diff2=addF(2,dH), sq2=addF(2,dH), var2=addF(2,d11), varE2=addF(2,d11), rstd2=addF(2,d11), norm2=addF(2,dH), h2=addF(2,dH);
    int32_t gate=addF(2,dI), up=addF(2,dI), sigg=addF(2,dI), silu=addF(2,dI), prod=addF(2,dI), down=addF(2,dH), vout=addF(2,dH);

    op(ANEURALNETWORKS_QUANTIZE,1,(int32_t[]){vattn},1,(int32_t[]){vattnq});
    FC(vattnq,cWo,cZbH,vo_q);
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){vo_q},1,(int32_t[]){vo});
    ADD3(vx,vo,x1);
    MEAN3(x1,cAxes,cOne,mean2); SUB3(x1,mean2,diff2); MUL3(diff2,diff2,sq2); MEAN3(sq2,cAxes,cOne,var2);
    ADD3(var2,cEps,varE2); op(ANEURALNETWORKS_SQRT,1,(int32_t[]){varE2},1,(int32_t[]){rstd2}); DIV3(diff2,rstd2,norm2); MUL3(norm2,cLn2,h2);
    op(ANEURALNETWORKS_QUANTIZE,1,(int32_t[]){h2},1,(int32_t[]){h2q});
    FC(h2q,cWg,cZbIg,gate_q); FC(h2q,cWu,cZbIu,up_q);
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){gate_q},1,(int32_t[]){gate});
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){up_q},1,(int32_t[]){up});
    op(ANEURALNETWORKS_LOGISTIC,1,(int32_t[]){gate},1,(int32_t[]){sigg});
    MUL3(gate,sigg,silu); MUL3(silu,up,prod);
    op(ANEURALNETWORKS_QUANTIZE,1,(int32_t[]){prod},1,(int32_t[]){prod_q});
    FC(prod_q,cWd,cZbHd,down_q);
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){down_q},1,(int32_t[]){down});
    ADD3(x1,down,vout);

    uint32_t ids[2]={(uint32_t)vx,(uint32_t)vattn}, outs[1]={(uint32_t)vout};
    ANeuralNetworksModel_identifyInputsAndOutputs(m,2,ids,1,outs);
    return compile_neuron("m2", li);
}

// ---------- LM head: hq [1,H] -> logits [1,VOCAB] ----------
static ANeuralNetworksCompilation* build_lmhead(void){
    ANeuralNetworksModel_create(&m); gi=0;
    uint32_t dH[2]={1,H}, dW[2]={VOCAB,H}, dV[1]={VOCAB}, dOut[2]={1,VOCAB};
    cAct=ADDS(0);
    int32_t* zb=calloc(VOCAB,4);
    int32_t vin=addQ(2,dH,g_s_final);
    int32_t cW=addQc(2,dW,g_Wlm,(uint32_t)((size_t)VOCAB*H),g_sw_lm);
    int32_t cB=addI32c(1,dV,zb,4*VOCAB,g_s_final*g_sw_lm);
    int32_t vout=addQ(2,dOut,g_s_logits);
    FC(vin,cW,cB,vout);
    uint32_t ids[1]={(uint32_t)vin}, outs[1]={(uint32_t)vout};
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs);
    return compile_neuron("lmhead", 0);
}

// ---------- host helpers ----------
static float h2f(uint16_t h){ uint32_t sign=(h&0x8000u)<<16; uint32_t e=(h>>10)&0x1f; uint32_t m=h&0x3ff; uint32_t x;
    if(e==0){ if(m==0) x=sign; else { int sh=0; while(!(m&0x400)){m<<=1;sh++;} x=sign|((127-15-sh+1)<<23)|((m&0x3ff)<<13);} }
    else if(e==31){ x=sign|0x7f800000|(m<<13);} else x=sign|((e-15+127)<<23)|(m<<13);
    float f; memcpy(&f,&x,4); return f; }

static void host_rmsnorm(const float* x, const float* w, float* out){
    float ss=0; for(int i=0;i<H;i++) ss += x[i]*x[i];
    float rstd = 1.0f/sqrtf(ss/H + 1e-6f);
    for(int i=0;i<H;i++) out[i] = x[i]*rstd*w[i];
}

static float cache_k[NKV][CTXM][HD], cache_v[NKV][CTXM][HD];

static void host_attention(const float* qR, const float* K14, const float* V14, int pos, float* attn){
    // rows: positions 0..pos-1 -> t; new token -> index CTXM
    const int stride = (CTXM+1)*HD;
    for(int h=0;h<NH;h++){
        float sc[CTXM+1], mx=-1e30f;
        const float* qh = qR + h*HD;
        for(int t=0;t<=pos;t++){
            int row = (t < pos) ? t : CTXM;
            const float* kh = K14 + h*stride + (size_t)row*HD;
            float s=0; for(int d=0;d<HD;d++) s += qh[d]*kh[d];
            s *= 1.0f/sqrtf((float)HD);
            sc[t]=s; if(s>mx) mx=s;
        }
        float sum=0; for(int t=0;t<=pos;t++){ sc[t]=expf(sc[t]-mx); sum+=sc[t]; }
        float inv=1.0f/sum; for(int t=0;t<=pos;t++) sc[t]*=inv;
        for(int d=0;d<HD;d++){
            float s=0;
            for(int t=0;t<=pos;t++){ int row=(t<pos)?t:CTXM; s += sc[t]*V14[h*stride + (size_t)row*HD + d]; }
            attn[h*HD+d]=s;
        }
    }
    (void)cache_k; (void)cache_v;
}

static void update_cache(const float* K14, const float* V14, int pos){
    const int stride=(CTXM+1)*HD;
    // heads 0..6 = kv0, 7..13 = kv1
    memcpy(cache_k[0][pos], K14 + 0*stride + (size_t)CTXM*HD, HD*4);
    memcpy(cache_k[1][pos], K14 + 7*stride + (size_t)CTXM*HD, HD*4);
    memcpy(cache_v[0][pos], V14 + 0*stride + (size_t)CTXM*HD, HD*4);
    memcpy(cache_v[1][pos], V14 + 7*stride + (size_t)CTXM*HD, HD*4);
}

static int run_m1(ANeuralNetworksCompilation* comp, const float* x, float* qR, float* K14, float* V14, const float* cosv, const float* sinv, int pos){
    static float kc[CTXM*NKV*HD], vc[CTXM*NKV*HD];
    memset(kc,0,sizeof kc); memset(vc,0,sizeof vc);
    for(int t=0;t<pos;t++) for(int kv=0;kv<NKV;kv++) for(int d=0;d<HD;d++){
        kc[(t*NKV+kv)*HD+d]=cache_k[kv][t][d];
        vc[(t*NKV+kv)*HD+d]=cache_v[kv][t][d];
    }
    ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
    ANeuralNetworksExecution_setInput(ex,0,NULL,x,4*H);
    ANeuralNetworksExecution_setInput(ex,1,NULL,kc,4*CTXM*NKV*HD);
    ANeuralNetworksExecution_setInput(ex,2,NULL,vc,4*CTXM*NKV*HD);
    ANeuralNetworksExecution_setInput(ex,3,NULL,cosv,4*HD);
    ANeuralNetworksExecution_setInput(ex,4,NULL,sinv,4*HD);
    ANeuralNetworksExecution_setOutput(ex,0,NULL,qR,4*NH*HD);
    ANeuralNetworksExecution_setOutput(ex,1,NULL,K14,4*(size_t)NH*(CTXM+1)*HD);
    ANeuralNetworksExecution_setOutput(ex,2,NULL,V14,4*(size_t)NH*(CTXM+1)*HD);
    int rc=ANeuralNetworksExecution_compute(ex);
    ANeuralNetworksExecution_free(ex);
    return rc;
}

static int run_m2(ANeuralNetworksCompilation* comp, const float* x, const float* attn, float* out){
    ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
    ANeuralNetworksExecution_setInput(ex,0,NULL,x,4*H);
    ANeuralNetworksExecution_setInput(ex,1,NULL,attn,4*H);
    ANeuralNetworksExecution_setOutput(ex,0,NULL,out,4*H);
    int rc=ANeuralNetworksExecution_compute(ex);
    ANeuralNetworksExecution_free(ex);
    return rc;
}

static int run_lm(ANeuralNetworksCompilation* comp, const int8_t* hq, int8_t* logits){
    ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
    ANeuralNetworksExecution_setInput(ex,0,NULL,hq,H);
    ANeuralNetworksExecution_setOutput(ex,0,NULL,logits,VOCAB);
    int rc=ANeuralNetworksExecution_compute(ex);
    ANeuralNetworksExecution_free(ex);
    return rc;
}

int main(int argc, char** argv){
    const char* path = argc>1 ? argv[1] : "/data/local/tmp/q8_full.bin";
    int fd=open(path,O_RDONLY); if(fd<0){perror("open");return 1;}
    struct stat st; fstat(fd,&st); size_t fsz=st.st_size;
    uint8_t* base=mmap(NULL,fsz,PROT_READ,MAP_PRIVATE,fd,0); if(base==MAP_FAILED){perror("mmap");return 1;}
    uint8_t* p=base;
    if(memcmp(p,"Q85ENG",6)){printf("bad magic\n");return 1;} p+=8;
    int hdr[10]; memcpy(hdr,p,40); p+=40;
    printf("header: NL=%d H=%d NH=%d NKV=%d HD=%d INTER=%d VOCAB=%d CTXM=%d\n",hdr[0],hdr[1],hdr[2],hdr[3],hdr[4],hdr[5],hdr[6],hdr[7]);
    if(hdr[0]!=NL||hdr[1]!=H||hdr[6]!=VOCAB||hdr[7]!=CTXM){printf("config mismatch\n");return 1;}
    g_embed=(uint16_t*)p; p += (size_t)VOCAB*H*2;
    g_final_norm=(float*)p; p += (size_t)H*4;
    g_s_final=((float*)p)[0]; g_s_logits=((float*)p)[1]; p+=8;
    g_sw_lm=*(float*)p; p+=4;
    g_Wlm=(int8_t*)p; p += (size_t)VOCAB*H;
    for(int l=0;l<NL;l++){
        Layer* w=&layers[l];
        memcpy(w->scales,p,18*4); p+=18*4;
        w->ln1=(float*)p; p+=H*4;
        w->ln2=(float*)p; p+=H*4;
        w->bq=(int32_t*)p; p+=(size_t)H*4;
        w->bk=(int32_t*)p; p+=(size_t)NKV*HD*4;
        w->bv=(int32_t*)p; p+=(size_t)NKV*HD*4;
        w->Wq=(int8_t*)p; p+=(size_t)H*H;
        w->Wk=(int8_t*)p; p+=(size_t)NKV*HD*H;
        w->Wv=(int8_t*)p; p+=(size_t)NKV*HD*H;
        w->Wo=(int8_t*)p; p+=(size_t)H*H;
        w->Wg=(int8_t*)p; p+=(size_t)INTER*H;
        w->Wu=(int8_t*)p; p+=(size_t)INTER*H;
        w->Wd=(int8_t*)p; p+=(size_t)H*INTER;
    }
    printf("parsed file, remaining=%zu\n", fsz - (size_t)(p-base));

    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(n&&!strcmp(n,"mtk-neuron_shim")) g_neuron=d; }
    if(!g_neuron){printf("no neuron\n");return 1;}

    const char* mode = argc>2 ? argv[2] : "run";
    if (!strncmp(mode,"c",1) && mode[1]) { g_cache=1; }
    const char* cenv=getenv("NN_CACHE_DIR"); if(cenv) g_cache_dir=cenv;
    if (g_cache) mkdir(g_cache_dir, 0777);
    int nlim = NL, lstart = 0;
    if (strcmp(mode,"run")) { if (argc>3) lstart=atoi(argv[3]); if (argc>4) nlim=lstart+atoi(argv[4]); }
    if (nlim>NL) nlim=NL;
    const char* mode2 = mode;
    if (mode[0]=='c' && mode[1]=='c') mode2 = mode+1; // ccm1 -> cm1
    int cm1 = !strcmp(mode2,"cm1") || !strcmp(mode,"run");
    int cm2 = !strcmp(mode2,"cm2") || !strcmp(mode,"run");
    if (strcmp(mode,"run")) { if (argc<=3) nlim = NL; }
    ANeuralNetworksCompilation* m1[NL]; ANeuralNetworksCompilation* m2[NL];
    memset(m1,0,sizeof m1); memset(m2,0,sizeof m2);
    struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
    for(int l=0;l<NL;l++){
        if (cm1 && l>=lstart && l<nlim) { m1[l]=build_m1(&layers[l], l); printf("m1 L%d done\n",l); fflush(stdout); if(!m1[l]) { printf("build m1 L%d failed\n",l); return 1; } }
        if (cm2 && l>=lstart && l<nlim) { m2[l]=build_m2(&layers[l], l); printf("m2 L%d done\n",l); fflush(stdout); if(!m2[l]) { printf("build m2 L%d failed\n",l); return 1; } }
        if(l%4==3){ clock_gettime(CLOCK_MONOTONIC,&t1); printf("compiled up to L%d (%.0fs)\n", l, (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)/1e9); fflush(stdout); }
    }
    if (!strcmp(mode,"cf1") || !strcmp(mode,"cf2")) {
        int is2 = !strcmp(mode,"cf2");
        ANeuralNetworksCompilation* tmp;
        for(int i=0;i<nlim;i++){
            tmp = is2 ? build_m2(&layers[i%NL], i) : build_m1(&layers[i%NL], i);
            printf("%s[free] %d: %s\n", is2?"m2":"m1", i, tmp?"ok":"FAIL"); fflush(stdout);
            if(!tmp) return 1;
            ANeuralNetworksCompilation_free(tmp);
        }
        clock_gettime(CLOCK_MONOTONIC,&t1);
        printf("compile+free x%d done in %.1fs\n", nlim, (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)/1e9);
        return 0;
    }
    if (strcmp(mode,"run")) {
        clock_gettime(CLOCK_MONOTONIC,&t1);
        printf("compile-only %s done in %.1fs\n", mode, (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)/1e9);
        return 0;
    }
    ANeuralNetworksCompilation* lm = build_lmhead(); if(!lm){printf("build lmhead failed\n");return 1;}
    clock_gettime(CLOCK_MONOTONIC,&t1);
    printf("all compiled in %.1fs\n", (t1.tv_sec-t0.tv_sec)+(t1.tv_nsec-t0.tv_nsec)/1e9);

    // prompt: <|im_start|>user\nHello, how are you?<|im_end|>\n<|im_start|>assistant\n
    int seq[128]={151644,872,198,9707,11,1246,525,498,30,151645,198,151644,77091,198};
    int P=14, GEN=16;
    static float x[H], attn[H], hout[H], xf[H], cosv[HD], sinv[HD];
    static float qR[NH*HD], K14[(size_t)NH*(CTXM+1)*HD], V14[(size_t)NH*(CTXM+1)*HD];
    static int8_t hq[H], logits[VOCAB];
    double invf[HD/2]; for(int j=0;j<HD/2;j++) invf[j]=pow(THETA, -(double)(2*j)/(double)HD);
    int total_steps=P+GEN;
    for(int step=0; step<total_steps-1; step++){
        int tok=seq[step];
        for(int i=0;i<H;i++) x[i]=h2f(g_embed[(size_t)tok*H+i]);
        double pos=(double)step;
        for(int j=0;j<HD/2;j++){ float c=(float)cos(pos*invf[j]), s=(float)sin(pos*invf[j]); cosv[j]=c; cosv[j+HD/2]=c; sinv[j]=s; sinv[j+HD/2]=s; }
        for(int l=0;l<NL;l++){
            if(run_m1(m1[l], x, qR, K14, V14, cosv, sinv, step)){ printf("m1 run fail L%d step %d\n",l,step); return 1; }
            host_attention(qR, K14, V14, step, attn);
            update_cache(K14, V14, step);
            if(run_m2(m2[l], x, attn, hout)){ printf("m2 run fail L%d step %d\n",l,step); return 1; }
            memcpy(x, hout, sizeof x);
        }
        host_rmsnorm(x, g_final_norm, xf);
        for(int i=0;i<H;i++){ float v=roundf(xf[i]/g_s_final); if(v>127)v=127; if(v<-127)v=-127; hq[i]=(int8_t)v; }
        if(run_lm(lm, hq, logits)){ printf("lm run fail step %d\n",step); return 1; }
        int best=(int8_t)-127, bi=-1;
        for(int i=0;i<VOCAB;i++){ if(logits[i]>best){best=logits[i];bi=i;} }
        if(step>=P-1){
            seq[step+1]=bi;
            printf("GEN step=%d tok=%d logit=%.4f\n", step-P+1, bi, (float)best*g_s_logits);
            fflush(stdout);
        }
    }
    printf("SEQ:"); for(int i=0;i<P+GEN;i++) printf(" %d", seq[i]); printf("\n");
    return 0;
}
