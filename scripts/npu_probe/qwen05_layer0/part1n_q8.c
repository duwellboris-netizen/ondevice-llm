
// PoC-C: Qwen2.5-0.5B layer0 完整解码步 NNAPI 图 (fp32, 单 token, pos=5, CTX=8)
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <android/NeuralNetworks.h>

#define H 896
#define NH 14
#define NKV 2
#define HD 64
#define INTER 4864
#define CTX 8

static ANeuralNetworksModel* m; static int32_t gi;
static int32_t addT(int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp){
    ANeuralNetworksOperandType t={type,rank,dims,sc,zp}; ANeuralNetworksModel_addOperand(m,&t); return gi++;
}
static int32_t addF(uint32_t rank, const uint32_t* dims){ return addT(ANEURALNETWORKS_TENSOR_FLOAT32, rank, dims, 0, 0); }
static int32_t addQ(uint32_t rank, const uint32_t* dims, float sc){ ANeuralNetworksOperandType t={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,rank,dims,sc,0}; ANeuralNetworksModel_addOperand(m,&t); return gi++; }
static int32_t addQC(uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes, float sc){ int32_t i=addQ(rank,dims,sc); ANeuralNetworksModel_setOperandValue(m,i,d,bytes); return i; }
static int32_t addI32C(uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes, float sc){ ANeuralNetworksOperandType t={ANEURALNETWORKS_TENSOR_INT32,rank,dims,sc,0}; ANeuralNetworksModel_addOperand(m,&t); int32_t i=gi++; ANeuralNetworksModel_setOperandValue(m,i,d,bytes); return i; }
static int32_t addC(int32_t type, uint32_t rank, const uint32_t* dims, const void* data, uint32_t bytes){
    int32_t i = addT(type, rank, dims, 0, 0);
    if (ANeuralNetworksModel_setOperandValue(m, i, data, bytes) != 0) { printf("setOperandValue fail idx=%d bytes=%u\n", i, bytes); exit(1); }
    return i;
}
static int32_t ADDS(int32_t v){ return addC(ANEURALNETWORKS_INT32, 0, NULL, &v, 4); }
static int32_t ADDB(int v){ uint8_t b=(uint8_t)v; return addC(ANEURALNETWORKS_BOOL, 0, NULL, &b, 1); }
static int32_t ADDVEC(const int32_t* v, int n){ uint32_t d=(uint32_t)n; return addC(ANEURALNETWORKS_TENSOR_INT32, 1, &d, v, 4*n); }
static void op(int32_t opcode, int ni, const int32_t* in, int no, const int32_t* out){
    uint32_t ii[8], oo[4];
    for (int i=0;i<ni;i++) ii[i]=(uint32_t)in[i];
    for (int i=0;i<no;i++) oo[i]=(uint32_t)out[i];
    int rc = ANeuralNetworksModel_addOperation(m, opcode, ni, ii, no, oo);
    if (rc) printf("addOp fail op=%d rc=%d\n", opcode, rc);
}
static float* rf(FILE* f, size_t n){ float* p=malloc(n*4); if(fread(p,4,n,f)!=n){fprintf(stderr,"read fail n=%zu\n",n); exit(1);} return p; }

int main(int argc, char** argv) {
    FILE* f = fopen("/data/local/tmp/poc_c_q8.bin", "rb");
    if (!f) { perror("open q8"); return 1; }
    float* x    = rf(f, H);
    float* kc   = rf(f, (size_t)CTX*NKV*HD);
    float* vc   = rf(f, (size_t)CTX*NKV*HD);
    float* cosw = rf(f, HD);
    float* sinw = rf(f, HD);
    float* ln1  = rf(f, H);
    float* ln2  = rf(f, H);
    float* refout = rf(f, H);
    float scales[18]; if (fread(scales, 4, 18, f) != 18) return 1;
    int8_t* Wq=malloc((size_t)H*H); if(fread(Wq,1,(size_t)H*H,f)!=(size_t)H*H) return 1;
    int8_t* Wk=malloc((size_t)NKV*HD*H); if(fread(Wk,1,(size_t)NKV*HD*H,f)!=(size_t)NKV*HD*H) return 1;
    int8_t* Wv=malloc((size_t)NKV*HD*H); if(fread(Wv,1,(size_t)NKV*HD*H,f)!=(size_t)NKV*HD*H) return 1;
    int8_t* Wo=malloc((size_t)H*H); if(fread(Wo,1,(size_t)H*H,f)!=(size_t)H*H) return 1;
    int8_t* Wg=malloc((size_t)INTER*H); if(fread(Wg,1,(size_t)INTER*H,f)!=(size_t)INTER*H) return 1;
    int8_t* Wu=malloc((size_t)INTER*H); if(fread(Wu,1,(size_t)INTER*H,f)!=(size_t)INTER*H) return 1;
    int8_t* Wd=malloc((size_t)H*INTER); if(fread(Wd,1,(size_t)H*INTER,f)!=(size_t)H*INTER) return 1;
    int32_t* bq_i=malloc(4*H); if(fread(bq_i,4,H,f)!=H) return 1;
    int32_t* bk_i=malloc(4*NKV*HD); if(fread(bk_i,4,NKV*HD,f)!=NKV*HD) return 1;
    int32_t* bv_i=malloc(4*NKV*HD); if(fread(bv_i,4,NKV*HD,f)!=NKV*HD) return 1;
    fclose(f);
    (void)ln2; (void)refout; (void)Wo; (void)Wg; (void)Wu; (void)Wd;
    float s_h1=scales[0], s_q=scales[1], s_k=scales[2], s_v=scales[3], sw_q=scales[11], sw_k=scales[12], sw_v=scales[13];

    ANeuralNetworksModel_create(&m); gi = 0;
    ANeuralNetworksModel_create(&m); gi = 0;
    uint32_t dH[2]={1,H}, dI[2]={1,INTER}, d11[2]={1,1}, dWq[2]={H,H}, dWkO[2]={NKV*HD,H}, dWkb[1]={NKV*HD}, dN1[2]={1,NKV*HD},
             dWg[2]={INTER,H}, dWd[2]={H,INTER}, dHc[1]={H}, dIc[1]={INTER};
    uint32_t dQh[3]={NH,1,HD}, dKh[3]={NKV,1,HD}, dQhalf[3]={NH,1,HD/2}, dKhalf[3]={NKV,1,HD/2};
    uint32_t dKC0[3]={CTX,NKV,HD}, dKCT[3]={NKV,CTX,HD}, dBuf[3]={NKV,CTX+1,HD};
    uint32_t dHd1[3]={1,CTX+1,HD}, dHd2[3]={2,CTX+1,HD}, dHd4[3]={4,CTX+1,HD}, dHd8[3]={8,CTX+1,HD}, dHd7[3]={7,CTX+1,HD}, dHd14[3]={NH,CTX+1,HD};
    uint32_t dP[3]={NH,1,CTX+1}, dA[2]={1,H}, dOI[2]={1,INTER};
    uint32_t dCS[3]={1,1,HD}, dS1[3]={1,1,1}, dR1[1]={1};

    float* zbH = calloc(H, 4); float* zbI = calloc(INTER, 4);
    float neg1=-1.0f, scalev=1.0f/sqrtf((float)HD), beta=1.0f, epsv=1e-6f; int32_t ax1v=1;
    int32_t cCos=addC(ANEURALNETWORKS_TENSOR_FLOAT32,3,dCS,cosw,4*HD);
    int32_t cSin=addC(ANEURALNETWORKS_TENSOR_FLOAT32,3,dCS,sinw,4*HD);
    int32_t cNeg1=addC(ANEURALNETWORKS_TENSOR_FLOAT32,3,dS1,&neg1,4);
    int32_t cScale=addC(ANEURALNETWORKS_TENSOR_FLOAT32,3,dS1,&scalev,4);
    int32_t cEps=addC(ANEURALNETWORKS_TENSOR_FLOAT32,2,d11,&epsv,4);
    int32_t cAct=ADDS(0), cAxis0=ADDS(0), cAxis1=ADDS(1), cAxis2=ADDS(2);
    int32_t cBeta=addC(ANEURALNETWORKS_FLOAT32,0,NULL,&beta,4);
    int32_t cAdjT=ADDB(1), cAdjN=ADDB(0);
    int32_t cAxes1=addC(ANEURALNETWORKS_TENSOR_INT32,1,dR1,&ax1v,4);
    int32_t cLn1=addC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,ln1,4*H);
    int32_t cBq=addI32C(1,dHc,bq_i,4*H,s_h1*sw_q);
    int32_t cBk=addI32C(1,dWkb,bk_i,4*NKV*HD,s_h1*sw_k);
    int32_t cBv=addI32C(1,dWkb,bv_i,4*NKV*HD,s_h1*sw_v);
    int32_t cWq=addQC(2,dWq,Wq,(uint32_t)((size_t)H*H),sw_q);
    int32_t cWk=addQC(2,dWkO,Wk,(uint32_t)((size_t)NKV*HD*H),sw_k);
    int32_t cWv=addQC(2,dWkO,Wv,(uint32_t)((size_t)NKV*HD*H),sw_v);
    int32_t st0[3]={0,0,0}, stHD2[3]={0,0,HD/2}, st1[3]={1,0,0};
    int32_t szQ[3]={NH,1,HD/2}, szK[3]={NKV,1,HD/2}, sz1K[3]={1,CTX+1,HD}, sz7[3]={7,CTX+1,HD};
    int32_t cSt0=ADDVEC(st0,3), cStHD2=ADDVEC(stHD2,3), cSt1=ADDVEC(st1,3);
    int32_t cSzQ=ADDVEC(szQ,3), cSzK=ADDVEC(szK,3), cSz1K=ADDVEC(sz1K,3), cSz7=ADDVEC(sz7,3);
    int32_t perm[3]={1,0,2}; int32_t cPerm=ADDVEC(perm,3);
    int32_t rsq[3]={NH,1,HD}, rsk[3]={NKV,1,HD}, rsa[2]={1,H};
    int32_t cShq=ADDVEC(rsq,3), cShk=ADDVEC(rsk,3), cSha=ADDVEC(rsa,2);

    int32_t vx=addF(2,dH), vkc=addF(3,dKC0), vvc=addF(3,dKC0);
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
    // (removed tail operands)

#define MUL3(a,b,o)   op(ANEURALNETWORKS_MUL,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define ADD3(a,b,o)   op(ANEURALNETWORKS_ADD,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define SUB3(a,b,o)   op(ANEURALNETWORKS_SUB,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define DIV3(a,b,o)   op(ANEURALNETWORKS_DIV,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define MEAN3(a,ax,kd,o) op(ANEURALNETWORKS_MEAN,3,(int32_t[]){a,ax,kd},1,(int32_t[]){o})
#define FC(a,w,bias,o) op(ANEURALNETWORKS_FULLY_CONNECTED,4,(int32_t[]){a,w,bias,cAct},1,(int32_t[]){o})
#define CAT(a,b,axis,o) op(ANEURALNETWORKS_CONCATENATION,3,(int32_t[]){a,b,axis},1,(int32_t[]){o})
#define SL(a,st,sz,o) op(ANEURALNETWORKS_SLICE,3,(int32_t[]){a,st,sz},1,(int32_t[]){o})
#define RS(a,sh,o) op(ANEURALNETWORKS_RESHAPE,2,(int32_t[]){a,sh},1,(int32_t[]){o})

    // RMSNorm1
    MEAN3(vx,cAxes1,cAxis1,mean1); SUB3(vx,mean1,diff1); MUL3(diff1,diff1,sq1); MEAN3(sq1,cAxes1,cAxis1,var1);
    ADD3(var1,cEps,varE1); op(ANEURALNETWORKS_SQRT,1,(int32_t[]){varE1},1,(int32_t[]){rstd1}); DIV3(diff1,rstd1,norm1); MUL3(norm1,cLn1,h1);
    // QKV
    op(ANEURALNETWORKS_QUANTIZE,1,(int32_t[]){h1},1,(int32_t[]){h1q});
    FC(h1q,cWq,cBq,vq_q); FC(h1q,cWk,cBk,vkn_q); FC(h1q,cWv,cBv,vvn_q);
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){vq_q},1,(int32_t[]){vq});
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){vkn_q},1,(int32_t[]){vkn});
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){vvn_q},1,(int32_t[]){vvn});
    RS(vq,cShq,q3); RS(vkn,cShk,kn3); RS(vvn,cShk,vn3);
    // RoPE q
    SL(q3,cSt0,cSzQ,q1); SL(q3,cStHD2,cSzQ,q2); MUL3(q2,cNeg1,nq2); CAT(nq2,q1,cAxis2,rotq);
    MUL3(q3,cCos,qc); MUL3(rotq,cSin,qs); ADD3(qc,qs,qR);
    // RoPE k
    SL(kn3,cSt0,cSzK,k1s); SL(kn3,cStHD2,cSzK,k2s); MUL3(k2s,cNeg1,nk2); CAT(nk2,k1s,cAxis2,rotk);
    MUL3(kn3,cCos,kcc); MUL3(rotk,cSin,ks); ADD3(kcc,ks,kR);
    // KV concat
    op(ANEURALNETWORKS_TRANSPOSE,2,(int32_t[]){vkc,cPerm},1,(int32_t[]){kcTT});
    op(ANEURALNETWORKS_TRANSPOSE,2,(int32_t[]){vvc,cPerm},1,(int32_t[]){vcTT});
    CAT(kcTT,kR,cAxis1,Kall); CAT(vcTT,vn3,cAxis1,Vall);
    // GQA 2 -> 14
    SL(Kall,cSt0,cSz1K,kA); SL(Kall,cSt1,cSz1K,kB);
    CAT(kA,kA,cAxis0,ka2); CAT(ka2,ka2,cAxis0,ka4); CAT(ka4,ka4,cAxis0,ka8); SL(ka8,cSt0,cSz7,ka7);
    CAT(kB,kB,cAxis0,kb2); CAT(kb2,kb2,cAxis0,kb4); CAT(kb4,kb4,cAxis0,kb8); SL(kb8,cSt0,cSz7,kb7);
    CAT(ka7,kb7,cAxis0,K14);
    SL(Vall,cSt0,cSz1K,vA); SL(Vall,cSt1,cSz1K,vB);
    CAT(vA,vA,cAxis0,va2); CAT(va2,va2,cAxis0,va4); CAT(va4,va4,cAxis0,va8); SL(va8,cSt0,cSz7,va7);
    CAT(vB,vB,cAxis0,vb2); CAT(vb2,vb2,cAxis0,vb4); CAT(vb4,vb4,cAxis0,vb8); SL(vb8,cSt0,cSz7,vb7);
    CAT(va7,vb7,cAxis0,V14);
    // attention moved to host
    // truncated at ctx3

    uint32_t ids[3]={(uint32_t)vx,(uint32_t)vkc,(uint32_t)vvc}, outs[3]={(uint32_t)qR,(uint32_t)K14,(uint32_t)V14};
    ANeuralNetworksModel_identifyInputsAndOutputs(m,3,ids,3,outs);
    int rc = ANeuralNetworksModel_finish(m);
    printf("model finish rc=%d (ops=%d operands=%d)\n", rc, gi, gi);
    if (rc) return 1;

    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    ANeuralNetworksDevice* devs[2]={NULL,NULL};
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        if(n && !strcmp(n,"mtk-neuron_shim")) devs[0]=d;
        if(n && !strcmp(n,"nnapi-reference")) devs[1]=d; }
    printf("devs: neuron=%p ref=%p\n", (void*)devs[0], (void*)devs[1]);
    ANeuralNetworksCompilation* comp=NULL;
    struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
    rc=ANeuralNetworksCompilation_createForDevices(m,&devs[0],1,&comp);
    if(!rc) rc=ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER);
    if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
    clock_gettime(CLOCK_MONOTONIC,&t1);
    printf("compile rc=%d in %.0f ms\n", rc, (t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6);
    if (rc) return 1;

    static float qr_buf[NH*HD], k14_buf[NH*(CTX+1)*HD], v14_buf[NH*(CTX+1)*HD];
    static float out[NH*(CTX+1)*HD + 64];
    int iters = 5;
    clock_gettime(CLOCK_MONOTONIC,&t0);
    for (int it=0; it<iters; it++) {
        ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
        ANeuralNetworksExecution_setInput(ex,0,NULL,x,4*H);
        ANeuralNetworksExecution_setInput(ex,1,NULL,kc,4*CTX*NKV*HD);
        ANeuralNetworksExecution_setInput(ex,2,NULL,vc,4*CTX*NKV*HD);
        ANeuralNetworksExecution_setOutput(ex,0,NULL,qr_buf,4*NH*HD);
        ANeuralNetworksExecution_setOutput(ex,1,NULL,k14_buf,4*NH*(CTX+1)*HD);
        ANeuralNetworksExecution_setOutput(ex,2,NULL,v14_buf,4*NH*(CTX+1)*HD);
        rc=ANeuralNetworksExecution_compute(ex);
        ANeuralNetworksExecution_free(ex);
        if (rc){ printf("compute rc=%d at iter %d\n", rc, it); return 1; }
    }
    clock_gettime(CLOCK_MONOTONIC,&t1);
    double ms=((t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6)/iters;
    printf("%d iters: %.2f ms/iter\n", iters, ms);
    // host 稳定 attention: qR [14,64] @ K14 [14,9,64]^T -> softmax -> @ V14
    static float attn[NH*HD];
    for (int h=0; h<NH; h++) {
        float sc[CTX+1], mx=-1e30f;
        for (int t=0; t<=CTX; t++){ float s=0; for(int d=0;d<HD;d++) s += qr_buf[h*HD+d]*k14_buf[(h*(CTX+1)+t)*HD+d]; s*=1.0f/sqrtf((float)HD); sc[t]=s; if(s>mx) mx=s; }
        float sum=0; for(int t=0;t<=CTX;t++){ sc[t]=expf(sc[t]-mx); sum+=sc[t]; }
        for(int t=0;t<=CTX;t++) sc[t]/=sum;
        for(int d=0;d<HD;d++){ float s=0; for(int t=0;t<=CTX;t++) s += sc[t]*v14_buf[(h*(CTX+1)+t)*HD+d]; attn[h*HD+d]=s; }
    }
    FILE* f2=fopen("/data/local/tmp/ref_attn.bin","rb");
    float* attn_ref=malloc(4*H); if(fread(attn_ref,4,H,f2)!=H) return 1; fclose(f2);
    float maxd=0; for(int i=0;i<H;i++){ float d=fabsf(attn[i]-attn_ref[i]); if(d>maxd) maxd=d; }
    printf("PART1N+HOST-ATTN: maxdiff_vs_numpy=%.5g attn[:4]=%.5f %.5f %.5f %.5f ref[:4]=%.5f %.5f %.5f %.5f\n", maxd, attn[0],attn[1],attn[2],attn[3], attn_ref[0],attn_ref[1],attn_ref[2],attn_ref[3]);
    return 0;
}
