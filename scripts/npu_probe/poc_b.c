// PoC-B: 单 token 注意力块 (NH=2, HD=16, CTX=8, fp32)；BATCH_MATMUL 走混合设备列表 {neuron, nnapi-reference}
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <android/NeuralNetworks.h>

#define H 32
#define NH 2
#define HD 16
#define CTX 8
static float x_in[H], kc_in[CTX*H], vc_in[CTX*H];
static float Wq[H*H], Wk[H*H], Wv[H*H], Wo[H*H];
static float ref_out[H], nn_out[H];
static float frand(uint32_t* s){ *s = *s * 1664525u + 1013904223u; return ((float)(*s >> 8) / 16777216.0f) * 0.2f - 0.1f; }
static void fc(const float* x, const float* W, float* y, int rows, int cols){ for(int o=0;o<rows;o++){ float s=0; for(int k=0;k<cols;k++) s += W[o*cols+k]*x[k]; y[o]=s; } }
static void reference(void) {
    float q[H], kn[H], vn[H];
    fc(x_in, Wq, q, H, H); fc(x_in, Wk, kn, H, H); fc(x_in, Wv, vn, H, H);
    float K[(CTX+1)*H], V[(CTX+1)*H];
    memcpy(K, kc_in, sizeof kc_in); memcpy(K + CTX*H, kn, sizeof kn);
    memcpy(V, vc_in, sizeof vc_in); memcpy(V + CTX*H, vn, sizeof vn);
    float attn[H]; const float sc = 1.0f/sqrtf((float)HD);
    for (int h=0; h<NH; h++) {
        float sb[CTX+1], mx=-1e30f;
        for (int t=0; t<=CTX; t++){ float s=0; for(int d=0;d<HD;d++) s += q[h*HD+d]*K[t*H+h*HD+d]; s*=sc; sb[t]=s; if(s>mx) mx=s; }
        float sum=0; for (int t=0;t<=CTX;t++){ sb[t]=expf(sb[t]-mx); sum+=sb[t]; }
        for (int t=0;t<=CTX;t++) sb[t]/=sum;
        for (int d=0; d<HD; d++){ float s=0; for(int t=0;t<=CTX;t++) s += sb[t]*V[t*H+h*HD+d]; attn[h*HD+d]=s; }
    }
    fc(attn, Wo, ref_out, H, H);
}

int main(void) {
    uint32_t seed=777;
    for (int i=0;i<H*H;i++){ Wq[i]=frand(&seed); Wk[i]=frand(&seed); Wv[i]=frand(&seed); Wo[i]=frand(&seed); }
    for (int i=0;i<H;i++) x_in[i]=frand(&seed);
    for (int i=0;i<CTX*H;i++){ kc_in[i]=frand(&seed); vc_in[i]=frand(&seed); }
    reference();

    ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m);
    int32_t gi=0;
    #define ADDT(type, rank, dims, sc, zp) ({ ANeuralNetworksOperandType _t={type,(uint32_t)(rank),(dims),sc,zp}; ANeuralNetworksModel_addOperand(m,&_t); gi++; })
    #define ADDC(type, rank, dims, ptr, bytes, sc, zp) ({ int32_t _i=ADDT(type,rank,dims,sc,zp); ANeuralNetworksModel_setOperandValue(m,_i,ptr,(uint32_t)(bytes)); _i; })
    #define OP(op, ni, ...) ({ int32_t _o[1]={__VA_ARGS__}; (void)_o; })
    // 用显式数组的辅助宏
    #define DOOP(op, ni, in, no, out) ({ uint32_t _i[8], _o[4]; for(int _k=0;_k<(ni);_k++) _i[_k]=(uint32_t)(in)[_k]; for(int _k=0;_k<(no);_k++) _o[_k]=(uint32_t)(out)[_k]; ANeuralNetworksModel_addOperation(m,op,ni,_i,no,_o); })
    uint32_t dH[2]={1,H}, dC[2]={CTX,H}, dHc[2]={H,H};
    float zerosH[H]={0}; int32_t one_v=1, zero_v=0;
    int32_t cWq=ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dHc,Wq,sizeof Wq,0,0);
    int32_t cWk=ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dHc,Wk,sizeof Wk,0,0);
    int32_t cWv=ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dHc,Wv,sizeof Wv,0,0);
    int32_t cWo=ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dHc,Wo,sizeof Wo,0,0);
    uint32_t dH1[1]={H};
    int32_t cBias=ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,1,dH1,zerosH,sizeof zerosH,0,0);
    int32_t cAct=ADDC(ANEURALNETWORKS_INT32,0,NULL,&zero_v,4,0,0);
    uint32_t shQ[3]={NH,1,HD}, shK[3]={NH,CTX,HD}, shK0[3]={CTX,NH,HD}, shA[2]={1,H};
    uint32_t r3[1]={3}, r2[1]={2};
    int32_t perm[3]={1,0,2};
    int32_t cShQ=ADDC(ANEURALNETWORKS_TENSOR_INT32,1,r3,shQ,12,0,0);
    int32_t cShK=ADDC(ANEURALNETWORKS_TENSOR_INT32,1,r3,shK,12,0,0);
    int32_t cShK0=ADDC(ANEURALNETWORKS_TENSOR_INT32,1,r3,shK0,12,0,0);
    int32_t cPerm=ADDC(ANEURALNETWORKS_TENSOR_INT32,1,r3,perm,12,0,0);
    int32_t cShA=ADDC(ANEURALNETWORKS_TENSOR_INT32,1,r2,shA,8,0,0);
    int32_t cAxis0=ADDC(ANEURALNETWORKS_INT32,0,NULL,&zero_v,4,0,0);
    int32_t cAxis1=ADDC(ANEURALNETWORKS_INT32,0,NULL,&one_v,4,0,0);
    int32_t cAdjT=ADDC(ANEURALNETWORKS_BOOL,0,NULL,&one_v,1,0,0);
    int32_t cAdjN=ADDC(ANEURALNETWORKS_BOOL,0,NULL,&zero_v,1,0,0);
    float beta=1.0f; int32_t cBeta=ADDC(ANEURALNETWORKS_FLOAT32,0,NULL,&beta,4,0,0);
    float scv=1.0f/sqrtf((float)HD); uint32_t d111[3]={1,1,1};
    int32_t cScale=ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,3,d111,&scv,4,0,0);

    uint32_t dQh[3]={NH,1,HD}, dK0[3]={CTX,NH,HD}, dK3[3]={NH,CTX,HD}, dKall[3]={NH,CTX+1,HD}, dP[3]={NH,1,CTX+1};
    int32_t vx =ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vkc=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dC,0,0);
    int32_t vvc=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dC,0,0);
    int32_t vq =ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vkn=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vvn=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vq3=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dQh,0,0);
    int32_t vkn3=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dQh,0,0);
    int32_t vvn3=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dQh,0,0);
    int32_t vkc0=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dK0,0,0);
    int32_t vvc0=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dK0,0,0);
    int32_t vkc3=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dK3,0,0);
    int32_t vvc3=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dK3,0,0);
    int32_t vKall=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dKall,0,0);
    int32_t vVall=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dKall,0,0);
    int32_t vScores=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dP,0,0);
    int32_t vScaled=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dP,0,0);
    int32_t vProbs=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dP,0,0);
    int32_t vCtx=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,3,dQh,0,0);
    int32_t vAttn=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vOut=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);

    int32_t fc1[4]={vx,cWq,cBias,cAct};   DOOP(ANEURALNETWORKS_FULLY_CONNECTED,4,fc1,1,(int32_t[]){vq});
    int32_t fc2[4]={vx,cWk,cBias,cAct};   DOOP(ANEURALNETWORKS_FULLY_CONNECTED,4,fc2,1,(int32_t[]){vkn});
    int32_t fc3[4]={vx,cWv,cBias,cAct};   DOOP(ANEURALNETWORKS_FULLY_CONNECTED,4,fc3,1,(int32_t[]){vvn});
    int32_t rs1[2]={vq,cShQ};             DOOP(ANEURALNETWORKS_RESHAPE,2,rs1,1,(int32_t[]){vq3});
    int32_t rs2[2]={vkn,cShQ};            DOOP(ANEURALNETWORKS_RESHAPE,2,rs2,1,(int32_t[]){vkn3});
    int32_t rs3[2]={vvn,cShQ};            DOOP(ANEURALNETWORKS_RESHAPE,2,rs3,1,(int32_t[]){vvn3});
    int32_t rs4[2]={vkc,cShK0};           DOOP(ANEURALNETWORKS_RESHAPE,2,rs4,1,(int32_t[]){vkc0});
    int32_t rs5[2]={vvc,cShK0};           DOOP(ANEURALNETWORKS_RESHAPE,2,rs5,1,(int32_t[]){vvc0});
    int32_t tr1[2]={vkc0,cPerm};          DOOP(ANEURALNETWORKS_TRANSPOSE,2,tr1,1,(int32_t[]){vkc3});
    int32_t tr2[2]={vvc0,cPerm};          DOOP(ANEURALNETWORKS_TRANSPOSE,2,tr2,1,(int32_t[]){vvc3});
    int32_t cc1[3]={vkc3,vkn3,cAxis1};    DOOP(ANEURALNETWORKS_CONCATENATION,3,cc1,1,(int32_t[]){vKall});
    int32_t cc2[3]={vvc3,vvn3,cAxis1};    DOOP(ANEURALNETWORKS_CONCATENATION,3,cc2,1,(int32_t[]){vVall});
    int32_t mm1[4]={vq3,vKall,cAdjN,cAdjT}; DOOP(ANEURALNETWORKS_BATCH_MATMUL,4,mm1,1,(int32_t[]){vScores});
    int32_t ml1[3]={vScores,cScale,cAct}; DOOP(ANEURALNETWORKS_MUL,3,ml1,1,(int32_t[]){vScaled});
    int32_t sm1[2]={vScaled,cBeta};       DOOP(ANEURALNETWORKS_SOFTMAX,2,sm1,1,(int32_t[]){vProbs});
    int32_t mm2[4]={vProbs,vVall,cAdjN,cAdjN}; DOOP(ANEURALNETWORKS_BATCH_MATMUL,4,mm2,1,(int32_t[]){vCtx});
    int32_t rs6[2]={vCtx,cShA};           DOOP(ANEURALNETWORKS_RESHAPE,2,rs6,1,(int32_t[]){vAttn});
    int32_t fc4[4]={vAttn,cWo,cBias,cAct}; DOOP(ANEURALNETWORKS_FULLY_CONNECTED,4,fc4,1,(int32_t[]){vOut});

    uint32_t ids[3]={(uint32_t)vx,(uint32_t)vkc,(uint32_t)vvc}, outs[1]={(uint32_t)vOut};
    ANeuralNetworksModel_identifyInputsAndOutputs(m,3,ids,1,outs);
    int rc=ANeuralNetworksModel_finish(m);
    printf("model finish rc=%d\n", rc);
    if (rc) return 1;

    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    ANeuralNetworksDevice* devs[2]={NULL,NULL};
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        if(n && !strcmp(n,"mtk-neuron_shim")) devs[0]=d;
        if(n && !strcmp(n,"nnapi-reference")) devs[1]=d; }
    printf("devs: neuron=%p ref=%p\n", (void*)devs[0], (void*)devs[1]);

    ANeuralNetworksCompilation* comp=NULL;
    struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
    ANeuralNetworksDevice* only_ref[1]={devs[1]};
    if (getenv("POC_REF_ONLY")) rc=ANeuralNetworksCompilation_createForDevices(m,only_ref,1,&comp);
    else rc=ANeuralNetworksCompilation_createForDevices(m,devs,2,&comp);
    if(!rc) rc=ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER);
    if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
    clock_gettime(CLOCK_MONOTONIC,&t1);
    printf("compile(mixed) rc=%d in %.0f ms\n", rc, (t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6);
    if (rc) return 1;

    clock_gettime(CLOCK_MONOTONIC,&t0);
    for (int it=0; it<10; it++) {
        ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
        ANeuralNetworksExecution_setInput(ex,0,NULL,x_in,sizeof x_in);
        ANeuralNetworksExecution_setInput(ex,1,NULL,kc_in,sizeof kc_in);
        ANeuralNetworksExecution_setInput(ex,2,NULL,vc_in,sizeof vc_in);
        ANeuralNetworksExecution_setOutput(ex,0,NULL,nn_out,sizeof nn_out);
        rc=ANeuralNetworksExecution_compute(ex);
        ANeuralNetworksExecution_free(ex);
        if (rc){ printf("compute rc=%d at %d\n", rc, it); return 1; }
    }
    clock_gettime(CLOCK_MONOTONIC,&t1);
    double ms=((t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6)/10.0;
    printf("10 iters: %.2f ms/iter\n", ms);
    float maxd=0; int maxi=0;
    for(int i=0;i<H;i++){ float d=fabsf(ref_out[i]-nn_out[i]); if(d>maxd){maxd=d;maxi=i;} }
    printf("max abs diff = %g at %d (ref=%.6f nn=%.6f)\n", maxd, maxi, ref_out[maxi], nn_out[maxi]);
    return 0;
}
