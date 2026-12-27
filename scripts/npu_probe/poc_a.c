// PoC-A: RMSNorm + FFN (SwiGLU) 解码步，fp32，NNAPI 图，对比朴素参考实现
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <android/NeuralNetworks.h>

#define H 64
#define I 128
static float Wg[I*H], Wu[I*H], Wd[H*I], gamma[H], beta[H];
static float ref_out[H], nn_out[H], x_in[H];

static float frand(uint32_t* s){ *s = *s * 1664525u + 1013904223u; return ((float)(*s >> 8) / 16777216.0f) * 0.2f - 0.1f; }

static void reference(void) {
    // x_in -> rmsnorm -> ffn -> residual
    float mean=0, diff[H], sq[H], var=0, rstd, h[H];
    for (int i=0;i<H;i++) mean += x_in[i];
    mean /= H;
    for (int i=0;i<H;i++){ diff[i] = x_in[i]-mean; sq[i]=diff[i]*diff[i]; var += sq[i]; }
    var /= H; rstd = sqrtf(var + 1e-5f);
    for (int i=0;i<H;i++){ float n = diff[i]/rstd; h[i] = n*gamma[i] + beta[i]; }
    float gate[I], up[I];
    for (int o=0;o<I;o++){ float s1=0,s2=0; for(int k=0;k<H;k++){ s1 += Wg[o*H+k]*h[k]; s2 += Wu[o*H+k]*h[k]; } gate[o]=s1; up[o]=s2; }
    float silu[I], prod[I];
    for (int i=0;i<I;i++){ float sig = 1.0f/(1.0f+expf(-gate[i])); silu[i]=gate[i]*sig; prod[i]=silu[i]*up[i]; }
    for (int o=0;o<H;o++){ float s=0; for(int k=0;k<I;k++) s += Wd[o*I+k]*prod[k]; ref_out[o] = h[o] + s; }
}

typedef struct { int32_t n; } Dummy;

int main(void) {
    uint32_t seed=12345;
    for (int i=0;i<I*H;i++){ Wg[i]=frand(&seed); Wu[i]=frand(&seed); Wd[i]=frand(&seed); }
    for (int i=0;i<H;i++){ gamma[i]=0.5f+frand(&seed); beta[i]=frand(&seed); x_in[i]=frand(&seed); }
    reference();

    // ---- build NNAPI model ----
    ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m);
    int32_t gi=0;
    #define ADDT(type, rank, dims, sc, zp) ({ ANeuralNetworksOperandType _t={type,(uint32_t)(rank),(dims),sc,zp}; ANeuralNetworksModel_addOperand(m,&_t); gi++; })
    #define ADDC(type, rank, dims, ptr, bytes, sc, zp) ({ int32_t _i=ADDT(type,rank,dims,sc,zp); ANeuralNetworksModel_setOperandValue(m,_i,ptr,(uint32_t)(bytes)); _i; })
    uint32_t dH[2]={1,H}, dI[2]={1,I}, d1[2]={1,1}, d1d[1]={1}, dHc[2]={H,1}, dIc[2]={I,1}, dHc2[2]={I,H}, dHc3[2]={H,I};
    uint32_t dSeed[1]={1};
    // 标量/常量
    int32_t axes_v[1]={1}; float eps_v=1e-5f; int32_t zero_v=0, one_v=1;
    int32_t cAxes = ADDC(ANEURALNETWORKS_TENSOR_INT32,1,d1d,axes_v,4,0,0);
    int32_t cZero = ADDC(ANEURALNETWORKS_INT32,0,NULL,&zero_v,4,0,0);
    int32_t cEps  = ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,2,d1,&eps_v,4,0,0);
    int32_t cOneK = ADDC(ANEURALNETWORKS_INT32,0,NULL,&one_v,4,0,0);
    int32_t cGamma= ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,gamma,sizeof gamma,0,0);
    int32_t cBeta = ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,beta,sizeof beta,0,0);
    int32_t cWg   = ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dHc2,Wg,sizeof Wg,0,0); // [I,H]
    int32_t cWu   = ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dHc2,Wu,sizeof Wu,0,0);
    int32_t cWd   = ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dHc3,Wd,sizeof Wd,0,0); // [H,I]
    float zerosI[I]={0}, zerosH[H]={0};
    int32_t cBg   = ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,1,(uint32_t[]){I},zerosI,sizeof zerosI,0,0);
    int32_t cBu   = ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,1,(uint32_t[]){I},zerosI,sizeof zerosI,0,0);
    int32_t cBd   = ADDC(ANEURALNETWORKS_TENSOR_FLOAT32,1,(uint32_t[]){H},zerosH,sizeof zerosH,0,0);
    int32_t cAct  = ADDC(ANEURALNETWORKS_INT32,0,NULL,&zero_v,4,0,0);
    (void)dSeed; (void)cZero; (void)cOneK;

    // 中间 & 输入输出
    int32_t vx  = ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vMean=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,d1,0,0);
    int32_t vDiff=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vSq  =ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vVar =ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,d1,0,0);
    int32_t vVarE=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,d1,0,0);
    int32_t vRstd=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,d1,0,0);
    int32_t vNorm=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vScaled=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vH   =ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vGate=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dI,0,0);
    int32_t vUp  =ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dI,0,0);
    int32_t vSig =ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dI,0,0);
    int32_t vSilu=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dI,0,0);
    int32_t vProd=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dI,0,0);
    int32_t vDown=ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);
    int32_t vOut =ADDT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0,0);

    #define OP2(op, a, b, out) ({ uint32_t _i[2]={(uint32_t)(a),(uint32_t)(b)}, _o[1]={(uint32_t)(out)}; ANeuralNetworksModel_addOperation(m,op,2,_i,1,_o); })
    #define OP3(op, a, b, c, out) ({ uint32_t _i[3]={(uint32_t)(a),(uint32_t)(b),(uint32_t)(c)}, _o[1]={(uint32_t)(out)}; ANeuralNetworksModel_addOperation(m,op,3,_i,1,_o); })
    #define OP1(op, a, out) ({ uint32_t _i[1]={(uint32_t)(a)}, _o[1]={(uint32_t)(out)}; ANeuralNetworksModel_addOperation(m,op,1,_i,1,_o); })
    #define OP4FC(a, w, b, out) ({ uint32_t _i[4]={(uint32_t)(a),(uint32_t)(w),(uint32_t)(b),(uint32_t)cAct}, _o[1]={(uint32_t)(out)}; ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,_i,1,_o); })

    OP3(ANEURALNETWORKS_MEAN, vx, cAxes, cOneK, vMean);
    OP3(ANEURALNETWORKS_SUB, vx, vMean, cAct, vDiff);
    OP3(ANEURALNETWORKS_MUL, vDiff, vDiff, cAct, vSq);
    OP3(ANEURALNETWORKS_MEAN, vSq, cAxes, cOneK, vVar);
    OP3(ANEURALNETWORKS_ADD, vVar, cEps, cAct, vVarE);
    OP1(ANEURALNETWORKS_SQRT, vVarE, vRstd);
    OP3(ANEURALNETWORKS_DIV, vDiff, vRstd, cAct, vNorm);
    OP3(ANEURALNETWORKS_MUL, vNorm, cGamma, cAct, vScaled);
    OP3(ANEURALNETWORKS_ADD, vScaled, cBeta, cAct, vH);
    OP4FC(vH, cWg, cBg, vGate);
    OP4FC(vH, cWu, cBu, vUp);
    OP1(ANEURALNETWORKS_LOGISTIC, vGate, vSig);
    OP3(ANEURALNETWORKS_MUL, vGate, vSig, cAct, vSilu);
    OP3(ANEURALNETWORKS_MUL, vSilu, vUp, cAct, vProd);
    OP4FC(vProd, cWd, cBd, vDown);
    OP3(ANEURALNETWORKS_ADD, vH, vDown, cAct, vOut);

    uint32_t ids[1]={(uint32_t)vx}, outs[1]={(uint32_t)vOut};
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs);
    int rc = ANeuralNetworksModel_finish(m);
    printf("model finish rc=%d\n", rc);
    if (rc) return 1;

    ANeuralNetworksDevice* neuron=NULL;
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        printf("dev[%u]=%s\n", i, n?n:"?");
        if(n && !strcmp(n,"mtk-neuron_shim")) neuron=d; }
    printf("neuron=%p\n", (void*)neuron);
    ANeuralNetworksDevice* dv[1]={neuron}; bool ok=false; int r0=ANeuralNetworksModel_getSupportedOperationsForDevices(m,dv,1,&ok);
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        bool o2=false; int rr=ANeuralNetworksModel_getSupportedOperationsForDevices(m,&d,1,&o2); printf("  probe %s: rc=%d ok=%d\n", n?n:"?", rr, (int)o2); }
    printf("neuron supported all: rc=%d ok=%d\n", r0, (int)ok);
    if (!ok) { // 打印哪些 Op 不支持
        bool sup[32]; int no = gi; (void)no;
        printf("(need per-op diagnosis)\n"); return 1;
    }
    ANeuralNetworksCompilation* comp=NULL;
    rc = ANeuralNetworksCompilation_createForDevices(m,&neuron,1,&comp);
    if (!rc) rc = ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER);
    if (!rc) { struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0); rc = ANeuralNetworksCompilation_finish(comp); clock_gettime(CLOCK_MONOTONIC,&t1);
               printf("compile rc=%d in %.0f ms\n", rc, (t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6); }
    if (rc) return 1;
    memset(nn_out, 0, sizeof nn_out);
    struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
    for (int it=0; it<10; it++) {
        ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
        ANeuralNetworksExecution_setInput(ex,0,NULL,x_in,sizeof x_in);
        ANeuralNetworksExecution_setOutput(ex,0,NULL,nn_out,sizeof nn_out);
        rc = ANeuralNetworksExecution_compute(ex);
        ANeuralNetworksExecution_free(ex);
        if (rc) { printf("compute rc=%d\n", rc); return 1; }
    }
    clock_gettime(CLOCK_MONOTONIC,&t1);
    printf("10 iters in %.1f ms (%.2f ms/iter)\n", (t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6,
           ((t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6)/10.0);
    float maxd=0; int maxi=0;
    for (int i=0;i<H;i++){ float d=fabsf(ref_out[i]-nn_out[i]); if (d>maxd){maxd=d;maxi=i;} }
    printf("max abs diff = %g at %d (ref=%.6f nn=%.6f)\n", maxd, maxi, ref_out[maxi], nn_out[maxi]);
    return 0;
}
