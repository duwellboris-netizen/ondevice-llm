
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <android/NeuralNetworks.h>
#define H 896
#define INTER 4864
static ANeuralNetworksModel* m; static int32_t gi;
static int32_t addT(int32_t type, uint32_t rank, const uint32_t* dims){ ANeuralNetworksOperandType t={type,rank,dims,0,0}; ANeuralNetworksModel_addOperand(m,&t); return gi++; }
static int32_t addF(uint32_t rank, const uint32_t* dims){ return addT(ANEURALNETWORKS_TENSOR_FLOAT32, rank, dims); }
static int32_t addQ(uint32_t rank, const uint32_t* dims, float sc){ ANeuralNetworksOperandType t={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,rank,dims,sc,0}; ANeuralNetworksModel_addOperand(m,&t); return gi++; }
static int32_t addQC(uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes, float sc){ int32_t i=addQ(rank,dims,sc); ANeuralNetworksModel_setOperandValue(m,i,d,bytes); return i; }
static int32_t addI32C(uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes, float sc){ ANeuralNetworksOperandType t={ANEURALNETWORKS_TENSOR_INT32,rank,dims,sc,0}; ANeuralNetworksModel_addOperand(m,&t); int32_t i=gi++; ANeuralNetworksModel_setOperandValue(m,i,d,bytes); return i; }
static int32_t addC(int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes){ int32_t i=addT(type,rank,dims); ANeuralNetworksModel_setOperandValue(m,i,d,bytes); return i; }
static void op(int32_t opcode, int ni, const int32_t* in, int no, const int32_t* out){
    uint32_t ii[8], oo[4]; for(int i=0;i<ni;i++) ii[i]=(uint32_t)in[i]; for(int i=0;i<no;i++) oo[i]=(uint32_t)out[i];
    int rc=ANeuralNetworksModel_addOperation(m,opcode,ni,ii,no,oo); if(rc) printf("addOp fail op=%d rc=%d\n", opcode, rc);
}
static float* rf(FILE* f, size_t n){ float* p=malloc(n*4); if(fread(p,4,n,f)!=n){fprintf(stderr,"read fail\n");exit(1);} return p; }
int main(void){
    FILE* f=fopen("/data/local/tmp/poc_c_q8.bin","rb"); if(!f){perror("open q8");return 1;}
    float* x=rf(f,H); float* kc=rf(f,(size_t)8*2*64); float* vc=rf(f,(size_t)8*2*64);
    float* cosw=rf(f,64); float* sinw=rf(f,64); float* ln1=rf(f,H); float* ln2=rf(f,H); float* ref=rf(f,H);
    (void)kc;(void)vc;(void)cosw;(void)sinw;(void)ln1;
    float scales[18]; if(fread(scales,4,18,f)!=18) return 1;
    int8_t* Wq=malloc((size_t)H*H); if(fread(Wq,1,(size_t)H*H,f)!=(size_t)H*H) return 1;
    int8_t* Wk=malloc((size_t)128*H); if(fread(Wk,1,(size_t)128*H,f)!=(size_t)128*H) return 1;
    int8_t* Wv=malloc((size_t)128*H); if(fread(Wv,1,(size_t)128*H,f)!=(size_t)128*H) return 1;
    int8_t* Wo=malloc((size_t)H*H); if(fread(Wo,1,(size_t)H*H,f)!=(size_t)H*H) return 1;
    int8_t* Wg=malloc((size_t)INTER*H); if(fread(Wg,1,(size_t)INTER*H,f)!=(size_t)INTER*H) return 1;
    int8_t* Wu=malloc((size_t)INTER*H); if(fread(Wu,1,(size_t)INTER*H,f)!=(size_t)INTER*H) return 1;
    int8_t* Wd=malloc((size_t)H*INTER); if(fread(Wd,1,(size_t)H*INTER,f)!=(size_t)H*INTER) return 1;
    fclose(f);
    (void)Wq;(void)Wk;(void)Wv;
    float s_attn=scales[4], s_vo=scales[5], s_h2=scales[6], s_gate=scales[7], s_up=scales[8], s_prod=scales[9], s_down=scales[10],
          sw_o=scales[14], sw_g=scales[15], sw_u=scales[16], sw_d=scales[17];
    FILE* f2=fopen("/data/local/tmp/ref_attn.bin","rb");
    float* attn=malloc(4*H); if(fread(attn,4,H,f2)!=H){return 1;} fclose(f2);

    ANeuralNetworksModel_create(&m); gi=0;
    ANeuralNetworksModel_create(&m); gi=0;
    uint32_t dH[2]={1,H}, dI[2]={1,INTER}, d11[2]={1,1}, dQ[2]={H,H}, dWg[2]={INTER,H}, dWd[2]={H,INTER}, dH1[1]={H}, dI1[1]={INTER}, d1[1]={1};
    float* zbI=calloc(INTER,4);
    int32_t zv=0, ax1v=1; float epsv=1e-6f;
    int32_t cAct=addC(ANEURALNETWORKS_INT32,0,NULL,&zv,4);
    int32_t cOne=addC(ANEURALNETWORKS_INT32,0,NULL,&ax1v,4);
    int32_t cAxes=addC(ANEURALNETWORKS_TENSOR_INT32,1,d1,&ax1v,4);
    int32_t cEps=addC(ANEURALNETWORKS_TENSOR_FLOAT32,2,d11,&epsv,4);
    int32_t cLn2=addC(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,ln2,4*H);
    int32_t* zbH_i=calloc(H,4); int32_t* zbI_i=calloc(INTER,4);
    int32_t cWo=addQC(2,dQ,Wo,(uint32_t)((size_t)H*H),sw_o);
    int32_t cZbH=addI32C(1,dH1,zbH_i,4*H,s_attn*sw_o); // 仅 Wo 用; 下面 down 用单独常量
    int32_t cWg=addQC(2,dWg,Wg,(uint32_t)((size_t)INTER*H),sw_g);
    int32_t cWu=addQC(2,dWg,Wu,(uint32_t)((size_t)INTER*H),sw_u);
    int32_t cZbI=addI32C(1,dI1,zbI_i,4*INTER,s_h2*sw_g); // Wg 用
    int32_t cWd=addQC(2,dWd,Wd,(uint32_t)((size_t)INTER*H),sw_d);
    int32_t cZbHd=addI32C(1,dH1,zbH_i,4*H,s_prod*sw_d);
    int32_t vx=addF(2,dH), vattn=addF(2,dH);
    int32_t vattnq=addQ(2,dH,s_attn), vo_q=addQ(2,dH,s_vo), h2q=addQ(2,dH,s_h2);
    int32_t gate_q=addQ(2,dI,s_gate), up_q=addQ(2,dI,s_up), prod_q=addQ(2,dI,s_prod), down_q=addQ(2,dH,s_down);
    int32_t vo=addF(2,dH), x1=addF(2,dH);
    int32_t mean2=addF(2,d11), diff2=addF(2,dH), sq2=addF(2,dH), var2=addF(2,d11), varE2=addF(2,d11), rstd2=addF(2,d11), norm2=addF(2,dH), h2=addF(2,dH);
    int32_t gate=addF(2,dI), up=addF(2,dI), sigg=addF(2,dI), silu=addF(2,dI), prod=addF(2,dI), down=addF(2,dH), vout=addF(2,dH);
#define MUL3(a,b,o) op(ANEURALNETWORKS_MUL,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define ADD3(a,b,o) op(ANEURALNETWORKS_ADD,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define SUB3(a,b,o) op(ANEURALNETWORKS_SUB,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define DIV3(a,b,o) op(ANEURALNETWORKS_DIV,3,(int32_t[]){a,b,cAct},1,(int32_t[]){o})
#define MEAN3(a,ax,kd,o) op(ANEURALNETWORKS_MEAN,3,(int32_t[]){a,ax,kd},1,(int32_t[]){o})
#define FC(a,w,bias,o) op(ANEURALNETWORKS_FULLY_CONNECTED,4,(int32_t[]){a,w,bias,cAct},1,(int32_t[]){o})

    op(ANEURALNETWORKS_QUANTIZE,1,(int32_t[]){vattn},1,(int32_t[]){vattnq});
    FC(vattnq,cWo,cZbH,vo_q);
    op(ANEURALNETWORKS_DEQUANTIZE,1,(int32_t[]){vo_q},1,(int32_t[]){vo});
    ADD3(vx,vo,x1);
    MEAN3(x1,cAxes,cOne,mean2); SUB3(x1,mean2,diff2); MUL3(diff2,diff2,sq2); MEAN3(sq2,cAxes,cOne,var2);
    ADD3(var2,cEps,varE2); op(ANEURALNETWORKS_SQRT,1,(int32_t[]){varE2},1,(int32_t[]){rstd2}); DIV3(diff2,rstd2,norm2); MUL3(norm2,cLn2,h2);
    op(ANEURALNETWORKS_QUANTIZE,1,(int32_t[]){h2},1,(int32_t[]){h2q});
    FC(h2q,cWg,cZbI,gate_q);
    FC(h2q,cWu,cZbI,up_q);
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
    int rc=ANeuralNetworksModel_finish(m);
    printf("model finish rc=%d\n", rc); if(rc) return 1;
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    ANeuralNetworksDevice* neuron=NULL;
    for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(n&&!strcmp(n,"mtk-neuron_shim")) neuron=d; }
    ANeuralNetworksCompilation* comp=NULL;
    struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
    rc=ANeuralNetworksCompilation_createForDevices(m,&neuron,1,&comp);
    if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
    clock_gettime(CLOCK_MONOTONIC,&t1);
    printf("compile(neuron only) rc=%d in %.0f ms\n", rc, (t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6);
    if(rc) return 1;
    static float out[H]; int iters=5;
    clock_gettime(CLOCK_MONOTONIC,&t0);
    for(int it=0;it<iters;it++){
        ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
        ANeuralNetworksExecution_setInput(ex,0,NULL,x,4*H);
        ANeuralNetworksExecution_setInput(ex,1,NULL,attn,4*H);
        ANeuralNetworksExecution_setOutput(ex,0,NULL,out,4*H);
        rc=ANeuralNetworksExecution_compute(ex); ANeuralNetworksExecution_free(ex);
        if(rc){ printf("compute rc=%d\n", rc); return 1; }
    }
    clock_gettime(CLOCK_MONOTONIC,&t1);
    printf("%d iters: %.2f ms/iter\n", iters, ((t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6)/iters);
    int nans=0; for(int i=0;i<H;i++) if(out[i]!=out[i]) nans++;
    float maxd=0; int maxi=0; for(int i=0;i<H;i++){ float d=fabsf(out[i]-ref[i]); if(d>maxd){maxd=d;maxi=i;} }
    printf("nan=%d maxdiff_vs_numpy=%.5g out[:4]=%.5f %.5f %.5f %.5f ref[:4]=%.5f %.5f %.5f %.5f\n", nans, maxd, out[0],out[1],out[2],out[3], ref[0],ref[1],ref[2],ref[3]);
    return 0;
}
