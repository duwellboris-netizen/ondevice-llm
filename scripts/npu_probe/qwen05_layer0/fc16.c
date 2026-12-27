#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <android/NeuralNetworks.h>
static uint16_t f2h(float f){ uint32_t x; memcpy(&x,&f,4); uint32_t sign=(x>>16)&0x8000; int32_t e=((x>>23)&0xff)-127+15; uint32_t m=x&0x7fffff;
    if(e<=0) return (uint16_t)sign; if(e>=31) return (uint16_t)(sign|0x7c00); return (uint16_t)(sign|(e<<10)|(m>>13)); }
static float h2f(uint16_t h){ uint32_t sign=(h&0x8000u)<<16; uint32_t e=(h>>10)&0x1f; uint32_t m=h&0x3ff; uint32_t x; if(e==0){ if(m==0) x=sign; else { int sh=0; while(!(m&0x400)){m<<=1;sh++;} x=sign|((127-15-sh+1)<<23)|((m&0x3ff)<<13);} } else if(e==31){ x=sign|0x7f800000|(m<<13);} else x=sign|((e-15+127)<<23)|(m<<13); float f; memcpy(&f,&x,4); return f; }
int main(void){
    int H=896;
    FILE* f=fopen("/data/local/tmp/wo_test.bin","rb"); if(!f){perror("open");return 1;}
    float* W=malloc(4*H*H); fread(W,4,H*H,f); float* B=malloc(4*H); fread(B,4,H,f); float* A=malloc(4*H); fread(A,4,H,f); float* E=malloc(4*H); fread(E,4,H,f); fclose(f);
    uint16_t* Wh=malloc(2*H*H); uint16_t* Bh=malloc(2*H); uint16_t* Ah=malloc(2*H);
    for(int i=0;i<H*H;i++) Wh[i]=f2h(W[i]); for(int i=0;i<H;i++){ Bh[i]=f2h(B[i]); Ah[i]=f2h(A[i]); }
    for (int fp16=0; fp16<2; fp16++) {
        ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); int32_t gi=0; int32_t zv=0;
        uint32_t dH[2]={1,H}, dW[2]={H,H}, db[1]={H};
        int32_t T = fp16 ? ANEURALNETWORKS_TENSOR_FLOAT16 : ANEURALNETWORKS_TENSOR_FLOAT32;
        ANeuralNetworksOperandType ti={T,2,dH,0,0}; ANeuralNetworksModel_addOperand(m,&ti); int32_t in=gi++;
        ANeuralNetworksOperandType tw={T,2,dW,0,0}; ANeuralNetworksModel_addOperand(m,&tw); int32_t ww=gi++;
        ANeuralNetworksModel_setOperandValue(m,ww, fp16?(void*)Wh:(void*)W, fp16?2*H*H:4*H*H);
        ANeuralNetworksOperandType tb={T,1,db,0,0}; ANeuralNetworksModel_addOperand(m,&tb); int32_t bi=gi++;
        ANeuralNetworksModel_setOperandValue(m,bi, fp16?(void*)Bh:(void*)B, fp16?2*H:4*H);
        ANeuralNetworksOperandType ta={ANEURALNETWORKS_INT32,0,NULL,0,0}; ANeuralNetworksModel_addOperand(m,&ta); int32_t ac=gi++;
        ANeuralNetworksModel_setOperandValue(m,ac,&zv,4);
        ANeuralNetworksOperandType to={T,2,dH,0,0}; ANeuralNetworksModel_addOperand(m,&to); int32_t out=gi++;
        uint32_t ins[4]={(uint32_t)in,(uint32_t)ww,(uint32_t)bi,(uint32_t)ac}, outs[1]={(uint32_t)out}, ids[1]={(uint32_t)in};
        ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs);
        ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs);
        int rc=ANeuralNetworksModel_finish(m);
        uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd); ANeuralNetworksDevice* neuron=NULL;
        for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(n&&!strcmp(n,"mtk-neuron_shim")) neuron=d; }
        ANeuralNetworksCompilation* comp=NULL;
        if(!rc) rc=ANeuralNetworksCompilation_createForDevices(m,&neuron,1,&comp);
        if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
        printf("fp16=%d finish=%d compile=%d\n", fp16, ANeuralNetworksModel_finish ? 0 : 0, rc);
        if(rc) continue;
        uint16_t outh[H]; float outf[H]; int iters=20;
        struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
        for(int it=0; it<iters; it++){
            ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
            if(fp16){ ANeuralNetworksExecution_setInput(ex,0,NULL,Ah,2*H); ANeuralNetworksExecution_setOutput(ex,0,NULL,outh,2*H); }
            else { ANeuralNetworksExecution_setInput(ex,0,NULL,A,4*H); ANeuralNetworksExecution_setOutput(ex,0,NULL,outf,4*H); }
            rc=ANeuralNetworksExecution_compute(ex); ANeuralNetworksExecution_free(ex);
            if(rc){ printf("compute rc=%d\n", rc); break; }
        }
        clock_gettime(CLOCK_MONOTONIC,&t1);
        double ms=((t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6)/iters;
        if(fp16) for(int i=0;i<H;i++) outf[i]=h2f(outh[i]);
        float maxd=0; for(int i=0;i<H;i++){ float d=fabsf(outf[i]-E[i]); if(d>maxd) maxd=d; }
        printf("fp16=%d: %.2f ms/iter, maxdiff_vs_fp32ref=%g, out[:3]=%.5f %.5f %.5f\n", fp16, ms, maxd, outf[0], outf[1], outf[2]);
    }
    return 0;
}
