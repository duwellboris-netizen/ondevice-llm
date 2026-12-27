#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <android/NeuralNetworks.h>
static double bench(int inD, int outD, const int8_t* W, const int32_t* B, float sx, float sw){
    ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); int32_t gi=0; int32_t zv=0;
    uint32_t dIn[2]={1,inD}, dW[2]={outD,inD}, dOut[2]={1,outD}, dB[1]={outD};
    ANeuralNetworksOperandType ti={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dIn,sx,0}; ANeuralNetworksModel_addOperand(m,&ti); int32_t in=gi++;
    ANeuralNetworksOperandType tw={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dW,sw,0}; ANeuralNetworksModel_addOperand(m,&tw); int32_t ww=gi++;
    ANeuralNetworksModel_setOperandValue(m,ww,W,(uint32_t)outD*inD);
    ANeuralNetworksOperandType tb={ANEURALNETWORKS_TENSOR_INT32,1,dB,sx*sw,0}; ANeuralNetworksModel_addOperand(m,&tb); int32_t bi=gi++;
    ANeuralNetworksModel_setOperandValue(m,bi,B,(uint32_t)4*outD);
    ANeuralNetworksOperandType ta={ANEURALNETWORKS_INT32,0,NULL,0,0}; ANeuralNetworksModel_addOperand(m,&ta); int32_t ac=gi++;
    ANeuralNetworksModel_setOperandValue(m,ac,&zv,4);
    ANeuralNetworksOperandType to={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dOut,sx*sw*2.0f,0}; ANeuralNetworksModel_addOperand(m,&to); int32_t out=gi++;
    uint32_t ins[4]={(uint32_t)in,(uint32_t)ww,(uint32_t)bi,(uint32_t)ac}, outs[1]={(uint32_t)out}, ids[1]={(uint32_t)in};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs);
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs);
    int rc=ANeuralNetworksModel_finish(m); if(rc){ printf("finish rc=%d\n",rc); return -1; }
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd); ANeuralNetworksDevice* neuron=NULL;
    for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(n&&!strcmp(n,"mtk-neuron_shim")) neuron=d; }
    ANeuralNetworksCompilation* comp=NULL;
    rc=ANeuralNetworksCompilation_createForDevices(m,&neuron,1,&comp);
    if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
    if(rc){ printf("compile rc=%d\n",rc); return -1; }
    int8_t* inb=calloc(inD,1); int8_t* outb=malloc(outD); int iters=30;
    struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
    for(int it=0; it<iters; it++){
        ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
        ANeuralNetworksExecution_setInput(ex,0,NULL,inb,inD);
        ANeuralNetworksExecution_setOutput(ex,0,NULL,outb,outD);
        rc=ANeuralNetworksExecution_compute(ex); ANeuralNetworksExecution_free(ex);
        if(rc){ printf("compute rc=%d\n",rc); break; }
    }
    clock_gettime(CLOCK_MONOTONIC,&t1);
    double ms=((t1.tv_sec-t0.tv_sec)*1e3+(t1.tv_nsec-t0.tv_nsec)/1e6)/iters;
    return ms;
}
int main(void){
    FILE* f=fopen("/data/local/tmp/poc_c_q8.bin","rb"); if(!f){perror("open");return 1;}
    int H=896, INTER=4864;
    float* skip=malloc(4*(H+16*2*64*2+64*2+H*2+H)); // x,kc,vc,cos,sin,ln1,ln2,ref
    fseek(f,0,SEEK_SET); fread(skip,4,H, f); fread(skip,4,8*2*64,f); fread(skip,4,8*2*64,f); fread(skip,4,64,f); fread(skip,4,64,f); fread(skip,4,H,f); fread(skip,4,H,f); fread(skip,4,H,f);
    float scales[18]; fread(scales,4,18,f);
    int8_t* Wq=malloc(H*H); fread(Wq,1,H*H,f); int8_t* Wk=malloc(128*H); fread(Wk,1,128*H,f); int8_t* Wv=malloc(128*H); fread(Wv,1,128*H,f);
    int8_t* Wo=malloc(H*H); fread(Wo,1,H*H,f); int8_t* Wg=malloc(INTER*H); fread(Wg,1,(size_t)INTER*H,f);
    int8_t* Wu=malloc(INTER*H); fread(Wu,1,(size_t)INTER*H,f); int8_t* Wd=malloc((size_t)H*INTER); fread(Wd,1,(size_t)H*INTER,f);
    int32_t* zb0=malloc(4*INTER); memset(zb0,0,4*INTER);
    printf("int8 FC Wo [1,%d]x[%d,%d] (0.80M MAC): %.2f ms\n", H, H, H, bench(H,H,Wo,zb0,0.003f,scales[14]));
    printf("int8 FC Wg [1,%d]x[%d,%d] (4.36M MAC): %.2f ms\n", H, INTER, H, bench(H,INTER,Wg,zb0,0.05f,scales[15]));
    printf("int8 FC Wd [1,%d]x[%d,%d] (4.36M MAC): %.2f ms\n", INTER, H, INTER, bench(INTER,H,Wd,zb0,0.03f,scales[17]));
    printf("int8 FC Wq [1,%d]x[%d,%d] (0.80M MAC): %.2f ms\n", H, H, H, bench(H,H,Wq,zb0,0.014f,scales[11]));
    return 0;
}
