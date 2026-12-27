#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <android/NeuralNetworks.h>
int main(void){
    FILE* f=fopen("/data/local/tmp/wo_test.bin","rb"); if(!f){perror("open");return 1;}
    int H=896;
    float* W=malloc(4*H*H); float* B=malloc(4*H); float* A=malloc(4*H); float* E=malloc(4*H);
    fread(W,4,H*H,f); fread(B,4,H,f); fread(A,4,H,f); fread(E,4,H,f); fclose(f);
    ANeuralNetworksModel* m; ANeuralNetworksModel_create(&m); int32_t gi=0;
    uint32_t dH[2]={1,H}, dW[2]={H,H}, db[1]={H}; int32_t zv=0;
    #define ADD(type,rank,dims) ({ ANeuralNetworksOperandType _t={type,rank,dims,0,0}; ANeuralNetworksModel_addOperand(m,&_t); gi++; })
    int32_t in=ADD(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH);
    int32_t ww=ADD(ANEURALNETWORKS_TENSOR_FLOAT32,2,dW); ANeuralNetworksModel_setOperandValue(m,ww,W,4*H*H);
    int32_t bi=ADD(ANEURALNETWORKS_TENSOR_FLOAT32,1,db); ANeuralNetworksModel_setOperandValue(m,bi,B,4*H);
    int32_t ac=ADD(ANEURALNETWORKS_INT32,0,NULL); ANeuralNetworksModel_setOperandValue(m,ac,&zv,4);
    int32_t out=ADD(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH);
    uint32_t ins[4]={(uint32_t)in,(uint32_t)ww,(uint32_t)bi,(uint32_t)ac}, outs[1]={(uint32_t)out}, ids[1]={(uint32_t)in};
    printf("addOp rc=%d\n", ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs));
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs);
    printf("finish rc=%d\n", ANeuralNetworksModel_finish(m));
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        if(!n||strcmp(n,"mtk-neuron_shim")) continue;
        ANeuralNetworksCompilation* comp=NULL; int rc=ANeuralNetworksCompilation_createForDevices(m,&d,1,&comp);
        if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
        if(rc){ printf("compile rc=%d\n", rc); continue; }
        float* Y=malloc(4*H); memset(Y,0,4*H);
        ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
        ANeuralNetworksExecution_setInput(ex,0,NULL,A,4*H);
        ANeuralNetworksExecution_setOutput(ex,0,NULL,Y,4*H);
        rc=ANeuralNetworksExecution_compute(ex);
        int nans=0; for(int k=0;k<H;k++) if(Y[k]!=Y[k]) nans++;
        float maxd=0; for(int k=0;k<H;k++){ float dd=fabsf(Y[k]-E[k]); if(dd>maxd) maxd=dd; }
        printf("neuron FC(Wo real): compute rc=%d nan=%d maxdiff=%.6g Y[0..3]=%.4f %.4f %.4f %.4f E[0..3]=%.4f %.4f %.4f %.4f\n", rc, nans, maxd, Y[0],Y[1],Y[2],Y[3], E[0],E[1],E[2],E[3]);
    }
    return 0;
}
