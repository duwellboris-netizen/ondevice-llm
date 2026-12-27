#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <android/NeuralNetworks.h>
int main(void){
    const int H=896;
    ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m);
    int32_t gi=0;
    uint32_t d2[2]={1,H}, dW[2]={H,H}, db[1]={H}; int32_t zv=0;
    ANeuralNetworksOperandType t1={ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0}; ANeuralNetworksModel_addOperand(m,&t1); int32_t in=gi++;
    ANeuralNetworksOperandType t2={ANEURALNETWORKS_TENSOR_FLOAT32,2,dW,0,0}; ANeuralNetworksModel_addOperand(m,&t2); int32_t ww=gi++;
    float* W=malloc(4*H*H); for(int i=0;i<H*H;i++) W[i]=0.001f*((i%13)-6);
    int rw=ANeuralNetworksModel_setOperandValue(m,ww,W,4*H*H); printf("setW rc=%d\n",rw);
    ANeuralNetworksOperandType tb={ANEURALNETWORKS_TENSOR_FLOAT32,1,db,0,0}; ANeuralNetworksModel_addOperand(m,&tb); int32_t bi=gi++;
    float* B=calloc(H,4); ANeuralNetworksModel_setOperandValue(m,bi,B,4*H);
    ANeuralNetworksOperandType ta={ANEURALNETWORKS_INT32,0,NULL,0,0}; ANeuralNetworksModel_addOperand(m,&ta); int32_t ac=gi++;
    ANeuralNetworksModel_setOperandValue(m,ac,&zv,4);
    ANeuralNetworksOperandType to={ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0}; ANeuralNetworksModel_addOperand(m,&to); int32_t out=gi++;
    uint32_t ins[4]={(uint32_t)in,(uint32_t)ww,(uint32_t)bi,(uint32_t)ac}, outs[1]={(uint32_t)out}, ids[1]={(uint32_t)in};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs);
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs);
    printf("finish rc=%d\n", ANeuralNetworksModel_finish(m));
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        ANeuralNetworksCompilation* comp=NULL; int rc=ANeuralNetworksCompilation_createForDevices(m,&d,1,&comp);
        if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
        if(rc){ printf("%s compile rc=%d\n", n, rc); if(comp) ANeuralNetworksCompilation_free(comp); continue; }
        float inb[H]; for(int k=0;k<H;k++) inb[k]=1.0f;
        float outb[H]; memset(outb,0,sizeof outb);
        ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
        ANeuralNetworksExecution_setInput(ex,0,NULL,inb,4*H);
        ANeuralNetworksExecution_setOutput(ex,0,NULL,outb,4*H);
        int r2=ANeuralNetworksExecution_compute(ex);
        int nans=0; for(int k=0;k<H;k++) if(outb[k]!=outb[k]) nans++;
        printf("%-16s compute rc=%d nan=%d out[0..2]=%.4f %.4f %.4f\n", n, r2, nans, outb[0], outb[1], outb[2]);
        ANeuralNetworksExecution_free(ex); ANeuralNetworksCompilation_free(comp);
    }
    return 0;
}
