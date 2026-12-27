#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <android/NeuralNetworks.h>
int main(void){
    ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); int32_t gi=0;
    uint32_t di[2]={1,8}, dw[2]={4,8}, do_[2]={1,4}, db[1]={4}; int32_t zv=0;
    ANeuralNetworksOperandType ti={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,di,0.02f,128}; ANeuralNetworksModel_addOperand(m,&ti); int32_t in=gi++;
    ANeuralNetworksOperandType tw={ANEURALNETWORKS_TENSOR_QUANT8_SYMM_PER_CHANNEL,2,dw,0,0}; ANeuralNetworksModel_addOperand(m,&tw); int32_t w=gi++;
    int8_t wd[32]={0}; ANeuralNetworksModel_setOperandValue(m,w,wd,32);
    float scales[4]={0.01f,0.02f,0.01f,0.02f};
    ANeuralNetworksSymmPerChannelQuantParams cp={0,4,scales};
    int rcp=ANeuralNetworksModel_setOperandSymmPerChannelQuantParams(m,w,&cp); printf("setPerChannel rc=%d\n", rcp);
    ANeuralNetworksOperandType tb={ANEURALNETWORKS_TENSOR_INT32,1,db,0,0}; ANeuralNetworksModel_addOperand(m,&tb); int32_t b=gi++;
    int32_t bd[4]={0}; ANeuralNetworksModel_setOperandValue(m,b,bd,16);
    ANeuralNetworksOperandType ta={ANEURALNETWORKS_INT32,0,NULL,0,0}; ANeuralNetworksModel_addOperand(m,&ta); int32_t ac=gi++;
    ANeuralNetworksModel_setOperandValue(m,ac,&zv,4);
    ANeuralNetworksOperandType to={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,do_,0.015f,128}; ANeuralNetworksModel_addOperand(m,&to); int32_t out=gi++;
    uint32_t ins[4]={(uint32_t)in,(uint32_t)w,(uint32_t)b,(uint32_t)ac}, outs[1]={(uint32_t)out}, ids[1]={(uint32_t)in};
    int r=ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs);
    if(!r){ ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs); r=ANeuralNetworksModel_finish(m); }
    printf("finish rc=%d\n", r);
    if(r) return 0;
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        bool ok=false; ANeuralNetworksModel_getSupportedOperationsForDevices(m,&d,1,&ok);
        printf("%-16s supported=%s\n", n?n:"?", ok?"YES":"no"); }
    return 0;
}
