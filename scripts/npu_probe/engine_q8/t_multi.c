#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <android/NeuralNetworks.h>
static ANeuralNetworksCompilation* make_fc(int inD, int outD, size_t* wbuf){
    ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); int32_t gi=0, zv=0;
    uint32_t dIn[2]={1,inD}, dW[2]={outD,inD}, dOut[2]={1,outD}, dB[1]={outD};
    ANeuralNetworksOperandType ti={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dIn,0.02f,0};
    ANeuralNetworksModel_addOperand(m,&ti); int32_t in=gi++;
    ANeuralNetworksOperandType tw={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dW,0.01f,0};
    ANeuralNetworksModel_addOperand(m,&tw); int32_t ww=gi++;
    ANeuralNetworksModel_setOperandValue(m,ww,wbuf,(uint32_t)((size_t)inD*outD));
    ANeuralNetworksOperandType tb={ANEURALNETWORKS_TENSOR_INT32,1,dB,0.0002f,0};
    ANeuralNetworksModel_addOperand(m,&tb); int32_t bi=gi++;
    int32_t* zb=calloc(outD,4); ANeuralNetworksModel_setOperandValue(m,bi,zb,4*outD);
    ANeuralNetworksOperandType ta={ANEURALNETWORKS_INT32,0,NULL,0,0};
    ANeuralNetworksModel_addOperand(m,&ta); int32_t ac=gi++;
    ANeuralNetworksModel_setOperandValue(m,ac,&zv,4);
    ANeuralNetworksOperandType to={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dOut,0.0004f,0};
    ANeuralNetworksModel_addOperand(m,&to); int32_t out=gi++;
    uint32_t ins[4]={(uint32_t)in,(uint32_t)ww,(uint32_t)bi,(uint32_t)ac}, outs[1]={(uint32_t)out}, ids[1]={(uint32_t)in};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs);
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs);
    int rc=ANeuralNetworksModel_finish(m); if(rc){printf("finish rc=%d\n",rc);return NULL;}
    ANeuralNetworksCompilation* comp=NULL;
    rc=ANeuralNetworksCompilation_create(m,&comp);
    if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
    if(rc){ printf("compile rc=%d\n", rc); return NULL; }
    return comp;
}
static ANeuralNetworksCompilation* make_fc_neuron(int inD, int outD, size_t* wbuf){
    ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); int32_t gi=0, zv=0;
    uint32_t dIn[2]={1,inD}, dW[2]={outD,inD}, dOut[2]={1,outD}, dB[1]={outD};
    ANeuralNetworksOperandType ti={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dIn,0.02f,0};
    ANeuralNetworksModel_addOperand(m,&ti); int32_t in=gi++;
    ANeuralNetworksOperandType tw={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dW,0.01f,0};
    ANeuralNetworksModel_addOperand(m,&tw); int32_t ww=gi++;
    ANeuralNetworksModel_setOperandValue(m,ww,wbuf,(uint32_t)((size_t)inD*outD));
    ANeuralNetworksOperandType tb={ANEURALNETWORKS_TENSOR_INT32,1,dB,0.0002f,0};
    ANeuralNetworksModel_addOperand(m,&tb); int32_t bi=gi++;
    int32_t* zb=calloc(outD,4); ANeuralNetworksModel_setOperandValue(m,bi,zb,4*outD);
    ANeuralNetworksOperandType ta={ANEURALNETWORKS_INT32,0,NULL,0,0};
    ANeuralNetworksModel_addOperand(m,&ta); int32_t ac=gi++;
    ANeuralNetworksModel_setOperandValue(m,ac,&zv,4);
    ANeuralNetworksOperandType to={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dOut,0.0004f,0};
    ANeuralNetworksModel_addOperand(m,&to); int32_t out=gi++;
    uint32_t ins[4]={(uint32_t)in,(uint32_t)ww,(uint32_t)bi,(uint32_t)ac}, outs[1]={(uint32_t)out}, ids[1]={(uint32_t)in};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs);
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs);
    int rc=ANeuralNetworksModel_finish(m); if(rc){printf("finish rc=%d\n",rc);return NULL;}
    ANeuralNetworksDevice* neuron=NULL; uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(n&&!strcmp(n,"mtk-neuron_shim")) neuron=d; }
    ANeuralNetworksCompilation* comp=NULL;
    rc=ANeuralNetworksCompilation_createForDevices(m,&neuron,1,&comp);
    if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
    if(rc){ printf("compile rc=%d\n", rc); return NULL; }
    return comp;
}
int main(int argc, char** argv){
    int N = argc>1 ? atoi(argv[1]) : 12;
    int kind = argc>2 ? atoi(argv[2]) : 0; // 0: 3.2MB weight (896x896), 1: 14MB (4864x896)
    int inD = kind? 4864 : 896, outD = kind? 896 : 896; // 4.36M weight bytes ~4.36MB
    size_t wsize = (size_t)(kind? 4864*896 : 896*896); (void)inD; (void)outD;
    if(kind==2){ inD=896; outD=4864; wsize=(size_t)896*4864; }
    int8_t* W=calloc(wsize,1);
    ANeuralNetworksCompilation* comps[32];
    for(int i=0;i<N;i++){
        comps[i]=make_fc_neuron(inD,outD,W);
        printf("compiled %d: %s\n", i, comps[i]?"ok":"FAIL"); fflush(stdout);
        if(!comps[i]) break;
    }
    printf("done\n");
    return 0;
}
