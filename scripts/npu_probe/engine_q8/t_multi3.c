
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <android/NeuralNetworks.h>
static ANeuralNetworksDevice* neuron;
static int32_t gi; static ANeuralNetworksModel* m;
static int32_t ADT(int32_t type, uint32_t rank, const uint32_t* dims, float sc){ ANeuralNetworksOperandType t={type,rank,dims,sc,0}; ANeuralNetworksModel_addOperand(m,&t); return gi++; }
static void SET(int32_t idx, const void* d, uint32_t bytes){ ANeuralNetworksModel_setOperandValue(m,idx,d,bytes); }
static void OP(int32_t opc, int ni, const uint32_t* in, int no, const uint32_t* out){ ANeuralNetworksModel_addOperation(m,opc,ni,in,no,out); }
static ANeuralNetworksCompilation* build_m2like(int8_t* W1,int8_t* W2,int8_t* W4){
    ANeuralNetworksModel_create(&m); gi=0; int32_t zv=0;
    uint32_t dH[2]={1,896}, dI[2]={1,4864}, dWq[2]={896,896}, dWg[2]={4864,896}, dWd[2]={896,4864}, dH1[1]={896}, dI1[1]={4864};
    int32_t cAct=ADT(ANEURALNETWORKS_INT32,0,NULL,0); SET(cAct,&zv,4);
    int32_t* zbH=calloc(896,4); int32_t* zbI=calloc(4864,4);
    int32_t vx=ADT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0);
    int32_t xq=ADT(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dH,0.02f);
    int32_t w1=ADT(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dWq,0.004f); SET(w1,W1,896*896);
    int32_t b1=ADT(ANEURALNETWORKS_TENSOR_INT32,1,dH1,0.00008f); SET(b1,zbH,4*896);
    int32_t y1=ADT(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dH,0.001f);
    int32_t f1=ADT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0);
    int32_t x2q=ADT(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dH,0.02f);
    int32_t w2=ADT(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dWg,0.003f); SET(w2,W2,4864*896);
    int32_t b2=ADT(ANEURALNETWORKS_TENSOR_INT32,1,dI1,0.02f*0.003f); SET(b2,zbI,4*4864);
    int32_t y2=ADT(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dI,0.02f);
    int32_t f2=ADT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dI,0);
    int32_t x3q=ADT(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dI,0.02f);
    int32_t w4=ADT(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dWd,0.003f); SET(w4,W4,4864*896);
    int32_t b4=ADT(ANEURALNETWORKS_TENSOR_INT32,1,dH1,0.02f*0.003f); SET(b4,zbH,4*896);
    int32_t y4=ADT(ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dH,0.02f);
    int32_t f4=ADT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0);
    int32_t out=ADT(ANEURALNETWORKS_TENSOR_FLOAT32,2,dH,0);
    OP(ANEURALNETWORKS_QUANTIZE,1,(uint32_t[]){(uint32_t)vx},1,(uint32_t[]){(uint32_t)xq});
    OP(ANEURALNETWORKS_FULLY_CONNECTED,4,(uint32_t[]){(uint32_t)xq,(uint32_t)w1,(uint32_t)b1,(uint32_t)cAct},1,(uint32_t[]){(uint32_t)y1});
    OP(ANEURALNETWORKS_DEQUANTIZE,1,(uint32_t[]){(uint32_t)y1},1,(uint32_t[]){(uint32_t)f1});
    OP(ANEURALNETWORKS_QUANTIZE,1,(uint32_t[]){(uint32_t)f1},1,(uint32_t[]){(uint32_t)x2q});
    OP(ANEURALNETWORKS_FULLY_CONNECTED,4,(uint32_t[]){(uint32_t)x2q,(uint32_t)w2,(uint32_t)b2,(uint32_t)cAct},1,(uint32_t[]){(uint32_t)y2});
    OP(ANEURALNETWORKS_DEQUANTIZE,1,(uint32_t[]){(uint32_t)y2},1,(uint32_t[]){(uint32_t)f2});
    OP(ANEURALNETWORKS_QUANTIZE,1,(uint32_t[]){(uint32_t)f2},1,(uint32_t[]){(uint32_t)x3q});
    OP(ANEURALNETWORKS_FULLY_CONNECTED,4,(uint32_t[]){(uint32_t)x3q,(uint32_t)w4,(uint32_t)b4,(uint32_t)cAct},1,(uint32_t[]){(uint32_t)y4});
    OP(ANEURALNETWORKS_DEQUANTIZE,1,(uint32_t[]){(uint32_t)y4},1,(uint32_t[]){(uint32_t)f4});
    OP(ANEURALNETWORKS_ADD,3,(uint32_t[]){(uint32_t)vx,(uint32_t)f4,(uint32_t)cAct},1,(uint32_t[]){(uint32_t)out});
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,(uint32_t[]){(uint32_t)vx},1,(uint32_t[]){(uint32_t)out});
    int rc=ANeuralNetworksModel_finish(m); if(rc){printf("finish rc=%d\n",rc);return NULL;}
    ANeuralNetworksCompilation* comp=NULL;
    rc=ANeuralNetworksCompilation_createForDevices(m,&neuron,1,&comp);
    if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
    if(rc){printf("compile rc=%d\n",rc);return NULL;}
    return comp;
}
int main(int argc, char** argv){
    int N=argc>1?atoi(argv[1]):8;
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(n&&!strcmp(n,"mtk-neuron_shim")) neuron=d; }
    int8_t* W1=malloc(896*896); for(size_t i=0;i<896*896;i++) W1[i]=(int8_t)(((i*7)%251)-125);
    int8_t* W2=malloc(4864*896); for(size_t i=0;i<4864*896;i++) W2[i]=(int8_t)(((i*7)%251)-125);
    int8_t* W4=malloc(4864*896); for(size_t i=0;i<4864*896;i++) W4[i]=(int8_t)(((i*13)%251)-125);
    ANeuralNetworksCompilation* comps[16];
    for(int i=0;i<N;i++){ comps[i]=build_m2like(W1,W2,W4); printf("compiled %d: %s\n", i, comps[i]?"ok":"FAIL"); fflush(stdout); if(!comps[i]) break; }
    printf("done\n");
    return 0;
}
