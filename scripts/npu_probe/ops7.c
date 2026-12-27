#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>
#include <android/NeuralNetworks.h>
static int32_t gi;
static ANeuralNetworksModel* M(void){ gi=0; ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); return m; }
static int32_t T(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp) {
    ANeuralNetworksOperandType t={type,rank,dims,sc,zp}; ANeuralNetworksModel_addOperand(m,&t); return gi++;
}
static int OP(ANeuralNetworksModel* m, int32_t op, uint32_t ni, const int32_t* in, uint32_t no, const int32_t* out) {
    uint32_t ii[8], oo[4]; for (uint32_t k=0;k<ni;k++) ii[k]=(uint32_t)in[k]; for (uint32_t k=0;k<no;k++) oo[k]=(uint32_t)out[k];
    return ANeuralNetworksModel_addOperation(m, op, ni, ii, no, oo);
}
int main(void) {
    const char* names[2] = {"DEQUANTIZE[u8->f32]", "DEQUANTIZE[i8->f32]"};
    int32_t qtypes[2] = {ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED};
    int32_t zps[2] = {128, 0};
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    const char* devs[4] = {"mtk-neuron_shim","mtk-gpu_shim","mtk-mdla_shim","mtk-dsp_shim"};
    ANeuralNetworksDevice* dv[4] = {NULL,NULL,NULL,NULL};
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        for (int k=0;k<4;k++) if(!strcmp(n,devs[k])) dv[k]=d; }
    printf("%-22s %-7s %-7s %-7s %-7s\n","op","neuron","gpu","mdla","dsp");
    for (int q=0;q<2;q++) {
        ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
        int32_t a=T(m,qtypes[q],2,d2,0.02f,zps[q]), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
        int32_t in1[1]={a}; int r=OP(m,ANEURALNETWORKS_DEQUANTIZE,1,in1,1,&o);
        uint32_t id[1]={(uint32_t)a}, oo[1]={(uint32_t)o};
        if (!r) { ANeuralNetworksModel_identifyInputsAndOutputs(m,1,id,1,oo); r=ANeuralNetworksModel_finish(m); if(r){ m=NULL; } }
        printf("%-22s", names[q]);
        if (r) { printf(" build\n"); continue; }
        for (int k=0;k<4;k++){ bool ok=false; int rr=ANeuralNetworksModel_getSupportedOperationsForDevices(m,&dv[k],1,&ok); printf(" %-7s", rr?"qerr":(ok?"YES":"no")); }
        printf("\n");
    }
    return 0;
}
