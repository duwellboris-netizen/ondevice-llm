#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <android/NeuralNetworks.h>
// 测试 FC int8 的各种量化类型组合在 neuron 上的支持
static ANeuralNetworksModel* m; static int32_t gi;
static int32_t T(int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp){ ANeuralNetworksOperandType t={type,rank,dims,sc,zp}; ANeuralNetworksModel_addOperand(m,&t); return gi++; }
static int test(const char* name, int32_t DT, int32_t WT, int32_t OT, float dsc, int dzp, float wsc, int wzp, float osc, int ozp){
    m=NULL; ANeuralNetworksModel_create(&m); gi=0;
    uint32_t di[2]={1,8}, dw[2]={4,8}, do_[2]={1,4}, db[1]={4};
    int32_t in=T(DT,2,di,dsc,dzp);
    int32_t w=T(WT,2,dw,wsc,wzp); int8_t wd[32]={0}; ANeuralNetworksModel_setOperandValue(m,w,wd,32);
    int32_t b=T(ANEURALNETWORKS_TENSOR_INT32,1,db,dsc*wsc,0); int32_t bd[4]={0}; ANeuralNetworksModel_setOperandValue(m,b,bd,16);
    int32_t ac=T(ANEURALNETWORKS_INT32,0,NULL,0,0); int32_t zv=0; ANeuralNetworksModel_setOperandValue(m,ac,&zv,4);
    int32_t out=T(OT,2,do_,osc,ozp);
    uint32_t ins[4]={(uint32_t)in,(uint32_t)w,(uint32_t)b,(uint32_t)ac}, outs[1]={(uint32_t)out}, ids[1]={(uint32_t)in};
    int r=ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs);
    if(!r){ ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs); r=ANeuralNetworksModel_finish(m); }
    if(r){ printf("%-34s build rc=%d\n", name, r); return 0; }
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd); int okn=0, okm=0, okc=0;
    for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        bool ok=false; ANeuralNetworksModel_getSupportedOperationsForDevices(m,&d,1,&ok);
        if(!strcmp(n,"mtk-neuron_shim")) okn=ok;
        if(!strcmp(n,"mtk-mdla_shim")) okm=ok;
        if(!strcmp(n,"mtk-gpu_shim")) okc=ok; }
    printf("%-34s neuron=%s mdla=%s gpu=%s\n", name, okn?"YES":"no", okm?"YES":"no", okc?"YES":"no");
    return okn;
}
int main(void){
    const int32_t QS=ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED, QA=ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, SY=ANEURALNETWORKS_TENSOR_QUANT8_SYMM;
    test("signed in/w/out (zp0)", QS, QS, QS, 0.02f, 0, 0.01f, 0, 0.015f, 0);
    test("u8 in/w/out (zp128)", QA, QA, QA, 0.02f, 128, 0.01f, 128, 0.015f, 128);
    test("in signed, w symm, out signed", QS, SY, QS, 0.02f, 0, 0.01f, 0, 0.015f, 0);
    test("in u8, w SYMM, out u8", QA, SY, QA, 0.02f, 128, 0.01f, 0, 0.015f, 128);
    test("in u8, w ASYMM_SIGNED(zp0), out u8", QA, QS, QA, 0.02f, 128, 0.01f, 0, 0.015f, 128);
    return 0;
}
