#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <android/NeuralNetworks.h>
int main(void){
    // FC int8 [1,64] x [128,64] -> [1,128]，权重与 bias 均为模型输入
    int IN=64, OUT=128;
    ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); int32_t gi=0, zv=0;
    uint32_t dIn[2]={1,IN}, dW[2]={OUT,IN}, dOut[2]={1,OUT}, dB[1]={OUT};
    ANeuralNetworksOperandType t;
    t=(ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dIn,0.02f,0}; ANeuralNetworksModel_addOperand(m,&t); int32_t in=gi++;
    t=(ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dW,0.01f,0}; ANeuralNetworksModel_addOperand(m,&t); int32_t ww=gi++;
    t=(ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_INT32,1,dB,0.0002f,0}; ANeuralNetworksModel_addOperand(m,&t); int32_t bi=gi++;
    t=(ANeuralNetworksOperandType){ANEURALNETWORKS_INT32,0,NULL,0,0}; ANeuralNetworksModel_addOperand(m,&t); int32_t ac=gi++;
    t=(ANeuralNetworksOperandType){ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED,2,dOut,0.001f,0}; ANeuralNetworksModel_addOperand(m,&t); int32_t out=gi++;
    ANeuralNetworksModel_setOperandValue(m,ac,&zv,4);
    uint32_t ins[4]={(uint32_t)in,(uint32_t)ww,(uint32_t)bi,(uint32_t)ac}, outs[1]={(uint32_t)out};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs);
    ANeuralNetworksModel_identifyInputsAndOutputs(m,3,(uint32_t[]){(uint32_t)in,(uint32_t)ww,(uint32_t)bi},1,outs);
    int rc=ANeuralNetworksModel_finish(m); printf("finish=%d\n",rc); if(rc) return 1;
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd); ANeuralNetworksDevice* neuron=NULL;
    for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(n&&!strcmp(n,"mtk-neuron_shim")) neuron=d; }
    bool ok=false; int qr=ANeuralNetworksModel_getSupportedOperationsForDevices(m,&neuron,1,&ok);
    printf("supported query rc=%d ok=%d\n", qr, (int)ok);
    ANeuralNetworksCompilation* comp=NULL;
    rc=ANeuralNetworksCompilation_createForDevices(m,&neuron,1,&comp);
    if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
    printf("compile=%d\n",rc); if(rc) return 1;
    int8_t* WA=calloc(OUT*IN,1); for(int o=0;o<OUT;o++) for(int k=0;k<IN;k++) WA[o*IN+k] = (k==(o%IN)) ? 100 : 0; // identity 采样
    int8_t* WB=calloc(OUT*IN,1); for(int o=0;o<OUT;o++) for(int k=0;k<IN;k++) WB[o*IN+k] = (k==(o%IN)) ? -50 : 0;
    int32_t* zb=calloc(OUT,4);
    int8_t x1[IN], x2[IN], o1[OUT], o2[OUT], o3[OUT];
    for(int i=0;i<IN;i++){ x1[i]=10; x2[i]=-20; }
    // 1) exec1: 设权重 A + bias + x1 -> 算
    ANeuralNetworksExecution* e1=NULL; ANeuralNetworksExecution_create(comp,&e1);
    ANeuralNetworksExecution_setInput(e1,0,NULL,x1,IN);
    ANeuralNetworksExecution_setInput(e1,1,NULL,WA,OUT*IN);
    ANeuralNetworksExecution_setInput(e1,2,NULL,zb,4*OUT);
    ANeuralNetworksExecution_setOutput(e1,0,NULL,o1,OUT);
    rc=ANeuralNetworksExecution_compute(e1); printf("exec1 compute1 rc=%d o1[0..2]=%d %d %d\n", rc, o1[0],o1[1],o1[2]);
    // 2) 同一 execution 只改 x（不重设权重）-> 算
    ANeuralNetworksExecution_setInput(e1,0,NULL,x2,IN);
    ANeuralNetworksExecution_setOutput(e1,0,NULL,o2,OUT);
    rc=ANeuralNetworksExecution_compute(e1); printf("exec1 compute2 (只改x) rc=%d o2[0..2]=%d %d %d (预期 -200)\n", rc, o2[0],o2[1],o2[2]);
    // 3) 同一 execution 再次只改 x 回 x1
    ANeuralNetworksExecution_setInput(e1,0,NULL,x1,IN);
    ANeuralNetworksExecution_setOutput(e1,0,NULL,o3,OUT);
    rc=ANeuralNetworksExecution_compute(e1); printf("exec1 compute3 (只改x) rc=%d o3[0..2]=%d %d %d (预期 100)\n", rc, o3[0],o3[1],o3[2]);
    // 4) 另一 execution 用权重 B
    ANeuralNetworksExecution* e2=NULL; ANeuralNetworksExecution_create(comp,&e2);
    ANeuralNetworksExecution_setInput(e2,0,NULL,x1,IN);
    ANeuralNetworksExecution_setInput(e2,1,NULL,WB,OUT*IN);
    ANeuralNetworksExecution_setInput(e2,2,NULL,zb,4*OUT);
    ANeuralNetworksExecution_setOutput(e2,0,NULL,o2,OUT);
    rc=ANeuralNetworksExecution_compute(e2); printf("exec2 (权重B) rc=%d o2[0..2]=%d %d %d (预期 -50)\n", rc, o2[0],o2[1],o2[2]);
    // 5) e1 再算一次确认权重 A 没被 e2 影响
    ANeuralNetworksExecution_setInput(e1,0,NULL,x1,IN);
    ANeuralNetworksExecution_setOutput(e1,0,NULL,o3,OUT);
    rc=ANeuralNetworksExecution_compute(e1); printf("exec1 compute4 rc=%d o3[0..2]=%d %d %d (预期 100)\n", rc, o3[0],o3[1],o3[2]);
    return 0;
}
