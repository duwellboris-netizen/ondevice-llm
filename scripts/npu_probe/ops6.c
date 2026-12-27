#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>
#include <android/NeuralNetworks.h>
static int32_t gi;
static ANeuralNetworksModel* M(void){ gi=0; ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); return m; }
static float g_scale=0.02f; static int32_t g_zp=128; static int32_t g_qtype=ANEURALNETWORKS_TENSOR_QUANT8_ASYMM;
static int32_t T(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp) {
    ANeuralNetworksOperandType t={type,rank,dims,sc,zp}; ANeuralNetworksModel_addOperand(m,&t); return gi++;
}
static int32_t C(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t len, float sc, int32_t zp) {
    int32_t i=T(m,type,rank,dims,sc,zp); ANeuralNetworksModel_setOperandValue(m,i,d,len); return i;
}
static int32_t SI(ANeuralNetworksModel* m, int32_t v){ return C(m,ANEURALNETWORKS_INT32,0,NULL,&v,4,0,0); }
static int32_t QT(ANeuralNetworksModel* m, uint32_t rank, const uint32_t* dims){ return T(m,g_qtype,rank,dims,g_scale,g_zp); }
static int OP(ANeuralNetworksModel* m, int32_t op, uint32_t ni, const int32_t* in, uint32_t no, const int32_t* out) {
    uint32_t ii[8], oo[4]; for (uint32_t k=0;k<ni;k++) ii[k]=(uint32_t)in[k]; for (uint32_t k=0;k<no;k++) oo[k]=(uint32_t)out[k];
    return ANeuralNetworksModel_addOperation(m, op, ni, ii, no, oo);
}
typedef struct { const char* name; ANeuralNetworksModel* m; int32_t in[4]; int nIn; int32_t out; } Test;
static Test tests[64]; static int nt;
static void addT(const char* name, int nIn, int32_t* ins, int32_t out, ANeuralNetworksModel* m, int rc) {
    char* buf = malloc(64); snprintf(buf, 64, "%s%s", name, g_qtype==ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED?"[i8]":"[u8]");
    tests[nt].name=buf; tests[nt].m=rc?NULL:m; tests[nt].nIn=nIn; for(int i=0;i<nIn;i++)tests[nt].in[i]=ins[i]; tests[nt].out=out; nt++;
}
int main(void) {
    int32_t types[2] = {ANEURALNETWORKS_TENSOR_QUANT8_ASYMM, ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED};
    for (int ti=0; ti<2; ti++) {
        g_qtype = types[ti]; g_zp = (g_qtype==ANEURALNETWORKS_TENSOR_QUANT8_ASYMM_SIGNED) ? 0 : 128;
        // 二元+activation: ADD, MUL, SUB, DIV (dims [1,4])
        int binops[4] = {ANEURALNETWORKS_ADD, ANEURALNETWORKS_MUL, ANEURALNETWORKS_SUB, ANEURALNETWORKS_DIV};
        const char* bnames[4] = {"ADD","MUL","SUB","DIV"};
        for (int k=0;k<4;k++) {
            ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
            int32_t a=QT(m,2,d2), b=QT(m,2,d2), ac=SI(m,0), o=QT(m,2,d2);
            int32_t in3[3]={a,b,ac}; int r=OP(m,binops[k],3,in3,1,&o);
            int32_t id[2]={a,b}; addT(bnames[k], 2, id, o, m, r);
        }
        // MEAN: (in, axes INT32 tensor, keepDims INT32)
        { ANeuralNetworksModel* m=M(); uint32_t di[2]={2,4}, da[1]={1}, do_[2]={2,1}; int32_t axes[1]={1};
          int32_t a=QT(m,2,di), ax=C(m,ANEURALNETWORKS_TENSOR_INT32,1,da,axes,4,0,0), kd=SI(m,1), o=QT(m,2,do_);
          int32_t in3[3]={a,ax,kd}; int r=OP(m,ANEURALNETWORKS_MEAN,3,in3,1,&o);
          int32_t id[1]={a}; addT("MEAN", 1, id, o, m, r); }
        // SOFTMAX: (in, beta scalar FLOAT32)
        { ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4}; float beta=1.0f;
          int32_t a=QT(m,2,d2), bt=C(m,ANEURALNETWORKS_FLOAT32,0,NULL,&beta,4,0,0), o=QT(m,2,d2);
          int32_t in2[2]={a,bt}; int r=OP(m,ANEURALNETWORKS_SOFTMAX,2,in2,1,&o);
          int32_t id[1]={a}; addT("SOFTMAX", 1, id, o, m, r); }
        // unary: SQRT, LOGISTIC, TANH, RELU, RELU6
        int unops[5] = {ANEURALNETWORKS_SQRT, ANEURALNETWORKS_LOGISTIC, ANEURALNETWORKS_TANH, ANEURALNETWORKS_RELU, ANEURALNETWORKS_RELU6};
        const char* unames[5] = {"SQRT","LOGISTIC","TANH","RELU","RELU6"};
        for (int k=0;k<5;k++) {
            ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
            int32_t a=QT(m,2,d2), o=QT(m,2,d2); int32_t in1[1]={a}; int r=OP(m,unops[k],1,in1,1,&o);
            int32_t id[1]={a}; addT(unames[k], 1, id, o, m, r);
        }
    }
    for (int t=0;t<nt;t++){
        if (!tests[t].m) continue;
        uint32_t ii[4], oo[1]={(uint32_t)tests[t].out};
        for(int k=0;k<tests[t].nIn;k++) ii[k]=(uint32_t)tests[t].in[k];
        int ri=ANeuralNetworksModel_identifyInputsAndOutputs(tests[t].m, tests[t].nIn, ii, 1, oo);
        int rf=ANeuralNetworksModel_finish(tests[t].m);
        if (ri||rf) { tests[t].m=NULL; }
    }
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    printf("%-16s %-8s%-8s%-8s%-8s\n", "op", "neuron", "gpu", "mdla", "dsp");
    const char* devs[4] = {"mtk-neuron_shim","mtk-gpu_shim","mtk-mdla_shim","mtk-dsp_shim"};
    ANeuralNetworksDevice* dv[4] = {NULL,NULL,NULL,NULL};
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        for (int k=0;k<4;k++) if(!strcmp(n,devs[k])) dv[k]=d; }
    for (int t=0;t<nt;t++){
        printf("%-16s", tests[t].name);
        for (int k=0;k<4;k++){
            if (!tests[t].m) { printf(" %-7s", "build"); continue; }
            bool ok=false; int r=ANeuralNetworksModel_getSupportedOperationsForDevices(tests[t].m,&dv[k],1,&ok);
            printf(" %-7s", r? "qerr" : (ok?"YES":"no"));
        }
        printf("\n");
    }
    return 0;
}
