#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <android/NeuralNetworks.h>
static int32_t gi;
static ANeuralNetworksModel* M(void){ gi=0; ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); return m; }
static int32_t T(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp) {
    ANeuralNetworksOperandType t={type,rank,dims,sc,zp}; ANeuralNetworksModel_addOperand(m,&t); return gi++;
}
static int32_t C(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t len, float sc, int32_t zp) {
    int32_t i=T(m,type,rank,dims,sc,zp); ANeuralNetworksModel_setOperandValue(m,i,d,len); return i;
}
static int32_t SI(ANeuralNetworksModel* m, int32_t v){ return C(m,ANEURALNETWORKS_INT32,0,NULL,&v,4,0,0); }
static int OP(ANeuralNetworksModel* m, int32_t op, uint32_t ni, const int32_t* in, uint32_t no, const int32_t* out) {
    uint32_t ii[8], oo[4]; for (uint32_t k=0;k<ni;k++) ii[k]=(uint32_t)in[k]; for (uint32_t k=0;k<no;k++) oo[k]=(uint32_t)out[k];
    return ANeuralNetworksModel_addOperation(m, op, ni, ii, no, oo);
}
typedef struct { const char* name; ANeuralNetworksModel* m; int32_t in[4]; int nIn; int32_t out; } Test;
static Test tests[32]; static int nt;
static void addT(const char* n, ANeuralNetworksModel* m, int32_t* ins, int nIn, int32_t out, int rc) {
    tests[nt].name=n; tests[nt].m=rc?NULL:m; tests[nt].nIn=nIn; for(int i=0;i<nIn;i++)tests[nt].in[i]=ins[i]; tests[nt].out=out; nt++;
}
int main(void) {
    // MEAN with 3 inputs: in, axes tensor INT32[1], keepDims INT32 scalar
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={2,4}, da[1]={1}, do_[2]={2,1}; int32_t axes[1]={1};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0), ax=C(m,ANEURALNETWORKS_TENSOR_INT32,1,da,axes,4,0,0);
      int32_t kd=SI(m,1), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,do_,0,0);
      int32_t ins[3]={a,ax,kd}; int r=OP(m,ANEURALNETWORKS_MEAN,3,ins,1,&o);
      int32_t id[1]={a}; addT("MEAN(kd int32)", m, id, 1, o, r);
      if (r) printf("MEAN addOp=%d\n", r); }
    // REDUCE_SUM with 3 inputs keepDims INT32 scalar
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={2,4}, da[1]={1}, do_[2]={2,1}; int32_t axes[1]={1};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0), ax=C(m,ANEURALNETWORKS_TENSOR_INT32,1,da,axes,4,0,0);
      int32_t kd=SI(m,1), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,do_,0,0);
      int32_t ins[3]={a,ax,kd}; int r=OP(m,ANEURALNETWORKS_REDUCE_SUM,3,ins,1,&o);
      int32_t id[1]={a}; addT("REDUCE_SUM(kd i32)", m, id, 1, o, r);
      if (r) printf("REDUCE_SUM addOp=%d\n", r); }
    // DIV / SUB / MAXIMUM / MINIMUM with 3 inputs (a, b, act)
    int ops[4] = {ANEURALNETWORKS_DIV, ANEURALNETWORKS_SUB, ANEURALNETWORKS_MAXIMUM, ANEURALNETWORKS_MINIMUM};
    const char* names[4] = {"DIV","SUB","MAXIMUM","MINIMUM"};
    for (int k=0;k<4;k++) {
        ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
        int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0), b=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
        int32_t ac=SI(m,0), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
        int32_t in3[3]={a,b,ac}; int r=OP(m,ops[k],3,in3,1,&o);
        int32_t id[2]={a,b}; addT(names[k], m, id, 2, o, r);
        if (r) printf("%s addOp=%d\n", names[k], r);
    }
    for (int t=0;t<nt;t++){
        if (!tests[t].m) continue;
        uint32_t ii[4], oo[1]={(uint32_t)tests[t].out};
        for(int k=0;k<tests[t].nIn;k++) ii[k]=(uint32_t)tests[t].in[k];
        int ri=ANeuralNetworksModel_identifyInputsAndOutputs(tests[t].m, tests[t].nIn, ii, 1, oo);
        int rf=ANeuralNetworksModel_finish(tests[t].m);
        if (ri||rf) { printf("  %s: ident=%d finish=%d\n", tests[t].name, ri, rf); tests[t].m=NULL; }
    }
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    printf("%-22s", "op \\ device");
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(!strcmp(n,"nnapi-reference")) continue; printf(" %-15s", n); }
    printf("\n");
    for (int t=0;t<nt;t++){
        printf("%-22s", tests[t].name);
        for (uint32_t i=0;i<nd;i++){
            ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(!strcmp(n,"nnapi-reference")) continue;
            if (!tests[t].m) { printf(" %-15s", "build-err"); continue; }
            bool ok=false; int r=ANeuralNetworksModel_getSupportedOperationsForDevices(tests[t].m,&d,1,&ok);
            printf(" %-15s", r? "q-err" : (ok?"YES":"no"));
        }
        printf("\n");
    }
    return 0;
}
