#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <android/NeuralNetworks.h>
static int32_t gi;
static ANeuralNetworksModel* M(void){ gi=0; ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); return m; }
static int32_t T(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp) {
    ANeuralNetworksOperandType t = {type, rank, dims, sc, zp};
    int rc = ANeuralNetworksModel_addOperand(m, &t); if (rc) printf("   addOperand rc=%d\n", rc); return gi++;
}
static int32_t C(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t len, float sc, int32_t zp) {
    int32_t i = T(m, type, rank, dims, sc, zp); int rc = ANeuralNetworksModel_setOperandValue(m, i, d, len);
    if (rc) printf("   setValue rc=%d\n", rc); return i;
}
static int32_t SI(ANeuralNetworksModel* m, int32_t v){ return C(m, ANEURALNETWORKS_INT32, 0, NULL, &v, 4, 0, 0); }
static int32_t SB(ANeuralNetworksModel* m, bool v){ return C(m, ANEURALNETWORKS_BOOL, 0, NULL, &v, 1, 0, 0); }
static int OP(ANeuralNetworksModel* m, int32_t op, uint32_t ni, const int32_t* in, uint32_t no, const int32_t* out) {
    uint32_t ii[8], oo[4]; for (uint32_t k=0;k<ni;k++) ii[k]=(uint32_t)in[k]; for (uint32_t k=0;k<no;k++) oo[k]=(uint32_t)out[k];
    return ANeuralNetworksModel_addOperation(m, op, ni, ii, no, oo);
}
typedef struct { const char* name; ANeuralNetworksModel* m; int32_t in[6]; int nIn; int32_t out; } Test;
static Test tests[32]; static int nt;
static void addT(const char* n, ANeuralNetworksModel* m, int32_t* ins, int nIn, int32_t out, int rc) {
    if (rc) printf("%s addOp=%d\n", n, rc);
    tests[nt].name=n; tests[nt].m=rc?NULL:m; tests[nt].nIn=nIn; for(int i=0;i<nIn;i++)tests[nt].in[i]=ins[i]; tests[nt].out=out; nt++;
}
int main(void) {
    // REDUCE_SUM: (in, axes, keepDims BOOL)
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={2,3}, da[1]={1}, do_[1]={2}; int32_t axes[1]={1};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0), ax=C(m,ANEURALNETWORKS_TENSOR_INT32,1,da,axes,4,0,0);
      int32_t kd=SB(m,false), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,1,do_,0,0);
      int32_t ins[3]={a,ax,kd}; addT("REDUCE_SUM",m,ins,1,o, OP(m,ANEURALNETWORKS_REDUCE_SUM,3,ins,1,&o)); }
    // MEAN: (in, axes, keepDims BOOL)
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={2,3}, da[1]={1}, do_[1]={2}; int32_t axes[1]={1};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0), ax=C(m,ANEURALNETWORKS_TENSOR_INT32,1,da,axes,4,0,0);
      int32_t kd=SB(m,false), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,1,do_,0,0);
      int32_t ins[3]={a,ax,kd}; addT("MEAN",m,ins,1,o, OP(m,ANEURALNETWORKS_MEAN,3,ins,1,&o)); }
    // BATCH_MATMUL: (A, B, adjX BOOL, adjY BOOL)
    { ANeuralNetworksModel* m=M(); uint32_t da[3]={1,2,3}, db[3]={1,3,2}, do_[3]={1,2,2};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,3,da,0,0), b=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,3,db,0,0);
      int32_t ax=SB(m,false), ay=SB(m,false), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,3,do_,0,0);
      int32_t ins[4]={a,b,ax,ay}; addT("BATCH_MATMUL",m,ins,2,o, OP(m,ANEURALNETWORKS_BATCH_MATMUL,4,ins,1,&o)); }
    // CONV2D with 7 inputs (dup activation)
    { ANeuralNetworksModel* m=M(); uint32_t di[4]={1,8,8,1}, df[4]={1,3,3,1}, db[1]={1}, do_[4]={1,6,6,1};
      uint8_t f[9]; for(int i=0;i<9;i++)f[i]=128; int32_t bias[1]={0};
      int32_t in=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,di,0.02f,128);
      int32_t ff=C(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,df,f,9,0.02f,128);
      int32_t bb=C(m,ANEURALNETWORKS_TENSOR_INT32,1,db,bias,4,0.0004f,0);
      int32_t p=SI(m,0), s=SI(m,1), ac=SI(m,0);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,do_,0.04f,128);
      int32_t in7[7]={in,ff,bb,p,s,ac,ac}; addT("CONV2D_int8(7)",m,in7,1,o, OP(m,ANEURALNETWORKS_CONV_2D,7,in7,1,&o)); }
    // CONV2D with 6 inputs int8 (same as before but fresh)
    { ANeuralNetworksModel* m=M(); uint32_t di[4]={1,8,8,1}, df[4]={1,3,3,1}, db[1]={1}, do_[4]={1,6,6,1};
      uint8_t f[9]; for(int i=0;i<9;i++)f[i]=128; int32_t bias[1]={0};
      int32_t in=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,di,0.02f,128);
      int32_t ff=C(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,df,f,9,0.02f,128);
      int32_t bb=C(m,ANEURALNETWORKS_TENSOR_INT32,1,db,bias,4,0.0004f,0);
      int32_t p=SI(m,0), s=SI(m,1), ac=SI(m,0);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,do_,0.04f,128);
      int32_t in7[6]={in,ff,bb,p,s,ac}; addT("CONV2D_int8(6)",m,in7,1,o, OP(m,ANEURALNETWORKS_CONV_2D,6,in7,1,&o)); }
    // CONCATENATION 3 inputs (a,b,axis int32 scalar)
    { ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4}, do_[2]={1,8};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0), b=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
      int32_t ax=SI(m,1), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,do_,0,0);
      int32_t ins[3]={a,b,ax}; addT("CONCATENATION",m,ins,2,o, OP(m,ANEURALNETWORKS_CONCATENATION,3,ins,1,&o)); }
    // QUANTIZE (float->u8) 2 inputs
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={1,4};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,di,0.02f,128);
      int32_t ins[1]={a}; addT("QUANTIZE",m,ins,1,o, OP(m,ANEURALNETWORKS_QUANTIZE,1,ins,1,&o)); }
    // PAD 3 inputs (in, paddings INT32 tensor, padvalue) - try scalar pad value
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={1,4}, do_[2]={1,6}, dp[2]={2,2}; int32_t pads[4]={0,0,1,1}; float pv=0;
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0), pp=C(m,ANEURALNETWORKS_TENSOR_INT32,2,dp,pads,16,0,0);
      int32_t pval=C(m,ANEURALNETWORKS_FLOAT32,0,NULL,&pv,4,0,0);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,do_,0,0);
      int32_t ins[3]={a,pp,pval}; addT("PAD",m,ins,1,o, OP(m,ANEURALNETWORKS_PAD,3,ins,1,&o)); }
    // TANH / RELU6 / RELU / SUB(3) / DIV? sub
    { ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
      int32_t in1[1]={a}; addT("TANH",m,in1,1,o, OP(m,ANEURALNETWORKS_TANH,1,in1,1,&o)); }
    { ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
      int32_t in1[1]={a}; addT("RELU6",m,in1,1,o, OP(m,ANEURALNETWORKS_RELU6,1,in1,1,&o)); }

    for (int t=0;t<nt;t++){
        if (!tests[t].m) continue;
        uint32_t ii[4], oo[1]={(uint32_t)tests[t].out};
        for(int k=0;k<tests[t].nIn;k++) ii[k]=(uint32_t)tests[t].in[k];
        int ri=ANeuralNetworksModel_identifyInputsAndOutputs(tests[t].m, tests[t].nIn, ii, 1, oo);
        int rf=ANeuralNetworksModel_finish(tests[t].m);
        if (ri||rf) { printf("  %s: ident=%d finish=%d\n", tests[t].name, ri, rf); tests[t].m=NULL; }
    }
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    printf("%-16s", "op \\ device");
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(!strcmp(n,"nnapi-reference")) continue; printf(" %-15s", n); }
    printf("\n");
    for (int t=0;t<nt;t++){
        printf("%-16s", tests[t].name);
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
