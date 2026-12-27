#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <android/NeuralNetworks.h>
static int32_t gi;
static ANeuralNetworksModel* M(void){ gi=0; ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); return m; }
static int32_t T(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp) {
    ANeuralNetworksOperandType t = {type, rank, dims, sc, zp};
    int rc = ANeuralNetworksModel_addOperand(m, &t);
    if (rc) printf("   addOperand rc=%d\n", rc);
    return gi++;
}
static int32_t C(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t len, float sc, int32_t zp) {
    int32_t i = T(m, type, rank, dims, sc, zp);
    int rc = ANeuralNetworksModel_setOperandValue(m, i, d, len);
    if (rc) printf("   setValue rc=%d\n", rc);
    return i;
}
static int32_t SI(ANeuralNetworksModel* m, int32_t v){ return C(m, ANEURALNETWORKS_INT32, 0, NULL, &v, 4, 0, 0); }
static int32_t SF(ANeuralNetworksModel* m, float v){ return C(m, ANEURALNETWORKS_FLOAT32, 0, NULL, &v, 4, 0, 0); }
static int OP(ANeuralNetworksModel* m, int32_t op, uint32_t ni, const int32_t* in, uint32_t no, const int32_t* out) {
    uint32_t ii[8], oo[4]; for (uint32_t k=0;k<ni;k++) ii[k]=(uint32_t)in[k]; for (uint32_t k=0;k<no;k++) oo[k]=(uint32_t)out[k];
    return ANeuralNetworksModel_addOperation(m, op, ni, ii, no, oo);
}
typedef struct { const char* name; ANeuralNetworksModel* m; int32_t in[4]; int nIn; int32_t out; } Test;
static Test tests[32]; static int nt;
static void addT(const char* n, ANeuralNetworksModel* m, int32_t* ins, int nIn, int32_t out) {
    tests[nt].name=n; tests[nt].m=m; tests[nt].nIn=nIn; for(int i=0;i<nIn;i++)tests[nt].in[i]=ins[i]; tests[nt].out=out; nt++;
}
int main(void) {
    // FC fp32: 4 inputs (in, w, b, act)
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={1,8}, dw[2]={4,8}, db[1]={4}, do_[2]={1,4};
      float w[32], bb[4]={0}; for(int i=0;i<32;i++)w[i]=0.01f;
      int32_t in=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0);
      int32_t ww=C(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,dw,w,128,0,0);
      int32_t bi=C(m,ANEURALNETWORKS_TENSOR_FLOAT32,1,db,bb,16,0,0);
      int32_t ac=SI(m,0); int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,do_,0,0);
      int32_t ins[4]={in,ww,bi,ac}; int r=OP(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,&o);
      if(r) printf("FC_fp32 addOp=%d\n",r); addT("FC_fp32",m,ins,1,o); }
    // FC int8: 4 inputs
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={1,8}, dw[2]={4,8}, db[1]={4}, do_[2]={1,4};
      uint8_t w[32]; for(int i=0;i<32;i++)w[i]=128; int32_t bb[4]={0};
      int32_t in=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,di,0.02f,128);
      int32_t ww=C(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,dw,w,32,0.02f,128);
      int32_t bi=C(m,ANEURALNETWORKS_TENSOR_INT32,1,db,bb,16,0.0004f,0);
      int32_t ac=SI(m,0); int32_t o=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,do_,0.04f,128);
      int32_t ins[4]={in,ww,bi,ac}; int r=OP(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,&o);
      if(r) printf("FC_int8 addOp=%d\n",r); addT("FC_int8",m,ins,1,o); }
    // ADD 3 inputs
    { ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0), b=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
      int32_t ac=SI(m,0); int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
      int32_t in3[3]={a,b,ac}; int r=OP(m,ANEURALNETWORKS_ADD,3,in3,1,&o); if(r)printf("ADD addOp=%d\n",r);
      int32_t ins[2]={a,b}; addT("ADD",m,ins,2,o); }
    // MUL 3 inputs
    { ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0), b=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
      int32_t ac=SI(m,0); int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
      int32_t in3[3]={a,b,ac}; int r=OP(m,ANEURALNETWORKS_MUL,3,in3,1,&o); if(r)printf("MUL addOp=%d\n",r);
      int32_t ins[2]={a,b}; addT("MUL",m,ins,2,o); }
    // SOFTMAX: (in, beta scalar FLOAT32)
    { ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0); int32_t bt=SF(m,1.0f);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0); int32_t in2[2]={a,bt};
      int r=OP(m,ANEURALNETWORKS_SOFTMAX,2,in2,1,&o); if(r)printf("SOFTMAX addOp=%d\n",r);
      addT("SOFTMAX",m,in2,1,o); }
    // REDUCE_SUM (in, axes tensor) 
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={2,3}, da[1]={1}, do_[1]={2}; int32_t axes[1]={1};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0);
      int32_t ax=C(m,ANEURALNETWORKS_TENSOR_INT32,1,da,axes,4,0,0);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,1,do_,0,0); int32_t in2[2]={a,ax};
      int r=OP(m,ANEURALNETWORKS_REDUCE_SUM,2,in2,1,&o); if(r)printf("REDUCE_SUM addOp=%d\n",r);
      addT("REDUCE_SUM",m,in2,1,o); }
    // MEAN
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={2,3}, da[1]={1}, do_[1]={2}; int32_t axes[1]={1};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0);
      int32_t ax=C(m,ANEURALNETWORKS_TENSOR_INT32,1,da,axes,4,0,0);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,1,do_,0,0); int32_t in2[2]={a,ax};
      int r=OP(m,ANEURALNETWORKS_MEAN,2,in2,1,&o); if(r)printf("MEAN addOp=%d\n",r);
      addT("MEAN",m,in2,1,o); }
    // CONV2D int8 with scalar act
    { ANeuralNetworksModel* m=M(); uint32_t di[4]={1,8,8,1}, df[4]={1,3,3,1}, db[1]={1}, do_[4]={1,6,6,1};
      uint8_t f[9]; for(int i=0;i<9;i++)f[i]=128; int32_t bias[1]={0}; int32_t pad[4]={0,0,0,0}, str[2]={1,1};
      int32_t in=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,di,0.02f,128);
      int32_t ff=C(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,df,f,9,0.02f,128);
      int32_t bb=C(m,ANEURALNETWORKS_TENSOR_INT32,1,db,bias,4,0.0004f,0);
      int32_t p=SI(m,0); int32_t s=SI(m,1); int32_t ac=SI(m,0);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,do_,0.04f,128);
      int32_t in6[6]={in,ff,bb,p,s,ac}; int r=OP(m,ANEURALNETWORKS_CONV_2D,6,in6,1,&o);
      if(r)printf("CONV2D addOp=%d\n",r); addT("CONV2D_int8",m,in6,1,o); }
    // BATCH_MATMUL
    { ANeuralNetworksModel* m=M(); uint32_t da[3]={1,2,3}, db[3]={1,3,2}, do_[3]={1,2,2};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,3,da,0,0), b=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,3,db,0,0);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,3,do_,0,0); int32_t in2[2]={a,b};
      int r=OP(m,ANEURALNETWORKS_BATCH_MATMUL,2,in2,1,&o); if(r)printf("BATCH_MATMUL addOp=%d\n",r);
      addT("BATCH_MATMUL",m,in2,2,o); }
    // SQRT / LOGISTIC / TRANSPOSE / RESHAPE / RELU (from earlier, sanity)
    { ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
      int32_t in1[1]={a}; int r=OP(m,ANEURALNETWORKS_SQRT,1,in1,1,&o); if(r)printf("SQRT addOp=%d\n",r); addT("SQRT",m,in1,1,o); }
    { ANeuralNetworksModel* m=M(); uint32_t d2[2]={1,4};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,d2,0,0);
      int32_t in1[1]={a}; int r=OP(m,ANEURALNETWORKS_LOGISTIC,1,in1,1,&o); if(r)printf("LOGISTIC addOp=%d\n",r); addT("LOGISTIC",m,in1,1,o); }
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={2,3}, dp[1]={2}, do_[2]={3,2}; int32_t perm[2]={1,0};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0);
      int32_t pp=C(m,ANEURALNETWORKS_TENSOR_INT32,1,dp,perm,8,0,0);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,do_,0,0); int32_t in2[2]={a,pp};
      int r=OP(m,ANEURALNETWORKS_TRANSPOSE,2,in2,1,&o); if(r)printf("TRANSPOSE addOp=%d\n",r); addT("TRANSPOSE",m,in2,1,o); }
    { ANeuralNetworksModel* m=M(); uint32_t di[2]={1,4}, ds[1]={2}, do_[2]={2,2}; int32_t shape[2]={2,2};
      int32_t a=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0);
      int32_t sh=C(m,ANEURALNETWORKS_TENSOR_INT32,1,ds,shape,8,0,0);
      int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,do_,0,0); int32_t in2[2]={a,sh};
      int r=OP(m,ANEURALNETWORKS_RESHAPE,2,in2,1,&o); if(r)printf("RESHAPE addOp=%d\n",r); addT("RESHAPE",m,in2,1,o); }

    // finish all
    for (int t=0;t<nt;t++){
        uint32_t ii[4], oo[1]={(uint32_t)tests[t].out};
        for(int k=0;k<tests[t].nIn;k++) ii[k]=(uint32_t)tests[t].in[k];
        int ri=ANeuralNetworksModel_identifyInputsAndOutputs(tests[t].m, tests[t].nIn, ii, 1, oo);
        int rf=ANeuralNetworksModel_finish(tests[t].m);
        if (ri||rf) printf("  %s: ident=%d finish=%d\n", tests[t].name, ri, rf);
        else tests[t].out = tests[t].out; // ok
        tests[t].m = (ri||rf) ? NULL : tests[t].m;
    }
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    printf("%-14s", "op \\ device");
    const char* dn[8]; int ds[8]={0};
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(!strcmp(n,"nnapi-reference")) continue; dn[ds[0]++]=n; }
    for(int k=0;k<ds[0];k++) printf(" %-16s", dn[k]);
    printf("\n");
    for (int t=0;t<nt;t++){
        printf("%-14s", tests[t].name);
        for (uint32_t i=0;i<nd;i++){
            ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n); if(!strcmp(n,"nnapi-reference")) continue;
            if (!tests[t].m) { printf(" %-16s", "build-err"); continue; }
            bool ok=false; int r=ANeuralNetworksModel_getSupportedOperationsForDevices(tests[t].m,&d,1,&ok);
            printf(" %-16s", r? "q-err" : (ok?"YES":"no"));
        }
        printf("\n");
    }
    return 0;
}
