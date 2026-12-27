#include <stdio.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <stdlib.h>
#include <android/NeuralNetworks.h>
static int32_t gi;
static ANeuralNetworksModel* M(void){ gi=0; ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m); return m; }
static int32_t T(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp) {
    ANeuralNetworksOperandType t = {type, rank, dims, sc, zp};
    int rc = ANeuralNetworksModel_addOperand(m, &t); if (rc) printf("   addOperand rc=%d\n", rc); return gi++;
}
static int32_t C(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t len, float sc, int32_t zp) {
    int32_t i = T(m, type, rank, dims, sc, zp); int rc = ANeuralNetworksModel_setOperandValue(m, i, d, len);
    if (rc) printf("   setValue rc=%d len=%u\n", rc, len); return i;
}
static int32_t SI(ANeuralNetworksModel* m, int32_t v){ return C(m, ANEURALNETWORKS_INT32, 0, NULL, &v, 4, 0, 0); }
static int OP(ANeuralNetworksModel* m, int32_t op, uint32_t ni, const int32_t* in, uint32_t no, const int32_t* out) {
    uint32_t ii[8], oo[4]; for (uint32_t k=0;k<ni;k++) ii[k]=(uint32_t)in[k]; for (uint32_t k=0;k<no;k++) oo[k]=(uint32_t)out[k];
    return ANeuralNetworksModel_addOperation(m, op, ni, ii, no, oo);
}
typedef struct { const char* name; ANeuralNetworksModel* m; int32_t in[4]; int nIn; int32_t out; } Test;
static Test tests[32]; static int nt;
static void addT(const char* n, ANeuralNetworksModel* m, int32_t* ins, int nIn, int32_t out, int rc) {
    if (rc) printf("%s addOp=%d\n", n, rc);
    tests[nt].name=n; tests[nt].m=rc?NULL:m; tests[nt].nIn=nIn; for(int i=0;i<nIn;i++)tests[nt].in[i]=ins[i]; tests[nt].out=out; nt++;
}
static ANeuralNetworksModel* fc_fp16(void) {
    ANeuralNetworksModel* m=M();
    uint32_t di[2]={1,8}, dw[2]={4,8}, db[1]={4}, do_[2]={1,4};
    uint16_t w[32], bb[4]={0}; for(int i=0;i<32;i++) w[i]=0x2000; // fp16 0.0078? valid bits
    int32_t in=T(m,ANEURALNETWORKS_TENSOR_FLOAT16,2,di,0,0);
    int32_t ww=C(m,ANEURALNETWORKS_TENSOR_FLOAT16,2,dw,w,64,0,0);
    int32_t bi=C(m,ANEURALNETWORKS_TENSOR_FLOAT16,1,db,bb,8,0,0);
    int32_t ac=SI(m,0), o=T(m,ANEURALNETWORKS_TENSOR_FLOAT16,2,do_,0,0);
    int32_t ins[4]={in,ww,bi,ac}; int r=OP(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,&o);
    int32_t id[1]={in}; addT("FC_fp16",m,id,1,o,r); return m;
}
static ANeuralNetworksModel* conv(const char* name, uint32_t ic, uint32_t oc, int nIn) {
    ANeuralNetworksModel* m=M();
    uint32_t di[4]={1,8,8,ic}, df[4]={3,3,ic,oc}, db[1]={oc}, do_[4]={1,6,6,oc};
    uint8_t* f=malloc(3*3*ic*oc); memset(f,128,3*3*ic*oc);
    int32_t* bias=calloc(oc,4);
    int32_t in=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,di,0.02f,128);
    int32_t ff=C(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,df,f,3*3*ic*oc,0.02f,128);
    int32_t bb=C(m,ANEURALNETWORKS_TENSOR_INT32,1,db,bias,oc*4,0.0004f,0);
    int32_t p=SI(m,0), s=SI(m,1), dil=SI(m,1), ac=SI(m,0);
    int32_t o=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,do_,0.04f,128);
    int32_t ins[7]={in,ff,bb,p,s,dil,ac};
    int r=OP(m,ANEURALNETWORKS_CONV_2D,nIn,ins,1,&o);
    int32_t id[1]={in}; addT(name,m,id,1,o,r);
    free(f); free(bias); return m;
}
static ANeuralNetworksModel* conv_fp32(const char* name, int nIn) {
    ANeuralNetworksModel* m=M();
    uint32_t di[4]={1,8,8,1}, df[4]={3,3,1,1}, db[1]={1}, do_[4]={1,6,6,1};
    float* f=calloc(9,4); int32_t* bias=calloc(1,4);
    int32_t in=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,4,di,0,0);
    int32_t ff=C(m,ANEURALNETWORKS_TENSOR_FLOAT32,4,df,f,36,0,0);
    int32_t bb=C(m,ANEURALNETWORKS_TENSOR_FLOAT32,1,db,bias,4,0,0);
    int32_t p=SI(m,0), s=SI(m,1), dil=SI(m,1), ac=SI(m,0);
    int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,4,do_,0,0);
    int32_t ins[7]={in,ff,bb,p,s,dil,ac};
    int r=OP(m,ANEURALNETWORKS_CONV_2D,nIn,ins,1,&o);
    int32_t id[1]={in}; addT(name,m,id,1,o,r);
    free(f); free(bias); return m;
}
static ANeuralNetworksModel* embedding(void) {
    ANeuralNetworksModel* m=M();
    uint32_t di[1]={4}, dw[2]={16,8}, do_[2]={4,8};
    float w[16*8]; for(int i=0;i<128;i++) w[i]=0.01f*i;
    int32_t in=T(m,ANEURALNETWORKS_TENSOR_INT32,1,di,0,0);
    int32_t ww=C(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,dw,w,128*4,0,0);
    int32_t o=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,do_,0,0);
    int32_t ins[2]={in,ww}; int r=OP(m,ANEURALNETWORKS_EMBEDDING_LOOKUP,2,ins,1,&o);
    int32_t id[1]={in}; addT("EMBEDDING",m,id,1,o,r); return m;
}
int main(void) {
    fc_fp16();
    conv("CONV2D_i8(6)",1,1,6);
    conv("CONV2D_i8(7)",1,1,7);
    conv("CONV2D_i8_c3",3,4,7);
    conv_fp32("CONV2D_f32(7)",7);
    embedding();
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
