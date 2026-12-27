#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <android/NeuralNetworks.h>
static int32_t gi;
static int32_t T(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp) {
    ANeuralNetworksOperandType t={type,rank,dims,sc,zp}; int rc=ANeuralNetworksModel_addOperand(m,&t); if(rc)printf("  addOperand rc=%d\n",rc); return gi++;
}
static int32_t C(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t len, float sc, int32_t zp) {
    int32_t i=T(m,type,rank,dims,sc,zp); int rc=ANeuralNetworksModel_setOperandValue(m,i,d,len); if(rc)printf("  setValue rc=%d\n",rc); return i;
}
static int32_t SI(ANeuralNetworksModel* m, int32_t v){ return C(m,ANEURALNETWORKS_INT32,0,NULL,&v,4,0,0); }
static void test(const char* name, uint32_t* fdims, int paramOrder) {
    gi=0; ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m);
    uint32_t di[4]={1,8,8,3}, db[1]={4}, do_[4]={1,6,6,4};
    uint8_t* f=calloc(3*3*3*4,1); int32_t* bias=calloc(4,4);
    int32_t in=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,di,0.02f,128);
    int32_t ff=C(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,fdims,f,3*3*3*4,0.02f,128);
    int32_t bb=C(m,ANEURALNETWORKS_TENSOR_INT32,1,db,bias,16,0.0004f,0);
    int32_t p=SI(m,0), s=SI(m,1), one=SI(m,1), zero=SI(m,0);
    int32_t o=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,do_,0.04f,128);
    int32_t ins[7];
    if (paramOrder==0) { int32_t a[7]={in,ff,bb,p,s,one,zero}; memcpy(ins,a,sizeof a); }      // ..., dil=1, act=0
    else if (paramOrder==1) { int32_t a[7]={in,ff,bb,p,s,zero,one}; memcpy(ins,a,sizeof a); } // ..., act=0, dil=1
    else { int32_t a[7]={in,ff,bb,p,s,zero,zero}; memcpy(ins,a,sizeof a); }
    uint32_t ii[7]; for(int k=0;k<7;k++) ii[k]=(uint32_t)ins[k]; uint32_t oo[1]={(uint32_t)o};
    int ra=ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_CONV_2D,7,ii,1,oo);
    uint32_t id[1]={(uint32_t)in};
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,id,1,oo);
    int rf=ANeuralNetworksModel_finish(m);
    printf("%-18s addOp=%d finish=%d :", name, ra, rf);
    if (rf) { printf("\n"); return; }
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for (uint32_t i=0;i<nd;i++){
        ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        if(!strcmp(n,"nnapi-reference")) continue;
        bool ok=false; int r=ANeuralNetworksModel_getSupportedOperationsForDevices(m,&d,1,&ok);
        printf(" %s=%s", n, r?"ERR":(ok?"YES":"no"));
        if (!strcmp(n,"mtk-neuron_shim") && ok) {
            ANeuralNetworksCompilation* c=NULL; int rc=ANeuralNetworksCompilation_createForDevices(m,&d,1,&c);
            if(!rc) rc=ANeuralNetworksCompilation_finish(c);
            printf("(compile=%d)", rc);
            if(c) ANeuralNetworksCompilation_free(c);
        }
    }
    printf("\n");
    free(f); free(bias);
}
int main(void) {
    uint32_t f1[4]={3,3,3,4}, f2[4]={1,3,3,12}, f3[4]={4,3,3,3}, f4[4]={1,3,3,4};
    test("f{3,3,3,4} dil,act", f1, 0);
    test("f{1,3,3,12} dil,act", f2, 0);
    test("f{4,3,3,3} dil,act", f3, 0);
    test("f{1,3,3,4} dil,act", f4, 0);
    test("f{3,3,3,4} act,dil", f1, 1);
    return 0;
}
