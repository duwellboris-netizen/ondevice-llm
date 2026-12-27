#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <android/NeuralNetworks.h>
static double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e3+ts.tv_nsec/1e6; }
static int32_t gi;
static int32_t T(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp) {
    ANeuralNetworksOperandType t={type,rank,dims,sc,zp}; ANeuralNetworksModel_addOperand(m,&t); return gi++;
}
static int32_t C(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t len, float sc, int32_t zp) {
    int32_t i=T(m,type,rank,dims,sc,zp); ANeuralNetworksModel_setOperandValue(m,i,d,len); return i;
}
static int32_t SI(ANeuralNetworksModel* m, int32_t v){ return C(m,ANEURALNETWORKS_INT32,0,NULL,&v,4,0,0); }
int main(void) {
    gi=0; ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m);
    const int H=112,W=112,IC=3,OC=32;
    uint32_t di[4]={1,H,W,IC}, df[4]={OC,3,3,IC}, db[1]={OC}, do_[4]={1,H-2,W-2,OC};
    uint8_t* f=calloc(OC*3*3*IC,1); for(size_t i=0;i<(size_t)OC*3*3*IC;i++) f[i]=(uint8_t)(120+(i%16));
    int32_t* bias=calloc(OC,4);
    int32_t in=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,di,0.02f,128);
    int32_t ff=C(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,df,f,OC*3*3*IC,0.02f,128);
    int32_t bb=C(m,ANEURALNETWORKS_TENSOR_INT32,1,db,bias,OC*4,0.0004f,0);
    int32_t p=SI(m,0), s=SI(m,1), dil=SI(m,1), ac=SI(m,0);
    int32_t o=T(m,ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,4,do_,0.04f,128);
    uint32_t ins[7]={(uint32_t)in,(uint32_t)ff,(uint32_t)bb,(uint32_t)p,(uint32_t)s,(uint32_t)dil,(uint32_t)ac};
    uint32_t outs[1]={(uint32_t)o}, ids[1]={(uint32_t)in};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_CONV_2D,7,ins,1,outs);
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs);
    ANeuralNetworksModel_finish(m);
    uint8_t* inbuf=malloc(H*W*IC); memset(inbuf,128,H*W*IC);
    int outsz=(H-2)*(W-2)*OC; uint8_t* outbuf=calloc(outsz,1);
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for (uint32_t di_=0; di_<nd; di_++) {
        ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(di_,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        ANeuralNetworksCompilation* comp=NULL;
        int rc=ANeuralNetworksCompilation_createForDevices(m,&d,1,&comp);
        if(rc){ printf("%-16s create rc=%d\n",n,rc); continue; }
        ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
        rc=ANeuralNetworksCompilation_finish(comp);
        if(rc){ printf("%-16s compile rc=%d\n",n,rc); ANeuralNetworksCompilation_free(comp); continue; }
        double t0=now_ms(); int okc=0;
        for(int i=0;i<10;i++){
            ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
            ANeuralNetworksExecution_setInput(ex,0,NULL,inbuf,H*W*IC);
            ANeuralNetworksExecution_setOutput(ex,0,NULL,outbuf,outsz);
            int rr=ANeuralNetworksExecution_compute(ex);
            ANeuralNetworksExecution_free(ex);
            if(rr){ printf("%-16s compute rc=%d at %d\n",n,rr,i); break; }
            okc++;
        }
        double t1=now_ms();
        printf("%-16s run=%.2f ms  ok=%d out0=%d (%.1f MMAC)\n", n, okc?(t1-t0)/okc:0, okc, outbuf[0], (double)(H-2)*(W-2)*OC*9*IC/1e6);
        ANeuralNetworksCompilation_free(comp);
    }
    return 0;
}
