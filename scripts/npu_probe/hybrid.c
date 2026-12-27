#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <android/NeuralNetworks.h>
static int32_t gi;
static int32_t T(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, float sc, int32_t zp) {
    ANeuralNetworksOperandType t={type,rank,dims,sc,zp}; ANeuralNetworksModel_addOperand(m,&t); return gi++;
}
static int32_t C(ANeuralNetworksModel* m, int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t len, float sc, int32_t zp) {
    int32_t i=T(m,type,rank,dims,sc,zp); ANeuralNetworksModel_setOperandValue(m,i,d,len); return i;
}
static int32_t SI(ANeuralNetworksModel* m, int32_t v){ return C(m,ANEURALNETWORKS_INT32,0,NULL,&v,4,0,0); }
static int32_t SB(ANeuralNetworksModel* m, bool v){ return C(m,ANEURALNETWORKS_BOOL,0,NULL,&v,1,0,0); }
int main(void) {
    gi=0; ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m);
    uint32_t di[2]={1,8}, dw[2]={4,8}, db[1]={4}, dh[2]={1,4}, da[1]={1}, do_[1]={1};
    float w[32]; for(int i=0;i<32;i++) w[i]=0.25f; float bb[4]={0,0,0,0}; float bias[4]={0.5f,0.5f,0.5f,0.5f};
    for(int i=0;i<32;i++) w[i]=1.0f; // sum 8 inputs approx
    int32_t axes[1]={1};
    int32_t in=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,di,0,0);
    int32_t ww=C(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,dw,w,128,0,0);
    int32_t bi=C(m,ANEURALNETWORKS_TENSOR_FLOAT32,1,db,bb,16,0,0);
    int32_t ac=SI(m,0);
    int32_t mid=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,2,dh,0,0);
    uint32_t ins1[4]={(uint32_t)in,(uint32_t)ww,(uint32_t)bi,(uint32_t)ac}, outs1[1]={(uint32_t)mid};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins1,1,outs1);
    int32_t ax=C(m,ANEURALNETWORKS_TENSOR_INT32,1,da,axes,4,0,0);
    int32_t kd=SB(m,false);
    int32_t out=T(m,ANEURALNETWORKS_TENSOR_FLOAT32,1,do_,0,0);
    uint32_t ins2[3]={(uint32_t)mid,(uint32_t)ax,(uint32_t)kd}, outs2[1]={(uint32_t)out};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_REDUCE_SUM,3,ins2,1,outs2);
    uint32_t ids[1]={(uint32_t)in};
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs2);
    int rf=ANeuralNetworksModel_finish(m);
    printf("finish=%d\n", rf); if(rf) return 1;

    ANeuralNetworksDevice* devs[2]={NULL,NULL};
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for (uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        if(!strcmp(n,"mtk-neuron_shim")) devs[0]=d; if(!strcmp(n,"nnapi-reference")) devs[1]=d; }
    if(!devs[0]||!devs[1]){ printf("device missing\n"); return 1; }
    ANeuralNetworksCompilation* comp=NULL;
    int rc=ANeuralNetworksCompilation_createForDevices(m,devs,2,&comp);
    printf("createForDevices(neuron+ref) rc=%d\n", rc);
    if(rc) return 1;
    rc=ANeuralNetworksCompilation_finish(comp);
    printf("compile rc=%d\n", rc);
    if(rc) return 1;
    float* inbuf=calloc(8,4); for(int i=0;i<8;i++) inbuf[i]=1.0f;
    float outbuf[1]={-1};
    ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
    ANeuralNetworksExecution_setInput(ex,0,NULL,inbuf,32);
    ANeuralNetworksExecution_setOutput(ex,0,NULL,outbuf,4);
    rc=ANeuralNetworksExecution_compute(ex);
    printf("compute rc=%d out=%.2f (expect %.1f)\n", rc, outbuf[0], 8.0f*1.0f*4);
    return 0;
}
