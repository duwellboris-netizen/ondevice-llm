#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <android/NeuralNetworks.h>
static ANeuralNetworksModel* m; static int32_t gi;
static int32_t addT(int32_t type, uint32_t rank, const uint32_t* dims){ ANeuralNetworksOperandType t={type,rank,dims,0,0}; ANeuralNetworksModel_addOperand(m,&t); return gi++; }
static int32_t addF(uint32_t rank, const uint32_t* dims){ return addT(ANEURALNETWORKS_TENSOR_FLOAT32, rank, dims); }
static int32_t addC(uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes){ int32_t i=addF(rank,dims); ANeuralNetworksModel_setOperandValue(m,i,d,bytes); return i; }
static int32_t addRaw(int32_t type, uint32_t rank, const uint32_t* dims, const void* d, uint32_t bytes){ int32_t i=addT(type,rank,dims); ANeuralNetworksModel_setOperandValue(m,i,d,bytes); return i; }
int main(int argc, char** argv){
    int H = argc>1 ? atoi(argv[1]) : 896;
    int use_neuron = argc>2 ? atoi(argv[2]) : 1;  // 1=mixed, 0=ref only
    ANeuralNetworksModel_create(&m); gi=0;
    uint32_t dA[3]={1,1,(uint32_t)H}, dB[3]={1,(uint32_t)H,(uint32_t)H}, dOutB[3]={1,1,(uint32_t)H}, dH[2]={1,(uint32_t)H}, dW[2]={(uint32_t)H,(uint32_t)H}, db[1]={(uint32_t)H};
    float* X=malloc(4*H); for(int i=0;i<H;i++) X[i]=(float)(i%17)*0.01f;
    float* I=calloc((size_t)H*H,4); for(int i=0;i<H;i++) I[i*H+i]=1.0f;
    float* zb=calloc(H,4); uint8_t z=0, o=1;
    int32_t vA=addF(3,dA);
    int32_t cB=addC(3,dB,I,4*(size_t)H*H);
    int32_t cAdjN=addRaw(ANEURALNETWORKS_BOOL,0,NULL,&z,1);
    
    int32_t vOutB=addF(3,dOutB);
    int32_t sh[2]={1,H}; int32_t cSh=addRaw(ANEURALNETWORKS_TENSOR_INT32,1,(uint32_t[]){2},sh,8);
    int32_t vAttn=addF(2,dH);
    int32_t cW=addC(2,dW,I,4*(size_t)H*H);
    int32_t cBias=addC(1,db,zb,4*H);
    int32_t cAct=addRaw(ANEURALNETWORKS_INT32,0,NULL,&z,4);
    int32_t vY=addF(2,dH);
    int32_t vX2=addF(2,dH);
    int32_t vOut2=addF(2,dH);
    int32_t cAct2=addRaw(ANEURALNETWORKS_INT32,0,NULL,&z,4);
    uint32_t mmIn[4]={(uint32_t)vA,(uint32_t)cB,(uint32_t)cAdjN,(uint32_t)cAdjN}, mmOut[1]={(uint32_t)vOutB};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_BATCH_MATMUL,4,mmIn,1,mmOut);
    uint32_t rsIn[2]={(uint32_t)vOutB,(uint32_t)cSh}, rsOut[1]={(uint32_t)vAttn};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_RESHAPE,2,rsIn,1,rsOut);
    uint32_t fcIn[4]={(uint32_t)vAttn,(uint32_t)cW,(uint32_t)cBias,(uint32_t)cAct}, fcOut[1]={(uint32_t)vY};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,fcIn,1,fcOut);
    uint32_t addIn[3]={(uint32_t)vY,(uint32_t)vX2,(uint32_t)cAct2}, addOut[1]={(uint32_t)vOut2};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_ADD,3,addIn,1,addOut);
    uint32_t ids[2]={(uint32_t)vA,(uint32_t)vX2}, outs[1]={(uint32_t)vOut2};
    ANeuralNetworksModel_identifyInputsAndOutputs(m,2,ids,1,outs);
    int rc=ANeuralNetworksModel_finish(m); if(rc){ printf("finish rc=%d\n",rc); return 1; }
    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    ANeuralNetworksDevice* neuron=NULL,*ref=NULL;
    for(uint32_t i=0;i<nd;i++){ ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(i,&d); const char* n=NULL; ANeuralNetworksDevice_getName(d,&n);
        if(n&&!strcmp(n,"mtk-neuron_shim")) neuron=d; if(n&&!strcmp(n,"nnapi-reference")) ref=d; }
    ANeuralNetworksDevice* dv[2]; int ndv=0;
    if(use_neuron){ dv[0]=neuron; dv[1]=ref; ndv=2; } else { dv[0]=ref; ndv=1; }
    ANeuralNetworksCompilation* comp=NULL; rc=ANeuralNetworksCompilation_createForDevices(m,dv,ndv,&comp);
    if(!rc) rc=ANeuralNetworksCompilation_finish(comp);
    printf("H=%d mode=%s compile rc=%d\n", H, use_neuron?"mixed":"ref", rc); if(rc) return 1;
    float* Y=malloc(4*H); memset(Y,0,4*H);
    ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
    ANeuralNetworksExecution_setInput(ex,0,NULL,X,4*H);
    float* X2=malloc(4*H); for(int i=0;i<H;i++) X2[i]=0.5f;
    ANeuralNetworksExecution_setInput(ex,1,NULL,X2,4*H);
    ANeuralNetworksExecution_setOutput(ex,0,NULL,Y,4*H);
    rc=ANeuralNetworksExecution_compute(ex);
    int nans=0; for(int i=0;i<H;i++) if(Y[i]!=Y[i]) nans++;
    float maxd=0; for(int i=0;i<H;i++){ float d=fabsf(Y[i]-(X[i]+0.5f)); if(d>maxd) maxd=d; }
    printf("compute rc=%d nan=%d maxdiff_vs_x=%.5f Y[0..3]=%.4f %.4f %.4f %.4f X[0..3]=%.4f %.4f %.4f %.4f\n", rc, nans, maxd, Y[0],Y[1],Y[2],Y[3], X[0],X[1],X[2],X[3]);
    return 0;
}
