#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <android/NeuralNetworks.h>

static double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e3+ts.tv_nsec/1e6; }

int main(int argc, char** argv) {
    const int B = 16, IN = 4096, OUT = 16384, ITERS = 5;
    const int INB = B*IN, OUTB = B*OUT;
    uint8_t* w = malloc((size_t)IN*OUT);
    for (size_t i=0;i<(size_t)IN*OUT;i++) w[i] = (uint8_t)(128 + ((i*7)%17) - 8);
    int32_t* bias = calloc(OUT, sizeof(int32_t));
    uint8_t* in = calloc(INB, 1); for (int i=0;i<INB;i++) in[i]=(uint8_t)(100 + i%40);
    uint8_t* out = calloc(OUTB, 1);

    ANeuralNetworksModel* m=NULL; ANeuralNetworksModel_create(&m);
    int32_t gi=0;
    int32_t inT = gi++; { ANeuralNetworksOperandType t={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,(uint32_t[]){B,(uint32_t)IN},0.02f,128}; ANeuralNetworksModel_addOperand(m,&t); }
    int32_t wT = gi++; { ANeuralNetworksOperandType t={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,(uint32_t[]){(uint32_t)OUT,(uint32_t)IN},0.02f,128}; ANeuralNetworksModel_addOperand(m,&t); ANeuralNetworksModel_setOperandValue(m,wT,w,(uint32_t)((size_t)IN*OUT)); }
    int32_t bT = gi++; { ANeuralNetworksOperandType t={ANEURALNETWORKS_TENSOR_INT32,1,(uint32_t[]){(uint32_t)OUT},0.0004f,0}; ANeuralNetworksModel_addOperand(m,&t); ANeuralNetworksModel_setOperandValue(m,bT,bias,(uint32_t)(OUT*4)); }
    int32_t aT = gi++; { int32_t z=0; ANeuralNetworksOperandType t={ANEURALNETWORKS_INT32,0,NULL,0,0}; ANeuralNetworksModel_addOperand(m,&t); ANeuralNetworksModel_setOperandValue(m,aT,&z,4); }
    int32_t oT = gi++; { ANeuralNetworksOperandType t={ANEURALNETWORKS_TENSOR_QUANT8_ASYMM,2,(uint32_t[]){B,(uint32_t)OUT},0.04f,128}; ANeuralNetworksModel_addOperand(m,&t); }
    uint32_t ins[4]={(uint32_t)inT,(uint32_t)wT,(uint32_t)bT,(uint32_t)aT}, outs[1]={(uint32_t)oT};
    ANeuralNetworksModel_addOperation(m,ANEURALNETWORKS_FULLY_CONNECTED,4,ins,1,outs);
    uint32_t ids[1]={(uint32_t)inT};
    ANeuralNetworksModel_identifyInputsAndOutputs(m,1,ids,1,outs);
    int rfa = ANeuralNetworksModel_finish(m);
    if (rfa) { printf("finish rc=%d\n", rfa); return 1; }

    uint32_t nd=0; ANeuralNetworks_getDeviceCount(&nd);
    for (uint32_t di=0; di<nd; di++) {
        ANeuralNetworksDevice* d=NULL; ANeuralNetworks_getDevice(di,&d);
        const char* name=NULL; ANeuralNetworksDevice_getName(d,&name);
        ANeuralNetworksCompilation* comp=NULL;
        int rc = ANeuralNetworksCompilation_createForDevices(m,&d,1,&comp);
        if (rc) { printf("%-16s compile_create rc=%d\n", name, rc); continue; }
        rc = ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED);
        double tc0=now_ms();
        rc = ANeuralNetworksCompilation_finish(comp);
        double tc1=now_ms();
        if (rc) { printf("%-16s compile_finish rc=%d\n", name, rc); ANeuralNetworksCompilation_free(comp); continue; }
        double t0=now_ms();
        int okc=0;
        for (int i=0;i<ITERS;i++){
            ANeuralNetworksExecution* ex=NULL; ANeuralNetworksExecution_create(comp,&ex);
            ANeuralNetworksExecution_setInput(ex,0,NULL,in,INB);
            ANeuralNetworksExecution_setOutput(ex,0,NULL,out,OUTB);
            int rr=ANeuralNetworksExecution_compute(ex);
            ANeuralNetworksExecution_free(ex);
            if(rr){ printf("  compute rc=%d at %d\n", rr, i); break; }
            okc++;
        }
        double t1=now_ms();
        double per = okc? (t1-t0)/okc : 0;
        printf("%-16s compile=%.0fms  run=%.2f ms/call (%d iters)  out0=%d\n", name, tc1-tc0, per, okc, out[0]);
        ANeuralNetworksCompilation_free(comp);
    }
    return 0;
}
