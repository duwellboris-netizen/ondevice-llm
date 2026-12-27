#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>

typedef int (*fn_opts_create)(void**);
typedef int (*fn_opts_setint)(void*, int);
typedef int (*fn_create)(void**, const char*, void*, void*);
typedef int (*fn_setinput)(void*, int, void*, size_t);
typedef int (*fn_invoke)(void*);
typedef int (*fn_getoutput)(void*, int, void*, size_t);
typedef int (*fn_count)(void*, int, int*);
typedef int (*fn_tensor)(void*, int, void*);
typedef void (*fn_free)(void*);

int main(int argc, char** argv) {
    const char* model_path = argc > 1 ? argv[1] : "/data/local/tmp/tiny_fc_relu.tflite";
    int disallow_cpu = argc > 2 ? atoi(argv[2]) : 1;
    const char* accel = argc > 3 ? argv[3] : NULL;
    int accel_mode = argc > 4 ? atoi(argv[4]) : -1;
    int accel_flag = argc > 5 ? atoi(argv[5]) : -1;
    const char* variant = argc > 6 ? argv[6] : "create";
    int minsev = argc > 7 ? atoi(argv[7]) : -1;
    typedef int (*fn_setstr)(void*, const char*);
    void* nn = dlopen("libneuralnetworks.so", RTLD_NOW | RTLD_GLOBAL);
    printf("preload libneuralnetworks.so: %s\n", nn ? "OK" : dlerror());
    void* h = dlopen("libtflite_mtk.so", RTLD_NOW);
    if (!h) { printf("dlopen fail: %s\n", dlerror()); return 1; }
    fn_opts_create Options_create = (fn_opts_create)dlsym(h, "ANeuroPilotTFLiteOptions_create");
    fn_opts_setint Options_setDisallow = (fn_opts_setint)dlsym(h, "ANeuroPilotTFLiteOptions_setDisallowNnApiCpu");
    fn_free Options_free = (fn_free)dlsym(h, "ANeuroPilotTFLiteOptions_free");
    fn_create create = (fn_create)dlsym(h, "ANeuroPilotTFLite_create");
    fn_setinput setInput = (fn_setinput)dlsym(h, "ANeuroPilotTFLite_setInputTensorData");
    fn_invoke invoke = (fn_invoke)dlsym(h, "ANeuroPilotTFLite_invoke");
    fn_getoutput getOut = (fn_getoutput)dlsym(h, "ANeuroPilotTFLite_getOutputTensorData");
    fn_count getCount = (fn_count)dlsym(h, "ANeuroPilotTFLite_getTensorCount");
    fn_tensor getByIndex = (fn_tensor)dlsym(h, "ANeuroPilotTFLite_getTensorByIndex");
    fn_free freeModel = (fn_free)dlsym(h, "ANeuroPilotTFLite_free");
    printf("syms: opts=%p create=%p setInput=%p invoke=%p getOut=%p count=%p byIdx=%p\n",
           (void*)Options_create, (void*)create, (void*)setInput, (void*)invoke,
           (void*)getOut, (void*)getCount, (void*)getByIndex);

    if (minsev >= 0) {
        fn_opts_setint setSev = (fn_opts_setint)dlsym(h, "ANeuroPilotTFLite_setMinimumLogSeverity");
        if (setSev) printf("setMinimumLogSeverity(%d) rc=%d\n", minsev, setSev(NULL, minsev));
    }
    void* opts = NULL;
    int rc = Options_create ? Options_create(&opts) : -1;
    printf("Options_create rc=%d opts=%p\n", rc, opts);
    if (opts) { unsigned char* p=(unsigned char*)opts; printf("opts bytes[0..7]: "); for(int i=0;i<8;i++) printf("%02x ", p[i]); printf("\n"); }
    if (Options_setDisallow && opts) {
        rc = Options_setDisallow(opts, disallow_cpu);
        printf("setDisallowNnApiCpu(%d) rc=%d\n", disallow_cpu, rc);
    }
    if (accel_mode >= 0 && opts) {
        fn_opts_setint setMode = (fn_opts_setint)dlsym(h, "ANeuroPilotTFLiteOptions_setAccelerationMode");
        if (setMode) { rc = setMode(opts, accel_mode); printf("setAccelerationMode(%d) rc=%d bytes[0..7]: ", accel_mode, rc); unsigned char* p=(unsigned char*)opts; for(int i=0;i<8;i++) printf("%02x ", p[i]); printf("\n"); }
    }
    if (accel_flag >= 0 && opts) {
        fn_opts_setint setFlag = (fn_opts_setint)dlsym(h, "ANeuroPilotTFLiteOptions_setAcceleratorFlag");
        if (setFlag) { rc = setFlag(opts, accel_flag); printf("setAcceleratorFlag(%d) rc=%d\n", accel_flag, rc); }
    }
    if (accel && opts && accel[0] != '-') {
        fn_setstr setAccel = (fn_setstr)dlsym(h, "ANeuroPilotTFLiteOptions_setAcceleratorName");
        if (setAccel) { rc = setAccel(opts, accel); printf("setAcceleratorName(%s) rc=%d\n", accel, rc); }
        else printf("setAcceleratorName not found\n");
    }

    void* model = NULL;
    if (!strcmp(variant, "custom")) {
        typedef int (*fn4)(void**, const char*, void*, void*);
        fn4 f = (fn4)dlsym(h, "ANeuroPilotTFLite_createCustom");
        rc = f ? f(&model, model_path, opts, NULL) : -99;
    } else if (!strcmp(variant, "advcustom")) {
        typedef int (*fn4)(void**, const char*, void*, void*);
        fn4 f = (fn4)dlsym(h, "ANeuroPilotTFLite_createAdvCustom");
        rc = f ? f(&model, model_path, opts, NULL) : -99;
    } else if (!strcmp(variant, "adv")) {
        typedef int (*fn4)(void**, const char*, void*, void*);
        fn4 f = (fn4)dlsym(h, "ANeuroPilotTFLite_createAdv");
        rc = f ? f(&model, model_path, opts, NULL) : -99;
    } else {
        rc = create(&model, model_path, opts, NULL);
    }
    printf("create(%s) rc=%d model=%p\n", variant, rc, model);
    if (rc != 0 || !model) return 1;

    if (getCount) {
        int cin = -1, cout = -1;
        int r1 = getCount(model, 0, &cin), r2 = getCount(model, 1, &cout);
        printf("getTensorCount input=%d(rc %d) output=%d(rc %d)\n", cin, r1, cout, r2);
    }
    if (getByIndex) {
        unsigned char info[48]; memset(info, 0, sizeof info);
        int r = getByIndex(model, 0, info);
        printf("getTensorByIndex(0) rc=%d: ", r);
        for (int i = 0; i < 48; i++) printf("%02x", info[i]);
        printf("\n");
        memset(info, 0, sizeof info);
        r = getByIndex(model, 1, info);
        printf("getTensorByIndex(1) rc=%d: ", r);
        for (int i = 0; i < 48; i++) printf("%02x", info[i]);
        printf("\n");
    }

    float in[8] = {1,1,1,1,1,1,1,1};
    rc = setInput(model, 0, in, sizeof in);
    printf("setInputTensorData rc=%d\n", rc);
    rc = invoke(model);
    printf("invoke rc=%d\n", rc);
    float out[4] = {0,0,0,0};
    rc = getOut(model, 0, out, sizeof out);
    printf("getOutputTensorData rc=%d  out=[%.3f, %.3f, %.3f, %.3f]  (expect [1, 2, 0, 3])\n",
           rc, out[0], out[1], out[2], out[3]);
    if (freeModel) freeModel(model);
    if (Options_free && opts) Options_free(opts);
    return 0;
}
