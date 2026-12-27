#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <stdint.h>
#include <string.h>
#define _GNU_SOURCE
#include <dlfcn.h>
#include <sys/system_properties.h>

// 仅本探针进程生效：对 ro.build.version.sdk 谎报 34，绕过库里的 Android16 门禁
int __system_property_get(const char* name, char* value) {
    static int (*real)(const char*, char*) = NULL;
    if (!real) real = (int(*)(const char*, char*)) dlsym(RTLD_NEXT, "__system_property_get");
    if (name && strcmp(name, "ro.build.version.sdk") == 0) { strcpy(value, "34"); return 2; }
    return real ? real(name, value) : 0;
}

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
    const char* direct = argc > 8 ? argv[8] : "";
    int iters = argc > 9 ? atoi(argv[9]) : 1;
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

    if (strstr(direct, "patch")) {
        Dl_info di; void* sym = dlsym(h, "ANeuroPilotTFLite_create");
        if (sym && dladdr(sym, &di) && di.dli_fbase) {
            volatile unsigned char* avail = (volatile unsigned char*)((char*)di.dli_fbase + 0x69be60);
            printf("patch: base=%p avail@%p old=%d\n", di.dli_fbase, (void*)avail, *avail);
            *avail = 1;
        } else printf("patch: dladdr failed\n");
    }
    if (opts && strstr(direct, "nnapi")) { ((unsigned char*)opts)[2] = 1; printf("direct: opts[2]=1\n"); }
    if (opts && strstr(direct, "force")) { ((unsigned char*)opts)[0x169] = 1; printf("direct: opts[0x169]=1\n"); }
    void* model = NULL;
    if (!strcmp(variant, "custom")) {
        typedef int (*fn4)(void**, const char*, void*, void*);
        fn4 f = (fn4)dlsym(h, "ANeuroPilotTFLite_createCustom");
        rc = f ? f(&model, model_path, opts, NULL) : -99;
    } else if (!strcmp(variant, "advcustom")) {
        typedef int (*fn4)(void**, const char*, void*, void*);
        fn4 f = (fn4)dlsym(h, "ANeuroPilotTFLite_createAdvCustom");
        static void* emptyCustom[8] = {0};
        rc = f ? f(&model, model_path, (void*)emptyCustom, opts) : -99;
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

    int in_bytes = argc > 10 ? atoi(argv[10]) : 32;
    int out_bytes = argc > 11 ? atoi(argv[11]) : 16;
    unsigned char* inbuf = calloc(in_bytes, 1);
    unsigned char* outbuf = calloc(out_bytes, 1);
    if (in_bytes == 32 && out_bytes == 16) { float* fp=(float*)inbuf; for(int i=0;i<8;i++) fp[i]=1.0f; }
    else if (strstr(direct, "f32")) { float* fp=(float*)inbuf; for(int i=0;i<in_bytes/4;i++) fp[i]=1.0f; }
    else { for(int i=0;i<in_bytes;i++) inbuf[i]=(unsigned char)(100 + (i%50)); }
    rc = setInput(model, 0, inbuf, in_bytes);
    printf("setInputTensorData rc=%d (%d bytes)\n", rc, in_bytes);
    struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0);
    rc = invoke(model);
    int nok = (rc == 0);
    for (int it = 1; it < iters && rc == 0; it++) { rc = invoke(model); if (rc) break; else nok++; }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double ms = ((ts1.tv_sec - ts0.tv_sec) * 1000.0 + (ts1.tv_nsec - ts0.tv_nsec) / 1e6) / (nok ? nok : 1);
    printf("invoke rc=%d iters=%d avg=%.2f ms\n", rc, nok, ms);
    rc = getOut(model, 0, outbuf, out_bytes);
    if (out_bytes == 16) {
        float* o = (float*)outbuf;
        printf("getOutputTensorData rc=%d  out=[%.3f, %.3f, %.3f, %.3f]  (expect [1, 2, 0, 3])\n", rc, o[0], o[1], o[2], o[3]);
    } else {
        unsigned int sum = 0; for (int i=0;i<out_bytes;i++) sum = sum*31 + outbuf[i];
        printf("getOutputTensorData rc=%d  out_bytes=%d  first8=%d,%d,%d,%d,%d,%d,%d,%d  hash=%08x\n", rc, out_bytes,
               outbuf[0],outbuf[1],outbuf[2],outbuf[3],outbuf[4],outbuf[5],outbuf[6],outbuf[7], sum);
    }
    if (freeModel) freeModel(model);
    if (Options_free && opts) Options_free(opts);
    return 0;
}
