#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
// JNI 桥：llama.cpp (b12855) + mtmd 单图 VQA，Vulkan（Turnip）优先，失败回退 CPU。
// Java 侧 LlamaBridge.kt 调用；回调 onFirstToken / onDelta(byte[]) 在推理线程上。
#include <jni.h>
#include <android/log.h>

#include <string>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <exception>
#include <memory>

#include <dlfcn.h>
#include <unistd.h>
#include <sys/system_properties.h>
#include <sched.h>

#include <android/NeuralNetworks.h>

#include "ggml.h"
#include "ggml-backend.h"

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#define LOG_TAG "LlamaJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

// Turnip 的 WSI 桩库锚点（保证 libturnip_wsi_stub.so 在 libvqa.so 的 DT_NEEDED 里）
extern "C" void turnip_wsi_stub_anchor(void);

namespace {

struct Session {
    llama_model * model = nullptr;
    llama_context * lctx = nullptr;
    mtmd_context * mctx = nullptr;
    const llama_vocab * vocab = nullptr;
    jclass listener_cls = nullptr;
    jmethodID first_mid = nullptr;
    jmethodID delta_mid = nullptr;

    // 投机解码：0.5B draft 模型（可选）
    llama_model * draft_model = nullptr;
    llama_context * draft_ctx = nullptr;
    std::vector<llama_token> draft_prompt;        // 只含文本 token，跳过图像占位
    std::vector<llama_token> draft_prompt_cache;  // 上次已喂给 draft 的 prompt，相同则复用 KV
    bool spec = false;
    int n_draft = 4;
    llama_token image_pad_id = -1;  // 图像占位 token，draft 用它对齐位置
    int draft_prompt_len = 0;
    int draft_len = 0;
    llama_batch_ext * draft_batch = nullptr;

    // 最近一次 describe 的分阶段耗时（FrameTrace v1，JSON）
    std::string last_trace;
};

// llama/ggml 默认写 stderr（Android 上看不到），转发到 logcat
void android_log_cb(enum ggml_log_level level, const char * text, void *) {
    int prio = (level == GGML_LOG_LEVEL_ERROR) ? ANDROID_LOG_ERROR
             : (level == GGML_LOG_LEVEL_WARN ? ANDROID_LOG_WARN : ANDROID_LOG_INFO);
    __android_log_print(prio, "llama", "%s", text);
}

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::string jstr(JNIEnv * env, jstring s) {
    if (!s) return {};
    const char * p = env->GetStringUTFChars(s, nullptr);
    std::string out = p ? p : "";
    env->ReleaseStringUTFChars(s, p);
    return out;
}

// 返回字节串里完整 UTF-8 前缀的长度（避免把半个汉字发给 Java）
size_t utf8_complete_len(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char) s[i];
        size_t n;
        if      (c < 0x80)          n = 1;
        else if ((c & 0xE0) == 0xC0) n = 2;
        else if ((c & 0xF0) == 0xE0) n = 3;
        else if ((c & 0xF8) == 0xF0) n = 4;
        else { i++; continue; }  // 非法起始字节，跳过
        if (i + n > s.size()) break;
        i += n;
    }
    return i;
}

void emit(JNIEnv * env, jobject listener, jmethodID mid, const std::string & text) {
    jbyteArray arr = env->NewByteArray((jsize) text.size());
    if (!arr) return;
    env->SetByteArrayRegion(arr, 0, (jsize) text.size(), (const jbyte *) text.data());
    env->CallVoidMethod(listener, mid, arr);
    env->DeleteLocalRef(arr);
    if (env->ExceptionCheck()) env->ExceptionClear();
}

int argmax(const float * v, int n) {
    int best = 0;
    float bv = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; best = i; }
    }
    return best;
}

// 调试调参：adb shell setprop debug.vqa.<name> <值>（App 重启生效）
int prop_int(const char * name, int def) {
    char buf[PROP_VALUE_MAX] = {0};
    if (__system_property_get(name, buf) > 0) {
        int v = atoi(buf);
        if (v != 0) return v;
    }
    return def;
}

// 调试：把推理线程绑到指定 CPU 核，如 debug.vqa.affinity "4-7" 或 "7"（大核 4-6=A710, 7=X2）。
// 在 nativeInit 开头调用；之后创建的 llama/mtmd 线程池线程会继承该亲和性。
void apply_affinity_prop() {
    char buf[PROP_VALUE_MAX] = {0};
    if (__system_property_get("debug.vqa.affinity", buf) <= 0 || buf[0] == '\0') return;
    cpu_set_t set;
    CPU_ZERO(&set);
    int added = 0;
    const std::string s(buf);
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string part = s.substr(i, j - i);
        const size_t dash = part.find('-');
        if (dash == std::string::npos) {
            int c = atoi(part.c_str());
            if (c >= 0 && c < CPU_SETSIZE) { CPU_SET(c, &set); added++; }
        } else {
            int a = atoi(part.substr(0, dash).c_str());
            int b = atoi(part.substr(dash + 1).c_str());
            for (int c = a; c <= b && c < CPU_SETSIZE; c++) { CPU_SET(c, &set); added++; }
        }
        i = j + 1;
    }
    if (added > 0) {
        int rc = sched_setaffinity(0, sizeof(set), &set);
        LOGI("affinity: set \"%s\" (%d cpus) rc=%d", buf, added, rc);
    }
}

// 非 Adreno（Mali 等）GPU 的系统 Vulkan 驱动完整可用，直接用系统 loader/驱动，不碰 Turnip。
bool is_adreno_gpu() {
    char buf[PROP_VALUE_MAX] = {0};
    if (__system_property_get("ro.hardware.vulkan", buf) > 0) {
        if (strstr(buf, "adreno")) return true;
        if (strstr(buf, "mali") || strstr(buf, "immortalis")) return false;
    }
    if (__system_property_get("ro.hardware.egl", buf) > 0 && strstr(buf, "adreno")) return true;
    return access("/sys/class/kgsl", F_OK) == 0;
}

// 让 Vulkan loader 加载随 APK 打包的 Turnip 驱动（系统 Adreno 驱动只有 Vulkan 1.1，
// ggml 的量化 shader 编不过）。libvqa.so 从 nativeLibraryDir 加载，dladdr 能反推出目录。
void setup_vulkan_env() {
    static bool done = false;
    if (done) return;
    done = true;
    if (!is_adreno_gpu()) {
        char buf[PROP_VALUE_MAX] = {0};
        __system_property_get("ro.hardware.vulkan", buf);
        LOGI("VK: 非 Adreno GPU (vulkan=%s)，使用系统 Vulkan 驱动", buf);
        return;
    }
    turnip_wsi_stub_anchor();
    if (getenv("VK_ICD_FILENAMES") || getenv("VK_DRIVER_FILES")) return;

    Dl_info info{};
    if (!dladdr((void *) &setup_vulkan_env, &info) || !info.dli_fname) {
        LOGE("VK: dladdr 失败，无法定位 nativeLibraryDir");
        return;
    }
    std::string dir = info.dli_fname;
    const size_t slash = dir.rfind('/');
    if (slash == std::string::npos) return;
    dir.resize(slash);

    const std::string icd = dir + "/libvulkan_freedreno.so";
    if (access(icd.c_str(), R_OK) != 0) {
        LOGE("VK: 找不到 Turnip ICD: %s（回退系统驱动）", icd.c_str());
        return;
    }
    // ICD 由 loader 在自己的 namespace 里 dlopen，找不到 libvqa.so 的局部依赖；
    // 桩库必须以 RTLD_GLOBAL 提前进全局符号表，ICD 的 BIND_NOW 才能解析 WSI 符号。
    const std::string stub = dir + "/libturnip_wsi_stub.so";
    dlerror();
    void * stub_h = dlopen(stub.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!stub_h) {
        const char * err = dlerror();
        LOGE("VK: 加载 WSI 桩失败: %s", err ? err : "?");
    }

    // 通用 loader 只认 JSON manifest（library_path 绝对路径），裸 .so 路径不加载
    const std::string manifest = "/data/data/com.ondevice.vqa/files/freedreno_icd.json";
    bool manifest_ok = false;
    if (FILE * mf = fopen(manifest.c_str(), "w")) {
        fprintf(mf,
                "{\"file_format_version\":\"1.0.1\",\"ICD\":{"
                "\"library_path\":\"%s\",\"api_version\":\"1.4.363\",\"library_arch\":\"64\"}}\n",
                icd.c_str());
        fclose(mf);
        manifest_ok = true;
        setenv("VK_ICD_FILENAMES", manifest.c_str(), 1);
        setenv("VK_DRIVER_FILES", manifest.c_str(), 1);
    } else {
        LOGE("VK: 写 manifest 失败，退回 .so 路径");
        setenv("VK_ICD_FILENAMES", icd.c_str(), 1);
    }
    LOGI("VK: Turnip ICD=%s manifest=%s", icd.c_str(), manifest_ok ? "ok" : "fallback");
}

// GPU 加载抛异常时回退 CPU；llama.cpp 的 Vulkan 错误是 C++ 异常，不接住会 terminate
llama_model * load_model(const std::string & path, int n_gpu_layers, const char * tag, bool cpu_only = false) {
    try {
        auto p = llama_model_default_params();
        p.n_gpu_layers = n_gpu_layers;
        // 只让主模型看 CPU 设备：Vulkan 注册后即使 ngl=0，llama 仍会把权重放进
        // Vulkan_Host 缓冲，小 batch prefill 反而比纯 CPU 慢
        ggml_backend_dev_t cpu_devs[2] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
        if (cpu_only) p.devices = cpu_devs;
        llama_model * m = llama_model_load_from_file(path.c_str(), p);
        if (!m) LOGE("%s: 加载失败 (ngl=%d): %s", tag, n_gpu_layers, path.c_str());
        return m;
    } catch (const std::exception & e) {
        LOGE("%s: 异常 (ngl=%d): %s", tag, n_gpu_layers, e.what());
        return nullptr;
    } catch (...) {
        LOGE("%s: 未知异常 (ngl=%d)", tag, n_gpu_layers);
        return nullptr;
    }
}

// 流式输出：token → UTF-8，凑齐完整字符再回调 Java
struct Emitter {
    JNIEnv * env = nullptr;
    Session * s = nullptr;
    jobject listener = nullptr;
    std::string pending;
    bool first_sent = false;
    bool eog = false;
    int count = 0;
    int max_tokens = 0;

    void bytes(const std::string & text) {
        jbyteArray arr = env->NewByteArray((jsize) text.size());
        if (!arr) return;
        env->SetByteArrayRegion(arr, 0, (jsize) text.size(), (const jbyte *) text.data());
        env->CallVoidMethod(listener, s->delta_mid, arr);
        env->DeleteLocalRef(arr);
        if (env->ExceptionCheck()) env->ExceptionClear();
    }

    // 返回 false 表示已到 EOG / 输出上限
    bool token(llama_token tok) {
        if (llama_vocab_is_eog(s->vocab, tok)) { eog = true; return false; }
        if (count >= max_tokens) return false;
        count++;
        char buf[256];
        int n = llama_token_to_piece(s->vocab, tok, buf, sizeof(buf), 0, true);
        if (n > 0) {
            pending.append(buf, (size_t) n);
            size_t complete = utf8_complete_len(pending);
            if (complete > 0) {
                if (!first_sent) {
                    first_sent = true;
                    env->CallVoidMethod(listener, s->first_mid);
                    if (env->ExceptionCheck()) env->ExceptionClear();
                }
                bytes(pending.substr(0, complete));
                pending.erase(0, complete);
            }
        }
        return count < max_tokens;
    }

    void flush() {
        if (pending.empty()) return;
        if (!first_sent) {
            first_sent = true;
            env->CallVoidMethod(listener, s->first_mid);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
        bytes(pending);
        pending.clear();
    }
};

// draft 模型前进一步，返回 logits；失败返回 nullptr
float * draft_step(Session * s, llama_token tok, llama_pos pos) {
    llama_batch_ext_clear(s->draft_batch);
    int32_t idx = llama_batch_ext_add_token(s->draft_batch, 0, tok);
    if (idx < 0) return nullptr;
    llama_batch_ext_set_pos(s->draft_batch, idx, &pos);
    llama_batch_ext_set_output_logits(s->draft_batch, idx, true);
    if (llama_process(s->draft_ctx, LLAMA_PROCESS_TYPE_DECODE, s->draft_batch) != 0) return nullptr;
    return llama_get_logits_ith(s->draft_ctx, -1);
}

// 把 draft 的文本 prompt 一次喂完（跨帧复用，只在问题变化时重做）
bool draft_prefill(Session * s) {
    llama_memory_clear(llama_get_memory(s->draft_ctx), true);
    const int n = (int) s->draft_prompt.size();
    int i = 0;
    while (i < n) {
        llama_batch_ext_clear(s->draft_batch);
        int added = 0;
        for (; i < n && added < 32; i++, added++) {
            int32_t idx = llama_batch_ext_add_token(s->draft_batch, 0, s->draft_prompt[(size_t) i]);
            if (idx < 0) return false;
            llama_pos pos = (llama_pos) i;
            llama_batch_ext_set_pos(s->draft_batch, idx, &pos);
        }
        if (llama_process(s->draft_ctx, LLAMA_PROCESS_TYPE_DECODE, s->draft_batch) != 0) return false;
    }
    s->draft_prompt_len = n;
    s->draft_len = n;
    return true;
}

// 贪心投机解码：draft 提议 K 个 token，目标模型一次验证
int generate_speculative(Session * s, JNIEnv * env, jobject listener,
                         const float * first_logits, llama_pos n_past,
                         int max_tokens, int * n_proposed, int * n_accepted) {
    const int n_vocab = llama_vocab_n_tokens(s->vocab);
    const int K = s->n_draft;
    Emitter out;
    out.env = env;
    out.s = s;
    out.listener = listener;
    out.max_tokens = max_tokens;

    llama_memory_t tmem = llama_get_memory(s->lctx);
    llama_memory_t dmem = llama_get_memory(s->draft_ctx);

    // 每帧把 draft 恢复到 prompt 长度（图像内容不进 draft）
    if (s->draft_prompt != s->draft_prompt_cache) {
        if (!draft_prefill(s)) return -1;
        s->draft_prompt_cache = s->draft_prompt;
        LOGI("draft prefill: %zu tokens", s->draft_prompt.size());
    } else {
        llama_memory_seq_rm(dmem, 0, s->draft_prompt_len, -1);
        s->draft_len = s->draft_prompt_len;
    }

    std::unique_ptr<llama_batch_ext, void (*)(llama_batch_ext *)> tb(
        llama_batch_ext_init(s->lctx), llama_batch_ext_free);
    if (!tb) return -1;

    llama_pos P = n_past;
    llama_token pending = (llama_token) argmax(first_logits, n_vocab);
    if (!out.token(pending)) return out.count;
    int generated = out.count;

    int proposed_total = 0, accepted_total = 0;
    std::vector<llama_token> draft;
    draft.reserve((size_t) K);

    while (generated < max_tokens) {
        if (P + K + 2 >= (llama_pos) llama_n_ctx(s->lctx) - 4) break;

        // draft 先吃下 pending，再提议 K 个 token
        float * dl = draft_step(s, pending, (llama_pos) s->draft_len);
        if (!dl) return -1;
        s->draft_len++;
        draft.clear();
        for (int i = 0; i < K; i++) {
            llama_token tok = (llama_token) argmax(dl, n_vocab);
            draft.push_back(tok);
            if (llama_vocab_is_eog(s->vocab, tok)) break;
            dl = draft_step(s, tok, (llama_pos) s->draft_len);
            if (!dl) return -1;
            s->draft_len++;
        }
        const int k = (int) draft.size();
        proposed_total += k;

        // 目标模型一次评估 [pending, d1..dk]
        llama_batch_ext_clear(tb.get());
        std::vector<int32_t> idxs;
        idxs.reserve((size_t) k + 1);
        auto add = [&](llama_token tok, llama_pos pos) -> bool {
            int32_t idx = llama_batch_ext_add_token(tb.get(), 0, tok);
            if (idx < 0) return false;
            llama_batch_ext_set_pos(tb.get(), idx, &pos);
            llama_batch_ext_set_output_logits(tb.get(), idx, true);
            idxs.push_back(idx);
            return true;
        };
        if (!add(pending, P)) return -1;
        for (int i = 0; i < k; i++) if (!add(draft[(size_t) i], P + 1 + i)) return -1;
        if (llama_process(s->lctx, LLAMA_PROCESS_TYPE_DECODE, tb.get()) != 0) return -1;

        // 验证：第 i 个 logits 预测 draft[i]
        int A = 0;
        while (A < k) {
            const float * lg = llama_get_logits_ith(s->lctx, idxs[(size_t) A]);
            if (!lg) break;
            llama_token pred = (llama_token) argmax(lg, n_vocab);
            if (pred != draft[(size_t) A]) break;
            A++;
        }
        accepted_total += A;

        // 输出已接受的 draft
        bool stop = false;
        for (int i = 0; i < A; i++) {
            if (!out.token(draft[(size_t) i])) { stop = true; break; }
        }
        if (stop) { generated = out.count; break; }

        // 校正 token / 全部接受后的 bonus
        llama_token next;
        if (A < k) {
            const float * lg = llama_get_logits_ith(s->lctx, idxs[(size_t) A]);
            if (!lg) return -1;
            next = (llama_token) argmax(lg, n_vocab);
        } else {
            const float * lg = llama_get_logits_ith(s->lctx, idxs[(size_t) k]);
            if (!lg) return -1;
            next = (llama_token) argmax(lg, n_vocab);
        }

        // 目标 KV 只保留 pending + 已接受 draft；draft KV 同样回滚
        llama_pos P_new = P + 1 + A;
        llama_memory_seq_rm(tmem, 0, P_new, -1);
        int dkeep = s->draft_prompt_len + 1 + A;
        llama_memory_seq_rm(dmem, 0, dkeep, -1);
        s->draft_len = dkeep;
        P = P_new;

        generated = out.count;
        pending = next;
        if (!out.token(pending)) break;
        generated = out.count;
    }

    out.flush();
    if (n_proposed) *n_proposed = proposed_total;
    if (n_accepted) *n_accepted = accepted_total;
    return out.count;
}

// ---------------- NPU 探测（debug.vqa.npu_model 触发，验证 App 进程内可用性） ----------------
static volatile bool g_sdk_override = false;

} // namespace

// 对 ro.build.version.sdk 的受控插桩：仅 g_sdk_override 为真时谎报 34（绕过 MTK TFLite 库的 SDK>=36 门禁），其余透传
extern "C" __attribute__((visibility("default"))) int __system_property_get(const char* name, char* value) {
    static int (*real_fn)(const char*, char*) = nullptr;
    if (!real_fn) real_fn = (int(*)(const char*, char*)) dlsym(RTLD_NEXT, "__system_property_get");
    if (g_sdk_override && name && strcmp(name, "ro.build.version.sdk") == 0) {
        strcpy(value, "34");
        return 2;
    }
    return real_fn ? real_fn(name, value) : 0;
}

namespace {
// NNAPI 探测（App 进程内直接调标准 NNAPI；debug.vqa.nnapi_probe=1 触发）。
// 用 dlopen+dlsym 调用（这些 API 标注 API 29 引入，minSdk 28 下直接引用会编译报错）。
static void nnapi_probe_once() {
    char v[PROP_VALUE_MAX] = {0};
    if (__system_property_get("debug.vqa.nnapi_probe", v) <= 0 || v[0] != '1') return;
    void* h = dlopen("libneuralnetworks.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { LOGE("NNAPI probe: dlopen failed: %s", dlerror()); return; }
    typedef int (*f_u32)(uint32_t*);
    typedef int (*f_getdev)(uint32_t, ANeuralNetworksDevice**);
    typedef int (*f_devname)(const ANeuralNetworksDevice*, const char**);
    typedef int (*f_devtype)(const ANeuralNetworksDevice*, int32_t*);
    typedef int (*f_devver)(const ANeuralNetworksDevice*, const char**);
    typedef int (*f_mcreate)(ANeuralNetworksModel**);
    typedef int (*f_maddop)(ANeuralNetworksModel*, const ANeuralNetworksOperandType*);
    typedef int (*f_msetval)(ANeuralNetworksModel*, int32_t, const void*, uint32_t);
    typedef int (*f_maddopn)(ANeuralNetworksModel*, int32_t, uint32_t, const uint32_t*, uint32_t, const uint32_t*);
    typedef int (*f_mident)(ANeuralNetworksModel*, uint32_t, const uint32_t*, uint32_t, const uint32_t*);
    typedef int (*f_mfinish)(ANeuralNetworksModel*);
    typedef void (*f_mfree)(ANeuralNetworksModel*);
    typedef int (*f_msupp)(const ANeuralNetworksModel*, const ANeuralNetworksDevice* const*, uint32_t, bool*);
    typedef int (*f_ccreate)(ANeuralNetworksModel*, const ANeuralNetworksDevice* const*, uint32_t, ANeuralNetworksCompilation**);
    typedef int (*f_cpref)(ANeuralNetworksCompilation*, int);
    typedef int (*f_cfinish)(ANeuralNetworksCompilation*);
    typedef void (*f_cfree)(ANeuralNetworksCompilation*);
    typedef int (*f_ecreate)(ANeuralNetworksCompilation*, ANeuralNetworksExecution**);
    typedef int (*f_esetin)(ANeuralNetworksExecution*, int32_t, const ANeuralNetworksOperandType*, const void*, size_t);
    typedef int (*f_esetout)(ANeuralNetworksExecution*, int32_t, const ANeuralNetworksOperandType*, void*, size_t);
    typedef int (*f_ecompute)(ANeuralNetworksExecution*);
    typedef void (*f_efree)(ANeuralNetworksExecution*);
#define NL(T, N) T N = (T) dlsym(h, #N); if (!N) { LOGE("NNAPI probe: missing %s", #N); return; }
    NL(f_u32, ANeuralNetworks_getDeviceCount)
    NL(f_getdev, ANeuralNetworks_getDevice)
    NL(f_devname, ANeuralNetworksDevice_getName)
    NL(f_devtype, ANeuralNetworksDevice_getType)
    NL(f_devver, ANeuralNetworksDevice_getVersion)
    NL(f_mcreate, ANeuralNetworksModel_create)
    NL(f_maddop, ANeuralNetworksModel_addOperand)
    NL(f_msetval, ANeuralNetworksModel_setOperandValue)
    NL(f_maddopn, ANeuralNetworksModel_addOperation)
    NL(f_mident, ANeuralNetworksModel_identifyInputsAndOutputs)
    NL(f_mfinish, ANeuralNetworksModel_finish)
    NL(f_mfree, ANeuralNetworksModel_free)
    NL(f_msupp, ANeuralNetworksModel_getSupportedOperationsForDevices)
    NL(f_ccreate, ANeuralNetworksCompilation_createForDevices)
    NL(f_cpref, ANeuralNetworksCompilation_setPreference)
    NL(f_cfinish, ANeuralNetworksCompilation_finish)
    NL(f_cfree, ANeuralNetworksCompilation_free)
    NL(f_ecreate, ANeuralNetworksExecution_create)
    NL(f_esetin, ANeuralNetworksExecution_setInput)
    NL(f_esetout, ANeuralNetworksExecution_setOutput)
    NL(f_ecompute, ANeuralNetworksExecution_compute)
    NL(f_efree, ANeuralNetworksExecution_free)
#undef NL
    uint32_t nd = 0;
    int rc = ANeuralNetworks_getDeviceCount(&nd);
    LOGI("NNAPI probe: getDeviceCount rc=%d n=%u", rc, nd);
    std::vector<ANeuralNetworksDevice*> devs;
    for (uint32_t i = 0; i < nd; i++) {
        ANeuralNetworksDevice* d = nullptr;
        if (ANeuralNetworks_getDevice(i, &d) != 0 || !d) continue;
        const char* name = nullptr; int32_t type = -1; const char* ver = nullptr;
        ANeuralNetworksDevice_getName(d, &name);
        ANeuralNetworksDevice_getType(d, &type);
        ANeuralNetworksDevice_getVersion(d, &ver);
        LOGI("NNAPI probe: dev[%u] name=%s type=%d ver=%s", i, name ? name : "?", type, ver ? ver : "?");
        devs.push_back(d);
    }
    ANeuralNetworksModel* m = nullptr;
    if (ANeuralNetworksModel_create(&m) != 0) return;
    int32_t gi = 0;
    auto addT = [&](int32_t t, uint32_t rank, const uint32_t* dims, float sc, int32_t zp) {
        ANeuralNetworksOperandType ot; memset(&ot, 0, sizeof ot);
        ot.type = t; ot.dimensionCount = rank; ot.dimensions = dims; ot.scale = sc; ot.zeroPoint = zp;
        ANeuralNetworksModel_addOperand(m, &ot);
        return gi++;
    };
    uint32_t di[2] = {1, 8}, dw[2] = {4, 8}, db[1] = {4}, do_[2] = {1, 4};
    float w[32]; for (int i = 0; i < 32; i++) w[i] = (i < 8) ? 1.0f : 0.0f;   // row0 = sum(inputs) = 8
    float bb[4] = {0, 0, 0, 0};
    int32_t in = addT(ANEURALNETWORKS_TENSOR_FLOAT32, 2, di, 0, 0);
    int32_t ww = addT(ANEURALNETWORKS_TENSOR_FLOAT32, 2, dw, 0, 0);
    ANeuralNetworksModel_setOperandValue(m, ww, w, sizeof w);
    int32_t bi = addT(ANEURALNETWORKS_TENSOR_FLOAT32, 1, db, 0, 0);
    ANeuralNetworksModel_setOperandValue(m, bi, bb, sizeof bb);
    int32_t ac = addT(ANEURALNETWORKS_INT32, 0, nullptr, 0, 0);
    int32_t zero = 0; ANeuralNetworksModel_setOperandValue(m, ac, &zero, 4);
    int32_t out = addT(ANEURALNETWORKS_TENSOR_FLOAT32, 2, do_, 0, 0);
    uint32_t ins[4] = {(uint32_t) in, (uint32_t) ww, (uint32_t) bi, (uint32_t) ac};
    uint32_t outs[1] = {(uint32_t) out};
    rc = ANeuralNetworksModel_addOperation(m, ANEURALNETWORKS_FULLY_CONNECTED, 4, ins, 1, outs);
    uint32_t ids[1] = {(uint32_t) in};
    ANeuralNetworksModel_identifyInputsAndOutputs(m, 1, ids, 1, outs);
    rc = ANeuralNetworksModel_finish(m);
    LOGI("NNAPI probe: model finish rc=%d", rc);
    float inbuf[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    for (auto* d : devs) {
        const char* name = nullptr; ANeuralNetworksDevice_getName(d, &name);
        bool ok = false;
        int r0 = ANeuralNetworksModel_getSupportedOperationsForDevices(m, &d, 1, &ok);
        LOGI("NNAPI probe: %s supported rc=%d ok=%d", name ? name : "?", r0, (int) ok);
        if (r0 != 0 || !ok) continue;
        ANeuralNetworksCompilation* comp = nullptr;
        int r1 = ANeuralNetworksCompilation_createForDevices(m, &d, 1, &comp);
        if (r1 == 0) r1 = ANeuralNetworksCompilation_setPreference(comp, ANEURALNETWORKS_PREFER_FAST_SINGLE_ANSWER);
        if (r1 == 0) r1 = ANeuralNetworksCompilation_finish(comp);
        if (r1 != 0) { LOGE("NNAPI probe: %s compile rc=%d", name ? name : "?", r1); if (comp) ANeuralNetworksCompilation_free(comp); continue; }
        double t0 = now_ms();
        ANeuralNetworksExecution* ex = nullptr;
        ANeuralNetworksExecution_create(comp, &ex);
        ANeuralNetworksExecution_setInput(ex, 0, nullptr, inbuf, sizeof inbuf);
        float outbuf[4] = {0, 0, 0, 0};
        ANeuralNetworksExecution_setOutput(ex, 0, nullptr, outbuf, sizeof outbuf);
        int r2 = ANeuralNetworksExecution_compute(ex);
        double dt = now_ms() - t0;
        LOGI("NNAPI probe: %s compute rc=%d %.2fms out=[%.1f, %.1f, %.1f, %.1f] (expect 8,0,0,0)",
             name ? name : "?", r2, dt, outbuf[0], outbuf[1], outbuf[2], outbuf[3]);
        ANeuralNetworksExecution_free(ex);
        ANeuralNetworksCompilation_free(comp);
    }
    ANeuralNetworksModel_free(m);
}

static void npu_probe_once() {
    char path[PROP_VALUE_MAX] = {0};
    if (__system_property_get("debug.vqa.npu_model", path) <= 0 || path[0] == '\0') return;
    LOGI("NPU probe: model=%s", path);
    void* h = dlopen("libtflite_mtk.so", RTLD_NOW);
    if (!h) {
        LOGE("NPU probe: dlopen(name) failed: %s", dlerror());
        h = dlopen("/system_ext/lib64/libtflite_mtk.so", RTLD_NOW);
    }
    if (!h) { LOGE("NPU probe: dlopen(abs) failed: %s", dlerror()); return; }
    LOGI("NPU probe: dlopen ok");
    typedef int (*fn_optc)(void**);
    typedef int (*fn_create)(void**, const char*, void*, void*);
    typedef int (*fn_setin)(void*, int, void*, size_t);
    typedef int (*fn_invoke)(void*);
    typedef int (*fn_getout)(void*, int, void*, size_t);
    typedef void (*fn_free)(void*);
    auto Options_create = (fn_optc) dlsym(h, "ANeuroPilotTFLiteOptions_create");
    auto create  = (fn_create) dlsym(h, "ANeuroPilotTFLite_create");
    auto setIn   = (fn_setin) dlsym(h, "ANeuroPilotTFLite_setInputTensorData");
    auto invoke  = (fn_invoke) dlsym(h, "ANeuroPilotTFLite_invoke");
    auto getOut  = (fn_getout) dlsym(h, "ANeuroPilotTFLite_getOutputTensorData");
    auto freeM   = (fn_free) dlsym(h, "ANeuroPilotTFLite_free");
    if (!Options_create || !create || !setIn || !invoke || !getOut) { LOGE("NPU probe: dlsym missing"); return; }
    void* opts = nullptr;
    g_sdk_override = true;
    int rc = Options_create(&opts);
    LOGI("NPU probe: Options_create rc=%d opts=%p", rc, opts);
    if (!opts) { g_sdk_override = false; return; }
    ((unsigned char*) opts)[2] = 1;   // useNNAPI
    void* model = nullptr;
    rc = create(&model, path, opts, nullptr);
    g_sdk_override = false;
    LOGI("NPU probe: create rc=%d model=%p", rc, model);
    if (rc != 0 || !model) return;
    float in[8] = {1,1,1,1,1,1,1,1};
    float out[4] = {0,0,0,0};
    int r1 = setIn(model, 0, in, sizeof in);
    int r2 = invoke(model);
    int r3 = getOut(model, 0, out, sizeof out);
    LOGI("NPU probe: setIn=%d invoke=%d getOut=%d out=[%.2f, %.2f, %.2f, %.2f]",
         r1, r2, r3, out[0], out[1], out[2], out[3]);
    if (freeM) freeM(model);
}
} // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_ondevice_vqa_LlamaBridge_nativeInit(JNIEnv * env, jclass,
                                             jstring jmodel, jstring jmmproj, jstring jdraft,
                                             jint n_ctx, jint n_threads,
                                             jint img_min_tokens, jint img_max_tokens) {
    const std::string model_path = jstr(env, jmodel);
    const std::string mmproj_path = jstr(env, jmmproj);
    const std::string draft_path = jstr(env, jdraft);

    try {
    setup_vulkan_env();

    llama_log_set(android_log_cb, nullptr);
    mtmd_helper_log_set(android_log_cb, nullptr);
    llama_backend_init();
    apply_affinity_prop();

    // 只把视觉编码器放 GPU：小 batch 文本 prefill 与解码在 CPU 上更快
    auto * model = load_model(model_path, 0, "CPU", true);
    if (!model) model = load_model(model_path, 0, "CPU", false);
    if (!model) { LOGE("load model failed: %s", model_path.c_str()); return 0; }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) prop_int("debug.vqa.ctx", n_ctx);
    cparams.n_batch = (uint32_t) prop_int("debug.vqa.nbatch", 512);
    cparams.n_ubatch = (uint32_t) prop_int("debug.vqa.ubatch", 256);
    cparams.n_threads = prop_int("debug.vqa.threads", n_threads);
    cparams.n_threads_batch = prop_int("debug.vqa.threads_batch", cparams.n_threads);
    {
        char fa[PROP_VALUE_MAX] = {0};
        if (__system_property_get("debug.vqa.flash", fa) > 0 && fa[0] != '\0') {
            cparams.flash_attn_type = strcmp(fa, "0") == 0 ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
    }
    LOGI("cparams: ctx=%u batch=%u ubatch=%u threads=%d threads_batch=%d flash=%d",
         cparams.n_ctx, cparams.n_batch, cparams.n_ubatch, cparams.n_threads,
         cparams.n_threads_batch, (int) cparams.flash_attn_type);

    auto * lctx = llama_init_from_model(model, cparams);
    if (!lctx) { LOGE("init context failed"); llama_model_free(model); return 0; }

    auto vparams = mtmd_context_params_default();
    // 视觉编码器放 GPU 只对 Adreno（Turnip）有益（实测 8.1s→2.5s）；
    // Mali-G710 实测反而慢 8 倍（4.3s→36s，无 int dot/matrix cores），所以非 Adreno 默认用 CPU。
    // 调试：adb shell setprop debug.vqa.vision_gpu 1 可强制 GPU（重启 App 生效）。
    char vgpu[PROP_VALUE_MAX] = {0};
    const bool force_gpu = __system_property_get("debug.vqa.vision_gpu", vgpu) > 0 && strcmp(vgpu, "1") == 0;
    vparams.use_gpu = is_adreno_gpu() || force_gpu;
    LOGI("vision encoder backend: %s (adreno=%d force_prop=%d)", vparams.use_gpu ? "GPU" : "CPU", (int) is_adreno_gpu(), (int) force_gpu);
    vparams.print_timings = true;
    vparams.n_threads = n_threads;
    vparams.image_min_tokens = img_min_tokens;
    vparams.image_max_tokens = img_max_tokens;

    mtmd_context * mctx = nullptr;
    try {
        mctx = mtmd_init_from_file(mmproj_path.c_str(), model, vparams);
    } catch (const std::exception & e) {
        LOGE("视觉编码器 GPU 异常: %s", e.what());
    } catch (...) {
        LOGE("视觉编码器 GPU 未知异常");
    }
    if (!mctx) {
        LOGE("视觉编码器 GPU 初始化失败，回退 CPU: %s", mmproj_path.c_str());
        vparams.use_gpu = false;
        try {
            mctx = mtmd_init_from_file(mmproj_path.c_str(), model, vparams);
        } catch (const std::exception & e) {
            LOGE("视觉编码器 CPU 异常: %s", e.what());
        } catch (...) {
            LOGE("视觉编码器 CPU 未知异常");
        }
    }
    if (!mctx) { LOGE("load mmproj failed: %s", mmproj_path.c_str()); llama_free(lctx); llama_model_free(model); return 0; }

    auto * s = new Session();
    s->model = model;
    s->lctx = lctx;
    s->mctx = mctx;
    s->vocab = llama_model_get_vocab(model);

    // draft 位置对齐：图像 chunk 在目标里占若干个位置，draft 用 image_pad 占位
    {
        const char * pad = "<|image_pad|>";
        llama_token t[4];
        int n = llama_tokenize(s->vocab, pad, (int32_t) strlen(pad), t, 4, false, true);
        if (n == 1) s->image_pad_id = t[0];
        LOGI("image_pad token id=%d", s->image_pad_id);
    }

    // 投机解码：draft 模型只跑 CPU；词表必须与目标模型一致
    if (!draft_path.empty()) {
        s->draft_model = load_model(draft_path, 0, "DRAFT", true);
        if (s->draft_model) {
            auto dparams = llama_context_default_params();
            dparams.n_ctx = 512;
            dparams.n_batch = 32;
            dparams.n_ubatch = 32;
            dparams.n_threads = n_threads;
            dparams.n_threads_batch = n_threads;
            s->draft_ctx = llama_init_from_model(s->draft_model, dparams);
            const llama_vocab * dv = llama_model_get_vocab(s->draft_model);
            const int nv_t = llama_vocab_n_tokens(s->vocab);
            const int nv_d = llama_vocab_n_tokens(dv);
            if (s->draft_ctx && nv_t == nv_d) {
                s->draft_batch = llama_batch_ext_init(s->draft_ctx);
                s->spec = s->draft_batch != nullptr;
                LOGI("draft ready: %s vocab=%d spec=%d", draft_path.c_str(), nv_d, (int) s->spec);
            } else {
                LOGE("draft 不可用: ctx=%p vocab target=%d draft=%d", (void *) s->draft_ctx, nv_t, nv_d);
            }
        }
    }

    jclass cls = env->FindClass("com/ondevice/vqa/LlamaBridge$Listener");
    if (cls) {
        s->listener_cls = (jclass) env->NewGlobalRef(cls);
        s->first_mid = env->GetMethodID(cls, "onFirstToken", "()V");
        s->delta_mid = env->GetMethodID(cls, "onDelta", "([B)V");
    }
    LOGI("engine ready ctx=%d threads=%d img_tokens=%d..%d", n_ctx, n_threads, img_min_tokens, img_max_tokens);
    npu_probe_once();
    nnapi_probe_once();
    return (jlong) s;
    } catch (const std::exception & e) {
        LOGE("nativeInit 异常: %s", e.what());
    } catch (...) {
        LOGE("nativeInit 未知异常");
    }
    return 0;
}

extern "C" JNIEXPORT void JNICALL
Java_com_ondevice_vqa_LlamaBridge_nativeFree(JNIEnv * env, jclass, jlong handle) {
    auto * s = (Session *) handle;
    if (!s) return;
    if (s->listener_cls) env->DeleteGlobalRef(s->listener_cls);
    if (s->draft_batch) llama_batch_ext_free(s->draft_batch);
    if (s->draft_ctx) llama_free(s->draft_ctx);
    if (s->draft_model) llama_model_free(s->draft_model);
    mtmd_free(s->mctx);
    llama_free(s->lctx);
    llama_model_free(s->model);
    llama_backend_free();
    delete s;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_ondevice_vqa_LlamaBridge_nativeLastTrace(JNIEnv * env, jclass, jlong handle) {
    auto * s = (Session *) handle;
    if (!s) return env->NewStringUTF("");
    return env->NewStringUTF(s->last_trace.c_str());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_ondevice_vqa_LlamaBridge_nativeDescribe(JNIEnv * env, jclass, jlong handle,
                                                 jstring jprompt, jint width, jint height,
                                                 jbyteArray jrgb, jobject listener,
                                                 jint max_tokens) {
    auto * s = (Session *) handle;
    if (!s) return JNI_FALSE;

    const jsize rgb_len = env->GetArrayLength(jrgb);
    if (rgb_len != width * height * 3) {
        LOGE("rgb size %d != %d*%d*3", rgb_len, width, height);
        return JNI_FALSE;
    }
    std::vector<unsigned char> rgb((size_t) rgb_len);
    env->GetByteArrayRegion(jrgb, 0, rgb_len, (jbyte *) rgb.data());

    try {
    const std::string prompt = jstr(env, jprompt);
    const double t0 = now_ms();
    double tr_chunk0 = 0, tr_chunk1 = 0, tr_chunk2 = 0, tr_first = 0;
    int tr_img_tokens = 0;

    // Qwen2.5-VL 对话模板：system/user 文本 → 图片 part → 问题 + assistant 头
    std::string head = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                       "<|im_start|>user\n";
    std::string tail = prompt + "<|im_end|>\n<|im_start|>assistant\n";

    std::string pending;
    bool first_sent = false;

    mtmd_bitmap * bmp = mtmd_bitmap_init((uint32_t) width, (uint32_t) height, rgb.data());
    if (!bmp) { LOGE("bitmap init failed"); return JNI_FALSE; }

    mtmd_input_text head_text = { head.c_str(), head.size(), false, true };
    mtmd_input_text tail_text = { tail.c_str(), tail.size(), false, true };
    mtmd_input_part parts[3] = {
        { &head_text, nullptr },
        { nullptr,    bmp     },
        { &tail_text, nullptr },
    };
    const mtmd_input_part * parts_ptr[3] = { &parts[0], &parts[1], &parts[2] };

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    int32_t rc = mtmd_tokenize_from_parts(s->mctx, chunks, parts_ptr, 3, true);
    if (rc != 0) {
        LOGE("tokenize failed rc=%d", rc);
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
        return JNI_FALSE;
    }

    const double t_tok = now_ms();
    LOGI("tokenize %.0f ms (%zu bytes image %dx%d)", t_tok - t0, rgb.size(), (int) width, (int) height);

    llama_memory_clear(llama_get_memory(s->lctx), true);

    llama_pos n_past = 0;
    s->draft_prompt.clear();
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t ci = 0; ci < n_chunks && rc == 0; ci++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, ci);
        // 收集文本 chunk 的 token，作为 draft 模型的上下文（图像内容不进 draft）
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n_txt = 0;
            const llama_token * txt = mtmd_input_chunk_get_tokens_text(ch, &n_txt);
            if (txt) s->draft_prompt.insert(s->draft_prompt.end(), txt, txt + n_txt);
        } else if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE &&
                   s->image_pad_id >= 0) {
            // 图像在目标模型中占 n_pos 个位置；draft 用 image_pad 占位保持位置对齐
            const size_t n_pos = mtmd_input_chunk_get_n_pos(ch);
            s->draft_prompt.insert(s->draft_prompt.end(), n_pos, s->image_pad_id);
        }
        const bool is_image = mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_IMAGE;
        if (is_image) tr_img_tokens = (int) mtmd_input_chunk_get_n_tokens(ch);
        const double t_chunk = now_ms();
        LOGI("chunk %zu: type=%d tokens=%zu pos=%zu", ci, (int) mtmd_input_chunk_get_type(ch),
             mtmd_input_chunk_get_n_tokens(ch), (size_t) mtmd_input_chunk_get_n_pos(ch));
        rc = mtmd_helper_eval_chunk_single(s->mctx, s->lctx, ch, n_past, 0,
                                           (int32_t) llama_n_batch(s->lctx),
                                           ci == n_chunks - 1, &n_past);
        const double chunk_ms = now_ms() - t_chunk;
        if (ci == 0) tr_chunk0 = chunk_ms;
        else if (is_image) tr_chunk1 = chunk_ms;
        else tr_chunk2 += chunk_ms;
        LOGI("chunk %zu eval %.0f ms (n_past=%d)", ci, chunk_ms, (int) n_past);
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    if (rc != 0) { LOGE("eval chunks failed rc=%d", rc); return JNI_FALSE; }

    const double t_prompt = now_ms();
    LOGI("prompt eval %.0f ms (n_past=%d)", t_prompt - t_tok, (int) n_past);

    const int n_vocab = llama_vocab_n_tokens(s->vocab);
    int generated = 0;
    bool ok = true;

    // 投机解码：0.5B draft 提议，3B 目标模型批量验证
    if (s->spec) {
        int proposed = 0, accepted = 0;
        const float * first_logits = llama_get_logits_ith(s->lctx, -1);
        generated = generate_speculative(s, env, listener, first_logits, n_past, max_tokens,
                                         &proposed, &accepted);
        if (generated < 0) {
            LOGE("投机解码失败，本轮关闭 spec");
            s->spec = false;
            ok = false;
        } else {
            LOGI("spec: %d tokens, accept %d/%d (%.0f%%)", generated, accepted, proposed,
                 proposed > 0 ? 100.0 * accepted / proposed : 0.0);
        }
        llama_memory_clear(llama_get_memory(s->lctx), true);
        const double t_end = now_ms();
        LOGI("describe done: %d tokens, decode %.0f ms (%.1f ms/tok), total %.0f ms, ok=%d spec=1",
             generated, t_end - t_prompt, generated > 0 ? (t_end - t_prompt) / generated : 0.0,
             t_end - t0, (int) ok);
        {
            char tb[512];
            snprintf(tb, sizeof tb,
                "{\"tokenize_ms\":%.0f,\"chunk0_ms\":%.0f,\"chunk1_ms\":%.0f,\"chunk2_ms\":%.0f,"
                "\"prompt_ms\":%.0f,\"decode_ms\":%.0f,\"first_ms\":%.0f,\"total_ms\":%.0f,"
                "\"generated\":%d,\"prompt_tokens\":%d,\"image_tokens\":%d,\"ok\":%d,\"spec\":1}",
                t_tok - t0, tr_chunk0, tr_chunk1, tr_chunk2, t_prompt - t_tok, t_end - t_prompt,
                t_prompt - t0, t_end - t0, generated, (int) n_past, tr_img_tokens, (int) ok);
            s->last_trace = tb;
        }
        return ok ? JNI_TRUE : JNI_FALSE;
    }

    llama_batch_ext * batch = llama_batch_ext_init(s->lctx);

    for (int i = 0; i < max_tokens; i++) {
        const float * logits = llama_get_logits_ith(s->lctx, -1);
        if (!logits) { LOGE("no logits at step %d", i); ok = false; break; }

        llama_token tok = (llama_token) argmax(logits, n_vocab);
        if (llama_vocab_is_eog(s->vocab, tok)) break;

        char buf[256];
        int n = llama_token_to_piece(s->vocab, tok, buf, sizeof(buf), 0, true);
        if (n > 0) {
            pending.append(buf, (size_t) n);
            size_t complete = utf8_complete_len(pending);
            if (complete > 0) {
                std::string out = pending.substr(0, complete);
                pending.erase(0, complete);
                if (!first_sent) {
                    first_sent = true;
                    tr_first = now_ms() - t0;
                    env->CallVoidMethod(listener, s->first_mid);
                    if (env->ExceptionCheck()) env->ExceptionClear();
                }
                emit(env, listener, s->delta_mid, out);
            }
        }
        generated++;

        llama_batch_ext_clear(batch);
        int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
        if (idx < 0) { ok = false; break; }
        llama_pos pos = n_past++;
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, true);
        const double t_tok = now_ms();
        if (llama_process(s->lctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            LOGE("decode failed at token %d", i);
            ok = false;
            break;
        }
        if (prop_int("debug.vqa.verbose", 0)) {
            LOGI("tok %d: %.1f ms (n_past=%d)", generated, now_ms() - t_tok, (int) n_past);
        }
        if (n_past >= (llama_pos) llama_n_ctx(s->lctx) - 4) break;
    }

    if (!pending.empty()) {
        if (!first_sent) {
            first_sent = true;
            tr_first = now_ms() - t0;
            env->CallVoidMethod(listener, s->first_mid);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
        emit(env, listener, s->delta_mid, pending);
    }

    llama_batch_ext_free(batch);
    llama_memory_clear(llama_get_memory(s->lctx), true);
    const double t_end = now_ms();
    LOGI("describe done: %d tokens, decode %.0f ms (%.1f ms/tok), total %.0f ms, ok=%d",
         generated, t_end - t_prompt, generated > 0 ? (t_end - t_prompt) / generated : 0.0,
         t_end - t0, (int) ok);
    {
        char tb[512];
        snprintf(tb, sizeof tb,
            "{\"tokenize_ms\":%.0f,\"chunk0_ms\":%.0f,\"chunk1_ms\":%.0f,\"chunk2_ms\":%.0f,"
            "\"prompt_ms\":%.0f,\"decode_ms\":%.0f,\"first_ms\":%.0f,\"total_ms\":%.0f,"
            "\"generated\":%d,\"prompt_tokens\":%d,\"image_tokens\":%d,\"ok\":%d}",
            t_tok - t0, tr_chunk0, tr_chunk1, tr_chunk2, t_prompt - t_tok, t_end - t_prompt,
            tr_first > 0 ? tr_first : (t_prompt - t0), t_end - t0,
            generated, (int) n_past, tr_img_tokens, (int) ok);
        s->last_trace = tb;
    }
    return ok ? JNI_TRUE : JNI_FALSE;
    } catch (const std::exception & e) {
        LOGE("nativeDescribe 异常: %s", e.what());
    } catch (...) {
        LOGE("nativeDescribe 未知异常");
    }
    return JNI_FALSE;
}
