// JNI 桥：llama.cpp (b12855) + mtmd 单图 VQA，CPU 后端。
// Java 侧 LlamaBridge.kt 调用；回调 onFirstToken / onDelta(byte[]) 在推理线程上。
#include <jni.h>
#include <android/log.h>

#include <string>
#include <vector>
#include <cstring>
#include <cstdio>
#include <chrono>

#include "ggml.h"

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#define LOG_TAG "LlamaJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct Session {
    llama_model * model = nullptr;
    llama_context * lctx = nullptr;
    mtmd_context * mctx = nullptr;
    const llama_vocab * vocab = nullptr;
    jclass listener_cls = nullptr;
    jmethodID first_mid = nullptr;
    jmethodID delta_mid = nullptr;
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

} // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_ondevice_vqa_LlamaBridge_nativeInit(JNIEnv * env, jclass,
                                             jstring jmodel, jstring jmmproj,
                                             jint n_ctx, jint n_threads,
                                             jint img_min_tokens, jint img_max_tokens) {
    const std::string model_path = jstr(env, jmodel);
    const std::string mmproj_path = jstr(env, jmmproj);

    llama_log_set(android_log_cb, nullptr);
    mtmd_helper_log_set(android_log_cb, nullptr);
    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    auto * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { LOGE("load model failed: %s", model_path.c_str()); return 0; }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) n_ctx;
    cparams.n_batch = 512;
    cparams.n_ubatch = 256;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;

    auto * lctx = llama_init_from_model(model, cparams);
    if (!lctx) { LOGE("init context failed"); llama_model_free(model); return 0; }

    auto vparams = mtmd_context_params_default();
    vparams.use_gpu = false;
    vparams.print_timings = true;
    vparams.n_threads = n_threads;
    vparams.image_min_tokens = img_min_tokens;
    vparams.image_max_tokens = img_max_tokens;

    auto * mctx = mtmd_init_from_file(mmproj_path.c_str(), model, vparams);
    if (!mctx) { LOGE("load mmproj failed: %s", mmproj_path.c_str()); llama_free(lctx); llama_model_free(model); return 0; }

    auto * s = new Session();
    s->model = model;
    s->lctx = lctx;
    s->mctx = mctx;
    s->vocab = llama_model_get_vocab(model);

    jclass cls = env->FindClass("com/ondevice/vqa/LlamaBridge$Listener");
    if (cls) {
        s->listener_cls = (jclass) env->NewGlobalRef(cls);
        s->first_mid = env->GetMethodID(cls, "onFirstToken", "()V");
        s->delta_mid = env->GetMethodID(cls, "onDelta", "([B)V");
    }
    LOGI("engine ready ctx=%d threads=%d img_tokens=%d..%d", n_ctx, n_threads, img_min_tokens, img_max_tokens);
    return (jlong) s;
}

extern "C" JNIEXPORT void JNICALL
Java_com_ondevice_vqa_LlamaBridge_nativeFree(JNIEnv * env, jclass, jlong handle) {
    auto * s = (Session *) handle;
    if (!s) return;
    if (s->listener_cls) env->DeleteGlobalRef(s->listener_cls);
    mtmd_free(s->mctx);
    llama_free(s->lctx);
    llama_model_free(s->model);
    llama_backend_free();
    delete s;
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

    const std::string prompt = jstr(env, jprompt);
    const double t0 = now_ms();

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
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t ci = 0; ci < n_chunks && rc == 0; ci++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, ci);
        const double t_chunk = now_ms();
        LOGI("chunk %zu: type=%d tokens=%zu pos=%zu", ci, (int) mtmd_input_chunk_get_type(ch),
             mtmd_input_chunk_get_n_tokens(ch), (size_t) mtmd_input_chunk_get_n_pos(ch));
        rc = mtmd_helper_eval_chunk_single(s->mctx, s->lctx, ch, n_past, 0,
                                           (int32_t) llama_n_batch(s->lctx),
                                           ci == n_chunks - 1, &n_past);
        LOGI("chunk %zu eval %.0f ms (n_past=%d)", ci, now_ms() - t_chunk, (int) n_past);
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    if (rc != 0) { LOGE("eval chunks failed rc=%d", rc); return JNI_FALSE; }

    const double t_prompt = now_ms();
    LOGI("prompt eval %.0f ms (n_past=%d)", t_prompt - t_tok, (int) n_past);

    const int n_vocab = llama_vocab_n_tokens(s->vocab);
    llama_batch_ext * batch = llama_batch_ext_init(s->lctx);

    int generated = 0;
    bool ok = true;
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
        if (llama_process(s->lctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            LOGE("decode failed at token %d", i);
            ok = false;
            break;
        }
        if (n_past >= (llama_pos) llama_n_ctx(s->lctx) - 4) break;
    }

    if (!pending.empty()) {
        if (!first_sent) {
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
    return ok ? JNI_TRUE : JNI_FALSE;
}
