package com.ondevice.vqa

/**
 * llama.cpp JNI 桥。native 侧在后台线程同步跑完整推理，
 * onFirstToken / onDelta 回调也在该线程上。
 */
object LlamaBridge {

    interface Listener {
        fun onFirstToken()
        fun onDelta(bytes: ByteArray)
    }

    val available: Boolean = runCatching { System.loadLibrary("vqa") }.isSuccess

    external fun nativeInit(
        modelPath: String,
        mmprojPath: String,
        draftPath: String,
        nCtx: Int,
        nThreads: Int,
        imageMinTokens: Int,
        imageMaxTokens: Int,
    ): Long

    external fun nativeFree(handle: Long)

    external fun nativeDescribe(
        handle: Long,
        prompt: String,
        width: Int,
        height: Int,
        rgb: ByteArray,
        listener: Listener,
        maxTokens: Int,
    ): Boolean

    /** 最近一次 nativeDescribe 的分阶段耗时（JSON）；无数据返回空串 */
    external fun nativeLastTrace(handle: Long): String
}
