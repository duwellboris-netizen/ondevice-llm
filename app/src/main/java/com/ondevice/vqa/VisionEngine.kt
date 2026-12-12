package com.ondevice.vqa

/**
 * 推理引擎抽象：现在接 Termux 里的 llama-server（HTTP），
 * 后续换 JNI/AAR 或 QNN 时上层不用改。
 */
interface VisionEngine {
    interface Listener {
        fun onFirstToken()
        fun onDelta(text: String)
    }

    /** 阻塞调用，需在后台线程执行 */
    fun describe(jpeg: ByteArray, prompt: String, listener: Listener)
}
