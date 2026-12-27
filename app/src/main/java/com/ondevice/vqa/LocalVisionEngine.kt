package com.ondevice.vqa

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import java.io.File
import java.io.IOException

/**
 * 进程内推理：llama.cpp (mtmd) + Qwen2.5-VL，Vulkan（Turnip）优先，失败回退 CPU。
 * 首次调用时加载模型（2 GB 级，耗时数秒到十几秒）。
 */
class LocalVisionEngine(
    modelPath: String,
    mmprojPath: String,
    draftPath: String? = null,
    private val nCtx: Int = 4096,
    private val nThreads: Int = 4,
    private val imageMinTokens: Int = 64,
    private val imageMaxTokens: Int = 64,
) : VisionEngine {

    private val handle: Long = LlamaBridge.nativeInit(
        modelPath, mmprojPath, draftPath ?: "", nCtx, nThreads, imageMinTokens, imageMaxTokens
    ).also {
        if (it == 0L) throw IOException("模型加载失败: ${File(modelPath).name} / ${File(mmprojPath).name}")
        Log.i(TAG, "local engine ready: $modelPath")
    }

    override fun describe(jpeg: ByteArray, prompt: String, listener: VisionEngine.Listener) {
        val bmp = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size)
            ?: throw IOException("JPEG 解码失败")
        val w = bmp.width
        val h = bmp.height
        val pixels = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)

        val rgb = ByteArray(w * h * 3)
        var j = 0
        for (p in pixels) {
            rgb[j++] = ((p shr 16) and 0xFF).toByte()
            rgb[j++] = ((p shr 8) and 0xFF).toByte()
            rgb[j++] = (p and 0xFF).toByte()
        }

        var first = true
        val bridgeListener = object : LlamaBridge.Listener {
            override fun onFirstToken() {
                if (first) {
                    first = false
                    listener.onFirstToken()
                }
            }

            override fun onDelta(bytes: ByteArray) {
                listener.onDelta(String(bytes, Charsets.UTF_8))
            }
        }

        val ok = LlamaBridge.nativeDescribe(handle, prompt, w, h, rgb, bridgeListener, MAX_TOKENS)
        if (!ok) throw IOException("本地推理失败")
    }

    fun close() {
        runCatching { LlamaBridge.nativeFree(handle) }
    }

    /** 最近一次 describe 的 native 分阶段耗时（JSON），用于 FrameTrace */
    fun lastNativeTrace(): String =
        runCatching { LlamaBridge.nativeLastTrace(handle) }.getOrDefault("")

    companion object {
        private const val TAG = "LocalEngine"
        private const val MAX_TOKENS = 64

        // 投机解码实测：0.5B draft 看不到图像，接受率仅 5–9%，端到端 10.5–12 s
        // （纯目标模型 6 s）。CPU 上目标模型批量验证只省 ~2.6×，接受率要 >80% 才划算，
        // 因此默认关闭；换 GPU/NPU 目标后端后可打开重测。
        private const val USE_DRAFT = false

        private fun isDraft(f: File) =
            f.name.contains("draft", ignoreCase = true) || f.name.contains("0.5b", ignoreCase = true)

        /** 在 models 目录中找主模型、mmproj 和可选 draft 模型；找不到返回 null */
        fun fromDir(dir: File?, imageTokens: Int = 64): LocalVisionEngine? {
            if (dir == null || !dir.isDirectory) return null
            val ggufs = dir.listFiles { f -> f.isFile && f.name.endsWith(".gguf") } ?: return null
            val model = ggufs.filter { !it.name.startsWith("mmproj") && !isDraft(it) }
                .maxByOrNull { it.length() } ?: return null
            val mmproj = ggufs.firstOrNull { it.name.startsWith("mmproj") } ?: return null
            val draft = if (USE_DRAFT) {
                ggufs.firstOrNull { !it.name.startsWith("mmproj") && isDraft(it) }
            } else null
            if (!LlamaBridge.available) return null
            Log.i(TAG, "main=${model.name} mmproj=${mmproj.name} draft=${draft?.name} img_tokens=$imageTokens")
            return runCatching {
                LocalVisionEngine(
                    model.absolutePath, mmproj.absolutePath, draft?.absolutePath,
                    imageMinTokens = imageTokens, imageMaxTokens = imageTokens,
                )
            }
                .onFailure { Log.e(TAG, "初始化失败: ${it.message}") }
                .getOrNull()
        }
    }
}
