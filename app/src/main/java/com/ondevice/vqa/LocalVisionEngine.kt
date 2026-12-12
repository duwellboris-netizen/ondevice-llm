package com.ondevice.vqa

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import java.io.File
import java.io.IOException

/**
 * 进程内推理：llama.cpp (mtmd) + Qwen2.5-VL，CPU 后端。
 * 首次调用时加载模型（2 GB 级，耗时数秒到十几秒）。
 */
class LocalVisionEngine(
    modelPath: String,
    mmprojPath: String,
    private val nCtx: Int = 4096,
    private val nThreads: Int = 4,
    private val imageMinTokens: Int = 32,
    private val imageMaxTokens: Int = 32,
) : VisionEngine {

    private val handle: Long = LlamaBridge.nativeInit(
        modelPath, mmprojPath, nCtx, nThreads, imageMinTokens, imageMaxTokens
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

    companion object {
        private const val TAG = "LocalEngine"
        private const val MAX_TOKENS = 64

        /** 在 models 目录中找主模型与 mmproj；找不到返回 null */
        fun fromDir(dir: File?): LocalVisionEngine? {
            if (dir == null || !dir.isDirectory) return null
            val ggufs = dir.listFiles { f -> f.isFile && f.name.endsWith(".gguf") } ?: return null
            val model = ggufs.firstOrNull { !it.name.startsWith("mmproj") } ?: return null
            val mmproj = ggufs.firstOrNull { it.name.startsWith("mmproj") } ?: return null
            if (!LlamaBridge.available) return null
            return runCatching { LocalVisionEngine(model.absolutePath, mmproj.absolutePath) }
                .onFailure { Log.e(TAG, "初始化失败: ${it.message}") }
                .getOrNull()
        }
    }
}
