package com.ondevice.vqa

import android.util.Base64
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.TimeUnit

/**
 * 调用手机本地 llama-server（OpenAI 兼容接口，SSE 流式）。
 * 服务端需以 --mmproj 加载视觉模型，监听 127.0.0.1:8080。
 */
class HttpVisionEngine(private val baseUrl: String) : VisionEngine {

    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(180, TimeUnit.SECONDS)
        .writeTimeout(60, TimeUnit.SECONDS)
        .build()

    override fun describe(jpeg: ByteArray, prompt: String, listener: VisionEngine.Listener) {
        val b64 = Base64.encodeToString(jpeg, Base64.NO_WRAP)
        val content = JSONArray().apply {
            put(JSONObject().apply {
                put("type", "text")
                put("text", prompt)
            })
            put(JSONObject().apply {
                put("type", "image_url")
                put("image_url", JSONObject().put("url", "data:image/jpeg;base64,$b64"))
            })
        }
        val payload = JSONObject().apply {
            put("messages", JSONArray().put(JSONObject().apply {
                put("role", "user")
                put("content", content)
            }))
            put("max_tokens", 64)
            put("temperature", 0.2)
            put("stream", true)
        }.toString()

        val request = Request.Builder()
            .url("$baseUrl/v1/chat/completions")
            .post(payload.toRequestBody("application/json".toMediaType()))
            .build()

        client.newCall(request).execute().use { response ->
            if (!response.isSuccessful) throw IOException("HTTP ${response.code}")

            val source = response.body!!.source()
            var first = true
            while (!source.exhausted()) {
                val line = source.readUtf8Line() ?: break
                if (!line.startsWith("data:")) continue
                val data = line.removePrefix("data:").trim()
                if (data == "[DONE]") break
                val delta = runCatching {
                    val o = JSONObject(data)
                        .getJSONArray("choices")
                        .getJSONObject(0)
                        .optJSONObject("delta")
                    if (o == null || o.isNull("content")) "" else o.optString("content")
                }.getOrElse { if (it is JSONException) "" else throw it }
                if (delta.isNotEmpty()) {
                    if (first) {
                        first = false
                        listener.onFirstToken()
                    }
                    listener.onDelta(delta)
                }
            }
        }
    }
}
