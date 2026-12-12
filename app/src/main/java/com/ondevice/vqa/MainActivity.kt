package com.ondevice.vqa

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.ByteArrayOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.max

/**
 * 走路骨架：启动 → 自动拍一帧 → 上传本地引擎 → 流式显示回答。
 * 指标：首字延迟（TTFT）、总耗时、输出字数。
 */
class MainActivity : ComponentActivity() {

    private lateinit var previewView: PreviewView
    private lateinit var statusView: TextView
    private lateinit var answerView: TextView
    private lateinit var retakeButton: Button
    private lateinit var snapshotView: ImageView

    private var imageCapture: ImageCapture? = null
    private var lastCapturedAt = ""
    private var busy = false
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private val engine: VisionEngine by lazy { HttpVisionEngine(BuildConfig.ENGINE_URL) }

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else statusView.text = "需要相机权限"
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        previewView = findViewById(R.id.preview)
        previewView.implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        statusView = findViewById(R.id.status)
        answerView = findViewById(R.id.answer)
        retakeButton = findViewById(R.id.retake)
        snapshotView = findViewById(R.id.snapshot)

        retakeButton.setOnClickListener { captureAndAsk() }
        statusView.text = "引擎: ${BuildConfig.ENGINE_URL}"

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }
            val capture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
                .build()
            imageCapture = capture

            provider.unbindAll()
            provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, capture)

            // 预览稳定后自动拍第一帧
            statusView.postDelayed({ captureAndAsk() }, 1200)
        }, ContextCompat.getMainExecutor(this))
    }

    private fun captureAndAsk() {
        val capture = imageCapture ?: return
        if (busy) return
        busy = true
        statusView.text = "拍摄中…"
        answerView.text = ""

        capture.takePicture(ioExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                val jpeg = try {
                    jpegFromImage(image)
                } finally {
                    image.close()
                }
                runOnUiThread { ask(jpeg) }
            }

            override fun onError(exception: ImageCaptureException) {
                runOnUiThread {
                    statusView.text = "拍摄失败: ${exception.message}"
                    busy = false
                }
            }
        })
    }

    private fun ask(jpeg: ByteArray) {
        val capturedAt = SimpleDateFormat("HH:mm:ss", Locale.getDefault()).format(Date())
        lastCapturedAt = capturedAt
        BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size)?.let {
            snapshotView.setImageBitmap(it)
            snapshotView.visibility = ImageView.VISIBLE
        }
        statusView.text = "拍摄于 $capturedAt · 推理中 (${jpeg.size / 1024} KB)"
        val started = SystemClock.elapsedRealtime()
        var ttft = -1L
        val answer = StringBuilder()

        lifecycleScope.launch(Dispatchers.IO) {
            try {
                engine.describe(jpeg, PROMPT, object : VisionEngine.Listener {
                    override fun onFirstToken() {
                        ttft = SystemClock.elapsedRealtime() - started
                        runOnUiThread { statusView.text = "首字 ${ttft}ms，生成中…" }
                    }

                    override fun onDelta(text: String) {
                        answer.append(text)
                        runOnUiThread { answerView.text = answer.toString() }
                    }
                })
                val total = SystemClock.elapsedRealtime() - started
                logMetric("ok ttft=$ttft total=$total chars=${answer.length}")
                Log.i(TAG, "done ttft=${ttft} total=${total} chars=${answer.length}")
                runOnUiThread {
                    statusView.text = "拍摄于 $lastCapturedAt · 首字 ${ttft}ms | 总 ${total}ms | ${answer.length} 字"
                    busy = false
                }
            } catch (e: Exception) {
                val total = SystemClock.elapsedRealtime() - started
                logMetric("err total=$total msg=${e.message}")
                Log.e(TAG, "error total=${total}: ${e.message}")
                runOnUiThread {
                    statusView.text = "引擎错误(${total}ms): ${e.message}"
                    busy = false
                }
            }
        }
    }

    /** 指标追加到 App 外部目录，便于 adb pull 统计 */
    private fun logMetric(line: String) {
        runCatching {
            val dir = getExternalFilesDir(null) ?: return
            val f = java.io.File(dir, "metrics.txt")
            f.appendText(System.currentTimeMillis().toString() + " " + line + System.lineSeparator())
        }
    }

    /** ImageProxy(JPEG) → 旋转 → 最长边 1024 → JPEG 85 */
    private fun jpegFromImage(image: ImageProxy): ByteArray {
        val buffer = image.planes[0].buffer
        val raw = ByteArray(buffer.remaining()).also { buffer.get(it) }
        var bitmap = BitmapFactory.decodeByteArray(raw, 0, raw.size) ?: return raw

        val rotation = image.imageInfo.rotationDegrees
        if (rotation != 0) {
            val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
            bitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        }

        val longSide = max(bitmap.width, bitmap.height)
        if (longSide > 1024) {
            val scale = 1024f / longSide
            bitmap = Bitmap.createScaledBitmap(
                bitmap,
                (bitmap.width * scale).toInt(),
                (bitmap.height * scale).toInt(),
                true
            )
        }

        val out = ByteArrayOutputStream()
        bitmap.compress(Bitmap.CompressFormat.JPEG, 85, out)
        return out.toByteArray()
    }

    override fun onDestroy() {
        super.onDestroy()
        ioExecutor.shutdown()
    }

    companion object {
        private const val TAG = "VQA"
        private const val PROMPT = "请用中文简短描述你看到的内容，1 到 2 句话。"
    }
}
