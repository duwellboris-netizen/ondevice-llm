package com.ondevice.vqa

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.speech.tts.TextToSpeech
import android.util.Log
import android.widget.Button
import android.widget.ImageView
import android.widget.Switch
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
    private lateinit var continuousSwitch: Switch
    private lateinit var speechSwitch: Switch

    private var imageCapture: ImageCapture? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var lastCapturedAt = ""
    private var busy = false
    private var continuous = false
    private var speechEnabled = false
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private var snapshotBitmap: Bitmap? = null
    private val ioExecutor = Executors.newSingleThreadExecutor()
    private var engine: VisionEngine? = null
    private var engineLabel = ""
    private var localEngine: LocalVisionEngine? = null

    // FrameTrace v1（每帧一条 trace JSON）
    private lateinit var tracer: FrameTrace
    private var frameSeq = 0
    private var captureStartMs = 0L
    private var preprocessMs = 0L
    private var resStart: org.json.JSONObject? = null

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
        continuousSwitch = findViewById(R.id.continuous)
        speechSwitch = findViewById(R.id.speech)
        tracer = FrameTrace(this)

        retakeButton.setOnClickListener { captureAndAsk() }

        loadEngine()
        speechSwitch.setOnCheckedChangeListener { _, on -> speechEnabled = on }
        continuousSwitch.setOnCheckedChangeListener { _, on ->
            continuous = on
            if (on && !busy) captureAndAsk() else if (!on) statusView.text = "连续模式已停"
        }
        // 状态文案由 loadEngine 负责（先「加载引擎…」，加载完显示实际后端）

        initTts()

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
            == PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    /** 本地模型优先（files/models 下的 .gguf），否则回落到 Termux 常驻服务 */
    private fun loadEngine() {
        statusView.text = "加载引擎…"
        lifecycleScope.launch(Dispatchers.IO) {
            val dir = getExternalFilesDir(null)?.let { java.io.File(it, "models") }
            val local = LocalVisionEngine.fromDir(dir)
            runOnUiThread {
                if (local != null) {
                    localEngine = local
                    engine = local
                    engineLabel = "本地 llama.cpp"
                } else {
                    engine = HttpVisionEngine(BuildConfig.ENGINE_URL)
                    engineLabel = "HTTP ${BuildConfig.ENGINE_URL}"
                }
                statusView.text = "引擎: $engineLabel"
                Log.i(TAG, "engine=$engineLabel")
            }
        }
    }

    private fun startCamera(autoCapture: Boolean = true) {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            cameraProvider = provider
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
            if (autoCapture) statusView.postDelayed({ captureAndAsk() }, 1200)
        }, ContextCompat.getMainExecutor(this))
    }

    /** 推理期间停止预览，释放 cameraHAL 占用的 CPU（实测常驻 ~125% 一个大核）；推理完再恢复 */
    private fun pauseCamera() {
        cameraProvider?.unbindAll()
        imageCapture = null
    }

    private fun captureAndAsk() {
        val capture = imageCapture ?: return
        if (busy) return
        val eng = engine
        if (eng == null) {
            statusView.text = "模型加载中…"
            previewView.postDelayed({ captureAndAsk() }, 1000)
            return
        }
        busy = true
        statusView.text = "拍摄中…"
        captureStartMs = SystemClock.elapsedRealtime()
        resStart = tracer.snapshot()

        capture.takePicture(ioExecutor, object : ImageCapture.OnImageCapturedCallback() {
            override fun onCaptureSuccess(image: ImageProxy) {
                val pt0 = SystemClock.elapsedRealtime()
                val jpeg = try {
                    jpegFromImage(image)
                } finally {
                    image.close()
                }
                preprocessMs = SystemClock.elapsedRealtime() - pt0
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
            snapshotBitmap?.recycle()
            snapshotBitmap = it
        }
        statusView.text = "拍摄于 $capturedAt · 推理中 (${jpeg.size / 1024} KB)"
        pauseCamera()
        val started = SystemClock.elapsedRealtime()
        val capMs = started - captureStartMs
        val startSnap = resStart
        var ttft = -1L
        val answer = StringBuilder()

        lifecycleScope.launch(Dispatchers.IO) {
            try {
                (engine ?: throw IllegalStateException("引擎未就绪")).describe(jpeg, PROMPT, object : VisionEngine.Listener {
                    override fun onFirstToken() {
                        ttft = SystemClock.elapsedRealtime() - started
                        runOnUiThread {
                            statusView.text = "拍摄于 $lastCapturedAt · 首字 ${ttft}ms，生成中…"
                            answerView.text = ""
                        }
                    }

                    override fun onDelta(text: String) {
                        answer.append(text)
                        runOnUiThread { answerView.text = answer.toString() }
                    }
                })
                val total = SystemClock.elapsedRealtime() - started
                logMetric("ok ttft=$ttft total=$total chars=${answer.length}")
                writeTrace(1, ttft, total, answer.length, capMs, startSnap)
                if (speechEnabled && ttsReady) {
                    tts?.speak(answer.toString(), TextToSpeech.QUEUE_FLUSH, null, "vqa")
                }
                Log.i(TAG, "done ttft=${ttft} total=${total} chars=${answer.length}")
                runOnUiThread {
                    statusView.text = "拍摄于 $lastCapturedAt · 首字 ${ttft}ms | 总 ${total}ms | ${answer.length} 字"
                    startCamera(autoCapture = false)
                    busy = false
                    scheduleNext()
                }
            } catch (e: Exception) {
                val total = SystemClock.elapsedRealtime() - started
                logMetric("err total=$total msg=${e.message}")
                writeTrace(0, -1, total, answer.length, capMs, startSnap)
                Log.e(TAG, "error total=${total}: ${e.message}")
                runOnUiThread {
                    statusView.text = "引擎错误(${total}ms): ${e.message}"
                    startCamera(autoCapture = false)
                    busy = false
                    scheduleNext()
                }
            }
        }
    }

    /** 系统 TTS（离线中文）；不可用时静默降级，不影响文字回答 */
    private fun initTts() {
        tts = TextToSpeech(this) { status ->
            ttsReady = status == TextToSpeech.SUCCESS
            if (ttsReady) {
                val r = tts?.setLanguage(Locale.SIMPLIFIED_CHINESE)
                if (r == TextToSpeech.LANG_MISSING_DATA || r == TextToSpeech.LANG_NOT_SUPPORTED) {
                    ttsReady = false
                    Log.w(TAG, "TTS 中文不可用: $r")
                }
            } else {
                Log.w(TAG, "TTS 初始化失败: $status")
            }
        }
    }

    /** 连续模式：上一帧完成后隔一小段时间再拍，避免请求排队 */
    private fun scheduleNext() {
        if (!continuous) return
        previewView.postDelayed({
            if (continuous && !busy) captureAndAsk()
        }, NEXT_FRAME_DELAY_MS)
    }

    /** FrameTrace v1：每帧一条 JSON 追加到 files/trace.jsonl（阶段耗时 + 资源快照） */
    private fun writeTrace(ok: Int, ttft: Long, total: Long, chars: Int, capMs: Long, startSnap: org.json.JSONObject?) {
        runCatching {
            val o = org.json.JSONObject()
            o.put("ts", System.currentTimeMillis())
            o.put("seq", ++frameSeq)
            o.put("ok", ok)
            o.put("ttft_ms", ttft)
            o.put("total_ms", total)
            o.put("chars", chars)
            o.put("capture_ms", capMs)
            o.put("preprocess_ms", preprocessMs)
            o.put("tts", speechEnabled && ttsReady)
            val nt = localEngine?.lastNativeTrace().orEmpty()
            if (nt.isNotEmpty()) o.put("native", org.json.JSONObject(nt))
            if (startSnap != null) o.put("res_s", startSnap)
            o.put("res_e", tracer.snapshot())
            tracer.append(o)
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
        continuous = false
        tts?.stop()
        tts?.shutdown()
        tts = null
        ioExecutor.shutdown()
    }

    companion object {
        private const val TAG = "VQA"
        private const val PROMPT = "请用中文简短描述你看到的内容，1 到 2 句话。"
        private const val NEXT_FRAME_DELAY_MS = 1500L
    }
}
