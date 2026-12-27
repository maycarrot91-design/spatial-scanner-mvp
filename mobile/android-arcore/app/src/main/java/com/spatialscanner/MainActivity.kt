package com.spatialscanner

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.Gravity
import android.view.Surface
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.PointCloud
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.acos
import kotlin.math.sqrt

/**
 * SpatialScannerAR v9 — Native ARCore 6DoF + Upright Gravity + Metric Depth Anchor Client.
 *
 * Phase 1 (Live):
 *  - Selects highest useful CPU camera config (prefers 1280x720) & enables ARCore Depth API if supported.
 *  - Rotates YUV image, intrinsics K, OpenGL c2w pose, and metric depth anchors upright (0/90/180/270 deg).
 *  - Streams motion-gated keyframes with single-frame backpressure to PC `realtime_server.py`.
 * Phase 2 (One-Click Refine v9):
 *  - Triggers `POST /api/session/refine` on PC and polls live `[1/6]..[6/6]` progress.
 */
class MainActivity : AppCompatActivity(), GLSurfaceView.Renderer {

    private var session: Session? = null
    private var depthApiEnabled = false
    private var camResLabel = ""
    private val backgroundRenderer = BackgroundRenderer()
    private val mainHandler = Handler(Looper.getMainLooper())

    private lateinit var glView: GLSurfaceView
    private lateinit var trackingBadge: TextView
    private lateinit var depthBadge: TextView
    private lateinit var statusText: TextView
    private lateinit var serverInput: EditText
    private lateinit var btnToggle: Button
    private lateinit var btnReset: Button
    private lateinit var btnRefine: Button

    private val encoderExec = Executors.newSingleThreadExecutor()
    private lateinit var streamClient: StreamClient

    @Volatile private var scanning = false
    @Volatile private var refining = false
    private var lastKeyframePose: Pose? = null
    private var sentCount = 0
    private var lastTrackLabel = ""
    private var viewportW = 1
    private var viewportH = 1
    private var displayRotation = Surface.ROTATION_0

    private val projMatrix = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val vpMatrix = FloatArray(16)

    private val refinePollRunnable = object : Runnable {
        override fun run() {
            if (!refining) return
            streamClient.pollRefineStatus(serverInput.text.toString()) { res ->
                runOnUiThread {
                    res.onSuccess { obj ->
                        val st = obj.optString("status")
                        val sec = obj.optDouble("elapsed_sec", 0.0).toInt()
                        val stage = obj.optString("stage")
                        when (st) {
                            "running" -> {
                                statusText.text = "v9 Refine (${sec}s): $stage"
                                mainHandler.postDelayed(this, 2000L)
                            }
                            "done" -> {
                                refining = false
                                btnRefine.isEnabled = true
                                val rep = obj.optJSONObject("report")
                                val reg = rep?.optInt("registered_frames", 0) ?: 0
                                val tot = rep?.optInt("total_frames", 0) ?: 0
                                val iqr = rep?.optDouble("sparse_scale_iqr", 0.0) ?: 0.0
                                val msg = "v9 Done! $reg/$tot frames | IQR=${"%.3f".format(iqr)} | ${sec}s"
                                statusText.text = msg
                                Toast.makeText(this@MainActivity, msg, Toast.LENGTH_LONG).show()
                            }
                            "error" -> {
                                refining = false
                                btnRefine.isEnabled = true
                                statusText.text = "v9 Error: ${obj.optString("error")}"
                            }
                            else -> {
                                refining = false
                                btnRefine.isEnabled = true
                            }
                        }
                    }.onFailure {
                        mainHandler.postDelayed(this, 3000L)
                    }
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val prefs = getSharedPreferences("scanner_prefs", Context.MODE_PRIVATE)
        val savedUrl = prefs.getString("server_url", "https://192.168.10.31:8443") ?: "https://192.168.10.31:8443"

        streamClient = StreamClient(
            onStatus = { msg -> runOnUiThread { statusText.text = msg } },
            onAck = { obj ->
                val frames = obj.optInt("total_frames", sentCount)
                val ms = obj.optDouble("latency_ms", 0.0).toInt()
                val st = obj.optString("status")
                val src = obj.optString("scale_src", "-")
                runOnUiThread {
                    statusText.text = if (st == "jump_skipped") {
                        "Frames: $frames | Jump guarded (saved for v9)"
                    } else {
                        "Frames: $frames | PC: ${ms}ms | scale:$src"
                    }
                }
            },
        )

        val root = FrameLayout(this)
        glView = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
            setRenderer(this@MainActivity)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
        root.addView(glView, FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT))

        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(24, 48, 24, 0)
        }
        trackingBadge = TextView(this).apply {
            text = "ARCore: INIT"
            setTextColor(0xFFFFFFFF.toInt())
            setBackgroundColor(0xAA111827.toInt())
            setPadding(24, 14, 24, 14)
            textSize = 13f
        }
        depthBadge = TextView(this).apply {
            text = "Depth: ..."
            setTextColor(0xFFE0F2FE.toInt())
            setBackgroundColor(0xAA0C4A6E.toInt())
            setPadding(24, 14, 24, 14)
            textSize = 13f
        }
        val badgeLp = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
            marginEnd = 16
        }
        topBar.addView(trackingBadge, badgeLp)
        topBar.addView(depthBadge)
        root.addView(topBar, FrameLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP or Gravity.START))

        val overlay = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 20, 24, 32)
            setBackgroundColor(0xCC0B0E14.toInt())
        }
        statusText = TextView(this).apply {
            text = "Idle — Enter PC server URL"
            setTextColor(0xFFE5E7EB.toInt())
            textSize = 13f
        }
        serverInput = EditText(this).apply {
            setText(savedUrl)
            setTextColor(0xFFFFFFFF.toInt())
            setHintTextColor(0xFF9CA3AF.toInt())
            hint = "https://<PC_LAN_IP>:8443"
            isSingleLine = true
        }
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, 12, 0, 0)
        }
        btnToggle = Button(this).apply {
            text = "Start Scan"
            setOnClickListener {
                prefs.edit().putString("server_url", serverInput.text.toString().trim()).apply()
                toggleScan()
            }
        }
        btnReset = Button(this).apply {
            text = "Reset"
            setOnClickListener { resetScan() }
        }
        btnRefine = Button(this).apply {
            text = "Refine v9"
            setOnClickListener { triggerRefineV9() }
        }
        row.addView(btnToggle, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.2f))
        row.addView(btnReset, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 0.8f))
        row.addView(btnRefine, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.1f))

        overlay.addView(statusText)
        overlay.addView(serverInput)
        overlay.addView(row)

        root.addView(
            overlay,
            FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM),
        )
        setContentView(root)

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.CAMERA), 1001)
        }
    }

    private fun toggleScan() {
        if (!scanning) {
            streamClient.connect(serverInput.text.toString())
            lastKeyframePose = null
            sentCount = 0
            scanning = true
            btnToggle.text = "Stop Scan"
        } else {
            scanning = false
            streamClient.disconnect()
            btnToggle.text = "Start Scan"
            statusText.text = "Stopped (sent $sentCount keyframes)"
        }
    }

    private fun resetScan() {
        refining = false
        mainHandler.removeCallbacks(refinePollRunnable)
        btnRefine.isEnabled = true
        lastKeyframePose = null
        sentCount = 0
        statusText.text = "Resetting PC session..."
        streamClient.resetSession(serverInput.text.toString()) { res ->
            runOnUiThread {
                res.onSuccess { statusText.text = "Session reset" }
                    .onFailure { err -> statusText.text = "Reset failed: ${err.message}" }
            }
        }
    }

    private fun triggerRefineV9() {
        if (scanning) toggleScan()
        refining = true
        btnRefine.isEnabled = false
        statusText.text = "Starting v9 global refinement on PC..."
        streamClient.startRefine(serverInput.text.toString()) { res ->
            runOnUiThread {
                res.onSuccess {
                    mainHandler.postDelayed(refinePollRunnable, 1500L)
                }.onFailure { err ->
                    refining = false
                    btnRefine.isEnabled = true
                    statusText.text = "Refine start failed: ${err.message}"
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return
        try {
            if (session == null) {
                val s = Session(this)
                // Prefer 1280x720 (or >=960px width, <=1920px) CPU image for crisp UV texture baking
                try {
                    val configs = s.getSupportedCameraConfigs(CameraConfigFilter(s))
                    val preferred = configs
                        .filter { it.imageSize.width in 960..1920 }
                        .minByOrNull { kotlin.math.abs(it.imageSize.width - 1280) }
                    if (preferred != null) {
                        s.cameraConfig = preferred
                        camResLabel = "${preferred.imageSize.width}x${preferred.imageSize.height}"
                    } else {
                        val defSz = s.cameraConfig.imageSize
                        camResLabel = "${defSz.width}x${defSz.height}"
                    }
                } catch (_: Exception) {
                    camResLabel = "default"
                }

                depthApiEnabled = s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)
                val cfg = Config(s).apply {
                    focusMode = Config.FocusMode.AUTO
                    updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                    depthMode = if (depthApiEnabled) Config.DepthMode.AUTOMATIC else Config.DepthMode.DISABLED
                }
                s.configure(cfg)
                session = s
                Log.i("SpatialScannerAR", "ARCore ready | depthAPI=$depthApiEnabled | cpuImage=$camResLabel")
                depthBadge.text = if (depthApiEnabled) "Depth: API ($camResLabel)" else "Depth: PC ($camResLabel)"
            }
            session?.resume()
            glView.onResume()
        } catch (e: Exception) {
            statusText.text = "ARCore error: ${e.message}"
            Log.e("SpatialScannerAR", "ARCore init error", e)
        }
    }

    override fun onPause() {
        super.onPause()
        glView.onPause()
        session?.pause()
    }

    override fun onDestroy() {
        super.onDestroy()
        refining = false
        mainHandler.removeCallbacks(refinePollRunnable)
        streamClient.disconnect()
        encoderExec.shutdownNow()
        session?.close()
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0.05f, 0.07f, 0.10f, 1.0f)
        backgroundRenderer.createOnGlThread()
        session?.setCameraTextureName(backgroundRenderer.textureId)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewportW = width.coerceAtLeast(1)
        viewportH = height.coerceAtLeast(1)
        GLES20.glViewport(0, 0, viewportW, viewportH)
        @Suppress("DEPRECATION")
        displayRotation = windowManager.defaultDisplay.rotation
        session?.setDisplayGeometry(displayRotation, viewportW, viewportH)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val s = session ?: return
        try {
            s.setCameraTextureName(backgroundRenderer.textureId)
            val frame = s.update()
            val camera = frame.camera

            backgroundRenderer.drawCamera(frame)

            val trackLabel = when (camera.trackingState) {
                TrackingState.TRACKING -> "ARCore: TRACKING"
                TrackingState.PAUSED -> "ARCore: SEARCHING"
                else -> "ARCore: STOPPED"
            }
            if (trackLabel != lastTrackLabel) {
                lastTrackLabel = trackLabel
                val bgColor = if (camera.trackingState == TrackingState.TRACKING) 0xCC065F46.toInt() else 0xCC92400E.toInt()
                runOnUiThread {
                    trackingBadge.text = trackLabel
                    trackingBadge.setBackgroundColor(bgColor)
                }
            }

            // Acquire sparse feature point cloud for overlay & fallback depth anchors
            var pcAnchors: FloatArray? = null
            if (camera.trackingState == TrackingState.TRACKING) {
                camera.getProjectionMatrix(projMatrix, 0, 0.1f, 30.0f)
                camera.getViewMatrix(viewMatrix, 0)
                Matrix.multiplyMM(vpMatrix, 0, projMatrix, 0, viewMatrix, 0)
                val pointCloud = frame.acquirePointCloud()
                try {
                    backgroundRenderer.drawPointCloud(pointCloud, vpMatrix)
                    if (scanning && streamClient.canSendNow()) {
                        val buf = pointCloud.points
                        val n = buf.remaining()
                        pcAnchors = FloatArray(n)
                        buf.position(0)
                        buf.get(pcAnchors)
                    }
                } finally {
                    pointCloud.release()
                }
            }

            if (!scanning || camera.trackingState != TrackingState.TRACKING || !streamClient.canSendNow()) return
            val pose = camera.pose
            if (!shouldEmitKeyframe(pose)) return

            val image = try {
                frame.acquireCameraImage()
            } catch (_: Exception) {
                return
            }

            // 1. Sensor-aligned row-major OpenGL c2w
            val colMajor = FloatArray(16)
            pose.toMatrix(colMajor, 0)
            val rowMajor = FloatArray(16)
            for (r in 0 until 4) {
                for (c in 0 until 4) {
                    rowMajor[r * 4 + c] = colMajor[c * 4 + r]
                }
            }

            // 2. Determine gravity-upright CW rotation (0/90/180/270) from OpenGL camera axes vs world +Y
            //    cam_X dot world_Y = rowMajor[4]; cam_Y (UP in GL) dot world_Y = rowMajor[5]
            val rotDeg = when {
                rowMajor[4] < -0.5f -> 90
                rowMajor[4] > 0.5f -> 270
                rowMajor[5] < -0.5f -> 180
                else -> 0
            }

            val wRaw = image.width
            val hRaw = image.height
            val intr = camera.imageIntrinsics
            val fRaw = intr.focalLength
            val ppRaw = intr.principalPoint

            // 3. Transform intrinsics K' and pose c2w_gl' = c2w_gl @ M_gl(rotDeg)
            val (fxRot, fyRot, cxRot, cyRot, wRot, hRot) = rotateIntrinsics(fRaw[0], fRaw[1], ppRaw[0], ppRaw[1], wRaw, hRaw, rotDeg)
            val c2wRot = multiplyMat4(rowMajor, glRotationMatrix(rotDeg))

            // 4. Extract metric depth anchors (Depth API preferred, sparse ARCore point cloud fallback)
            val anchors = extractDepthAnchors(frame, rotDeg, c2wRot, fxRot, fyRot, cxRot, cyRot, wRot, hRot, pcAnchors)

            // 5. Convert & rotate YUV420 -> upright JPEG (close image immediately!)
            val jpegBytes = try {
                yuv420ToRotatedJpeg(image, rotDeg, quality = 85)
            } finally {
                image.close()
            }

            val tsSec = frame.timestamp / 1_000_000_000.0
            if (jpegBytes != null) {
                lastKeyframePose = pose
                sentCount += 1
                encoderExec.execute {
                    streamClient.sendFrame(jpegBytes, c2wRot, fxRot, fyRot, cxRot, cyRot, tsSec, anchors)
                }
            }
        } catch (_: Exception) {
        }
    }

    private fun extractDepthAnchors(
        frame: Frame,
        rotDeg: Int,
        c2wGlRot: FloatArray,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        wRot: Int,
        hRot: Int,
        pcWorldData: FloatArray?,
    ): List<FloatArray> {
        val out = ArrayList<FloatArray>(160)
        // Priority 1: ARCore Depth API (16-bit LE millimeters)
        if (depthApiEnabled) {
            try {
                val depthImg = frame.acquireDepthImage16Bits()
                try {
                    val dw = depthImg.width
                    val dh = depthImg.height
                    val plane = depthImg.planes[0]
                    val buf = plane.buffer
                    val rowStride = plane.rowStride
                    val pxStride = plane.pixelStride
                    val grid = 12
                    for (gy in 1 until grid) {
                        val y = dh * gy / grid
                        for (gx in 1 until grid) {
                            val x = dw * gx / grid
                            val pos = y * rowStride + x * pxStride
                            if (pos + 1 >= buf.limit()) continue
                            val lo = buf.get(pos).toInt() and 0xFF
                            val hi = buf.get(pos + 1).toInt() and 0xFF
                            val mm = lo or (hi shl 8)
                            if (mm in 200..5500) {
                                val uN = (x + 0.5f) / dw
                                val vN = (y + 0.5f) / dh
                                val (uR, vR) = rotateNormalizedUV(uN, vN, rotDeg)
                                out.add(floatArrayOf(uR, vR, mm / 1000.0f))
                            }
                        }
                    }
                } finally {
                    depthImg.close()
                }
            } catch (_: Exception) {
            }
        }
        if (out.size >= 12 || pcWorldData == null) return out

        // Priority 2: Project sparse ARCore world point cloud into upright OpenCV camera frame
        // c2w_cv = c2w_gl @ diag(1, -1, -1, 1); inverse rotation is R_cv^T
        val r00 = c2wGlRot[0]; val r01 = -c2wGlRot[1]; val r02 = -c2wGlRot[2]; val tx = c2wGlRot[3]
        val r10 = c2wGlRot[4]; val r11 = -c2wGlRot[5]; val r12 = -c2wGlRot[6]; val ty = c2wGlRot[7]
        val r20 = c2wGlRot[8]; val r21 = -c2wGlRot[9]; val r22 = -c2wGlRot[10]; val tz = c2wGlRot[11]

        var i = 0
        while (i + 3 < pcWorldData.size && out.size < 160) {
            val conf = pcWorldData[i + 3]
            if (conf >= 0.25f) {
                val dx = pcWorldData[i] - tx
                val dy = pcWorldData[i + 1] - ty
                val dz = pcWorldData[i + 2] - tz
                val xc = r00 * dx + r10 * dy + r20 * dz
                val yc = r01 * dx + r11 * dy + r21 * dz
                val zc = r02 * dx + r12 * dy + r22 * dz
                if (zc in 0.2f..5.5f) {
                    val u = (fx * xc / zc + cx) / wRot
                    val v = (fy * yc / zc + cy) / hRot
                    if (u in 0.02f..0.98f && v in 0.02f..0.98f) {
                        out.add(floatArrayOf(u, v, zc))
                    }
                }
            }
            i += 4
        }
        return out
    }

    private data class RotatedK(val fx: Float, val fy: Float, val cx: Float, val cy: Float, val w: Int, val h: Int)

    private fun rotateIntrinsics(fx: Float, fy: Float, cx: Float, cy: Float, w: Int, h: Int, rotDeg: Int): RotatedK {
        return when (rotDeg) {
            90 -> RotatedK(fy, fx, (h - 1) - cy, cx, h, w)
            180 -> RotatedK(fx, fy, (w - 1) - cx, (h - 1) - cy, w, h)
            270 -> RotatedK(fy, fx, cy, (w - 1) - cx, h, w)
            else -> RotatedK(fx, fy, cx, cy, w, h)
        }
    }

    private fun rotateNormalizedUV(u: Float, v: Float, rotDeg: Int): Pair<Float, Float> {
        return when (rotDeg) {
            90 -> Pair(1f - v, u)
            180 -> Pair(1f - u, 1f - v)
            270 -> Pair(v, 1f - u)
            else -> Pair(u, v)
        }
    }

    private fun glRotationMatrix(rotDeg: Int): FloatArray {
        return when (rotDeg) {
            90 -> floatArrayOf(0f, -1f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)
            180 -> floatArrayOf(-1f, 0f, 0f, 0f, 0f, -1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)
            270 -> floatArrayOf(0f, 1f, 0f, 0f, -1f, 0f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)
            else -> floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f)
        }
    }

    private fun multiplyMat4(a: FloatArray, b: FloatArray): FloatArray {
        val o = FloatArray(16)
        for (r in 0 until 4) {
            for (c in 0 until 4) {
                o[r * 4 + c] =
                    a[r * 4 + 0] * b[0 * 4 + c] +
                    a[r * 4 + 1] * b[1 * 4 + c] +
                    a[r * 4 + 2] * b[2 * 4 + c] +
                    a[r * 4 + 3] * b[3 * 4 + c]
            }
        }
        return o
    }

    private fun shouldEmitKeyframe(cur: Pose): Boolean {
        val prev = lastKeyframePose ?: return true
        val dx = cur.tx() - prev.tx()
        val dy = cur.ty() - prev.ty()
        val dz = cur.tz() - prev.tz()
        val dist = sqrt(dx * dx + dy * dy + dz * dz)
        if (dist >= 0.12f) return true

        val qDot = (cur.qx() * prev.qx() + cur.qy() * prev.qy() + cur.qz() * prev.qz() + cur.qw() * prev.qw())
            .coerceIn(-1f, 1f)
        val angleDeg = Math.toDegrees(2.0 * acos(kotlin.math.abs(qDot).toDouble()))
        return angleDeg >= 12.0
    }

    private fun yuv420ToRotatedJpeg(image: Image, rotDeg: Int, quality: Int): ByteArray? {
        if (image.format != ImageFormat.YUV_420_888) return null
        val w = image.width
        val h = image.height
        val nv21 = ByteArray(w * h * 3 / 2)

        val yPlane = image.planes[0]
        val yBuf = yPlane.buffer
        val yRowStride = yPlane.rowStride
        var dst = 0
        for (row in 0 until h) {
            yBuf.position(row * yRowStride)
            yBuf.get(nv21, dst, w)
            dst += w
        }

        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val uvRowStride = uPlane.rowStride
        val uvPixelStride = uPlane.pixelStride
        val halfH = h / 2
        val halfW = w / 2
        for (row in 0 until halfH) {
            for (col in 0 until halfW) {
                val idx = row * uvRowStride + col * uvPixelStride
                nv21[dst++] = vBuf.get(idx)
                nv21[dst++] = uBuf.get(idx)
            }
        }

        val (rotData, outW, outH) = rotateNv21(nv21, w, h, rotDeg)
        val out = ByteArrayOutputStream()
        val yuv = YuvImage(rotData, ImageFormat.NV21, outW, outH, null)
        yuv.compressToJpeg(Rect(0, 0, outW, outH), quality, out)
        return out.toByteArray()
    }

    private fun rotateNv21(data: ByteArray, w: Int, h: Int, rotDeg: Int): Triple<ByteArray, Int, Int> {
        if (rotDeg == 0) return Triple(data, w, h)
        val ySize = w * h
        return when (rotDeg) {
            90 -> {
                val out = ByteArray(data.size)
                for (y in 0 until h) {
                    val dstX = h - 1 - y
                    val yRow = y * w
                    for (x in 0 until w) {
                        out[x * h + dstX] = data[yRow + x]
                    }
                }
                val hw = w / 2; val hh = h / 2
                for (y in 0 until hh) {
                    val dstX = hh - 1 - y
                    val rowOff = ySize + y * w
                    for (x in 0 until hw) {
                        val s = rowOff + x * 2
                        val d = ySize + (x * hh + dstX) * 2
                        out[d] = data[s]
                        out[d + 1] = data[s + 1]
                    }
                }
                Triple(out, h, w)
            }
            180 -> {
                val out = ByteArray(data.size)
                for (i in 0 until ySize) out[ySize - 1 - i] = data[i]
                val uvPairs = ySize / 4
                for (i in 0 until uvPairs) {
                    val s = ySize + i * 2
                    val d = ySize + (uvPairs - 1 - i) * 2
                    out[d] = data[s]
                    out[d + 1] = data[s + 1]
                }
                Triple(out, w, h)
            }
            270 -> {
                val out = ByteArray(data.size)
                for (y in 0 until h) {
                    val yRow = y * w
                    for (x in 0 until w) {
                        val dstY = w - 1 - x
                        out[dstY * h + y] = data[yRow + x]
                    }
                }
                val hw = w / 2; val hh = h / 2
                for (y in 0 until hh) {
                    val rowOff = ySize + y * w
                    for (x in 0 until hw) {
                        val dstY = hw - 1 - x
                        val s = rowOff + x * 2
                        val d = ySize + (dstY * hh + y) * 2
                        out[d] = data[s]
                        out[d + 1] = data[s + 1]
                    }
                }
                Triple(out, h, w)
            }
            else -> Triple(data, w, h)
        }
    }
}
