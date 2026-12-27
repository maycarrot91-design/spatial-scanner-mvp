package com.spatialscanner

import android.os.Handler
import android.os.Looper
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.SecureRandom
import java.security.cert.X509Certificate
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import javax.net.ssl.SSLContext
import javax.net.ssl.TrustManager
import javax.net.ssl.X509TrustManager

/**
 * Resilient binary WebSocket client speaking `/ws/ingest` of `realtime_server.py` (v9):
 *   [uint32_be header_len][UTF-8 JSON header][JPEG bytes]
 *
 * Sends gravity-upright `opengl_c2w` pose, rotated intrinsics `K`, and metric `depth_anchors`.
 */
class StreamClient(
    private val onStatus: (String) -> Unit,
    private val onAck: (JSONObject) -> Unit,
) {
    private val client: OkHttpClient = buildLanClient()
    private val mainHandler = Handler(Looper.getMainLooper())
    private var webSocket: WebSocket? = null
    private var baseHttpUrl: String = ""
    private var wsUrl: String = ""

    @Volatile
    private var shouldStayConnected: Boolean = false

    @Volatile
    var isConnected: Boolean = false
        private set

    private val inFlight = AtomicBoolean(false)
    private val inFlightSinceMs = AtomicLong(0L)

    private val reconnectRunnable = Runnable {
        if (shouldStayConnected && !isConnected && wsUrl.isNotEmpty()) {
            openSocket()
        }
    }

    fun connect(serverBaseUrl: String) {
        shouldStayConnected = true
        val trimmed = serverBaseUrl.trim().trimEnd('/')
        if (trimmed.startsWith("https://")) {
            baseHttpUrl = trimmed
            wsUrl = "wss://" + trimmed.removePrefix("https://") + "/ws/ingest"
        } else if (trimmed.startsWith("http://")) {
            baseHttpUrl = trimmed
            wsUrl = "ws://" + trimmed.removePrefix("http://") + "/ws/ingest"
        } else {
            baseHttpUrl = "https://$trimmed"
            wsUrl = "wss://$trimmed/ws/ingest"
        }
        openSocket()
    }

    private fun openSocket() {
        mainHandler.removeCallbacks(reconnectRunnable)
        webSocket?.cancel()
        inFlight.set(false)
        onStatus("Connecting $wsUrl ...")
        val req = Request.Builder().url(wsUrl).build()
        webSocket = client.newWebSocket(req, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                isConnected = true
                inFlight.set(false)
                onStatus("Connected")
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                try {
                    val obj = JSONObject(text)
                    val type = obj.optString("type")
                    if (type == "ack" || type == "dropped" || type == "error") {
                        inFlight.set(false)
                    }
                    if (type == "ack") {
                        onAck(obj)
                    }
                } catch (_: Exception) {
                }
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                isConnected = false
                inFlight.set(false)
                if (shouldStayConnected) {
                    onStatus("Disconnected (${t.message}), reconnecting...")
                    mainHandler.postDelayed(reconnectRunnable, 1500L)
                } else {
                    onStatus("Error: ${t.message}")
                }
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                isConnected = false
                inFlight.set(false)
                if (shouldStayConnected) {
                    onStatus("Closed ($code), reconnecting...")
                    mainHandler.postDelayed(reconnectRunnable, 1500L)
                } else {
                    onStatus("Closed ($code)")
                }
            }
        })
    }

    fun disconnect() {
        shouldStayConnected = false
        isConnected = false
        inFlight.set(false)
        mainHandler.removeCallbacks(reconnectRunnable)
        webSocket?.close(1000, "client stop")
        webSocket = null
    }

    fun canSendNow(): Boolean {
        if (!isConnected || webSocket == null) return false
        val now = System.currentTimeMillis()
        if (inFlight.get()) {
            if (now - inFlightSinceMs.get() > 4000L) {
                inFlight.set(false)
            } else {
                return false
            }
        }
        return true
    }

    fun sendFrame(
        jpegBytes: ByteArray,
        poseRowMajor4x4: FloatArray,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        timestampSec: Double,
        depthAnchors: List<FloatArray> = emptyList(),
    ): Boolean {
        val ws = webSocket ?: return false
        if (!canSendNow()) return false

        val poseArr = JSONArray()
        for (r in 0 until 4) {
            val row = JSONArray()
            for (c in 0 until 4) row.put(poseRowMajor4x4[r * 4 + c].toDouble())
            poseArr.put(row)
        }
        val kArr = JSONArray()
            .put(JSONArray().put(fx.toDouble()).put(0.0).put(cx.toDouble()))
            .put(JSONArray().put(0.0).put(fy.toDouble()).put(cy.toDouble()))
            .put(JSONArray().put(0.0).put(0.0).put(1.0))

        val header = JSONObject()
            .put("pose_convention", "opengl_c2w")
            .put("pose", poseArr)
            .put("K", kArr)
            .put("timestamp", timestampSec)

        if (depthAnchors.isNotEmpty()) {
            val ancArr = JSONArray()
            for (a in depthAnchors) {
                ancArr.put(JSONArray().put(a[0].toDouble()).put(a[1].toDouble()).put(a[2].toDouble()))
            }
            header.put("depth_anchors", ancArr)
        }

        val hdrBytes = header.toString().toByteArray(Charsets.UTF_8)
        val lenBuf = ByteBuffer.allocate(4).order(ByteOrder.BIG_ENDIAN).putInt(hdrBytes.size).array()

        val out = ByteArrayOutputStream(4 + hdrBytes.size + jpegBytes.size)
        out.write(lenBuf)
        out.write(hdrBytes)
        out.write(jpegBytes)

        inFlightSinceMs.set(System.currentTimeMillis())
        inFlight.set(true)
        val ok = ws.send(ByteString.of(*out.toByteArray()))
        if (!ok) inFlight.set(false)
        return ok
    }

    fun resetSession(serverBaseUrl: String, callback: (Result<JSONObject>) -> Unit) {
        postEmpty("${resolveHttpBase(serverBaseUrl)}/api/session/reset", callback)
    }

    fun finishSession(serverBaseUrl: String, callback: (Result<JSONObject>) -> Unit) {
        postEmpty("${resolveHttpBase(serverBaseUrl)}/api/session/finish", callback)
    }

    fun startRefine(serverBaseUrl: String, callback: (Result<JSONObject>) -> Unit) {
        postEmpty("${resolveHttpBase(serverBaseUrl)}/api/session/refine", callback)
    }

    fun pollRefineStatus(serverBaseUrl: String, callback: (Result<JSONObject>) -> Unit) {
        val req = Request.Builder().url("${resolveHttpBase(serverBaseUrl)}/api/session/refine/status").get().build()
        client.newCall(req).enqueue(object : okhttp3.Callback {
            override fun onFailure(call: okhttp3.Call, e: java.io.IOException) {
                callback(Result.failure(e))
            }

            override fun onResponse(call: okhttp3.Call, response: Response) {
                val body = response.body?.string() ?: ""
                if (response.isSuccessful) {
                    try {
                        callback(Result.success(JSONObject(body)))
                    } catch (e: Exception) {
                        callback(Result.failure(e))
                    }
                } else {
                    callback(Result.failure(RuntimeException("HTTP ${response.code}: $body")))
                }
            }
        })
    }

    private fun resolveHttpBase(serverBaseUrl: String): String {
        val trimmed = serverBaseUrl.trim().trimEnd('/')
        if (trimmed.isNotEmpty()) {
            return if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) trimmed else "https://$trimmed"
        }
        return baseHttpUrl
    }

    private fun postEmpty(url: String, callback: (Result<JSONObject>) -> Unit) {
        val req = Request.Builder().url(url).post(ByteArray(0).toRequestBody(null)).build()
        client.newCall(req).enqueue(object : okhttp3.Callback {
            override fun onFailure(call: okhttp3.Call, e: java.io.IOException) {
                callback(Result.failure(e))
            }

            override fun onResponse(call: okhttp3.Call, response: Response) {
                val body = response.body?.string() ?: ""
                if (response.isSuccessful) {
                    try {
                        callback(Result.success(JSONObject(body)))
                    } catch (e: Exception) {
                        callback(Result.failure(e))
                    }
                } else {
                    callback(Result.failure(RuntimeException("HTTP ${response.code}: $body")))
                }
            }
        })
    }

    private fun buildLanClient(): OkHttpClient {
        // Local LAN dev helper: accepts the self-signed cert auto-generated by `realtime_server.py`.
        val trustAll = arrayOf<TrustManager>(object : X509TrustManager {
            override fun checkClientTrusted(chain: Array<X509Certificate>, authType: String) {}
            override fun checkServerTrusted(chain: Array<X509Certificate>, authType: String) {}
            override fun getAcceptedIssuers(): Array<X509Certificate> = arrayOf()
        })
        val sslContext = SSLContext.getInstance("TLS")
        sslContext.init(null, trustAll, SecureRandom())
        val tm = trustAll[0] as X509TrustManager
        return OkHttpClient.Builder()
            .sslSocketFactory(sslContext.socketFactory, tm)
            .hostnameVerifier { _, _ -> true }
            .readTimeout(60, TimeUnit.SECONDS)
            .writeTimeout(30, TimeUnit.SECONDS)
            .pingInterval(15, TimeUnit.SECONDS)
            .build()
    }
}
