package com.spatialscanner

import android.opengl.GLES11Ext
import android.opengl.GLES20
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.PointCloud
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/**
 * Minimal OpenGL ES 2.0 renderer for:
 *  1) Live ARCore camera background (`GL_TEXTURE_EXTERNAL_OES`)
 *  2) Live sparse ARCore feature point cloud (cyan dots) for visual tracking feedback
 */
class BackgroundRenderer {
    var textureId: Int = -1
        private set

    private var bgProgram = 0
    private var bgPosLoc = 0
    private var bgTexLoc = 0

    private var pcProgram = 0
    private var pcMvpLoc = 0
    private var pcPosLoc = 0
    private var pcColorLoc = 0
    private var pcSizeLoc = 0

    private val quadCoords: FloatBuffer = ByteBuffer.allocateDirect(8 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
            put(floatArrayOf(-1f, -1f, +1f, -1f, -1f, +1f, +1f, +1f))
            position(0)
        }
    private val quadTexCoords: FloatBuffer = ByteBuffer.allocateDirect(8 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val transformedTexCoords: FloatBuffer = ByteBuffer.allocateDirect(8 * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    private var hasTransformedCoords = false

    fun createOnGlThread() {
        val textures = IntArray(1)
        GLES20.glGenTextures(1, textures, 0)
        textureId = textures[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureId)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)

        val bgVs = """
            attribute vec4 aPos;
            attribute vec2 aTex;
            varying vec2 vTex;
            void main() {
                gl_Position = aPos;
                vTex = aTex;
            }
        """.trimIndent()
        val bgFs = """
            #extension GL_OES_EGL_image_external : require
            precision mediump float;
            varying vec2 vTex;
            uniform samplerExternalOES sTex;
            void main() {
                gl_FragColor = texture2D(sTex, vTex);
            }
        """.trimIndent()
        bgProgram = linkProgram(bgVs, bgFs)
        bgPosLoc = GLES20.glGetAttribLocation(bgProgram, "aPos")
        bgTexLoc = GLES20.glGetAttribLocation(bgProgram, "aTex")

        val pcVs = """
            uniform mat4 uMVP;
            uniform float uPointSize;
            attribute vec4 aPos;
            void main() {
                gl_Position = uMVP * vec4(aPos.xyz, 1.0);
                gl_PointSize = uPointSize;
            }
        """.trimIndent()
        val pcFs = """
            precision mediump float;
            uniform vec4 uColor;
            void main() {
                vec2 c = gl_PointCoord - vec2(0.5);
                if (dot(c, c) > 0.25) discard;
                gl_FragColor = uColor;
            }
        """.trimIndent()
        pcProgram = linkProgram(pcVs, pcFs)
        pcMvpLoc = GLES20.glGetUniformLocation(pcProgram, "uMVP")
        pcPosLoc = GLES20.glGetAttribLocation(pcProgram, "aPos")
        pcColorLoc = GLES20.glGetUniformLocation(pcProgram, "uColor")
        pcSizeLoc = GLES20.glGetUniformLocation(pcProgram, "uPointSize")
    }

    fun drawCamera(frame: Frame) {
        if (frame.hasDisplayGeometryChanged() || !hasTransformedCoords) {
            quadCoords.position(0)
            quadTexCoords.position(0)
            transformedTexCoords.position(0)
            frame.transformCoordinates2d(
                Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES,
                quadCoords,
                Coordinates2d.TEXTURE_NORMALIZED,
                transformedTexCoords,
            )
            hasTransformedCoords = true
        }
        if (frame.timestamp == 0L) return

        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthMask(false)
        GLES20.glUseProgram(bgProgram)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureId)

        quadCoords.position(0)
        transformedTexCoords.position(0)
        GLES20.glVertexAttribPointer(bgPosLoc, 2, GLES20.GL_FLOAT, false, 0, quadCoords)
        GLES20.glVertexAttribPointer(bgTexLoc, 2, GLES20.GL_FLOAT, false, 0, transformedTexCoords)
        GLES20.glEnableVertexAttribArray(bgPosLoc)
        GLES20.glEnableVertexAttribArray(bgTexLoc)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(bgPosLoc)
        GLES20.glDisableVertexAttribArray(bgTexLoc)
        GLES20.glDepthMask(true)
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
    }

    fun drawPointCloud(pointCloud: PointCloud, mvpMatrix: FloatArray) {
        val points = pointCloud.points
        val count = points.remaining() / 4
        if (count <= 0) return

        points.position(0)
        GLES20.glUseProgram(pcProgram)
        GLES20.glUniformMatrix4fv(pcMvpLoc, 1, false, mvpMatrix, 0)
        GLES20.glUniform4f(pcColorLoc, 0.12f, 0.90f, 0.96f, 0.92f)
        GLES20.glUniform1f(pcSizeLoc, 9.0f)
        GLES20.glVertexAttribPointer(pcPosLoc, 4, GLES20.GL_FLOAT, false, 16, points)
        GLES20.glEnableVertexAttribArray(pcPosLoc)
        GLES20.glDrawArrays(GLES20.GL_POINTS, 0, count)
        GLES20.glDisableVertexAttribArray(pcPosLoc)
    }

    private fun compile(type: Int, src: String): Int {
        val sh = GLES20.glCreateShader(type)
        GLES20.glShaderSource(sh, src)
        GLES20.glCompileShader(sh)
        return sh
    }

    private fun linkProgram(vs: String, fs: String): Int {
        val p = GLES20.glCreateProgram()
        GLES20.glAttachShader(p, compile(GLES20.GL_VERTEX_SHADER, vs))
        GLES20.glAttachShader(p, compile(GLES20.GL_FRAGMENT_SHADER, fs))
        GLES20.glLinkProgram(p)
        return p
    }
}
