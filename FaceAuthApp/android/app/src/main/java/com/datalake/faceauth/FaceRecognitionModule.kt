package com.datalake.faceauth

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Base64
import com.facebook.react.bridge.*
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * FaceRecognitionModule.kt
 * ========================
 * Native Android module wrapping two TFLite models:
 *  1. YuNet      — face detection + 5-pt landmarks
 *  2. MobileFaceNet INT8 — 128-d face embedding
 *
 * Exposed to React Native via the bridge:
 *   - initialize()         : load models into memory
 *   - detectFace(base64)   : run YuNet on a JPEG frame
 *   - getEmbedding(base64) : run MobileFaceNet on a cropped face
 */
class FaceRecognitionModule(private val reactContext: ReactApplicationContext) :
    ReactContextBaseJavaModule(reactContext) {

    override fun getName(): String = "FaceRecognitionModule"

    // ── Model state ──────────────────────────────────────────────────────────
    private var yunetInterpreter: Interpreter? = null
    private var mbfInterpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null
    private var isInitialized = false

    companion object {
        // YuNet input: 160x120 RGB
        private const val YUNET_W = 160
        private const val YUNET_H = 120
        // MobileFaceNet input: 112x112 RGB (float32 normalized)
        private const val MBF_SIZE = 112
        private const val EMBEDDING_DIM = 512
    }

    // ── Initialize ───────────────────────────────────────────────────────────
    @ReactMethod
    fun initialize(promise: Promise) {
        try {
            if (isInitialized) {
                promise.resolve(true)
                return
            }

            val options = Interpreter.Options().apply {
                numThreads = 2
                // Try GPU delegate; fall back to CPU on failure
                try {
                    gpuDelegate = GpuDelegate()
                    addDelegate(gpuDelegate!!)
                } catch (e: Exception) {
                    gpuDelegate = null
                }
            }

            yunetInterpreter = Interpreter(loadModelFile("yunet.tflite"), options)
            mbfInterpreter   = Interpreter(loadModelFile("mobilefacenet_int8.tflite"), options)
            isInitialized    = true
            promise.resolve(true)
        } catch (e: Exception) {
            promise.reject("INIT_ERROR", "Failed to initialize face models: ${e.message}", e)
        }
    }

    // ── Face Detection ───────────────────────────────────────────────────────
    @ReactMethod
    fun detectFace(base64Frame: String, promise: Promise) {
        if (!isInitialized) {
            promise.reject("NOT_INITIALIZED", "Call initialize() first")
            return
        }
        try {
            val imageBytes = Base64.decode(base64Frame, Base64.DEFAULT)
            val bitmap = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
                ?: throw Exception("Failed to decode image")

            val resized = Bitmap.createScaledBitmap(bitmap, YUNET_W, YUNET_H, true)
            val inputBuffer = bitmapToByteBuffer(resized, YUNET_W, YUNET_H, normalize = true)

            // YuNet output: [1, num_faces, 15] — x,y,w,h + 5 landmarks (10 values) + score
            val outputShape = yunetInterpreter!!.getOutputTensor(0).shape()
            val outputBuffer = Array(1) { Array(outputShape[1]) { FloatArray(15) } }

            yunetInterpreter!!.run(inputBuffer, outputBuffer)

            // Parse first face detection
            val result = Arguments.createMap()
            val faces  = Arguments.createArray()

            val imgW = bitmap.width.toFloat()
            val imgH = bitmap.height.toFloat()
            val scaleX = imgW / YUNET_W
            val scaleY = imgH / YUNET_H

            for (i in 0 until outputShape[1]) {
                val det = outputBuffer[0][i]
                val score = det[14]
                if (score < 0.6f) continue  // confidence threshold

                val faceMap = Arguments.createMap().apply {
                    putDouble("x",      (det[0] * scaleX).toDouble())
                    putDouble("y",      (det[1] * scaleY).toDouble())
                    putDouble("width",  (det[2] * scaleX).toDouble())
                    putDouble("height", (det[3] * scaleY).toDouble())
                    putDouble("score",  score.toDouble())
                    // 5 landmarks (x,y pairs at indices 4-13)
                    val landmarks = Arguments.createArray()
                    for (j in 0..4) {
                        val lm = Arguments.createMap()
                        lm.putDouble("x", (det[4 + j * 2]     * scaleX).toDouble())
                        lm.putDouble("y", (det[4 + j * 2 + 1] * scaleY).toDouble())
                        landmarks.pushMap(lm)
                    }
                    putArray("landmarks", landmarks)
                }
                faces.pushMap(faceMap)
            }

            result.putArray("faces", faces)
            result.putBoolean("faceDetected", faces.size() > 0)
            promise.resolve(result)

        } catch (e: Exception) {
            promise.reject("DETECT_ERROR", "Detection failed: ${e.message}", e)
        }
    }

    // ── Face Embedding ───────────────────────────────────────────────────────
    @ReactMethod
    fun getEmbedding(base64CroppedFace: String, promise: Promise) {
        if (!isInitialized) {
            promise.reject("NOT_INITIALIZED", "Call initialize() first")
            return
        }
        try {
            val imageBytes = Base64.decode(base64CroppedFace, Base64.DEFAULT)
            val bitmap = BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
                ?: throw Exception("Failed to decode face crop")

            val resized     = Bitmap.createScaledBitmap(bitmap, MBF_SIZE, MBF_SIZE, true)
            val inputBuffer = bitmapToByteBuffer(resized, MBF_SIZE, MBF_SIZE, normalize = true)

            val embeddingOutput = Array(1) { FloatArray(EMBEDDING_DIM) }
            mbfInterpreter!!.run(inputBuffer, embeddingOutput)

            val embedding = embeddingOutput[0]
            // L2 normalize
            val norm = Math.sqrt(embedding.map { it * it.toDouble() }.sum()).toFloat()
            val normalised = if (norm > 0f) embedding.map { it / norm } else embedding.toList()

            val result = Arguments.createArray()
            normalised.forEach { result.pushDouble(it.toDouble()) }
            promise.resolve(result)

        } catch (e: Exception) {
            promise.reject("EMBED_ERROR", "Embedding failed: ${e.message}", e)
        }
    }

    // ── Helpers ──────────────────────────────────────────────────────────────
    private fun loadModelFile(filename: String): MappedByteBuffer {
        val assetFileDescriptor = reactContext.assets.openFd(filename)
        val inputStream = FileInputStream(assetFileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        return fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            assetFileDescriptor.startOffset,
            assetFileDescriptor.declaredLength,
        )
    }

    private fun bitmapToByteBuffer(
        bitmap: Bitmap,
        width: Int,
        height: Int,
        normalize: Boolean,
    ): ByteBuffer {
        val buffer = ByteBuffer
            .allocateDirect(4 * width * height * 3)
            .order(ByteOrder.nativeOrder())
        val pixels = IntArray(width * height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
        for (px in pixels) {
            val r = (px shr 16) and 0xFF
            val g = (px shr 8)  and 0xFF
            val b =  px         and 0xFF
            if (normalize) {
                buffer.putFloat((r - 127.5f) / 128f)
                buffer.putFloat((g - 127.5f) / 128f)
                buffer.putFloat((b - 127.5f) / 128f)
            } else {
                buffer.putFloat(r.toFloat())
                buffer.putFloat(g.toFloat())
                buffer.putFloat(b.toFloat())
            }
        }
        buffer.rewind()
        return buffer
    }

    // ── Cleanup ──────────────────────────────────────────────────────────────
    @ReactMethod
    fun release(promise: Promise) {
        yunetInterpreter?.close()
        mbfInterpreter?.close()
        gpuDelegate?.close()
        yunetInterpreter = null
        mbfInterpreter   = null
        gpuDelegate      = null
        isInitialized    = false
        promise.resolve(true)
    }
}
