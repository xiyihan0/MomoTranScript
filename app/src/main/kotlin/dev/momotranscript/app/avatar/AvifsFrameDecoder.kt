package dev.momotranscript.app.avatar

import android.graphics.Bitmap
import org.aomedia.avif.android.AvifDecoder
import java.nio.ByteBuffer

/**
 * Decodes single-frame `.avif` and multi-frame 4:4:4 `.avifs` sequences sliced from `MMTAVIF1`
 * using the official AOMedia `libavif` + `libdav1d` Android library (`org.aomedia.avif.android:avif`),
 * guaranteeing consistent AV1 High-Profile (yuv444p) decoding across all Android 8–16 devices.
 */
object AvifsFrameDecoder {

    /**
     * Probes the dimensions of a single-frame `.avif` payload without allocating pixel buffers.
     */
    fun probeDimensions(avifBytes: ByteArray): Pair<Int, Int>? {
        if (avifBytes.size < 12) return null
        val direct = ByteBuffer.allocateDirect(avifBytes.size)
        direct.put(avifBytes)
        direct.flip()
        val decoder = AvifDecoder.create(direct, 1) ?: return null
        return try {
            val w = decoder.width
            val h = decoder.height
            if (w > 0 && h > 0) w to h else null
        } finally {
            decoder.release()
        }
    }

    /**
     * Decodes the first frame of a single-frame `.avif` image into an ARGB_8888 [Bitmap].
     */
    fun decodeSingleBitmap(
        avifBytes: ByteArray,
        threads: Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 4),
    ): Bitmap? {
        if (avifBytes.size < 12) return null
        val direct = ByteBuffer.allocateDirect(avifBytes.size)
        direct.put(avifBytes)
        direct.flip()
        val decoder = AvifDecoder.create(direct, threads) ?: return null
        return try {
            val w = decoder.width
            val h = decoder.height
            if (w <= 0 || h <= 0) return null
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            val rc = decoder.nextFrame(bmp)
            if (rc == 0) {
                bmp
            } else {
                bmp.recycle()
                null
            }
        } finally {
            decoder.release()
        }
    }

    fun decodeSequenceRgb(
        avifsBytes: ByteArray,
        expectedCount: Int,
        tplSize: Int,
        threads: Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 4),
    ): ByteArray? {
        if (avifsBytes.isEmpty() || expectedCount <= 0 || tplSize <= 0) return null

        val direct = ByteBuffer.allocateDirect(avifsBytes.size)
        direct.put(avifsBytes)
        direct.flip()

        val decoder = AvifDecoder.create(direct, threads) ?: return null
        val frameW = decoder.width
        val frameH = decoder.height
        if (frameW <= 0 || frameH <= 0 || decoder.frameCount < expectedCount) {
            decoder.release()
            return null
        }

        val frameSize = tplSize * tplSize * 3
        val out = ByteArray(expectedCount * frameSize)
        val bmp = Bitmap.createBitmap(frameW, frameH, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(tplSize * tplSize)

        try {
            for (i in 0 until expectedCount) {
                val rc = decoder.nextFrame(bmp)
                if (rc != 0) return null

                val target = if (frameW == tplSize && frameH == tplSize) {
                    bmp
                } else {
                    Bitmap.createScaledBitmap(bmp, tplSize, tplSize, true)
                }
                target.getPixels(pixels, 0, tplSize, 0, 0, tplSize, tplSize)
                if (target !== bmp) target.recycle()

                var dst = i * frameSize
                for (px in pixels) {
                    out[dst++] = ((px ushr 16) and 0xFF).toByte()
                    out[dst++] = ((px ushr 8) and 0xFF).toByte()
                    out[dst++] = (px and 0xFF).toByte()
                }
            }
            return out
        } finally {
            bmp.recycle()
            decoder.release()
        }
    }
}
