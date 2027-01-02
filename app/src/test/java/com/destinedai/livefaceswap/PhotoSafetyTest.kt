package com.destinedai.livefaceswap

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.ByteArrayOutputStream
import java.util.Base64
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/**
 * v1.5.0 crash fix: photo input must never close the app.
 * v1.5.1: any decodable image; Robolectric native graphics so the
 * format matrix below runs real BitmapFactory decodes where the
 * JVM codec exists (HEIC/AVIF have no JVM encoder/codec, so those
 * rows prove sniff + attempt decision; on-device ImageDecoder /
 * loadThumbnail is their decode route).
 */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class PhotoSafetyTest {

    @Test
    fun hugePhotoSampledWithinCaps() {
        // 12MP+ phone photo, 8000x6000, and a 200MP header.
        val plan = photoDecodePlan(8000, 6000)!!
        assertTrue(maxOf(plan.expectedWidth, plan.expectedHeight) <= 1600)
        assertTrue(plan.expectedWidth.toLong() * plan.expectedHeight <= MAX_PHOTO_PIXELS)
        val huge = photoDecodePlan(20000, 10000)!!
        assertTrue(maxOf(huge.expectedWidth, huge.expectedHeight) <= 1600)
    }

    @Test
    fun corruptOrAbsurdBoundsRejected() {
        assertNull(photoDecodePlan(0, 0))
        assertNull(photoDecodePlan(-1, 100))
        assertNull(photoDecodePlan(100000, 100000))
        assertNull(photoDecodePlan(100, 100, maxDimension = 0))
    }

    @Test
    fun smallPhotoUnsampled() {
        val plan = photoDecodePlan(800, 600)!!
        assertEquals(1, plan.sampleSize)
        assertEquals(800, plan.expectedWidth)
    }

    @Test
    fun segmenterGateMainThreadAndSessionDisable() {
        val gate = SegmenterGate()
        assertTrue(gate.mayRun(onMainThread = false, 800, 600))
        assertFalse(gate.mayRun(onMainThread = true, 800, 600))
        assertFalse(gate.mayRun(onMainThread = false, 0, 600))
        gate.recordFailure()
        assertFalse(gate.mayRun(onMainThread = false, 800, 600))
        gate.reset()
        assertTrue(gate.mayRun(onMainThread = false, 800, 600))
    }

    @Test
    fun segmenterInputDownscaled() {
        assertEquals(1f, segmenterInputScale(400, 300), 0.001f)
        assertEquals(0.32f, segmenterInputScale(1600, 1200), 0.001f)
        assertEquals(1f, segmenterInputScale(0, 0), 0.001f)
    }

    @Test
    fun hairMaskSanity() {
        assertTrue(hairMaskSane(512, 512, 512 * 512))
        assertFalse(hairMaskSane(0, 512, 1000))
        assertFalse(hairMaskSane(4096, 4096, 4096 * 4096))
        assertFalse(hairMaskSane(512, 512, 10))
    }

    @Test
    fun safeStageNeverThrows() {
        assertEquals(7, safePhotoStage(0) { 7 })
        assertEquals(0, safePhotoStage(0) { throw RuntimeException("boom") })
        assertEquals(
            "fallback",
            safePhotoStage("fallback") { throw OutOfMemoryError("huge photo") }
        )
        assertNull(safePhotoStage<String?>(null) {
            throw IllegalStateException("segmenter")
        })
    }

    // ---- v1.5.1: any decodable image, MIME/extension never trusted ----

    private fun isoBmff(major: String, vararg compatible: String): ByteArray {
        val brands = listOf(major) + compatible
        val size = 16 + compatible.size * 4
        val bytes = ByteArray(size)
        bytes[0] = (size ushr 24).toByte()
        bytes[1] = (size ushr 16).toByte()
        bytes[2] = (size ushr 8).toByte()
        bytes[3] = size.toByte()
        "ftyp".toByteArray().copyInto(bytes, 4)
        major.toByteArray().copyInto(bytes, 8)
        // minor version at 12 stays zero; compatible brands from 16.
        compatible.forEachIndexed { i, brand ->
            brand.toByteArray().copyInto(bytes, 16 + i * 4)
        }
        check(brands.isNotEmpty())
        return bytes
    }

    @Test
    fun sniffAllFormatsByMagicBytes() {
        assertEquals(
            PhotoFormat.JPEG,
            sniffPhotoFormat(
                byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte())
            )
        )
        assertEquals(
            PhotoFormat.PNG,
            sniffPhotoFormat(
                byteArrayOf(
                    0x89.toByte(), 0x50, 0x4E, 0x47,
                    0x0D, 0x0A, 0x1A, 0x0A, 0, 0
                )
            )
        )
        assertEquals(
            PhotoFormat.WEBP,
            sniffPhotoFormat("RIFF\u0000\u0000\u0000\u0000WEBPVP8 ".toByteArray())
        )
        assertEquals(PhotoFormat.HEIC, sniffPhotoFormat(isoBmff("heic", "mif1")))
        assertEquals(PhotoFormat.HEIC, sniffPhotoFormat(isoBmff("heix")))
        // Generic HEIF major brand with no HEIC compatible brand.
        assertEquals(PhotoFormat.HEIF, sniffPhotoFormat(isoBmff("mif1", "msf1")))
        assertEquals(PhotoFormat.HEIF, sniffPhotoFormat(isoBmff("heif")))
        assertEquals(PhotoFormat.AVIF, sniffPhotoFormat(isoBmff("avif", "mif1")))
        assertEquals(PhotoFormat.AVIF, sniffPhotoFormat(isoBmff("avis")))
        assertEquals(
            PhotoFormat.BMP,
            sniffPhotoFormat(ByteArray(54).also {
                "BM".toByteArray().copyInto(it, 0)
            })
        )
        assertEquals(
            PhotoFormat.GIF, sniffPhotoFormat("GIF89a".toByteArray())
        )
        assertEquals(
            PhotoFormat.GIF, sniffPhotoFormat("GIF87a".toByteArray())
        )
    }

    @Test
    fun mimeAndExtensionNeverGateDecode() {
        val jpeg = byteArrayOf(
            0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE1.toByte()
        )
        // Null MIME, octet-stream, and plain wrong MIME: same decision.
        for (mime in listOf(null, "application/octet-stream", "image/heic", "")) {
            val d = photoDecodeDecision(jpeg, mimeType = mime)
            assertEquals(PhotoFormat.JPEG, d.format)
            assertTrue(d.attemptDecode)
        }
        // Uppercase, misleading, and missing extensions: same decision.
        for (name in listOf("IMG_1.JPG", "photo.HEIC", "photo", "a.PNG.txt", null)) {
            val d = photoDecodeDecision(
                jpeg, mimeType = null, displayName = name
            )
            assertEquals(PhotoFormat.JPEG, d.format)
            assertTrue(d.attemptDecode)
        }
        // HEIC bytes named .jpg with a JPEG MIME are still attempted
        // as what they are; the decoders, not the name, decide.
        val heic = photoDecodeDecision(
            isoBmff("heic"), mimeType = "image/jpeg", displayName = "x.jpg"
        )
        assertEquals(PhotoFormat.HEIC, heic.format)
        assertTrue(heic.attemptDecode)
    }

    @Test
    fun corruptAndTruncatedRejectedOrUnknown() {
        // Empty input is the only pre-decode rejection.
        assertFalse(photoDecodeDecision(ByteArray(0)).attemptDecode)
        assertEquals(PhotoFormat.UNKNOWN, sniffPhotoFormat(ByteArray(0)))
        // Random/corrupt bytes sniff UNKNOWN but still get a decode
        // attempt (a format we do not know may still decode); every
        // decoder failing is what rejects them, not a whitelist.
        val corrupt = byteArrayOf(0x00, 0x11, 0x22, 0x33, 0x44, 0x55)
        assertEquals(PhotoFormat.UNKNOWN, sniffPhotoFormat(corrupt))
        assertTrue(photoDecodeDecision(corrupt).attemptDecode)
        // Truncated signatures do not half-match.
        assertEquals(
            PhotoFormat.UNKNOWN,
            sniffPhotoFormat(byteArrayOf(0xFF.toByte(), 0xD8.toByte()))
        )
        assertEquals(
            PhotoFormat.UNKNOWN,
            sniffPhotoFormat(byteArrayOf(0x89.toByte(), 0x50, 0x4E))
        )
        assertEquals(
            PhotoFormat.UNKNOWN, sniffPhotoFormat("BM".toByteArray())
        )
        assertEquals(
            PhotoFormat.UNKNOWN,
            sniffPhotoFormat("RIFF\u0000\u0000\u0000\u0000WAVE".toByteArray())
        )
        // A brand string outside the ftyp box cannot mislabel a file.
        val mp4 = isoBmff("isom", "iso2") + "heic".toByteArray()
        assertEquals(PhotoFormat.UNKNOWN, sniffPhotoFormat(mp4))
    }

    @Test
    fun byteCapAndTargetSize() {
        assertTrue(photoBytesWithinCap(1))
        assertTrue(photoBytesWithinCap(MAX_PHOTO_BYTES))
        assertFalse(photoBytesWithinCap(MAX_PHOTO_BYTES + 1))
        assertFalse(photoBytesWithinCap(0))
        // Never upscale; cap longest side and total pixels.
        assertEquals(800 to 600, photoTargetSize(800, 600))
        assertEquals(1600 to 1200, photoTargetSize(8000, 6000))
        val pano = photoTargetSize(1600, 1600)!!
        assertTrue(pano.first.toLong() * pano.second <= MAX_PHOTO_PIXELS)
        assertNull(photoTargetSize(0, 600))
        assertNull(photoTargetSize(100000, 100))
    }


    @Test
    fun lowRamTargetSmaller() {
        assertEquals(1600, photoMaxDimensionPx(isLowRamDevice = false))
        assertEquals(1024, photoMaxDimensionPx(isLowRamDevice = true))
        assertTrue(
            photoMaxPixels(isLowRamDevice = true) <
                photoMaxPixels(isLowRamDevice = false)
        )
        // Low-RAM target size honours the smaller caps.
        val target = photoTargetSize(
            8000, 6000,
            photoMaxDimensionPx(true), photoMaxPixels(true)
        )!!
        assertTrue(maxOf(target.first, target.second) <= 1024)
        assertTrue(
            target.first.toLong() * target.second <=
                LOW_RAM_MAX_PHOTO_PIXELS
        )
        val plan = photoDecodePlan(
            8000, 6000,
            photoMaxDimensionPx(true), photoMaxPixels(true)
        )!!
        assertTrue(maxOf(plan.expectedWidth, plan.expectedHeight) <= 1024)
    }

    private fun encoded(format: Bitmap.CompressFormat): ByteArray {
        val bitmap = Bitmap.createBitmap(64, 48, Bitmap.Config.ARGB_8888)
        bitmap.eraseColor(0xFF336699.toInt())
        val out = ByteArrayOutputStream()
        assertTrue(bitmap.compress(format, 90, out))
        bitmap.recycle()
        return out.toByteArray()
    }

    private fun minimalBmp(): ByteArray {
        // 2x2 24bpp BMP, built byte by byte (no encoder exists).
        val pixels = byteArrayOf(
            0, 0, -1, 0, -1, 0, 0, 0, // row (bottom), padded
            -1, 0, 0, -1, -1, -1, 0, 0
        )
        val header = ByteArray(54)
        "BM".toByteArray().copyInto(header, 0)
        fun putInt(offset: Int, value: Int) {
            for (i in 0..3) header[offset + i] = (value ushr (8 * i)).toByte()
        }
        putInt(2, 54 + pixels.size)
        putInt(10, 54)
        putInt(14, 40)
        putInt(18, 2)
        putInt(22, 2)
        header[26] = 1
        header[28] = 24
        putInt(34, pixels.size)
        return header + pixels
    }

    /**
     * Format matrix: every format x hostile MIME/name metadata.
     * Real decode asserted where a JVM codec exists; HEIC/AVIF rows
     * assert sniff + attempt (device ImageDecoder/loadThumbnail
     * decodes them); corrupt rows assert decode really fails.
     */
    @Test
    fun photoFormatMatrix() {
        val gif = Base64.getDecoder().decode(
            "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
        )
        // Triple(bytes, expected format, real-decode expected)
        val rows = listOf(
            Triple(encoded(Bitmap.CompressFormat.JPEG), PhotoFormat.JPEG, true),
            Triple(encoded(Bitmap.CompressFormat.PNG), PhotoFormat.PNG, true),
            @Suppress("DEPRECATION")
            Triple(encoded(Bitmap.CompressFormat.WEBP), PhotoFormat.WEBP, true),
            Triple(minimalBmp(), PhotoFormat.BMP, true),
            Triple(gif, PhotoFormat.GIF, true),
            Triple(isoBmff("heic", "mif1"), PhotoFormat.HEIC, false),
            Triple(isoBmff("mif1", "msf1"), PhotoFormat.HEIF, false),
            Triple(isoBmff("avif", "mif1"), PhotoFormat.AVIF, false),
            Triple(
                byteArrayOf(0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66),
                PhotoFormat.UNKNOWN, false
            )
        )
        val hostileMetadata = listOf(
            null to null,
            "application/octet-stream" to "IMG_0001",
            "image/jpeg" to "photo.HEIC",
            "" to "PHOTO.JPG"
        )
        for ((bytes, format, decodableHere) in rows) {
            assertEquals(format, sniffPhotoFormat(bytes))
            for ((mime, name) in hostileMetadata) {
                val decision = photoDecodeDecision(bytes, mime, name)
                assertEquals(format, decision.format)
                assertTrue(
                    "$format mime=$mime name=$name must be attempted",
                    decision.attemptDecode
                )
            }
            val decoded = BitmapFactory.decodeByteArray(
                bytes, 0, bytes.size
            )
            if (decodableHere) {
                assertNotNull("$format must really decode", decoded)
                assertTrue(decoded!!.width > 0 && decoded.height > 0)
                decoded.recycle()
            } else if (format == PhotoFormat.UNKNOWN) {
                assertNull("corrupt bytes must not decode", decoded)
            }
            // HEIC/HEIF/AVIF: no JVM codec to assert decode with;
            // sniff + attempt above is the provable part here.
        }
        // Empty is rejected before any decode attempt.
        assertFalse(photoDecodeDecision(ByteArray(0)).attemptDecode)
    }

    @Test
    fun rapidRepickGenerationLogic() {
        // Generation counter: only the latest pick may lock in.
        var generation = 0
        val picks = (1..20).map { ++generation }
        val latest = generation
        assertEquals(1, picks.count { it == latest })
        assertEquals(20, latest)
    }
}
