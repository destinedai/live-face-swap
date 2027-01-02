package com.destinedai.livefaceswap

/**
 * Pure photo-input safety logic (v1.5.0 crash fix).
 *
 * Rule: picking a photo must NEVER close the app. Every stage
 * (decode, detection, colour stats, hair ML/heuristic, thumbnail)
 * is guarded; a failed stage falls back (smaller bitmap, heuristic
 * hair, approximate alignment, unreadable status) instead of
 * propagating an exception to the UI thread or an executor thread,
 * whose uncaught exceptions kill the process.
 */

/** Largest decoded photo dimension (face texture quality cap). */
const val MAX_PHOTO_DIMENSION_PX = 1600

/** Decoded pixel budget: 1600x1600 ARGB = ~10MB worst case. */
const val MAX_PHOTO_PIXELS = 1600L * 1600L

/** Reject absurd source dimensions before allocating anything. */
const val MAX_SOURCE_DIMENSION_PX = 32768

/**
 * Cap for reading the picked photo's bytes once into memory (v1.5.1).
 * 64 MiB covers essentially every phone photo (HEIC/JPEG/WebP are far
 * smaller; only huge PNGs approach it). Over-cap is NOT a rejection:
 * the byte strategies are skipped and the URI-based strategies
 * (ImageDecoder source, loadThumbnail, stream decode) still run.
 */
const val MAX_PHOTO_BYTES = 64L * 1024L * 1024L

/** Low-RAM devices decode smaller: still ample for a face texture. */
const val LOW_RAM_MAX_PHOTO_DIMENSION_PX = 1024
const val LOW_RAM_MAX_PHOTO_PIXELS = 1024L * 1024L

/** Decoded-dimension cap for this device class. */
fun photoMaxDimensionPx(isLowRamDevice: Boolean): Int =
    if (isLowRamDevice) LOW_RAM_MAX_PHOTO_DIMENSION_PX
    else MAX_PHOTO_DIMENSION_PX

/** Decoded-pixel cap for this device class. */
fun photoMaxPixels(isLowRamDevice: Boolean): Long =
    if (isLowRamDevice) LOW_RAM_MAX_PHOTO_PIXELS else MAX_PHOTO_PIXELS

/** True when [byteCount] may be held in memory for byte-based decode. */
fun photoBytesWithinCap(byteCount: Long): Boolean =
    byteCount in 1..MAX_PHOTO_BYTES

/**
 * Image formats recognised by magic bytes (v1.5.1). Sniffing is
 * diagnostic ONLY: it never gates decode. ANY decodable image is
 * accepted — MIME type and file name/extension are never trusted
 * (providers routinely report null, application/octet-stream, a
 * wrong type, or an uppercase/missing extension for a perfectly
 * good photo). The platform decoders are the only judge; UNKNOWN
 * still gets every decode attempt.
 */
enum class PhotoFormat {
    JPEG, PNG, WEBP, HEIC, HEIF, AVIF, BMP, GIF, UNKNOWN
}

/** Decode decision: sniffed [format] plus whether to attempt decode. */
data class PhotoDecodeDecision(
    val format: PhotoFormat,
    val attemptDecode: Boolean
)

/**
 * Decision for a picked photo. [mimeType] and [displayName] are
 * accepted only so callers/tests can prove they are IGNORED: a null
 * or octet-stream MIME, an uppercase ".JPG", a ".heic" name on JPEG
 * bytes, or no extension at all changes nothing. Only truly empty
 * input is rejected here; corrupt/non-image bytes are rejected by
 * every decoder failing, not by a format whitelist.
 */
fun photoDecodeDecision(
    bytes: ByteArray,
    mimeType: String? = null,
    displayName: String? = null
): PhotoDecodeDecision {
    // Deliberately unused: never trust MIME type or file name.
    @Suppress("UNUSED_EXPRESSION") mimeType
    @Suppress("UNUSED_EXPRESSION") displayName
    return PhotoDecodeDecision(
        format = sniffPhotoFormat(bytes),
        attemptDecode = bytes.isNotEmpty()
    )
}

private fun ByteArray.hasAscii(offset: Int, text: String): Boolean {
    if (size < offset + text.length) return false
    for (i in text.indices) {
        if (this[offset + i] != text[i].code.toByte()) return false
    }
    return true
}

private fun ByteArray.asciiAt(offset: Int, length: Int): String? {
    if (offset < 0 || size < offset + length) return null
    val chars = CharArray(length)
    for (i in 0 until length) {
        val b = this[offset + i].toInt() and 0xFF
        if (b < 0x20 || b > 0x7E) return null
        chars[i] = b.toChar()
    }
    return String(chars)
}

/**
 * Magic-byte sniffing for JPEG/PNG/WebP/HEIC/HEIF/AVIF/BMP/GIF.
 * Truncated signatures and random/corrupt bytes are UNKNOWN.
 */
fun sniffPhotoFormat(bytes: ByteArray): PhotoFormat {
    if (bytes.size < 2) return PhotoFormat.UNKNOWN
    fun u(i: Int) = bytes[i].toInt() and 0xFF
    // JPEG: FF D8 FF
    if (bytes.size >= 3 && u(0) == 0xFF && u(1) == 0xD8 && u(2) == 0xFF) {
        return PhotoFormat.JPEG
    }
    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if (bytes.size >= 8 && u(0) == 0x89 && bytes.hasAscii(1, "PNG") &&
        u(4) == 0x0D && u(5) == 0x0A && u(6) == 0x1A && u(7) == 0x0A
    ) return PhotoFormat.PNG
    // GIF: GIF87a / GIF89a (first frame is decoded)
    if (bytes.hasAscii(0, "GIF87a") || bytes.hasAscii(0, "GIF89a")) {
        return PhotoFormat.GIF
    }
    // WebP: RIFF....WEBP
    if (bytes.hasAscii(0, "RIFF") && bytes.hasAscii(8, "WEBP")) {
        return PhotoFormat.WEBP
    }
    // BMP: "BM" plus a plausible header size (>= 26 bytes total).
    if (bytes.hasAscii(0, "BM") && bytes.size >= 26) return PhotoFormat.BMP
    // ISO-BMFF family (HEIC/HEIF/AVIF): ....ftyp<brand>...
    if (bytes.hasAscii(4, "ftyp")) {
        val boxSize = if (bytes.size >= 4) {
            (u(0).toLong() shl 24) or (u(1).toLong() shl 16) or
                (u(2).toLong() shl 8) or u(3).toLong()
        } else 0L
        // Brands: major at 8, minor at 12, compatible from 16.
        // Scan only inside the declared ftyp box (capped), so a
        // brand string later in the file cannot mislabel it.
        val scanEnd = minOf(
            bytes.size.toLong(),
            if (boxSize in 16..4096) boxSize else 64L
        ).toInt()
        val brands = mutableListOf<String>()
        bytes.asciiAt(8, 4)?.let { brands.add(it) }
        var offset = 16
        while (offset + 4 <= scanEnd) {
            bytes.asciiAt(offset, 4)?.let { brands.add(it) }
            offset += 4
        }
        if (brands.any { it == "avif" || it == "avis" }) {
            return PhotoFormat.AVIF
        }
        if (brands.any {
                it in setOf("heic", "heix", "hevc", "hevx")
            }
        ) return PhotoFormat.HEIC
        if (brands.any {
                it in setOf(
                    "heif", "mif1", "mif2", "msf1", "heim", "heis",
                    "hevm", "hevs"
                )
            }
        ) return PhotoFormat.HEIF
    }
    return PhotoFormat.UNKNOWN
}

/**
 * Exact aspect-preserving target size within [maxDimension] and
 * [maxPixels] for ImageDecoder.setTargetSize, or null for
 * unreadable/absurd bounds. Never upscales.
 */
fun photoTargetSize(
    boundsWidth: Int,
    boundsHeight: Int,
    maxDimension: Int = MAX_PHOTO_DIMENSION_PX,
    maxPixels: Long = MAX_PHOTO_PIXELS
): Pair<Int, Int>? {
    if (boundsWidth <= 0 || boundsHeight <= 0) return null
    if (boundsWidth > MAX_SOURCE_DIMENSION_PX ||
        boundsHeight > MAX_SOURCE_DIMENSION_PX
    ) return null
    if (maxDimension <= 0 || maxPixels <= 0) return null
    val longest = maxOf(boundsWidth, boundsHeight).toDouble()
    val pixels = boundsWidth.toDouble() * boundsHeight.toDouble()
    var scale = minOf(1.0, maxDimension / longest)
    if (pixels * scale * scale > maxPixels) {
        scale = kotlin.math.sqrt(maxPixels / pixels)
    }
    val w = maxOf(1, (boundsWidth * scale).toInt())
    val h = maxOf(1, (boundsHeight * scale).toInt())
    return w to h
}

data class PhotoDecodePlan(
    val sampleSize: Int,
    val expectedWidth: Int,
    val expectedHeight: Int
)

/**
 * Bounds-first decode plan, or null when the bounds are unreadable
 * or absurd (corrupt file, zero/negative dims, gigapixel header).
 * Sample size is a power of two bringing the longest side to at
 * most [maxDimension] and total pixels within [maxPixels].
 */
fun photoDecodePlan(
    boundsWidth: Int,
    boundsHeight: Int,
    maxDimension: Int = MAX_PHOTO_DIMENSION_PX,
    maxPixels: Long = MAX_PHOTO_PIXELS
): PhotoDecodePlan? {
    if (boundsWidth <= 0 || boundsHeight <= 0) return null
    if (boundsWidth > MAX_SOURCE_DIMENSION_PX ||
        boundsHeight > MAX_SOURCE_DIMENSION_PX
    ) return null
    if (maxDimension <= 0 || maxPixels <= 0) return null
    var sample = 1
    while (true) {
        val w = maxOf(1, boundsWidth / sample)
        val h = maxOf(1, boundsHeight / sample)
        if (maxOf(w, h) <= maxDimension && w.toLong() * h.toLong() <= maxPixels) {
            return PhotoDecodePlan(sample, w, h)
        }
        if (sample >= 1024) return PhotoDecodePlan(sample, w, h)
        sample *= 2
    }
}

/**
 * Session gate for the ML hair segmenter: one failure (init,
 * inference, bad mask) disables ML for the rest of the session and
 * the heuristic matte takes over. A native/GPU crash cannot be
 * caught, so the segmenter additionally runs CPU-only, off the
 * main thread, on a downscaled bitmap (see HairSegmenter).
 */
class SegmenterGate {
    @Volatile
    var disabledForSession: Boolean = false
        private set

    fun mayRun(onMainThread: Boolean, bitmapWidth: Int, bitmapHeight: Int): Boolean {
        if (disabledForSession) return false
        if (onMainThread) return false
        if (bitmapWidth <= 0 || bitmapHeight <= 0) return false
        return true
    }

    fun recordFailure() {
        disabledForSession = true
    }

    /** Test/restart hook. */
    fun reset() {
        disabledForSession = false
    }
}

/** Downscale factor so the segmenter input longest side <= [maxSide]. */
fun segmenterInputScale(width: Int, height: Int, maxSide: Int = 512): Float {
    if (width <= 0 || height <= 0 || maxSide <= 0) return 1f
    val longest = maxOf(width, height)
    return if (longest <= maxSide) 1f else maxSide.toFloat() / longest
}

/** Mask dimensions from the segmenter are sane and bounded. */
fun hairMaskSane(width: Int, height: Int, confidenceCount: Int): Boolean {
    if (width <= 0 || height <= 0) return false
    if (width > 1024 || height > 1024) return false
    return confidenceCount >= width * height
}

/**
 * Runs [stage], returning its result or [fallback] on ANY throwable
 * (including OutOfMemoryError from a huge photo). This is the
 * never-crash contract for every photo-input stage.
 */
inline fun <T> safePhotoStage(fallback: T, stage: () -> T): T =
    try {
        stage()
    } catch (t: Throwable) {
        fallback
    }
