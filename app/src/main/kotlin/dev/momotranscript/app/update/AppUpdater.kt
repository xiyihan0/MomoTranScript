package dev.momotranscript.app.update

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.Settings
import androidx.core.content.FileProvider
import dev.momotranscript.app.model.ModelScopeConfig
import dev.momotranscript.app.model.ModelScopeDownloader
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.longOrNull
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.nio.charset.StandardCharsets
import java.security.MessageDigest

data class AppReleaseInfo(
    val versionCode: Int,
    val versionName: String,
    val tag: String,
    val apkFileName: String,
    val apkUrl: String,
    val fallbackApkUrl: String = "",
    val sha256: String = "",
    val sizeBytes: Long = -1L,
    val releaseNotes: String = "",
    val publishedAt: String = "",
    val sourceLabel: String = "ModelScope 镜像",
    val htmlUrl: String = GITHUB_RELEASES_WEB_URL,
) {
    companion object {
        const val GITHUB_RELEASES_WEB_URL = "https://github.com/xiyihan0/MomoTranScript/releases"
    }
}

data class ApkDownloadProgress(
    val downloadedBytes: Long,
    val totalBytes: Long,
    val speedBytesPerSec: Long,
    val sourceLabel: String,
)

sealed interface UpdateCheckOutcome {
    data class UpdateAvailable(val release: AppReleaseInfo) : UpdateCheckOutcome
    data class UpToDate(val latestVersionName: String, val sourceLabel: String) : UpdateCheckOutcome
    data class Failed(val message: String) : UpdateCheckOutcome
}

sealed interface InstallLaunchResult {
    data object Launched : InstallLaunchResult
    data object NeedsUnknownSourcesPermission : InstallLaunchResult
    data class Failed(val message: String) : InstallLaunchResult
}

/**
 * Dual-source in-app updater for MomoTranScript:
 * 1. Primary (fast domestic mirror): ModelScope `releases/latest.json`
 * 2. Fallback: GitHub Releases API (`xiyihan0/MomoTranScript/releases/latest`)
 *
 * Strictly zero network activity until explicitly called by the UI (after privacy consent).
 * Downloads APK to `cacheDir/updates/`, verifies SHA-256 when provided, and hands off to the
 * Android system package installer via `FileProvider`.
 */
object AppUpdater {
    const val LATEST_MANIFEST_REL_PATH = "releases/latest.json"
    const val GITHUB_LATEST_API_URL = "https://api.github.com/repos/xiyihan0/MomoTranScript/releases/latest"
    const val GITHUB_RELEASES_WEB_URL = AppReleaseInfo.GITHUB_RELEASES_WEB_URL
    private const val CONNECT_TIMEOUT_MS = 10_000
    private const val READ_TIMEOUT_MS = 20_000
    private const val MAX_REDIRECTS = 6

    /**
     * Compares two semantic version strings (ignoring leading `v`/`V` and pre-release suffixes).
     * Returns positive if [a] > [b], negative if [a] < [b], zero if equal.
     */
    fun compareSemVer(a: String, b: String): Int {
        val pa = parseSemVerParts(a)
        val pb = parseSemVerParts(b)
        val maxLen = maxOf(pa.size, pb.size)
        for (i in 0 until maxLen) {
            val va = pa.getOrElse(i) { 0 }
            val vb = pb.getOrElse(i) { 0 }
            if (va != vb) return va.compareTo(vb)
        }
        return 0
    }

    private fun parseSemVerParts(raw: String): List<Int> {
        val cleaned = raw.trim().removePrefix("v").removePrefix("V").substringBefore('-').substringBefore('+')
        if (cleaned.isBlank()) return emptyList()
        return cleaned.split('.').map { seg -> seg.filter { it.isDigit() }.toIntOrNull() ?: 0 }
    }

    fun isNewerRelease(
        remote: AppReleaseInfo,
        currentVersionName: String,
        currentVersionCode: Int,
    ): Boolean {
        val cmp = compareSemVer(remote.versionName, currentVersionName)
        if (cmp > 0) return true
        if (cmp == 0 && remote.versionCode > 0 && currentVersionCode > 0 && remote.versionCode > currentVersionCode) {
            return true
        }
        return false
    }

    /**
     * Parses ModelScope `releases/latest.json` payload.
     */
    fun parseModelScopeManifest(jsonText: String): AppReleaseInfo? {
        val root = runCatching { Json.parseToJsonElement(jsonText).jsonObject }.getOrNull() ?: return null
        val versionName = root.str("versionName").removePrefix("v").removePrefix("V")
        val apkUrl = root.str("apkUrl")
        if (versionName.isBlank() || apkUrl.isBlank()) return null
        val tag = root.str("tag").ifBlank { "v$versionName" }
        val apkFileName = root.str("apkFileName").ifBlank { "MomoTranScript-$versionName-arm64-release.apk" }
        return AppReleaseInfo(
            versionCode = root["versionCode"]?.jsonPrimitive?.intOrNull ?: 0,
            versionName = versionName,
            tag = tag,
            apkFileName = sanitizeApkFileName(apkFileName),
            apkUrl = apkUrl,
            fallbackApkUrl = root.str("fallbackApkUrl"),
            sha256 = normalizeSha256(root.str("sha256")),
            sizeBytes = root["sizeBytes"]?.jsonPrimitive?.longOrNull ?: -1L,
            releaseNotes = root.str("releaseNotes"),
            publishedAt = root.str("publishedAt"),
            sourceLabel = "ModelScope 国内镜像",
            htmlUrl = root.str("htmlUrl").ifBlank { "$GITHUB_RELEASES_WEB_URL/tag/$tag" },
        )
    }

    /**
     * Parses GitHub Releases API `/releases/latest` JSON payload.
     */
    fun parseGitHubLatestRelease(jsonText: String): AppReleaseInfo? {
        val root = runCatching { Json.parseToJsonElement(jsonText).jsonObject }.getOrNull() ?: return null
        val tag = root.str("tag_name")
        val versionName = tag.removePrefix("v").removePrefix("V")
        if (versionName.isBlank()) return null

        val assets = root["assets"]?.jsonArray ?: return null
        var chosen: JsonObject? = null
        for (elem in assets) {
            val obj = runCatching { elem.jsonObject }.getOrNull() ?: continue
            val name = obj.str("name")
            if (!name.endsWith(".apk", ignoreCase = true)) continue
            if (name.contains("arm64", ignoreCase = true)) {
                chosen = obj
                break
            }
            if (chosen == null) chosen = obj
        }
        val apkObj = chosen ?: return null
        val downloadUrl = apkObj.str("browser_download_url")
        if (downloadUrl.isBlank()) return null
        val apkName = sanitizeApkFileName(apkObj.str("name").ifBlank { "MomoTranScript-$versionName-arm64-release.apk" })
        val digest = normalizeSha256(apkObj.str("digest"))
        val sizeBytes = apkObj["size"]?.jsonPrimitive?.longOrNull ?: -1L
        val msMirrorUrl = ModelScopeDownloader.buildResolveUrl(
            ModelScopeConfig(),
            "releases/$apkName",
        )

        return AppReleaseInfo(
            versionCode = 0,
            versionName = versionName,
            tag = tag,
            apkFileName = apkName,
            apkUrl = downloadUrl,
            fallbackApkUrl = msMirrorUrl,
            sha256 = digest,
            sizeBytes = sizeBytes,
            releaseNotes = root.str("body"),
            publishedAt = root.str("published_at"),
            sourceLabel = "GitHub Releases",
            htmlUrl = root.str("html_url").ifBlank { "$GITHUB_RELEASES_WEB_URL/tag/$tag" },
        )
    }

    /**
     * Checks ModelScope first (fast in China), falling back to GitHub Releases API if unreachable
     * or if the manifest is missing.
     */
    suspend fun checkForUpdate(
        currentVersionName: String,
        currentVersionCode: Int,
        msConfig: ModelScopeConfig = ModelScopeConfig(),
    ): UpdateCheckOutcome = withContext(Dispatchers.IO) {
        val errors = ArrayList<String>(2)
        var msRelease: AppReleaseInfo? = null
        var ghRelease: AppReleaseInfo? = null

        // 1. Primary: ModelScope releases/latest.json
        val msUrl = ModelScopeDownloader.buildResolveUrl(msConfig, LATEST_MANIFEST_REL_PATH)
        try {
            val body = fetchText(msUrl, token = msConfig.accessToken.trim())
            msRelease = parseModelScopeManifest(body)
            if (msRelease == null) errors.add("ModelScope 清单解析失败")
        } catch (e: Exception) {
            errors.add("ModelScope: ${e.message ?: e.javaClass.simpleName}")
        }

        // If ModelScope succeeded and already has a newer version, return immediately (fast path in China).
        if (msRelease != null && isNewerRelease(msRelease, currentVersionName, currentVersionCode)) {
            return@withContext UpdateCheckOutcome.UpdateAvailable(msRelease)
        }

        // 2. Fallback / freshness check: GitHub Releases API
        try {
            val body = fetchText(GITHUB_LATEST_API_URL, acceptHeader = "application/vnd.github+json")
            ghRelease = parseGitHubLatestRelease(body)
            if (ghRelease == null) errors.add("GitHub Release 解析失败")
        } catch (e: Exception) {
            errors.add("GitHub: ${e.message ?: e.javaClass.simpleName}")
        }

        val best: AppReleaseInfo? = when {
            msRelease != null && ghRelease != null -> {
                if (compareSemVer(ghRelease.versionName, msRelease.versionName) > 0) ghRelease else msRelease
            }
            msRelease != null -> msRelease
            else -> ghRelease
        }

        if (best == null) {
            return@withContext UpdateCheckOutcome.Failed(
                if (errors.isEmpty()) "无法连接更新源，请检查网络" else errors.joinToString("；"),
            )
        }

        if (isNewerRelease(best, currentVersionName, currentVersionCode)) {
            UpdateCheckOutcome.UpdateAvailable(best)
        } else {
            UpdateCheckOutcome.UpToDate(best.versionName, best.sourceLabel)
        }
    }

    /**
     * Downloads and SHA-256 verifies the APK into `cacheDir/updates/`, trying primary URL first
     * and automatically falling back to [AppReleaseInfo.fallbackApkUrl] on failure.
     */
    suspend fun downloadUpdateApk(
        context: Context,
        release: AppReleaseInfo,
        msConfig: ModelScopeConfig = ModelScopeConfig(),
        onProgress: (ApkDownloadProgress) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        val updatesDir = File(context.cacheDir, "updates").apply { mkdirs() }
        val targetApk = File(updatesDir, sanitizeApkFileName(release.apkFileName))

        // Clean up older cached APKs to avoid wasting cache storage
        updatesDir.listFiles()?.forEach { f ->
            if (f.name != targetApk.name && (f.name.endsWith(".apk") || f.name.endsWith(".part"))) {
                f.delete()
            }
        }

        // Reuse already downloaded verified APK if present
        if (targetApk.isFile && targetApk.length() > 0L) {
            val ok = when {
                release.sha256.isNotBlank() -> computeSha256(targetApk).equals(release.sha256, ignoreCase = true)
                release.sizeBytes > 0L -> targetApk.length() == release.sizeBytes
                else -> false
            }
            if (ok) {
                onProgress(
                    ApkDownloadProgress(
                        downloadedBytes = targetApk.length(),
                        totalBytes = targetApk.length(),
                        speedBytesPerSec = 0L,
                        sourceLabel = "已缓存校验通过",
                    ),
                )
                return@withContext targetApk
            }
            targetApk.delete()
        }

        val candidates = buildList {
            if (release.apkUrl.isNotBlank()) add(release.apkUrl to release.sourceLabel)
            if (release.fallbackApkUrl.isNotBlank() && release.fallbackApkUrl != release.apkUrl) {
                val fbLabel = if (release.fallbackApkUrl.contains("modelscope.cn", ignoreCase = true)) {
                    "ModelScope 备用镜像"
                } else {
                    "GitHub 备用线路"
                }
                add(release.fallbackApkUrl to fbLabel)
            }
        }
        if (candidates.isEmpty()) throw IOException("更新包下载地址为空")

        var lastError: Exception? = null
        val partFile = File(updatesDir, "${targetApk.name}.part")
        for ((urlStr, label) in candidates) {
            currentCoroutineContext().ensureActive()
            partFile.delete()
            try {
                val actualSha = downloadFileWithSha256(
                    urlStr = urlStr,
                    token = msConfig.accessToken.trim(),
                    dstPart = partFile,
                ) { done, total, speed ->
                    onProgress(
                        ApkDownloadProgress(
                            downloadedBytes = done,
                            totalBytes = if (total > 0L) total else release.sizeBytes,
                            speedBytesPerSec = speed,
                            sourceLabel = label,
                        ),
                    )
                }
                if (release.sha256.isNotBlank() && !actualSha.equals(release.sha256, ignoreCase = true)) {
                    partFile.delete()
                    throw IOException("安装包 SHA-256 校验不一致，已丢弃")
                }
                if (targetApk.exists()) targetApk.delete()
                if (!partFile.renameTo(targetApk)) {
                    partFile.copyTo(targetApk, overwrite = true)
                    partFile.delete()
                }
                return@withContext targetApk
            } catch (e: Exception) {
                partFile.delete()
                if (e is kotlinx.coroutines.CancellationException) throw e
                lastError = e
            }
        }
        throw lastError ?: IOException("安装包下载失败")
    }

    /**
     * Launches the Android system package installer for a verified local APK via [FileProvider].
     */
    fun launchApkInstaller(context: Context, apkFile: File): InstallLaunchResult {
        if (!apkFile.isFile || apkFile.length() <= 0L) {
            return InstallLaunchResult.Failed("安装包不存在或已损坏")
        }
        if (!context.packageManager.canRequestPackageInstalls()) {
            return InstallLaunchResult.NeedsUnknownSourcesPermission
        }
        return runCatching {
            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                apkFile,
            )
            val intent = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(uri, "application/vnd.android.package-archive")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(intent)
            InstallLaunchResult.Launched
        }.getOrElse { e ->
            InstallLaunchResult.Failed(e.message ?: "无法调起系统安装器")
        }
    }

    fun createUnknownSourcesSettingsIntent(context: Context): Intent =
        Intent(
            Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
            Uri.parse("package:${context.packageName}"),
        ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)

    private fun sanitizeApkFileName(raw: String): String {
        val base = raw.substringAfterLast('/').replace(Regex("[^A-Za-z0-9._-]"), "_")
        return if (base.endsWith(".apk", ignoreCase = true)) base else "$base.apk"
    }

    private fun normalizeSha256(raw: String): String =
        raw.trim().removePrefix("sha256:").removePrefix("SHA256:").trim()

    private fun JsonObject.str(key: String): String =
        runCatching { this[key]?.jsonPrimitive?.content }.getOrNull()?.trim().orEmpty()

    private fun fetchText(
        urlStr: String,
        token: String = "",
        acceptHeader: String = "application/json",
    ): String {
        val conn = openConnectionFollowingRedirects(urlStr, token, acceptHeader)
        try {
            val code = conn.responseCode
            if (code !in 200..299) {
                throw IOException("HTTP $code")
            }
            return conn.inputStream.bufferedReader(StandardCharsets.UTF_8).use { it.readText() }
        } finally {
            conn.disconnect()
        }
    }

    private suspend fun downloadFileWithSha256(
        urlStr: String,
        token: String,
        dstPart: File,
        onProgress: (done: Long, total: Long, speedBytesPerSec: Long) -> Unit,
    ): String {
        val conn = openConnectionFollowingRedirects(urlStr, token, "*/*")
        try {
            val code = conn.responseCode
            if (code !in 200..299) {
                throw IOException("HTTP $code")
            }
            val total = conn.contentLengthLong
            val digest = MessageDigest.getInstance("SHA-256")
            val buf = ByteArray(64 * 1024)
            var done = 0L
            var lastTickNs = System.nanoTime()
            var lastTickBytes = 0L
            var speed = 0L

            conn.inputStream.use { input ->
                FileOutputStream(dstPart).use { output ->
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val n = input.read(buf)
                        if (n <= 0) break
                        output.write(buf, 0, n)
                        digest.update(buf, 0, n)
                        done += n

                        val now = System.nanoTime()
                        val elapsedNs = now - lastTickNs
                        if (elapsedNs >= 200_000_000L) {
                            speed = ((done - lastTickBytes) * 1_000_000_000L) / elapsedNs.coerceAtLeast(1L)
                            lastTickNs = now
                            lastTickBytes = done
                            onProgress(done, total, speed)
                        }
                    }
                    output.flush()
                }
            }
            onProgress(done, total, speed)
            return digest.digest().joinToString("") { "%02x".format(it) }
        } finally {
            conn.disconnect()
        }
    }

    private fun openConnectionFollowingRedirects(
        initialUrl: String,
        token: String,
        acceptHeader: String,
    ): HttpURLConnection {
        var current = initialUrl
        for (hop in 0..MAX_REDIRECTS) {
            val uri = URI(current)
            val conn = URL(current).openConnection() as HttpURLConnection
            conn.instanceFollowRedirects = false
            conn.connectTimeout = CONNECT_TIMEOUT_MS
            conn.readTimeout = READ_TIMEOUT_MS
            conn.requestMethod = "GET"
            conn.setRequestProperty("User-Agent", "MomoTranScript-Android/AppUpdater")
            conn.setRequestProperty("Accept", acceptHeader)
            if (token.isNotEmpty() && isModelScopeHost(uri.host)) {
                conn.setRequestProperty("Authorization", "Bearer $token")
            }
            val code = conn.responseCode
            if (code in listOf(301, 302, 303, 307, 308)) {
                val loc = conn.getHeaderField("Location")
                conn.disconnect()
                if (loc.isNullOrBlank()) throw IOException("重定向缺少 Location 头")
                current = uri.resolve(loc).toString()
                continue
            }
            return conn
        }
        throw IOException("重定向次数过多")
    }

    private fun isModelScopeHost(host: String?): Boolean {
        val h = host?.lowercase() ?: return false
        return h == "modelscope.cn" || h.endsWith(".modelscope.cn")
    }

    private fun computeSha256(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(64 * 1024)
        FileInputStream(file).use { input ->
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                digest.update(buf, 0, n)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }
}
