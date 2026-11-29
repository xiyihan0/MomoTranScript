package dev.momotranscript.app.update

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AppUpdaterTest {

    @Test
    fun semVerComparisonHandlesTagsAndPatchUpdates() {
        assertTrue(AppUpdater.compareSemVer("0.6.9", "0.6.8") > 0)
        assertTrue(AppUpdater.compareSemVer("v0.7.0", "0.6.9") > 0)
        assertTrue(AppUpdater.compareSemVer("0.6.10", "0.6.9") > 0)
        assertEquals(0, AppUpdater.compareSemVer("v0.6.9", "0.6.9"))
        assertTrue(AppUpdater.compareSemVer("0.6.8", "0.6.9") < 0)
    }

    @Test
    fun parsesModelScopeManifestAndComparesVersionCode() {
        val json = """
            {
              "versionCode": 27,
              "versionName": "0.6.9",
              "tag": "v0.6.9",
              "apkFileName": "MomoTranScript-0.6.9-arm64-release.apk",
              "apkUrl": "https://www.modelscope.cn/models/xiyihan/momotranscript-models/resolve/master/releases/MomoTranScript-0.6.9-arm64-release.apk",
              "fallbackApkUrl": "https://github.com/xiyihan0/MomoTranScript/releases/download/v0.6.9/MomoTranScript-0.6.9-arm64-release.apk",
              "sha256": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
              "sizeBytes": 13900000,
              "releaseNotes": "- 修复差分归属与头像合并\n- 新增 App 内更新"
            }
        """.trimIndent()

        val info = AppUpdater.parseModelScopeManifest(json)
        assertNotNull(info)
        info!!
        assertEquals(27, info.versionCode)
        assertEquals("0.6.9", info.versionName)
        assertEquals("v0.6.9", info.tag)
        assertEquals("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", info.sha256)
        assertEquals(13900000L, info.sizeBytes)
        assertTrue(AppUpdater.isNewerRelease(info, "0.6.8", 26))
        assertTrue(AppUpdater.isNewerRelease(info, "0.6.9", 26))
        assertFalse(AppUpdater.isNewerRelease(info, "0.6.9", 27))
        assertFalse(AppUpdater.isNewerRelease(info, "0.7.0", 28))
    }

    @Test
    fun parsesGitHubLatestReleaseAndPrefersArm64Apk() {
        val json = """
            {
              "tag_name": "v0.6.9",
              "html_url": "https://github.com/xiyihan0/MomoTranScript/releases/tag/v0.6.9",
              "published_at": "2026-11-29T08:00:00Z",
              "body": "修复 MoeTalk 导出与新增应用内更新",
              "assets": [
                {
                  "name": "MomoTranScript-0.6.9-x86_64-release.apk",
                  "size": 14000000,
                  "browser_download_url": "https://example.com/x86.apk"
                },
                {
                  "name": "MomoTranScript-0.6.9-arm64-release.apk",
                  "size": 13855440,
                  "digest": "sha256:7b234dc8a8375727b6f1d2825c8ddc4402f0f2afe1160a2ba432b1f52e5153dd",
                  "browser_download_url": "https://github.com/xiyihan0/MomoTranScript/releases/download/v0.6.9/MomoTranScript-0.6.9-arm64-release.apk"
                }
              ]
            }
        """.trimIndent()

        val info = AppUpdater.parseGitHubLatestRelease(json)
        assertNotNull(info)
        info!!
        assertEquals("0.6.9", info.versionName)
        assertEquals("MomoTranScript-0.6.9-arm64-release.apk", info.apkFileName)
        assertEquals("7b234dc8a8375727b6f1d2825c8ddc4402f0f2afe1160a2ba432b1f52e5153dd", info.sha256)
        assertTrue(info.fallbackApkUrl.contains("modelscope.cn"))
        assertTrue(AppUpdater.isNewerRelease(info, "0.6.8", 26))
        assertFalse(AppUpdater.isNewerRelease(info, "0.6.9", 27))
    }
}
