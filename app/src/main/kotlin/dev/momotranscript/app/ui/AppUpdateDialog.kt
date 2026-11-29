package dev.momotranscript.app.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import dev.momotranscript.app.BuildConfig
import dev.momotranscript.app.update.ApkDownloadProgress
import dev.momotranscript.app.update.AppReleaseInfo
import java.io.File

@Composable
fun AppUpdateDialog(
    release: AppReleaseInfo,
    isDownloading: Boolean,
    downloadProgress: ApkDownloadProgress?,
    downloadedApk: File?,
    needsInstallPermission: Boolean,
    errorMessage: String?,
    onStartDownload: () -> Unit,
    onCancelDownload: () -> Unit,
    onInstallNow: () -> Unit,
    onOpenInstallPermissionSettings: () -> Unit,
    onOpenReleaseWebPage: () -> Unit,
    onDismiss: () -> Unit,
) {
    AlertDialog(
        onDismissRequest = {
            if (!isDownloading) onDismiss()
        },
        shape = RoundedCornerShape(22.dp),
        title = {
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text(
                    text = "发现新版本 v${release.versionName}",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                )
                val sizeStr = if (release.sizeBytes > 0L) {
                    " · %.1f MB".format(release.sizeBytes / (1024f * 1024f))
                } else {
                    ""
                }
                Text(
                    text = "当前 v${BuildConfig.VERSION_NAME} → v${release.versionName}$sizeStr · ${release.sourceLabel}",
                    style = MaterialTheme.typography.labelSmall,
                    fontFamily = FontFamily.Monospace,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        },
        text = {
            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                if (release.releaseNotes.isNotBlank()) {
                    Surface(
                        color = MaterialTheme.colorScheme.surfaceContainer,
                        shape = RoundedCornerShape(14.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(
                            text = release.releaseNotes,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurface,
                            modifier = Modifier
                                .heightIn(max = 220.dp)
                                .verticalScroll(rememberScrollState())
                                .padding(12.dp),
                        )
                    }
                }

                if (isDownloading) {
                    val prog = downloadProgress
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        val doneMb = (prog?.downloadedBytes ?: 0L) / (1024f * 1024f)
                        val totalBytes = prog?.totalBytes ?: -1L
                        val speedStr = if ((prog?.speedBytesPerSec ?: 0L) > 0L) {
                            " · %.1f MB/s".format(prog!!.speedBytesPerSec / (1024f * 1024f))
                        } else {
                            ""
                        }
                        Text(
                            text = if (totalBytes > 0L) {
                                "${prog?.sourceLabel ?: "下载中"} · %.1f / %.1f MB$speedStr".format(
                                    doneMb,
                                    totalBytes / (1024f * 1024f),
                                )
                            } else {
                                "${prog?.sourceLabel ?: "连接更新源…"} · %.1f MB$speedStr".format(doneMb)
                            },
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.primary,
                        )
                        if (totalBytes > 0L && prog != null) {
                            LinearProgressIndicator(
                                progress = { (prog.downloadedBytes.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f) },
                                modifier = Modifier.fillMaxWidth(),
                            )
                        } else {
                            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        }
                    }
                } else if (downloadedApk != null) {
                    Surface(
                        color = MaterialTheme.colorScheme.secondaryContainer,
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Row(
                            modifier = Modifier.padding(10.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.CheckCircle,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onSecondaryContainer,
                                modifier = Modifier.size(18.dp),
                            )
                            Text(
                                text = if (needsInstallPermission) {
                                    "安装包已下载并校验通过，请先允许本应用「安装未知应用」权限后再点击继续安装。"
                                } else {
                                    "安装包已下载并校验通过，点击下方按钮即可调起系统安装器。"
                                },
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSecondaryContainer,
                            )
                        }
                    }
                }

                if (!errorMessage.isNullOrBlank()) {
                    Surface(
                        color = MaterialTheme.colorScheme.errorContainer,
                        shape = RoundedCornerShape(12.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(
                            text = errorMessage,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                            modifier = Modifier.padding(10.dp),
                        )
                    }
                }

                OutlinedButton(
                    onClick = onOpenReleaseWebPage,
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(12.dp),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                ) {
                    Text("在浏览器查看 Release 页面", style = MaterialTheme.typography.labelMedium)
                }
            }
        },
        confirmButton = {
            when {
                isDownloading -> {
                    FilledTonalButton(
                        onClick = onCancelDownload,
                        shape = RoundedCornerShape(12.dp),
                    ) {
                        Icon(Icons.Rounded.Close, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("取消下载")
                    }
                }
                downloadedApk != null && needsInstallPermission -> {
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        FilledTonalButton(
                            onClick = onOpenInstallPermissionSettings,
                            shape = RoundedCornerShape(12.dp),
                        ) {
                            Text("去授权")
                        }
                        Button(
                            onClick = onInstallNow,
                            shape = RoundedCornerShape(12.dp),
                        ) {
                            Text("继续安装")
                        }
                    }
                }
                downloadedApk != null -> {
                    Button(
                        onClick = onInstallNow,
                        shape = RoundedCornerShape(12.dp),
                    ) {
                        Text("立即安装")
                    }
                }
                else -> {
                    Button(
                        onClick = onStartDownload,
                        shape = RoundedCornerShape(12.dp),
                    ) {
                        Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("立即下载并更新")
                    }
                }
            }
        },
        dismissButton = {
            if (!isDownloading) {
                TextButton(onClick = onDismiss) {
                    Text("稍后再说")
                }
            }
        },
    )
}
