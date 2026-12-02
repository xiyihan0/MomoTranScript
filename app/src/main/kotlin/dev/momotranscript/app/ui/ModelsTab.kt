package dev.momotranscript.app.ui

import android.content.Intent
import android.net.Uri
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.KeyboardArrowUp
import androidx.compose.material.icons.rounded.List
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.Switch
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.momotranscript.app.BuildConfig
import dev.momotranscript.app.engine.OnnxTranscriptionEngine
import dev.momotranscript.app.model.ModelDownloadProgress
import dev.momotranscript.app.model.ModelPackSpec
import dev.momotranscript.app.model.ModelPackStatus
import dev.momotranscript.app.model.ModelScopeConfig
import dev.momotranscript.app.update.AppReleaseInfo

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelsTab(
    packStatuses: List<ModelPackStatus>,
    config: ModelScopeConfig,
    onSaveConfig: (ModelScopeConfig) -> Unit,
    backendMode: Int,
    onSelectBackendMode: (Int) -> Unit,
    excludeNearDuplicateNp: Boolean,
    onToggleExcludeNearDuplicateNp: (Boolean) -> Unit,
    downloadingPackId: String?,
    downloadProgress: ModelDownloadProgress?,
    downloadError: String?,
    isImportingLocal: Boolean,
    isJobRunning: Boolean,
    packInspectNote: String,
    coreVersion: String,
    availableUpdate: AppReleaseInfo?,
    isCheckingUpdate: Boolean,
    updateStatusNote: String?,
    onCheckUpdate: () -> Unit,
    onOpenUpdateDialog: () -> Unit,
    onDownloadPack: (ModelPackSpec) -> Unit,
    onCancelDownload: () -> Unit,
    onDeletePack: (ModelPackSpec) -> Unit,
    onImportLocalFolder: () -> Unit,
    onRefresh: () -> Unit,
) {
    val context = LocalContext.current
    fun openExternalUrl(url: String) {
        runCatching {
            context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
        }
    }

    var expandAdvanced by remember { mutableStateOf(false) }
    var repoInput by remember(config.repoId) { mutableStateOf(config.repoId) }
    var revInput by remember(config.revision) { mutableStateOf(config.revision) }
    var prefixInput by remember(config.pathPrefix) { mutableStateOf(config.pathPrefix) }
    var tokenInput by remember(config.accessToken) { mutableStateOf(config.accessToken) }

    val installedMiB = packStatuses.sumOf { it.installedBytes }.toDouble() / (1024.0 * 1024.0)
    val readyCount = packStatuses.count { it.isReady }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        // 1. Compact summary & local import bar
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween,
        ) {
            Text(
                text = "已就绪 $readyCount/${packStatuses.size} · ${"%.1f".format(installedMiB)} MB",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(
                    onClick = onImportLocalFolder,
                    enabled = !isImportingLocal && downloadingPackId == null && !isJobRunning,
                    shape = RoundedCornerShape(10.dp),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Icon(Icons.Rounded.List, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text(
                        text = if (isImportingLocal) "导入中…" else "导入本地",
                        style = MaterialTheme.typography.labelSmall,
                        maxLines = 1,
                    )
                }
                OutlinedButton(
                    onClick = onRefresh,
                    enabled = downloadingPackId == null,
                    shape = RoundedCornerShape(10.dp),
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("刷新", style = MaterialTheme.typography.labelSmall, maxLines = 1)
                }
            }
        }

        if (isImportingLocal) {
            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
        }

        downloadError?.let { err ->
            Surface(
                color = MaterialTheme.colorScheme.errorContainer,
                shape = RoundedCornerShape(14.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(
                    text = err,
                    color = MaterialTheme.colorScheme.onErrorContainer,
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(12.dp),
                )
            }
        }

        // 2. Modular pack cards
        packStatuses.forEach { st ->
            val isThisDownloading = downloadingPackId == st.spec.id
            val anyDownloading = downloadingPackId != null

            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(18.dp),
                colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
                border = BorderStroke(
                    width = 1.dp,
                    color = if (st.isReady) MaterialTheme.colorScheme.secondary.copy(alpha = 0.35f)
                    else MaterialTheme.colorScheme.outlineVariant,
                ),
            ) {
                Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            Text(
                                text = st.spec.title,
                                style = MaterialTheme.typography.titleSmall,
                                fontWeight = FontWeight.SemiBold,
                            )
                            Text(
                                text = "${st.spec.subtitle} · ${"%.0f".format(st.spec.approxTotalMiB)} MB",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        Spacer(Modifier.width(8.dp))
                        StatusBadge(
                            ready = st.isReady,
                            text = if (st.isReady) "已就绪" else "${st.installedFiles}/${st.totalFiles}",
                        )
                    }

                    if (isThisDownloading && downloadProgress != null) {
                        val prog = downloadProgress
                        val frac = if (prog.totalBytes > 0L) {
                            (prog.downloadedBytes.toFloat() / prog.totalBytes.toFloat()).coerceIn(0f, 1f)
                        } else {
                            null
                        }
                        if (frac != null) {
                            LinearProgressIndicator(progress = { frac }, modifier = Modifier.fillMaxWidth())
                        } else {
                            LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        }
                        val doneMb = prog.downloadedBytes / (1024.0 * 1024.0)
                        val totalMb = prog.totalBytes / (1024.0 * 1024.0)
                        val spdMb = prog.speedBytesPerSec / (1024.0 * 1024.0)
                        val sizeText = if (prog.totalBytes > 0) {
                            "${"%.1f".format(doneMb)}/${"%.1f".format(totalMb)} MB"
                        } else {
                            "${"%.1f".format(doneMb)} MB"
                        }
                        Text(
                            text = "[${prog.fileIndex}/${prog.fileCount}] $sizeText · ${"%.1f".format(spdMb)} MB/s",
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.primary,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        if (isThisDownloading) {
                            OutlinedButton(
                                onClick = onCancelDownload,
                                modifier = Modifier.weight(1f),
                                shape = RoundedCornerShape(12.dp),
                            ) {
                                Icon(Icons.Rounded.Close, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("取消")
                            }
                        } else if (!st.isReady) {
                            Button(
                                onClick = { onDownloadPack(st.spec) },
                                enabled = !anyDownloading && !isJobRunning,
                                modifier = Modifier.weight(1f),
                                shape = RoundedCornerShape(12.dp),
                            ) {
                                Icon(Icons.Rounded.Add, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("下载")
                            }
                        } else {
                            FilledTonalButton(
                                onClick = { onDownloadPack(st.spec) },
                                enabled = !anyDownloading && !isJobRunning,
                                modifier = Modifier.weight(1f),
                                shape = RoundedCornerShape(12.dp),
                            ) {
                                Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                                Spacer(Modifier.width(6.dp))
                                Text("检查更新")
                            }
                            IconButton(
                                onClick = { onDeletePack(st.spec) },
                                enabled = !anyDownloading && !isJobRunning,
                            ) {
                                Icon(
                                    imageVector = Icons.Rounded.Delete,
                                    contentDescription = "删除模型包",
                                    tint = MaterialTheme.colorScheme.error,
                                )
                            }
                        }
                    }
                }
            }
        }

        // 3. Collapsible Advanced Settings (inference backend, ModelScope repo, engine diagnostics)
        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(18.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable { expandAdvanced = !expandAdvanced },
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Icon(
                            imageVector = Icons.Rounded.Settings,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(20.dp),
                        )
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = "高级设置",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }
                    Icon(
                        imageVector = if (expandAdvanced) Icons.Rounded.KeyboardArrowUp else Icons.Rounded.KeyboardArrowDown,
                        contentDescription = "展开高级设置",
                    )
                }

                AnimatedVisibility(visible = expandAdvanced) {
                    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)

                        Text(
                            text = "推理后端",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Medium,
                        )
                        val backendOptions = listOf(
                            OnnxTranscriptionEngine.BACKEND_AUTO_GPU_CPU to "自动",
                            OnnxTranscriptionEngine.BACKEND_OPENCL_ALL to "OpenCL",
                            OnnxTranscriptionEngine.BACKEND_VULKAN_ALL to "Vulkan",
                            OnnxTranscriptionEngine.BACKEND_CPU_FP16 to "CPU",
                        )
                        SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                            backendOptions.forEachIndexed { idx, (modeVal, label) ->
                                SegmentedButton(
                                    selected = backendMode == modeVal,
                                    onClick = { onSelectBackendMode(modeVal) },
                                    enabled = !isJobRunning,
                                    shape = SegmentedButtonDefaults.itemShape(index = idx, count = backendOptions.size),
                                    icon = {},
                                ) {
                                    Text(label, maxLines = 1, softWrap = false, style = MaterialTheme.typography.labelMedium)
                                }
                            }
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "屏蔽极近亲剧情皮",
                                    style = MaterialTheme.typography.bodyMedium,
                                    fontWeight = FontWeight.Medium,
                                )
                                Text(
                                    text = "如战损白子等与原皮几乎一致的变体",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            Spacer(Modifier.width(8.dp))
                            Switch(
                                checked = excludeNearDuplicateNp,
                                onCheckedChange = onToggleExcludeNearDuplicateNp,
                                enabled = !isJobRunning,
                            )
                        }

                        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)

                        Text(
                            text = "模型源",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.Medium,
                        )
                        OutlinedTextField(
                            value = repoInput,
                            onValueChange = { repoInput = it },
                            label = { Text("ModelScope 仓库") },
                            singleLine = true,
                            modifier = Modifier.fillMaxWidth(),
                        )
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            OutlinedTextField(
                                value = revInput,
                                onValueChange = { revInput = it },
                                label = { Text("分支") },
                                singleLine = true,
                                modifier = Modifier.weight(1f),
                            )
                            OutlinedTextField(
                                value = prefixInput,
                                onValueChange = { prefixInput = it },
                                label = { Text("子目录") },
                                singleLine = true,
                                modifier = Modifier.weight(1f),
                            )
                        }
                        OutlinedTextField(
                            value = tokenInput,
                            onValueChange = { tokenInput = it },
                            label = { Text("Token（可选）") },
                            singleLine = true,
                            visualTransformation = PasswordVisualTransformation(),
                            modifier = Modifier.fillMaxWidth(),
                        )
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.End,
                        ) {
                            FilledTonalButton(
                                onClick = {
                                    onSaveConfig(
                                        ModelScopeConfig(
                                            repoId = repoInput.trim().ifEmpty { ModelScopeConfig.DEFAULT_REPO_ID },
                                            revision = revInput.trim().ifEmpty { ModelScopeConfig.DEFAULT_REVISION },
                                            pathPrefix = prefixInput.trim(),
                                            accessToken = tokenInput.trim(),
                                        ),
                                    )
                                },
                            ) {
                                Text("保存")
                            }
                        }

                        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)

                        Text(
                            text = coreVersion,
                            style = MaterialTheme.typography.labelSmall,
                            fontFamily = FontFamily.Monospace,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        if (packInspectNote.isNotEmpty()) {
                            Text(
                                text = "AVIFS: $packInspectNote",
                                style = MaterialTheme.typography.labelSmall,
                                fontFamily = FontFamily.Monospace,
                                color = MaterialTheme.colorScheme.secondary,
                            )
                        }
                    }
                }
            }
        }

        // 4. Version, update & MIIT compliance footer
        Surface(
            color = MaterialTheme.colorScheme.surfaceContainer,
            shape = RoundedCornerShape(16.dp),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            text = "MomoTranScript v${BuildConfig.VERSION_NAME}",
                            style = MaterialTheme.typography.labelMedium,
                            fontWeight = FontWeight.SemiBold,
                        )
                        if (!updateStatusNote.isNullOrBlank()) {
                            Text(
                                text = updateStatusNote,
                                style = MaterialTheme.typography.labelSmall,
                                color = if (availableUpdate != null) {
                                    MaterialTheme.colorScheme.primary
                                } else {
                                    MaterialTheme.colorScheme.onSurfaceVariant
                                },
                            )
                        }
                    }
                    Spacer(Modifier.width(8.dp))
                    if (availableUpdate != null) {
                        Button(
                            onClick = onOpenUpdateDialog,
                            shape = RoundedCornerShape(10.dp),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                        ) {
                            Text(
                                text = "更新 v${availableUpdate.versionName}",
                                style = MaterialTheme.typography.labelSmall,
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                    } else {
                        FilledTonalButton(
                            onClick = onCheckUpdate,
                            enabled = !isCheckingUpdate,
                            shape = RoundedCornerShape(10.dp),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                        ) {
                            Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(14.dp))
                            Spacer(Modifier.width(4.dp))
                            Text(
                                text = if (isCheckingUpdate) "检查中…" else "检查更新",
                                style = MaterialTheme.typography.labelSmall,
                            )
                        }
                    }
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    OutlinedButton(
                        onClick = { openExternalUrl(BuildConfig.PRIVACY_POLICY_URL) },
                        modifier = Modifier.weight(1f),
                        shape = RoundedCornerShape(10.dp),
                        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 4.dp),
                    ) {
                        Text("隐私政策", style = MaterialTheme.typography.labelSmall, maxLines = 1)
                    }
                    OutlinedButton(
                        onClick = { openExternalUrl(BuildConfig.USER_AGREEMENT_URL) },
                        modifier = Modifier.weight(1f),
                        shape = RoundedCornerShape(10.dp),
                        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 4.dp),
                    ) {
                        Text("用户协议", style = MaterialTheme.typography.labelSmall, maxLines = 1)
                    }
                    OutlinedButton(
                        onClick = { openExternalUrl(BuildConfig.HOMEPAGE_URL) },
                        modifier = Modifier.weight(1f),
                        shape = RoundedCornerShape(10.dp),
                        contentPadding = PaddingValues(horizontal = 6.dp, vertical = 4.dp),
                    ) {
                        Text("应用主页", style = MaterialTheme.typography.labelSmall, maxLines = 1)
                    }
                }

                val filingNumber = BuildConfig.APP_ICP_NUMBER.ifBlank { BuildConfig.SITE_ICP_NUMBER }
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = filingNumber,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.primary,
                        modifier = Modifier.clickable { openExternalUrl("https://beian.miit.gov.cn/") },
                    )
                    Text(
                        text = BuildConfig.CONTACT_EMAIL,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
        Spacer(Modifier.height(12.dp))
    }
}

@Composable
private fun StatusBadge(ready: Boolean, text: String) {
    val bg = if (ready) Color(0xFFE6F6EC) else MaterialTheme.colorScheme.primaryContainer
    val fg = if (ready) Color(0xFF1B7A43) else MaterialTheme.colorScheme.onPrimaryContainer
    Surface(
        color = bg,
        shape = RoundedCornerShape(999.dp),
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            if (ready) {
                Icon(
                    imageVector = Icons.Rounded.CheckCircle,
                    contentDescription = null,
                    tint = fg,
                    modifier = Modifier.size(14.dp),
                )
            }
            Text(
                text = text,
                style = MaterialTheme.typography.labelSmall,
                fontWeight = FontWeight.SemiBold,
                color = fg,
            )
        }
    }
}
