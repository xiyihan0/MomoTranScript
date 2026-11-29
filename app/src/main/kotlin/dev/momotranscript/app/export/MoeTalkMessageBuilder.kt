package dev.momotranscript.app.export

import dev.momotranscript.app.avatar.AvatarVisualMatch
import dev.momotranscript.app.avatar.InsertVisualMatch
import dev.momotranscript.app.nativecore.NativeAssembledMessage
import dev.momotranscript.app.nativecore.NativeDetectedElement
import dev.momotranscript.app.nativecore.WindowBox
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlin.math.abs

/**
 * Pure, JVM-testable helper for mapping transcribed messages (`bubble_left`, `bubble_right`,
 * `insert_image`, `narration`, `reply`, `bond`) into native MoeTalk `CHAT` items.
 *
 * Ensures wide left/right-aligned `CharFace` / `Emoji` / illustration boxes anchored under an
 * avatar or flush with a dialogue column are NEVER misclassified as centered protagonist
 * (`sCharacter = {no: "0", index: "1"}, isCenter = true`), and keeps `sCharacter` + `name`
 * consistent so MoeTalk's `isfirst()` (`MoeScript/CHAT.js`) merges standalone diffs seamlessly
 * with the speaker's dialogue bubbles.
 */
object MoeTalkMessageBuilder {

    data class SideSpeakerState(
        val no: String,
        val index: String,
        val name: String,
    )

    data class EmittedTurnKey(
        val type: String,
        val no: String,
        val index: String,
        val name: String,
        val isRight: Boolean,
        val isCenter: Boolean,
    )

    private val codeHeadRegex = Regex("^(CH|NP)(\\d+)(.*)$")

    /**
     * Normalizes an uppercase filesystem avatar stem (e.g. `NONOMI`, `NONOMI_BG`, `CH0092_BG`)
     * to MoeTalk's exact `Char.json` profile key (`nonomi`, `nonomi_BG`, `CH0092_BG`).
     *
     * MoeTalk's `loadhead()` uppercases filenames when loading `.webp`, but `isfirst()` in
     * `MoeScript/CHAT.js:405` compares `sCharacter.index` case-sensitively!
     */
    fun normalizeMoetalkHead(
        rawHead: String,
        headMap: Map<String, String> = emptyMap(),
    ): String {
        val trimmed = rawHead.trim()
        if (trimmed.isEmpty() || trimmed == "1" || trimmed.startsWith("custom-")) return trimmed
        headMap[trimmed]?.let { return it }
        headMap[trimmed.uppercase()]?.let { return it }

        val upper = trimmed.uppercase()
        var base = upper
        var suffix = ""
        for (suf in listOf("_L2D_2", "_L2D", "_BG")) {
            if (base.endsWith(suf)) {
                suffix = suf
                base = base.removeSuffix(suf)
                break
            }
        }
        val m = codeHeadRegex.matchEntire(base)
        return if (m != null) {
            m.groupValues[1] + m.groupValues[2] + m.groupValues[3].lowercase() + suffix
        } else {
            base.lowercase() + suffix
        }
    }

    /**
     * Returns an explicit `name` override ONLY when [speaker] differs from MoeTalk's native
     * default display name (`loadname(no)` in `MoeScript/CHAR.js`).
     *
     * Native MoeTalk messages omit `data.name` unless manually renamed, and `CHAT.js:412`
     * compares `toString(cur.name) != toString(prev.name)` strictly. Omitting default names
     * ensures newly inserted MoeTalk messages/CharFaces merge seamlessly with exported lines.
     */
    fun resolveExplicitOverrideName(
        speaker: String,
        scharNo: String,
        defaultNames: Map<String, String> = emptyMap(),
    ): String {
        val sp = speaker.trim()
        if (sp.isEmpty() || scharNo == "0") return ""
        if (scharNo.startsWith("custom-")) return ""
        val officialDefault = defaultNames[scharNo]?.trim()
        if (!officialDefault.isNullOrEmpty()) {
            return if (sp == officialDefault) "" else sp
        }
        // Fallback when running against a legacy catalog without `moetalk_default_names`:
        // official BLDA full names end with their default given name (e.g. "十六夜野宫" -> "野宫").
        if (sp == scharNo || (sp.length >= 2 && scharNo.endsWith(sp))) {
            return ""
        }
        return sp
    }

    /**
     * In MoeTalk (`CHAT.js:399-415`), `data.isFirst = true` means "FORCE show avatar even when
     * the previous message is the same character". Normal speaker changes show the avatar
     * automatically without `isFirst: true`; setting `isFirst: true` unnecessarily breaks merging
     * when a user later inserts a new CharFace above the message.
     */
    fun shouldForceIsFirst(
        isNewTurn: Boolean,
        isProtagonist: Boolean,
        isCenter: Boolean,
        scharNo: String,
        scharIndex: String,
        explicitName: String,
        isRight: Boolean,
        prevEmitted: EmittedTurnKey?,
    ): Boolean {
        if (!isNewTurn || isProtagonist || isCenter || scharNo == "0") return false
        val prev = prevEmitted ?: return false
        if (prev.isCenter || (prev.type != "chat" && prev.type != "image")) return false
        return prev.no == scharNo &&
            prev.index == scharIndex &&
            prev.name == explicitName &&
            prev.isRight == isRight
    }

    data class InsertPlacement(
        val scharNo: String,
        val scharIndex: String,
        val speakerName: String,
        val isFirst: Boolean,
        val isRight: Boolean,
        val isCenter: Boolean,
        val heads: JsonObject? = null,
        val updatesSideState: Boolean = false,
    )

    fun medianOrNull(values: List<Int>): Float? {
        if (values.isEmpty()) return null
        val sorted = values.sorted()
        val mid = sorted.size / 2
        return if (sorted.size % 2 == 1) {
            sorted[mid].toFloat()
        } else {
            (sorted[mid - 1] + sorted[mid]) / 2f
        }
    }

    /**
     * Finds the avatar element that genuinely anchors [insBox] (matching C++ `momoscript.cpp`
     * step 2b: same horizontal column alignment and no intervening narration/reply/same-side avatar).
     */
    fun findAnchoredAvatarForInsert(
        insBox: WindowBox,
        avatarElems: List<NativeDetectedElement>,
        insertElems: List<NativeDetectedElement>,
        resetY0s: List<Int>,
        imgW: Int,
        preferredIsRight: Boolean? = null,
    ): NativeDetectedElement? {
        if (avatarElems.isEmpty() || imgW <= 0) return null
        val sortedInserts = insertElems.sortedWith(compareBy({ it.box[1] }, { it.box[0] }))
        var best: NativeDetectedElement? = null
        var bestY0 = Int.MIN_VALUE

        for (av in avatarElems) {
            if (av.box.size != 4) continue
            val avLeft = (av.box[0] + av.box[2]) < imgW
            if (preferredIsRight != null && avLeft == preferredIsRight) continue

            val avY0 = av.box[1]
            if (insBox.y0 < avY0 - imgW * 0.035f) continue

            // Reject if an intervening narration/reply or another same-side avatar lies between av and insBox
            if (resetY0s.any { ry -> ry > avY0 && ry <= insBox.y0 }) continue
            val blockedBySameSideAv = avatarElems.any { other ->
                other.id != av.id &&
                    other.box.size == 4 &&
                    ((other.box[0] + other.box[2]) < imgW) == avLeft &&
                    other.box[1] > avY0 &&
                    other.box[1] <= insBox.y0
            }
            if (blockedBySameSideAv) continue

            // Extend anchorY1 across aligned insert_images between av and insBox
            var anchorY1 = av.box[3]
            for (cand in sortedInserts) {
                if (cand.box.size != 4) continue
                val cy0 = cand.box[1]
                if (cy0 > insBox.y0) break
                if (cy0 < avY0 - imgW * 0.035f || cy0 > anchorY1 + imgW * 0.12f) continue
                if (resetY0s.any { ry -> ry > avY0 && ry <= cy0 }) break
                val candAligned = if (avLeft) {
                    cand.box[0] >= av.box[0] - imgW * 0.025f && cand.box[0] <= av.box[2] + imgW * 0.18f
                } else {
                    cand.box[2] <= av.box[2] + imgW * 0.025f && cand.box[2] >= av.box[0] - imgW * 0.18f
                }
                if (candAligned && cand.box[3] > anchorY1) {
                    anchorY1 = cand.box[3]
                }
            }

            if (insBox.y0 > anchorY1 + imgW * 0.12f) continue
            val aligned = if (avLeft) {
                insBox.x0 >= av.box[0] - imgW * 0.025f && insBox.x0 <= av.box[2] + imgW * 0.18f
            } else {
                insBox.x1 <= av.box[2] + imgW * 0.025f && insBox.x1 >= av.box[0] - imgW * 0.18f
            }
            if (aligned && avY0 >= bestY0) {
                bestY0 = avY0
                best = av
            }
        }
        return best
    }

    /**
     * Resolves speaker ownership, alignment (`isCenter` / `isRight`), avatar display (`isFirst`),
     * and display `name` for an `insert_image` message so MoeTalk renders and merges it accurately.
     */
    fun resolveInsertPlacement(
        msg: NativeAssembledMessage,
        box: WindowBox?,
        imgW: Int,
        leftColX0: Float?,
        rightColX1: Float?,
        anchoredAvatar: NativeDetectedElement?,
        anchoredAvatarResolved: List<Pair<String, String>>,
        insVm: InsertVisualMatch?,
        lastLeftState: SideSpeakerState?,
        lastRightState: SideSpeakerState?,
        canonToLastName: Map<String, String>,
        nextSameSideSpeaker: String?,
        resolveOfficialFromSpeakerName: (String) -> Pair<String, String>?,
        resolveOfficialHeadForCanon: (String) -> String?,
        ensureCustomChar: (clusterKey: String, displayName: String, cropBox: WindowBox?) -> Pair<String, String>,
    ): InsertPlacement {
        // 1. Anchored directly to an avatar group or standalone speaker name (e.g. [Avatar+Name] -> [CharFace] -> [Bubble])
        if (anchoredAvatar != null || msg.speaker.isNotBlank()) {
            val isRight = if (anchoredAvatar != null) {
                (anchoredAvatar.box[0] + anchoredAvatar.box[2]) >= imgW
            } else {
                msg.isRight
            }
            val sidePrev = if (isRight) lastRightState else lastLeftState
            var headsObj: JsonObject? = null
            val scharPair: Pair<String, String> = if (anchoredAvatarResolved.isNotEmpty()) {
                if (anchoredAvatarResolved.size > 1 && msg.isFirstTurn && anchoredAvatar != null) {
                    val gw = (anchoredAvatar.box[2] - anchoredAvatar.box[0]).coerceAtLeast(1)
                    val gh = (anchoredAvatar.box[3] - anchoredAvatar.box[1]).coerceAtLeast(1)
                    headsObj = buildJsonObject {
                        put("direction", if (gh > gw * 1.35) "column" else "row")
                        put(
                            "list",
                            buildJsonArray {
                                for (k in 1 until anchoredAvatarResolved.size) {
                                    add(JsonPrimitive(anchoredAvatarResolved[k].second))
                                }
                            },
                        )
                    }
                }
                anchoredAvatarResolved[0]
            } else if (!msg.isFirstTurn && sidePrev != null) {
                sidePrev.no to sidePrev.index
            } else if (msg.speaker.isNotBlank()) {
                resolveOfficialFromSpeakerName(msg.speaker)
                    ?: ensureCustomChar(
                        "name:${msg.speaker}",
                        msg.speaker,
                        anchoredAvatar?.let { WindowBox(it.box[0], it.box[1], it.box[2], it.box[3]) },
                    )
            } else if (insVm != null && insVm.status == "matched" && insVm.kind == "charface" && insVm.character.isNotBlank()) {
                val head = resolveOfficialHeadForCanon(insVm.character)
                if (head != null) {
                    insVm.character to head
                } else {
                    ensureCustomChar(
                        "av:${anchoredAvatar?.id ?: "unknown"}",
                        "未知角色",
                        anchoredAvatar?.let { WindowBox(it.box[0], it.box[1], it.box[2], it.box[3]) },
                    )
                }
            } else {
                ensureCustomChar(
                    "av:${anchoredAvatar?.id ?: "unknown"}",
                    "未知角色",
                    anchoredAvatar?.let { WindowBox(it.box[0], it.box[1], it.box[2], it.box[3]) },
                )
            }

            val resolvedName = when {
                msg.speaker.isNotBlank() -> msg.speaker
                sidePrev != null && sidePrev.no == scharPair.first && sidePrev.name.isNotBlank() -> sidePrev.name
                !canonToLastName[scharPair.first].isNullOrBlank() -> canonToLastName[scharPair.first]!!
                !nextSameSideSpeaker.isNullOrBlank() -> nextSameSideSpeaker
                else -> ""
            }
            val isProtag = scharPair.first == "0"
            return InsertPlacement(
                scharNo = scharPair.first,
                scharIndex = scharPair.second,
                speakerName = if (isProtag) "" else resolvedName,
                isFirst = msg.isFirstTurn && !isProtag,
                isRight = isRight && !isProtag,
                isCenter = false,
                heads = if (isProtag) null else headsObj,
                updatesSideState = !isProtag,
            )
        }

        // 2. Unanchored insert_image: check bubble-column flush alignment before geometric center
        var isCenter = false
        var isRight = false
        if (box == null) {
            isCenter = true
        } else {
            val flushLeft = leftColX0 != null && abs(box.x0 - leftColX0) <= imgW * 0.04f
            val flushRight = rightColX1 != null && abs(box.x1 - rightColX1) <= imgW * 0.04f
            when {
                flushLeft && !flushRight -> {
                    isCenter = false
                    isRight = false
                }
                flushRight && !flushLeft -> {
                    isCenter = false
                    isRight = true
                }
                else -> {
                    val offset = (box.x0 + box.x1) - imgW
                    if (abs(offset) < imgW * 0.08f) {
                        isCenter = true
                    } else {
                        isRight = offset > 0
                    }
                }
            }
        }

        if (isCenter) {
            return InsertPlacement(
                scharNo = "0",
                scharIndex = "1",
                speakerName = "",
                isFirst = false,
                isRight = false,
                isCenter = true,
                updatesSideState = false,
            )
        }

        if (isRight) {
            val prev = lastRightState
            return if (prev != null && prev.no != "0") {
                InsertPlacement(
                    scharNo = prev.no,
                    scharIndex = prev.index,
                    speakerName = prev.name,
                    isFirst = false,
                    isRight = true,
                    isCenter = false,
                    updatesSideState = false,
                )
            } else {
                InsertPlacement(
                    scharNo = "0",
                    scharIndex = "1",
                    speakerName = "",
                    isFirst = false,
                    isRight = false,
                    isCenter = false,
                    updatesSideState = false,
                )
            }
        }

        // Left-side unanchored image (e.g. standalone CharFace / meme sent right after a character's bubble)
        if (insVm != null && insVm.status == "matched" && insVm.kind == "charface" && insVm.character.isNotBlank()) {
            val canon = insVm.character
            if (lastLeftState != null && lastLeftState.no == canon) {
                return InsertPlacement(
                    scharNo = lastLeftState.no,
                    scharIndex = lastLeftState.index,
                    speakerName = lastLeftState.name,
                    isFirst = false,
                    isRight = false,
                    isCenter = false,
                    updatesSideState = false,
                )
            }
            val head = resolveOfficialHeadForCanon(canon)
            if (head != null) {
                val matchedName = canonToLastName[canon]
                    ?.takeIf { it.isNotBlank() }
                    ?: nextSameSideSpeaker?.takeIf { it.isNotBlank() }
                    ?: ""
                return InsertPlacement(
                    scharNo = canon,
                    scharIndex = head,
                    speakerName = matchedName,
                    isFirst = false,
                    isRight = false,
                    isCenter = false,
                    updatesSideState = true,
                )
            }
        }

        if (lastLeftState != null && lastLeftState.no != "0") {
            return InsertPlacement(
                scharNo = lastLeftState.no,
                scharIndex = lastLeftState.index,
                speakerName = lastLeftState.name,
                isFirst = false,
                isRight = false,
                isCenter = false,
                updatesSideState = false,
            )
        }

        return InsertPlacement(
            scharNo = "0",
            scharIndex = "1",
            speakerName = "",
            isFirst = false,
            isRight = false,
            isCenter = false,
            updatesSideState = false,
        )
    }

    /**
     * Builds the final MoeTalk JSON object for an `insert_image` given resolved placement & asset refs.
     */
    fun buildImageMessageJson(
        placement: InsertPlacement,
        content: String,
        fileRef: String,
        note: String,
    ): JsonObject = buildJsonObject {
        put("type", "image")
        put("replyDepth", 0)
        put(
            "sCharacter",
            buildJsonObject {
                put("no", placement.scharNo)
                put("index", placement.scharIndex)
            },
        )
        put("content", content)
        put("file", fileRef)
        put("isFirst", placement.isFirst)
        put("isRight", placement.isRight)
        put("isCenter", placement.isCenter)
        if (placement.speakerName.isNotBlank() && !placement.isCenter && placement.scharNo != "0") {
            put("name", placement.speakerName)
        }
        if (placement.heads != null && !placement.isCenter) {
            put("heads", placement.heads)
        }
        if (note.isNotBlank()) {
            put("time", note)
        }
    }
}
