package dev.momotranscript.app.export

import dev.momotranscript.app.avatar.InsertVisualMatch
import dev.momotranscript.app.nativecore.NativeAssembledMessage
import dev.momotranscript.app.nativecore.NativeDetectedElement
import dev.momotranscript.app.nativecore.WindowBox
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MoeTalkMessageBuilderTest {

    private fun stubEnsureCustom(key: String, name: String, @Suppress("UNUSED_PARAMETER") box: WindowBox?): Pair<String, String> =
        "custom:$key" to "custom:$key"

    @Test
    fun wideAnchoredLeftCharFaceIsNotMisclassifiedAsCenteredProtagonist() {
        // Reproduces 阿村36-39.pdf layout: page width=443, avatar at x=[16,74],
        // wide CharFace at x=[86,349] whose midpoint (217.5) is within 8% of imgW/2 (221.5).
        val imgW = 443
        val avatar = NativeDetectedElement(id = "av_1", classId = 0, score = 0.98f, box = listOf(16, 400, 74, 458))
        val insElem = NativeDetectedElement(id = "img_1", classId = 5, score = 0.97f, box = listOf(86, 430, 349, 695))
        val insBox = WindowBox(86, 430, 349, 695)
        val msg = NativeAssembledMessage(
            kind = "insert_image",
            speaker = "野宫",
            isRight = false,
            isFirstTurn = true,
            content = "",
            note = "",
            box = listOf(86, 430, 349, 695),
        )

        val anchored = MoeTalkMessageBuilder.findAnchoredAvatarForInsert(
            insBox = insBox,
            avatarElems = listOf(avatar),
            insertElems = listOf(insElem),
            resetY0s = emptyList(),
            imgW = imgW,
            preferredIsRight = false,
        )
        assertNotNull(anchored)
        assertEquals("av_1", anchored!!.id)

        val placement = MoeTalkMessageBuilder.resolveInsertPlacement(
            msg = msg,
            box = insBox,
            imgW = imgW,
            leftColX0 = 86f,
            rightColX1 = 428f,
            anchoredAvatar = anchored,
            anchoredAvatarResolved = listOf("十六夜野宫" to "NONOMI"),
            insVm = InsertVisualMatch(
                kind = "charface",
                status = "matched",
                character = "十六夜野宫",
                expressionId = "CFID_4/CharID_224/9",
                source = "moetalk:CharFace",
                confidence = 0.95f,
            ),
            lastLeftState = null,
            lastRightState = null,
            canonToLastName = emptyMap(),
            nextSameSideSpeaker = "野宫",
            resolveOfficialFromSpeakerName = { null },
            resolveOfficialHeadForCanon = { if (it == "十六夜野宫") "NONOMI" else null },
            ensureCustomChar = ::stubEnsureCustom,
        )

        assertEquals("十六夜野宫", placement.scharNo)
        assertEquals("NONOMI", placement.scharIndex)
        assertEquals("野宫", placement.speakerName)
        assertTrue(placement.isFirst)
        assertFalse(placement.isCenter)
        assertFalse(placement.isRight)
        assertTrue(placement.updatesSideState)

        val json = MoeTalkMessageBuilder.buildImageMessageJson(
            placement = placement,
            content = "CharFace",
            fileRef = "GameData/BLDA/CharFace/CFID_4/CharID_224/9.webp",
            note = "",
        )
        assertEquals("十六夜野宫", json["sCharacter"]!!.jsonObject["no"]!!.jsonPrimitive.content)
        assertEquals("NONOMI", json["sCharacter"]!!.jsonObject["index"]!!.jsonPrimitive.content)
        assertEquals("野宫", json["name"]!!.jsonPrimitive.content)
        assertTrue(json["isFirst"]!!.jsonPrimitive.boolean)
        assertFalse(json["isCenter"]!!.jsonPrimitive.boolean)
    }

    @Test
    fun standaloneWideCharFaceAfterBubbleMergesWithSameCharacterAndName() {
        // Reproduces [野宫 chat ("……")] -> [standalone wide left-aligned image] with no new avatar.
        val imgW = 443
        val insBox = WindowBox(86, 900, 349, 1165) // centered by geometry, but flush with leftColX0=86!
        val msg = NativeAssembledMessage(
            kind = "insert_image",
            speaker = "",
            isRight = false,
            isFirstTurn = false,
            content = "",
            note = "",
            box = listOf(86, 900, 349, 1165),
        )

        val placement = MoeTalkMessageBuilder.resolveInsertPlacement(
            msg = msg,
            box = insBox,
            imgW = imgW,
            leftColX0 = 86f,
            rightColX1 = 428f,
            anchoredAvatar = null,
            anchoredAvatarResolved = emptyList(),
            insVm = null, // even an unmatched meme/custom image should merge with 野宫!
            lastLeftState = MoeTalkMessageBuilder.SideSpeakerState("十六夜野宫", "NONOMI", "野宫"),
            lastRightState = null,
            canonToLastName = mapOf("十六夜野宫" to "野宫"),
            nextSameSideSpeaker = null,
            resolveOfficialFromSpeakerName = { null },
            resolveOfficialHeadForCanon = { null },
            ensureCustomChar = ::stubEnsureCustom,
        )

        assertEquals("十六夜野宫", placement.scharNo)
        assertEquals("NONOMI", placement.scharIndex)
        assertEquals("野宫", placement.speakerName)
        assertFalse(placement.isCenter)
        assertFalse(placement.isFirst)
        assertFalse(placement.isRight)
    }

    @Test
    fun unanchoredCharFaceForAnotherCharacterKeepsCachedNameForMoeTalkMerge() {
        val imgW = 443
        val insBox = WindowBox(88, 1200, 348, 1460)
        val msg = NativeAssembledMessage(
            kind = "insert_image",
            speaker = "",
            isRight = false,
            isFirstTurn = false,
            content = "",
            note = "",
            box = listOf(88, 1200, 348, 1460),
        )

        val placement = MoeTalkMessageBuilder.resolveInsertPlacement(
            msg = msg,
            box = insBox,
            imgW = imgW,
            leftColX0 = 86f,
            rightColX1 = 428f,
            anchoredAvatar = null,
            anchoredAvatarResolved = emptyList(),
            insVm = InsertVisualMatch(
                kind = "charface",
                status = "matched",
                character = "黑见芹香",
                expressionId = "CFID_4/CharID_230/1",
                source = "moetalk:CharFace",
                confidence = 0.91f,
            ),
            lastLeftState = MoeTalkMessageBuilder.SideSpeakerState("砂狼白子", "SHIROKO", "白子"),
            lastRightState = null,
            canonToLastName = mapOf("黑见芹香" to "芹香"),
            nextSameSideSpeaker = "芹香",
            resolveOfficialFromSpeakerName = { null },
            resolveOfficialHeadForCanon = { if (it == "黑见芹香") "SERIKA" else null },
            ensureCustomChar = ::stubEnsureCustom,
        )

        assertEquals("黑见芹香", placement.scharNo)
        assertEquals("SERIKA", placement.scharIndex)
        assertEquals("芹香", placement.speakerName)
        assertFalse(placement.isCenter)
        assertTrue(placement.updatesSideState)
    }

    @Test
    fun genuinelyCenteredIllustrationRemainsCentered() {
        val imgW = 500
        // Centered box x=[120, 380], not flush with leftColX0=90 or rightColX1=480, no avatar anchor
        val insBox = WindowBox(120, 600, 380, 900)
        val msg = NativeAssembledMessage(
            kind = "insert_image",
            speaker = "",
            isRight = false,
            isFirstTurn = false,
            content = "",
            note = "",
            box = listOf(120, 600, 380, 900),
        )

        val placement = MoeTalkMessageBuilder.resolveInsertPlacement(
            msg = msg,
            box = insBox,
            imgW = imgW,
            leftColX0 = 90f,
            rightColX1 = 480f,
            anchoredAvatar = null,
            anchoredAvatarResolved = emptyList(),
            insVm = null,
            lastLeftState = MoeTalkMessageBuilder.SideSpeakerState("十六夜野宫", "NONOMI", "野宫"),
            lastRightState = null,
            canonToLastName = emptyMap(),
            nextSameSideSpeaker = null,
            resolveOfficialFromSpeakerName = { null },
            resolveOfficialHeadForCanon = { null },
            ensureCustomChar = ::stubEnsureCustom,
        )

        assertTrue(placement.isCenter)
        assertEquals("0", placement.scharNo)
        assertEquals("1", placement.scharIndex)
        assertEquals("", placement.speakerName)
    }

    @Test
    fun interveningNarrationBlocksStaleAvatarAnchor() {
        val imgW = 443
        val avatar = NativeDetectedElement(id = "av_1", classId = 0, score = 0.98f, box = listOf(16, 400, 74, 458))
        val insBox = WindowBox(86, 490, 349, 750)
        val anchored = MoeTalkMessageBuilder.findAnchoredAvatarForInsert(
            insBox = insBox,
            avatarElems = listOf(avatar),
            insertElems = emptyList(),
            resetY0s = listOf(470), // narration between avatar (400) and image (490)
            imgW = imgW,
            preferredIsRight = false,
        )
        assertNull(anchored)
    }

    @Test
    fun normalizesMoetalkHeadCasingToMatchNativeCharJson() {
        val exactMap = mapOf(
            "NONOMI" to "nonomi",
            "CH0144_NOHELMET_BG" to "CH0144_NOHELMET_BG",
            "SENSEI" to "SENSEI",
            "YUSTINA_SR1" to "Yustina_SR1",
        )
        assertEquals("nonomi", MoeTalkMessageBuilder.normalizeMoetalkHead("NONOMI", exactMap))
        assertEquals("CH0144_NOHELMET_BG", MoeTalkMessageBuilder.normalizeMoetalkHead("CH0144_NOHELMET_BG", exactMap))
        assertEquals("SENSEI", MoeTalkMessageBuilder.normalizeMoetalkHead("SENSEI", exactMap))
        assertEquals("Yustina_SR1", MoeTalkMessageBuilder.normalizeMoetalkHead("YUSTINA_SR1", exactMap))

        // Fallback rule (even when running on an older catalog without moetalk_head_map)
        assertEquals("nonomi", MoeTalkMessageBuilder.normalizeMoetalkHead("NONOMI"))
        assertEquals("nonomi_BG", MoeTalkMessageBuilder.normalizeMoetalkHead("NONOMI_BG"))
        assertEquals("shiroko_L2D_2", MoeTalkMessageBuilder.normalizeMoetalkHead("SHIROKO_L2D_2"))
        assertEquals("CH0092_BG", MoeTalkMessageBuilder.normalizeMoetalkHead("CH0092_BG"))
        assertEquals("NP0044_BG", MoeTalkMessageBuilder.normalizeMoetalkHead("NP0044_BG"))
        assertEquals("custom-0001", MoeTalkMessageBuilder.normalizeMoetalkHead("custom-0001"))
    }

    @Test
    fun omitsDefaultOfficialNameAndKeepsCustomRename() {
        val defaultNames = mapOf("十六夜野宫" to "野宫", "黑见芹香" to "芹香")
        // Default display name -> omitted so newly inserted native MoeTalk messages merge!
        assertEquals("", MoeTalkMessageBuilder.resolveExplicitOverrideName("野宫", "十六夜野宫", defaultNames))
        assertEquals("", MoeTalkMessageBuilder.resolveExplicitOverrideName("野宫", "十六夜野宫")) // fallback suffix rule
        // Renamed speaker in fanfic -> preserved as explicit name override
        assertEquals("野宫前辈", MoeTalkMessageBuilder.resolveExplicitOverrideName("野宫前辈", "十六夜野宫", defaultNames))
        // Custom char already carries display name in TEMP.CHAR
        assertEquals("", MoeTalkMessageBuilder.resolveExplicitOverrideName("路人甲", "custom-0001", defaultNames))
    }

    @Test
    fun forcesIsFirstOnlyOnSameCharacterConsecutiveBreak() {
        val sensei = MoeTalkMessageBuilder.EmittedTurnKey("chat", "0", "1", "", false, false)
        val nonomi = MoeTalkMessageBuilder.EmittedTurnKey("chat", "十六夜野宫", "nonomi", "", false, false)

        // Switching from Sensei -> Nonomi: MoeTalk auto-shows avatar, so do NOT force isFirst=true
        // (allows a user to insert a new Nonomi CharFace above and merge cleanly!)
        assertFalse(
            MoeTalkMessageBuilder.shouldForceIsFirst(
                isNewTurn = true,
                isProtagonist = false,
                isCenter = false,
                scharNo = "十六夜野宫",
                scharIndex = "nonomi",
                explicitName = "",
                isRight = false,
                prevEmitted = sensei,
            ),
        )

        // Same character Nonomi -> Nonomi with an explicit new avatar in screenshot: force isFirst=true
        assertTrue(
            MoeTalkMessageBuilder.shouldForceIsFirst(
                isNewTurn = true,
                isProtagonist = false,
                isCenter = false,
                scharNo = "十六夜野宫",
                scharIndex = "nonomi",
                explicitName = "",
                isRight = false,
                prevEmitted = nonomi,
            ),
        )
    }
}
