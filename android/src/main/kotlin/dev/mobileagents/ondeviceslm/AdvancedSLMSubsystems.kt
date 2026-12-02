package dev.mobileagents.ondeviceslm

data class ExtractedReasoningAndJSON(
    val reasoningTrace: String?,
    val repairedJSON: String
)

class GrammarConstrainedJSONRepair {
    fun extractAndRepair(rawStreamChunk: String): ExtractedReasoningAndJSON {
        var remaining = rawStreamChunk
        var reasoning: String? = null

        val startIdx = remaining.indexOf("<think>")
        val endIdx = remaining.indexOf("</think>")
        if (startIdx >= 0 && endIdx > startIdx) {
            reasoning = remaining.substring(startIdx + 7, endIdx).trim()
            remaining = remaining.substring(endIdx + 8).trim()
        }

        val repaired = StringBuilder(remaining.trim())
        var inString = false
        var escaped = false
        val stack = ArrayDeque<Char>()

        for (ch in repaired) {
            if (escaped) {
                escaped = false
                continue
            }
            if (ch == '\\' && inString) {
                escaped = true
                continue
            }
            if (ch == '"') {
                inString = !inString
                continue
            }
            if (!inString) {
                when (ch) {
                    '{' -> stack.addLast('}')
                    '[' -> stack.addLast(']')
                    '}', ']' -> if (stack.lastOrNull() == ch) stack.removeLast()
                }
            }
        }

        if (inString) repaired.append('"')
        while (stack.isNotEmpty()) {
            repaired.append(stack.removeLast())
        }

        return ExtractedReasoningAndJSON(reasoning, repaired.toString())
    }
}

data class ConversationTurnItem(
    val id: String,
    val role: String,
    val content: String,
    val tokenCount: Int,
    val isPinned: Boolean = false
)

data class CompactedContextResult(
    val retainedTurns: List<ConversationTurnItem>,
    val evictedCount: Int,
    val totalTokensAfterCompaction: Int,
    val summaryHeader: String?
)

class SLMContextWindowCompactor {
    fun compact(turns: List<ConversationTurnItem>, maxTokenBudget: Int): CompactedContextResult {
        val totalInitial = turns.sumOf { it.tokenCount }
        if (totalInitial <= maxTokenBudget) {
            return CompactedContextResult(turns, 0, totalInitial, null)
        }

        val pinned = turns.filter { it.isPinned }
        val unpinned = turns.filterNot { it.isPinned }
        var usedTokens = pinned.sumOf { it.tokenCount }
        val keptUnpinned = mutableListOf<ConversationTurnItem>()

        for (turn in unpinned.asReversed()) {
            if (usedTokens + turn.tokenCount <= maxTokenBudget) {
                keptUnpinned.add(0, turn)
                usedTokens += turn.tokenCount
            }
        }

        val evicted = unpinned.size - keptUnpinned.size
        val keptIds = (pinned + keptUnpinned).map { it.id }.toSet()
        val orderedRetained = turns.filter { keptIds.contains(it.id) }

        return CompactedContextResult(
            retainedTurns = orderedRetained,
            evictedCount = evicted,
            totalTokensAfterCompaction = usedTokens,
            summaryHeader = if (evicted > 0) "[Compacted $evicted older turns to fit $maxTokenBudget-token KV cache]" else null
        )
    }
}

data class EpisodicMemoryEntry(
    val id: String,
    val text: String,
    val tags: Set<String>,
    val recencyWeight: Double = 1.0
)

class OnDeviceEpisodicMemory {
    private val entries = mutableListOf<EpisodicMemoryEntry>()

    @Synchronized
    fun store(entry: EpisodicMemoryEntry) {
        entries.add(entry)
    }

    @Synchronized
    fun recallTopK(query: String, limit: Int = 3): List<EpisodicMemoryEntry> {
        val queryTokens = query.lowercase().split(Regex("[^a-z0-9]+")).filter { it.isNotBlank() }.toSet()
        return entries
            .map { entry ->
                val entryTokens = entry.text.lowercase().split(Regex("[^a-z0-9]+")).filter { it.isNotBlank() }.toSet() +
                        entry.tags.map { it.lowercase() }
                val overlap = queryTokens.intersect(entryTokens).size.toDouble()
                entry to (overlap * entry.recencyWeight)
            }
            .filter { it.second > 0.0 }
            .sortedByDescending { it.second }
            .take(limit)
            .map { it.first }
    }
}

enum class LoRAAdapterProfile(val adapterId: String) {
    CALENDAR_AND_PRODUCTIVITY_Q4("lora_productivity_q4"),
    CODE_AND_STRUCTURED_JSON_Q4("lora_json_tool_q4"),
    GENERAL_CONVERSATIONAL_Q4("lora_chat_q4")
}

class LoRAAdapterSelector {
    fun selectAdapter(prompt: String): LoRAAdapterProfile {
        val lower = prompt.lowercase()
        return when {
            "calendar" in lower || "meeting" in lower || "remind" in lower ->
                LoRAAdapterProfile.CALENDAR_AND_PRODUCTIVITY_Q4
            "json" in lower || "schema" in lower || "code" in lower ->
                LoRAAdapterProfile.CODE_AND_STRUCTURED_JSON_Q4
            else -> LoRAAdapterProfile.GENERAL_CONVERSATIONAL_Q4
        }
    }
}
