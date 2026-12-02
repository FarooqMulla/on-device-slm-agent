import Foundation

// MARK: - 1. Grammar-Constrained Streaming JSON Repair & <think> Extractor

public struct ExtractedReasoningAndJSON: Sendable, Equatable {
    public let reasoningTrace: String?
    public let repairedJSON: String
}

public struct GrammarConstrainedJSONRepair: Sendable {
    public init() {}

    /// Extracts `<think>...</think>` blocks and repairs truncated/partial JSON emitted by streaming 3B SLMs.
    public func extractAndRepair(_ rawStreamChunk: String) -> ExtractedReasoningAndJSON {
        var remaining = rawStreamChunk
        var reasoning: String?

        if let startRange = remaining.range(of: "<think>"),
           let endRange = remaining.range(of: "</think>") {
            reasoning = String(remaining[startRange.upperBound..<endRange.lowerBound])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            remaining = String(remaining[endRange.upperBound...])
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }

        var repaired = remaining.trimmingCharacters(in: .whitespacesAndNewlines)
        var inString = false
        var escaped = false
        var stack: [Character] = []

        for ch in repaired {
            if escaped {
                escaped = false
                continue
            }
            if ch == "\\" && inString {
                escaped = true
                continue
            }
            if ch == "\"" {
                inString.toggle()
                continue
            }
            if !inString {
                if ch == "{" { stack.append("}") }
                else if ch == "[" { stack.append("]") }
                else if (ch == "}" || ch == "]"), stack.last == ch {
                    _ = stack.popLast()
                }
            }
        }

        if inString {
            repaired.append("\"")
        }
        while let closing = stack.popLast() {
            repaired.append(closing)
        }

        return ExtractedReasoningAndJSON(reasoningTrace: reasoning, repairedJSON: repaired)
    }
}

// MARK: - 2. KV-Cache Context Window Compactor

public struct ConversationTurnItem: Sendable, Equatable {
    public let id: String
    public let role: String
    public let content: String
    public let tokenCount: Int
    public let isPinned: Bool

    public init(id: String, role: String, content: String, tokenCount: Int, isPinned: Bool = false) {
        self.id = id
        self.role = role
        self.content = content
        self.tokenCount = tokenCount
        self.isPinned = isPinned
    }
}

public struct CompactedContextResult: Sendable, Equatable {
    public let retainedTurns: [ConversationTurnItem]
    public let evictedCount: Int
    public let totalTokensAfterCompaction: Int
    public let summaryHeader: String?
}

public struct SLMContextWindowCompactor: Sendable {
    public init() {}

    public func compact(
        turns: [ConversationTurnItem],
        maxTokenBudget: Int
    ) -> CompactedContextResult {
        let totalInitial = turns.reduce(0) { $0 + $1.tokenCount }
        if totalInitial <= maxTokenBudget {
            return CompactedContextResult(
                retainedTurns: turns,
                evictedCount: 0,
                totalTokensAfterCompaction: totalInitial,
                summaryHeader: nil
            )
        }

        let pinned = turns.filter(\.isPinned)
        let unpinned = turns.filter { !$0.isPinned }
        var usedTokens = pinned.reduce(0) { $0 + $1.tokenCount }
        var keptUnpinned: [ConversationTurnItem] = []

        for turn in unpinned.reversed() {
            if usedTokens + turn.tokenCount <= maxTokenBudget {
                keptUnpinned.insert(turn, at: 0)
                usedTokens += turn.tokenCount
            }
        }

        let evicted = unpinned.count - keptUnpinned.count
        let keptIds = Set((pinned + keptUnpinned).map(\.id))
        let orderedRetained = turns.filter { keptIds.contains($0.id) }

        return CompactedContextResult(
            retainedTurns: orderedRetained,
            evictedCount: evicted,
            totalTokensAfterCompaction: usedTokens,
            summaryHeader: evicted > 0 ? "[Compacted \(evicted) older turns to fit \(maxTokenBudget)-token KV cache]" : nil
        )
    }
}

// MARK: - 3. On-Device Episodic Semantic Memory & LoRA Adapter Selector

public struct EpisodicMemoryEntry: Sendable, Equatable {
    public let id: String
    public let text: String
    public let tags: Set<String>
    public let recencyWeight: Double

    public init(id: String, text: String, tags: Set<String>, recencyWeight: Double = 1.0) {
        self.id = id
        self.text = text
        self.tags = tags
        self.recencyWeight = recencyWeight
    }
}

public actor OnDeviceEpisodicMemory {
    private var entries: [EpisodicMemoryEntry] = []

    public init() {}

    public func store(_ entry: EpisodicMemoryEntry) {
        entries.append(entry)
    }

    public func recallTopK(query: String, limit: Int = 3) -> [EpisodicMemoryEntry] {
        let queryTokens = Set(
            query.lowercased()
                .split { !$0.isLetter && !$0.isNumber }
                .map(String.init)
        )
        let scored: [(EpisodicMemoryEntry, Double)] = entries.map { entry in
            let entryTokens = Set(
                entry.text.lowercased()
                    .split { !$0.isLetter && !$0.isNumber }
                    .map(String.init)
            ).union(entry.tags.map { $0.lowercased() })
            let overlap = Double(queryTokens.intersection(entryTokens).count)
            let score = overlap * entry.recencyWeight
            return (entry, score)
        }
        return scored
            .filter { $0.1 > 0 }
            .sorted { $0.1 > $1.1 }
            .prefix(limit)
            .map(\.0)
    }
}

public enum LoRAAdapterProfile: String, Sendable, Equatable {
    case calendarAndProductivityQ4 = "lora_productivity_q4"
    case codeAndStructuredJSONQ4 = "lora_json_tool_q4"
    case generalConversationalQ4 = "lora_chat_q4"
}

public struct LoRAAdapterSelector: Sendable {
    public init() {}

    public func selectAdapter(for prompt: String) -> LoRAAdapterProfile {
        let lower = prompt.lowercased()
        if lower.contains("calendar") || lower.contains("meeting") || lower.contains("remind") {
            return .calendarAndProductivityQ4
        }
        if lower.contains("json") || lower.contains("schema") || lower.contains("code") {
            return .codeAndStructuredJSONQ4
        }
        return .generalConversationalQ4
    }
}
