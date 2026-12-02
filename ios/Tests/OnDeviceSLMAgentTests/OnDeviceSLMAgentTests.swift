import Testing
@testable import OnDeviceSLMAgent

@Suite("OnDeviceSLMAgent Tests")
struct OnDeviceSLMAgentTests {

    @Test("Executes local calendar tool via ReAct loop and synthesizes answer")
    func executesCalendarToolAndSynthesizesAnswer() async throws {
        let agent = OnDeviceReActAgent()
        let result = try await agent.run(userPrompt: "Check my calendar for the Design meeting today")

        #expect(result.backend == .appleFoundationModels)
        #expect(result.budget.contextWindowTokens == 8192)
        #expect(result.steps.count == 2)
        #expect(result.steps[0].toolCall?.name == "calendar.search_events")
        #expect(result.answer.contains("calendar.search_events"))
        #expect(result.answer.contains("Design Sync"))
    }

    @Test("Downscales KV-cache and token budget under serious thermal pressure and blocks critical")
    func thermalAndMemoryGuardEnforcesBudgets() async throws {
        let guardPolicy = DeviceThermalAndMemoryGuard(minimumMemoryMB: 768)

        let seriousBudget = try guardPolicy.computeBudget(
            for: DeviceHardwareTelemetry(thermalLevel: .serious, availableMemoryMB: 2048)
        )
        #expect(seriousBudget.contextWindowTokens == 2048)
        #expect(seriousBudget.maxGenerationTokens == 256)
        #expect(seriousBudget.quantizationBits == 4)

        #expect(throws: OnDeviceSLMError.thermalThrottled(.critical)) {
            try guardPolicy.computeBudget(
                for: DeviceHardwareTelemetry(thermalLevel: .critical, availableMemoryMB: 2048)
            )
        }

        #expect(throws: OnDeviceSLMError.insufficientMemory(availableMB: 512, requiredMB: 768)) {
            try guardPolicy.computeBudget(
                for: DeviceHardwareTelemetry(thermalLevel: .nominal, availableMemoryMB: 512)
            )
        }
    }

    @Test("Recovers from schema validation error via self-correction observation")
    func selfCorrectsSchemaValidationFailure() async throws {
        struct SelfCorrectingSLM: OnDeviceSLMRuntime {
            let backendKind: SLMBackendKind = .mlxSwift

            func generateNextStep(
                userPrompt: String,
                availableTools: [LocalToolDefinition],
                history: [AgentTrajectoryStep],
                budget: SLMInferenceBudget
            ) async throws -> SLMModelOutput {
                if history.isEmpty {
                    // First attempt passes wrong type for 'title'
                    return .toolCall(
                        thought: "Attempt reminder creation with wrong argument type",
                        call: SLMToolCall(name: "reminders.add_reminder", arguments: ["title": .integer(42)])
                    )
                }
                if history.count == 1 {
                    return .toolCall(
                        thought: "Fix schema error by passing string title",
                        call: SLMToolCall(name: "reminders.add_reminder", arguments: ["title": .string("Buy milk")])
                    )
                }
                return .finalAnswer(thought: "Done", answer: "Reminder saved: \(history.last?.observation ?? "")")
            }
        }

        let agent = OnDeviceReActAgent(runtime: SelfCorrectingSLM())
        let result = try await agent.run(userPrompt: "Remind me to buy milk")

        #expect(result.steps.count == 3)
        #expect(result.steps[0].observation?.contains("VALIDATION_ERROR") == true)
        #expect(result.steps[1].observation?.contains("\"status\":\"created\"") == true)
        #expect(result.answer.contains("Buy milk"))
    }

    @Test("Detects duplicate tool-call loops and halts")
    func detectsDuplicateToolCallLoops() async throws {
        struct LoopingSLM: OnDeviceSLMRuntime {
            let backendKind: SLMBackendKind = .llamaCpp
            func generateNextStep(
                userPrompt: String,
                availableTools: [LocalToolDefinition],
                history: [AgentTrajectoryStep],
                budget: SLMInferenceBudget
            ) async throws -> SLMModelOutput {
                .toolCall(
                    thought: "Repeat identical call",
                    call: SLMToolCall(name: "contacts.lookup", arguments: ["name": .string("Sam")])
                )
            }
        }

        let agent = OnDeviceReActAgent(runtime: LoopingSLM())
        await #expect(throws: OnDeviceSLMError.duplicateToolCallLoop(tool: "contacts.lookup")) {
            try await agent.run(userPrompt: "Find Sam")
        }
    }

    @Test("Repairs truncated streaming JSON, compacts KV context window, and recalls episodic memory")
    func advancedSLMSubsystemsRepairCompactAndRecall() async {
        let repairer = GrammarConstrainedJSONRepair()
        let extracted = repairer.extractAndRepair("<think>Need calendar tool</think>{\"tool\":\"calendar.search_events\",\"args\":[{\"query\":\"Sync")
        #expect(extracted.reasoningTrace == "Need calendar tool")
        #expect(extracted.repairedJSON == "{\"tool\":\"calendar.search_events\",\"args\":[{\"query\":\"Sync\"}]}")

        let compactor = SLMContextWindowCompactor()
        let turns = [
            ConversationTurnItem(id: "sys", role: "system", content: "System Prompt", tokenCount: 100, isPinned: true),
            ConversationTurnItem(id: "t1", role: "user", content: "Old turn 1", tokenCount: 300),
            ConversationTurnItem(id: "t2", role: "assistant", content: "Old turn 2", tokenCount: 300),
            ConversationTurnItem(id: "t3", role: "user", content: "Latest turn", tokenCount: 250)
        ]
        let compacted = compactor.compact(turns: turns, maxTokenBudget: 400)
        #expect(compacted.retainedTurns.map(\.id) == ["sys", "t3"])
        #expect(compacted.evictedCount == 2)

        let memory = OnDeviceEpisodicMemory()
        await memory.store(EpisodicMemoryEntry(id: "m1", text: "User prefers morning standups at 9am", tags: ["calendar", "standup"]))
        await memory.store(EpisodicMemoryEntry(id: "m2", text: "Favorite coffee is oat flat white", tags: ["food"]))
        let recalled = await memory.recallTopK(query: "When should we schedule the standup?", limit: 1)
        #expect(recalled.first?.id == "m1")

        let lora = LoRAAdapterSelector().selectAdapter(for: "Check my calendar for tomorrow")
        #expect(lora == .calendarAndProductivityQ4)
    }
}
