package dev.mobileagents.ondeviceslm

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class OnDeviceSLMAgentTest {

    @Test
    fun executesCalendarToolViaReActLoopAndSynthesizesAnswer() {
        val agent = OnDeviceReActAgent()
        val result = agent.run("Check my calendar for the Design meeting today")

        assertEquals(SLMBackendKind.GEMINI_NANO_AICORE, result.backend)
        assertEquals(8192, result.budget.contextWindowTokens)
        assertEquals(2, result.steps.size)
        assertEquals("calendar.search_events", result.steps[0].toolCall?.name)
        assertTrue(result.answer.contains("calendar.search_events"))
        assertTrue(result.answer.contains("Design Sync"))
    }

    @Test
    fun thermalAndMemoryGuardEnforcesBudgets() {
        val guard = DeviceThermalAndMemoryGuard(minimumMemoryMB = 768)

        val seriousBudget = guard.computeBudget(
            DeviceHardwareTelemetry(thermalLevel = DeviceThermalLevel.SERIOUS, availableMemoryMB = 2048)
        )
        assertEquals(2048, seriousBudget.contextWindowTokens)
        assertEquals(256, seriousBudget.maxGenerationTokens)
        assertEquals(4, seriousBudget.quantizationBits)

        assertFailsWith<OnDeviceSLMException.ThermalThrottled> {
            guard.computeBudget(DeviceHardwareTelemetry(thermalLevel = DeviceThermalLevel.CRITICAL, availableMemoryMB = 2048))
        }

        assertFailsWith<OnDeviceSLMException.InsufficientMemory> {
            guard.computeBudget(DeviceHardwareTelemetry(thermalLevel = DeviceThermalLevel.NOMINAL, availableMemoryMB = 512))
        }
    }

    @Test
    fun selfCorrectsSchemaValidationFailure() {
        val selfCorrectingRuntime = object : OnDeviceSLMRuntime {
            override val backendKind = SLMBackendKind.EXECUTORCH
            override fun generateNextStep(
                userPrompt: String,
                availableTools: List<LocalToolDefinition>,
                history: List<AgentTrajectoryStep>,
                budget: SLMInferenceBudget
            ): SLMModelOutput {
                if (history.isEmpty()) {
                    return SLMModelOutput.ToolCall(
                        thought = "Attempt reminder with wrong type",
                        call = SLMToolCall("reminders.add_reminder", mapOf("title" to ToolValue.IntVal(42)))
                    )
                }
                if (history.size == 1) {
                    return SLMModelOutput.ToolCall(
                        thought = "Fix schema error with string title",
                        call = SLMToolCall("reminders.add_reminder", mapOf("title" to ToolValue.Str("Buy milk")))
                    )
                }
                return SLMModelOutput.FinalAnswer("Done", "Reminder saved: ${history.last().observation}")
            }
        }

        val agent = OnDeviceReActAgent(runtime = selfCorrectingRuntime)
        val result = agent.run("Remind me to buy milk")

        assertEquals(3, result.steps.size)
        assertTrue(result.steps[0].observation!!.contains("VALIDATION_ERROR"))
        assertTrue(result.steps[1].observation!!.contains("\"status\":\"created\""))
        assertTrue(result.answer.contains("Buy milk"))
    }

    @Test
    fun detectsDuplicateToolCallLoops() {
        val loopingRuntime = object : OnDeviceSLMRuntime {
            override val backendKind = SLMBackendKind.LLAMA_CPP_JNI
            override fun generateNextStep(
                userPrompt: String,
                availableTools: List<LocalToolDefinition>,
                history: List<AgentTrajectoryStep>,
                budget: SLMInferenceBudget
            ): SLMModelOutput = SLMModelOutput.ToolCall(
                thought = "Repeat call",
                call = SLMToolCall("contacts.lookup", mapOf("name" to ToolValue.Str("Sam")))
            )
        }

        val agent = OnDeviceReActAgent(runtime = loopingRuntime)
        assertFailsWith<OnDeviceSLMException.DuplicateToolCallLoop> {
            agent.run("Find Sam")
        }
    }

    @Test
    fun advancedSLMSubsystemsRepairCompactAndRecall() {
        val repairer = GrammarConstrainedJSONRepair()
        val extracted = repairer.extractAndRepair("<think>Need calendar tool</think>{\"tool\":\"calendar.search_events\",\"args\":[{\"query\":\"Sync")
        assertEquals("Need calendar tool", extracted.reasoningTrace)
        assertEquals("{\"tool\":\"calendar.search_events\",\"args\":[{\"query\":\"Sync\"}]}", extracted.repairedJSON)

        val compactor = SLMContextWindowCompactor()
        val turns = listOf(
            ConversationTurnItem("sys", "system", "System Prompt", 100, isPinned = true),
            ConversationTurnItem("t1", "user", "Old turn 1", 300),
            ConversationTurnItem("t2", "assistant", "Old turn 2", 300),
            ConversationTurnItem("t3", "user", "Latest turn", 250)
        )
        val compacted = compactor.compact(turns, maxTokenBudget = 400)
        assertEquals(listOf("sys", "t3"), compacted.retainedTurns.map { it.id })
        assertEquals(2, compacted.evictedCount)

        val memory = OnDeviceEpisodicMemory()
        memory.store(EpisodicMemoryEntry("m1", "User prefers morning standups at 9am", setOf("calendar", "standup")))
        memory.store(EpisodicMemoryEntry("m2", "Favorite coffee is oat flat white", setOf("food")))
        val recalled = memory.recallTopK("When should we schedule the standup?", limit = 1)
        assertEquals("m1", recalled.firstOrNull()?.id)

        val lora = LoRAAdapterSelector().selectAdapter("Check my calendar for tomorrow")
        assertEquals(LoRAAdapterProfile.CALENDAR_AND_PRODUCTIVITY_Q4, lora)
    }
}
