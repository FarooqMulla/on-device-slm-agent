package dev.mobileagents.ondeviceslm

enum class SLMBackendKind(val id: String) {
    GEMINI_NANO_AICORE("gemini_nano_aicore"),
    EXECUTORCH("executorch_qnn_xnnpack"),
    ONNX_RUNTIME_GENAI("onnx_runtime_genai"),
    LLAMA_CPP_JNI("llama_cpp_jni")
}

enum class DeviceThermalLevel(val rank: Int) {
    NOMINAL(0),
    FAIR(1),
    SERIOUS(2),
    CRITICAL(3)
}

data class DeviceHardwareTelemetry(
    val thermalLevel: DeviceThermalLevel = DeviceThermalLevel.NOMINAL,
    val availableMemoryMB: Int = 4096,
    val batteryLevelPercent: Int = 85,
    val isBatterySaverEnabled: Boolean = false
)

data class SLMInferenceBudget(
    val contextWindowTokens: Int,
    val maxGenerationTokens: Int,
    val quantizationBits: Int
)

sealed class OnDeviceSLMException(message: String) : RuntimeException(message) {
    class ThermalThrottled(val level: DeviceThermalLevel) :
        OnDeviceSLMException("Inference blocked: thermal level is $level")
    class InsufficientMemory(val availableMB: Int, val requiredMB: Int) :
        OnDeviceSLMException("Insufficient memory: ${availableMB}MB < ${requiredMB}MB")
    class UnknownTool(val toolName: String) :
        OnDeviceSLMException("Unknown local tool: $toolName")
    class SchemaValidationFailed(val toolName: String, val reason: String) :
        OnDeviceSLMException("Schema validation failed for $toolName: $reason")
    class MaxIterationsExceeded(val maxIterations: Int) :
        OnDeviceSLMException("Exceeded max iterations: $maxIterations")
    class DuplicateToolCallLoop(val toolName: String) :
        OnDeviceSLMException("Detected duplicate tool-call loop for $toolName")
}

class DeviceThermalAndMemoryGuard(private val minimumMemoryMB: Int = 768) {
    fun computeBudget(telemetry: DeviceHardwareTelemetry): SLMInferenceBudget {
        if (telemetry.thermalLevel == DeviceThermalLevel.CRITICAL) {
            throw OnDeviceSLMException.ThermalThrottled(DeviceThermalLevel.CRITICAL)
        }
        if (telemetry.availableMemoryMB < minimumMemoryMB) {
            throw OnDeviceSLMException.InsufficientMemory(telemetry.availableMemoryMB, minimumMemoryMB)
        }
        if (telemetry.thermalLevel == DeviceThermalLevel.SERIOUS || telemetry.isBatterySaverEnabled) {
            return SLMInferenceBudget(contextWindowTokens = 2048, maxGenerationTokens = 256, quantizationBits = 4)
        }
        if (telemetry.thermalLevel == DeviceThermalLevel.FAIR || telemetry.availableMemoryMB < 1536) {
            return SLMInferenceBudget(contextWindowTokens = 4096, maxGenerationTokens = 512, quantizationBits = 4)
        }
        return SLMInferenceBudget(contextWindowTokens = 8192, maxGenerationTokens = 1024, quantizationBits = 8)
    }
}

enum class ToolParameterType { STRING, INTEGER, BOOLEAN }

data class ToolParameterSpec(
    val name: String,
    val type: ToolParameterType,
    val description: String,
    val required: Boolean = true
)

sealed class ToolValue {
    data class Str(val value: String) : ToolValue()
    data class IntVal(val value: Int) : ToolValue()
    data class BoolVal(val value: Boolean) : ToolValue()
}

data class LocalToolDefinition(
    val name: String,
    val description: String,
    val parameters: List<ToolParameterSpec>
) {
    fun validate(arguments: Map<String, ToolValue>) {
        for (param in parameters) {
            val value = arguments[param.name]
            if (value == null) {
                if (param.required) {
                    throw OnDeviceSLMException.SchemaValidationFailed(
                        name, "Missing required parameter '${param.name}'"
                    )
                }
                continue
            }
            val valid = when (param.type) {
                ToolParameterType.STRING -> value is ToolValue.Str
                ToolParameterType.INTEGER -> value is ToolValue.IntVal
                ToolParameterType.BOOLEAN -> value is ToolValue.BoolVal
            }
            if (!valid) {
                throw OnDeviceSLMException.SchemaValidationFailed(
                    name, "Parameter '${param.name}' expected ${param.type}"
                )
            }
        }
    }
}

fun interface LocalDeviceTool {
    fun execute(arguments: Map<String, ToolValue>): String
}

data class RegisteredLocalTool(
    val definition: LocalToolDefinition,
    val handler: LocalDeviceTool
)

class LocalToolRegistry(initialTools: List<RegisteredLocalTool> = emptyList()) {
    private val tools = linkedMapOf<String, RegisteredLocalTool>()

    init {
        initialTools.forEach { register(it) }
    }

    fun register(tool: RegisteredLocalTool) {
        tools[tool.definition.name] = tool
    }

    fun definitions(): List<LocalToolDefinition> = tools.values.map { it.definition }.sortedBy { it.name }

    fun invoke(name: String, arguments: Map<String, ToolValue>): String {
        val tool = tools[name] ?: throw OnDeviceSLMException.UnknownTool(name)
        tool.definition.validate(arguments)
        return tool.handler.execute(arguments)
    }

    companion object {
        fun defaultMobileSuite(): LocalToolRegistry {
            val calendarTool = RegisteredLocalTool(
                definition = LocalToolDefinition(
                    name = "calendar.search_events",
                    description = "Search Android CalendarContract events on-device.",
                    parameters = listOf(
                        ToolParameterSpec("query", ToolParameterType.STRING, "Search keyword", required = true),
                        ToolParameterSpec("limit", ToolParameterType.INTEGER, "Max events", required = false)
                    )
                ),
                handler = LocalDeviceTool { args ->
                    val query = (args["query"] as? ToolValue.Str)?.value ?: ""
                    val limit = (args["limit"] as? ToolValue.IntVal)?.value ?: 5
                    "[{\"title\":\"$query Sync\",\"start\":\"2026-12-01T14:00:00Z\",\"limit\":$limit}]"
                }
            )

            val reminderTool = RegisteredLocalTool(
                definition = LocalToolDefinition(
                    name = "reminders.add_reminder",
                    description = "Create an on-device task/reminder via AppFunctions.",
                    parameters = listOf(
                        ToolParameterSpec("title", ToolParameterType.STRING, "Reminder title", required = true),
                        ToolParameterSpec("highPriority", ToolParameterType.BOOLEAN, "Priority flag", required = false)
                    )
                ),
                handler = LocalDeviceTool { args ->
                    val title = (args["title"] as? ToolValue.Str)?.value ?: ""
                    val high = (args["highPriority"] as? ToolValue.BoolVal)?.value ?: false
                    "{\"status\":\"created\",\"title\":\"$title\",\"highPriority\":$high}"
                }
            )

            val contactsTool = RegisteredLocalTool(
                definition = LocalToolDefinition(
                    name = "contacts.lookup",
                    description = "Look up contact details from Android ContactsContract.",
                    parameters = listOf(
                        ToolParameterSpec("name", ToolParameterType.STRING, "Contact display name", required = true)
                    )
                ),
                handler = LocalDeviceTool { args ->
                    val name = (args["name"] as? ToolValue.Str)?.value ?: ""
                    val email = name.lowercase().replace(" ", ".") + "@example.com"
                    "{\"name\":\"$name\",\"email\":\"$email\"}"
                }
            )

            return LocalToolRegistry(listOf(calendarTool, reminderTool, contactsTool))
        }
    }
}

data class SLMToolCall(
    val name: String,
    val arguments: Map<String, ToolValue>
)

sealed class SLMModelOutput {
    data class ToolCall(val thought: String, val call: SLMToolCall) : SLMModelOutput()
    data class FinalAnswer(val thought: String, val answer: String) : SLMModelOutput()
}

data class AgentTrajectoryStep(
    val stepIndex: Int,
    val thought: String,
    val toolCall: SLMToolCall? = null,
    val observation: String? = null
)

data class OnDeviceAgentResult(
    val backend: SLMBackendKind,
    val budget: SLMInferenceBudget,
    val answer: String,
    val steps: List<AgentTrajectoryStep>
)

interface OnDeviceSLMRuntime {
    val backendKind: SLMBackendKind
    fun generateNextStep(
        userPrompt: String,
        availableTools: List<LocalToolDefinition>,
        history: List<AgentTrajectoryStep>,
        budget: SLMInferenceBudget
    ): SLMModelOutput
}

class DeterministicOnDeviceSLM(
    override val backendKind: SLMBackendKind = SLMBackendKind.GEMINI_NANO_AICORE
) : OnDeviceSLMRuntime {
    override fun generateNextStep(
        userPrompt: String,
        availableTools: List<LocalToolDefinition>,
        history: List<AgentTrajectoryStep>,
        budget: SLMInferenceBudget
    ): SLMModelOutput {
        val last = history.lastOrNull()
        if (last?.observation != null && !last.observation.startsWith("VALIDATION_ERROR")) {
            return SLMModelOutput.FinalAnswer(
                thought = "Received local tool observation; synthesizing concise mobile response.",
                answer = "Completed on-device using ${last.toolCall?.name ?: "tool"}: ${last.observation}"
            )
        }
        val lower = userPrompt.lowercase()
        return when {
            "calendar" in lower || "meeting" in lower -> SLMModelOutput.ToolCall(
                thought = "User asked about meetings; querying local calendar tool.",
                call = SLMToolCall(
                    name = "calendar.search_events",
                    arguments = mapOf("query" to ToolValue.Str("Design"), "limit" to ToolValue.IntVal(3))
                )
            )
            "remind" in lower -> SLMModelOutput.ToolCall(
                thought = "User requested a reminder; invoking local reminders tool.",
                call = SLMToolCall(
                    name = "reminders.add_reminder",
                    arguments = mapOf("title" to ToolValue.Str(userPrompt), "highPriority" to ToolValue.BoolVal(true))
                )
            )
            "contact" in lower || "email" in lower -> SLMModelOutput.ToolCall(
                thought = "User asked for contact lookup; querying on-device contacts.",
                call = SLMToolCall(
                    name = "contacts.lookup",
                    arguments = mapOf("name" to ToolValue.Str("Alex Rivera"))
                )
            )
            else -> SLMModelOutput.FinalAnswer(
                thought = "No local device tool needed; answering directly on-device.",
                answer = "Processed locally via ${backendKind.id} (maxTokens=${budget.maxGenerationTokens}): $userPrompt"
            )
        }
    }
}

class OnDeviceReActAgent(
    private val runtime: OnDeviceSLMRuntime = DeterministicOnDeviceSLM(),
    private val registry: LocalToolRegistry = LocalToolRegistry.defaultMobileSuite(),
    private val hardwareGuard: DeviceThermalAndMemoryGuard = DeviceThermalAndMemoryGuard(),
    private val maxIterations: Int = 5
) {
    fun run(
        userPrompt: String,
        telemetry: DeviceHardwareTelemetry = DeviceHardwareTelemetry()
    ): OnDeviceAgentResult {
        val budget = hardwareGuard.computeBudget(telemetry)
        val tools = registry.definitions()
        val steps = mutableListOf<AgentTrajectoryStep>()
        val seenCalls = mutableSetOf<String>()

        for (index in 0 until maxIterations) {
            when (val output = runtime.generateNextStep(userPrompt, tools, steps, budget)) {
                is SLMModelOutput.FinalAnswer -> {
                    steps.add(AgentTrajectoryStep(stepIndex = index, thought = output.thought))
                    return OnDeviceAgentResult(
                        backend = runtime.backendKind,
                        budget = budget,
                        answer = output.answer,
                        steps = steps
                    )
                }
                is SLMModelOutput.ToolCall -> {
                    val call = output.call
                    val sig = "${call.name}:${call.arguments.entries.sortedBy { it.key }.joinToString(",") { "${it.key}=${it.value}" }}"
                    if (!seenCalls.add(sig)) {
                        throw OnDeviceSLMException.DuplicateToolCallLoop(call.name)
                    }
                    val observation = try {
                        registry.invoke(call.name, call.arguments)
                    } catch (e: OnDeviceSLMException.SchemaValidationFailed) {
                        "VALIDATION_ERROR[${e.toolName}]: ${e.reason}"
                    }
                    steps.add(
                        AgentTrajectoryStep(
                            stepIndex = index,
                            thought = output.thought,
                            toolCall = call,
                            observation = observation
                        )
                    )
                }
            }
        }
        throw OnDeviceSLMException.MaxIterationsExceeded(maxIterations)
    }
}
