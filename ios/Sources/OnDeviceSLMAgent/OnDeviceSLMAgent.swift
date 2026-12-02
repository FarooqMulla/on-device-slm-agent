import Foundation

// MARK: - On-Device SLM Engine & Device Guards

public enum SLMBackendKind: String, Sendable, Codable, CaseIterable {
    case appleFoundationModels = "apple_foundation_models"
    case mlxSwift = "mlx_swift"
    case llamaCpp = "llama_cpp"
    case coreML = "coreml_stateful"
}

public enum DeviceThermalLevel: String, Sendable, Codable, Comparable {
    case nominal
    case fair
    case serious
    case critical

    private var rank: Int {
        switch self {
        case .nominal: return 0
        case .fair: return 1
        case .serious: return 2
        case .critical: return 3
        }
    }

    public static func < (lhs: DeviceThermalLevel, rhs: DeviceThermalLevel) -> Bool {
        lhs.rank < rhs.rank
    }
}

public struct DeviceHardwareTelemetry: Sendable, Equatable {
    public let thermalLevel: DeviceThermalLevel
    public let availableMemoryMB: Int
    public let batteryLevelPercent: Int
    public let isLowPowerModeEnabled: Bool

    public init(
        thermalLevel: DeviceThermalLevel = .nominal,
        availableMemoryMB: Int = 4096,
        batteryLevelPercent: Int = 85,
        isLowPowerModeEnabled: Bool = false
    ) {
        self.thermalLevel = thermalLevel
        self.availableMemoryMB = availableMemoryMB
        self.batteryLevelPercent = batteryLevelPercent
        self.isLowPowerModeEnabled = isLowPowerModeEnabled
    }
}

public struct SLMInferenceBudget: Sendable, Equatable {
    public let contextWindowTokens: Int
    public let maxGenerationTokens: Int
    public let quantizationBits: Int

    public init(contextWindowTokens: Int, maxGenerationTokens: Int, quantizationBits: Int) {
        self.contextWindowTokens = contextWindowTokens
        self.maxGenerationTokens = maxGenerationTokens
        self.quantizationBits = quantizationBits
    }
}

public enum OnDeviceSLMError: Error, Sendable, Equatable {
    case thermalThrottled(DeviceThermalLevel)
    case insufficientMemory(availableMB: Int, requiredMB: Int)
    case unknownTool(String)
    case schemaValidationFailed(tool: String, reason: String)
    case maxIterationsExceeded(Int)
    case duplicateToolCallLoop(tool: String)
}

public struct DeviceThermalAndMemoryGuard: Sendable {
    public let minimumMemoryMB: Int

    public init(minimumMemoryMB: Int = 768) {
        self.minimumMemoryMB = minimumMemoryMB
    }

    public func computeBudget(for telemetry: DeviceHardwareTelemetry) throws -> SLMInferenceBudget {
        if telemetry.thermalLevel == .critical {
            throw OnDeviceSLMError.thermalThrottled(.critical)
        }
        if telemetry.availableMemoryMB < minimumMemoryMB {
            throw OnDeviceSLMError.insufficientMemory(
                availableMB: telemetry.availableMemoryMB,
                requiredMB: minimumMemoryMB
            )
        }
        if telemetry.thermalLevel == .serious || telemetry.isLowPowerModeEnabled {
            return SLMInferenceBudget(contextWindowTokens: 2048, maxGenerationTokens: 256, quantizationBits: 4)
        }
        if telemetry.thermalLevel == .fair || telemetry.availableMemoryMB < 1536 {
            return SLMInferenceBudget(contextWindowTokens: 4096, maxGenerationTokens: 512, quantizationBits: 4)
        }
        return SLMInferenceBudget(contextWindowTokens: 8192, maxGenerationTokens: 1024, quantizationBits: 8)
    }
}

// MARK: - Typed Local Tool Registry (AppIntents-style)

public enum ToolParameterType: String, Sendable, Codable, Equatable {
    case string
    case integer
    case boolean
}

public struct ToolParameterSpec: Sendable, Codable, Equatable {
    public let name: String
    public let type: ToolParameterType
    public let description: String
    public let required: Bool

    public init(name: String, type: ToolParameterType, description: String, required: Bool = true) {
        self.name = name
        self.type = type
        self.description = description
        self.required = required
    }
}

public enum ToolValue: Sendable, Equatable, Codable {
    case string(String)
    case integer(Int)
    case boolean(Bool)

    public var stringValue: String? {
        if case .string(let v) = self { return v }
        return nil
    }

    public var intValue: Int? {
        if case .integer(let v) = self { return v }
        return nil
    }

    public var boolValue: Bool? {
        if case .boolean(let v) = self { return v }
        return nil
    }
}

public struct LocalToolDefinition: Sendable, Equatable {
    public let name: String
    public let description: String
    public let parameters: [ToolParameterSpec]

    public init(name: String, description: String, parameters: [ToolParameterSpec]) {
        self.name = name
        self.description = description
        self.parameters = parameters
    }

    public func validate(arguments: [String: ToolValue]) throws {
        for param in parameters {
            guard let val = arguments[param.name] else {
                if param.required {
                    throw OnDeviceSLMError.schemaValidationFailed(
                        tool: name,
                        reason: "Missing required parameter '\(param.name)'"
                    )
                }
                continue
            }
            switch (param.type, val) {
            case (.string, .string), (.integer, .integer), (.boolean, .boolean):
                break
            default:
                throw OnDeviceSLMError.schemaValidationFailed(
                    tool: name,
                    reason: "Parameter '\(param.name)' expected type \(param.type.rawValue)"
                )
            }
        }
    }
}

public protocol LocalDeviceTool: Sendable {
    var definition: LocalToolDefinition { get }
    func execute(arguments: [String: ToolValue]) async throws -> String
}

public struct ClosureDeviceTool: LocalDeviceTool {
    public let definition: LocalToolDefinition
    private let handler: @Sendable ([String: ToolValue]) async throws -> String

    public init(
        definition: LocalToolDefinition,
        handler: @escaping @Sendable ([String: ToolValue]) async throws -> String
    ) {
        self.definition = definition
        self.handler = handler
    }

    public func execute(arguments: [String: ToolValue]) async throws -> String {
        try await handler(arguments)
    }
}

public actor LocalToolRegistry {
    private var tools: [String: any LocalDeviceTool] = [:]

    public init(tools: [any LocalDeviceTool] = []) {
        for tool in tools {
            self.tools[tool.definition.name] = tool
        }
    }

    public func register(_ tool: any LocalDeviceTool) {
        tools[tool.definition.name] = tool
    }

    public func definitions() -> [LocalToolDefinition] {
        tools.values.map(\.definition).sorted { $0.name < $1.name }
    }

    public func invoke(name: String, arguments: [String: ToolValue]) async throws -> String {
        guard let tool = tools[name] else {
            throw OnDeviceSLMError.unknownTool(name)
        }
        try tool.definition.validate(arguments: arguments)
        return try await tool.execute(arguments: arguments)
    }

    public static func defaultMobileSuite() -> LocalToolRegistry {
        let calendarTool = ClosureDeviceTool(
            definition: LocalToolDefinition(
                name: "calendar.search_events",
                description: "Search on-device EventKit calendar events by date or query.",
                parameters: [
                    ToolParameterSpec(name: "query", type: .string, description: "Search keyword", required: true),
                    ToolParameterSpec(name: "limit", type: .integer, description: "Max events", required: false)
                ]
            ),
            handler: { args in
                let query = args["query"]?.stringValue ?? ""
                let limit = args["limit"]?.intValue ?? 5
                return "[{\"title\":\"\(query) Sync\",\"start\":\"2026-12-01T14:00:00Z\",\"limit\":\(limit)}]"
            }
        )

        let reminderTool = ClosureDeviceTool(
            definition: LocalToolDefinition(
                name: "reminders.add_reminder",
                description: "Create an on-device reminder item.",
                parameters: [
                    ToolParameterSpec(name: "title", type: .string, description: "Reminder title", required: true),
                    ToolParameterSpec(name: "highPriority", type: .boolean, description: "Priority flag", required: false)
                ]
            ),
            handler: { args in
                let title = args["title"]?.stringValue ?? ""
                let high = args["highPriority"]?.boolValue ?? false
                return "{\"status\":\"created\",\"title\":\"\(title)\",\"highPriority\":\(high)}"
            }
        )

        let contactsTool = ClosureDeviceTool(
            definition: LocalToolDefinition(
                name: "contacts.lookup",
                description: "Look up contact details from on-device address book.",
                parameters: [
                    ToolParameterSpec(name: "name", type: .string, description: "Contact display name", required: true)
                ]
            ),
            handler: { args in
                let name = args["name"]?.stringValue ?? ""
                return "{\"name\":\"\(name)\",\"email\":\"\(name.lowercased().replacingOccurrences(of: " ", with: "."))@example.com\"}"
            }
        )

        return LocalToolRegistry(tools: [calendarTool, reminderTool, contactsTool])
    }
}

// MARK: - ReAct SLM Model Protocol & Agent Orchestrator

public struct SLMToolCall: Sendable, Equatable, Codable {
    public let name: String
    public let arguments: [String: ToolValue]

    public init(name: String, arguments: [String: ToolValue]) {
        self.name = name
        self.arguments = arguments
    }
}

public enum SLMModelOutput: Sendable, Equatable {
    case toolCall(thought: String, call: SLMToolCall)
    case finalAnswer(thought: String, answer: String)
}

public struct AgentTrajectoryStep: Sendable, Equatable {
    public let stepIndex: Int
    public let thought: String
    public let toolCall: SLMToolCall?
    public let observation: String?

    public init(stepIndex: Int, thought: String, toolCall: SLMToolCall? = nil, observation: String? = nil) {
        self.stepIndex = stepIndex
        self.thought = thought
        self.toolCall = toolCall
        self.observation = observation
    }
}

public struct OnDeviceAgentResult: Sendable, Equatable {
    public let backend: SLMBackendKind
    public let budget: SLMInferenceBudget
    public let answer: String
    public let steps: [AgentTrajectoryStep]

    public init(backend: SLMBackendKind, budget: SLMInferenceBudget, answer: String, steps: [AgentTrajectoryStep]) {
        self.backend = backend
        self.budget = budget
        self.answer = answer
        self.steps = steps
    }
}

public protocol OnDeviceSLMRuntime: Sendable {
    var backendKind: SLMBackendKind { get }
    func generateNextStep(
        userPrompt: String,
        availableTools: [LocalToolDefinition],
        history: [AgentTrajectoryStep],
        budget: SLMInferenceBudget
    ) async throws -> SLMModelOutput
}

public struct DeterministicOnDeviceSLM: OnDeviceSLMRuntime {
    public let backendKind: SLMBackendKind

    public init(backendKind: SLMBackendKind = .appleFoundationModels) {
        self.backendKind = backendKind
    }

    public func generateNextStep(
        userPrompt: String,
        availableTools: [LocalToolDefinition],
        history: [AgentTrajectoryStep],
        budget: SLMInferenceBudget
    ) async throws -> SLMModelOutput {
        if let last = history.last, let obs = last.observation, !obs.hasPrefix("VALIDATION_ERROR:") {
            return .finalAnswer(
                thought: "Received local tool observation; synthesizing concise mobile response.",
                answer: "Completed on-device using \(last.toolCall?.name ?? "tool"): \(obs)"
            )
        }
        let lower = userPrompt.lowercased()
        if lower.contains("calendar") || lower.contains("meeting") {
            return .toolCall(
                thought: "User asked about meetings; querying local calendar tool.",
                call: SLMToolCall(name: "calendar.search_events", arguments: [
                    "query": .string("Design"),
                    "limit": .integer(3)
                ])
            )
        }
        if lower.contains("remind") {
            return .toolCall(
                thought: "User requested a reminder; invoking local reminders tool.",
                call: SLMToolCall(name: "reminders.add_reminder", arguments: [
                    "title": .string(userPrompt),
                    "highPriority": .boolean(true)
                ])
            )
        }
        if lower.contains("contact") || lower.contains("email") {
            return .toolCall(
                thought: "User asked for contact lookup; querying on-device contacts.",
                call: SLMToolCall(name: "contacts.lookup", arguments: [
                    "name": .string("Alex Rivera")
                ])
            )
        }
        return .finalAnswer(
            thought: "No local device tool needed; answering directly on-device.",
            answer: "Processed locally via \(backendKind.rawValue) (maxTokens=\(budget.maxGenerationTokens)): \(userPrompt)"
        )
    }
}

public final class OnDeviceReActAgent: Sendable {
    private let runtime: any OnDeviceSLMRuntime
    private let registry: LocalToolRegistry
    private let hardwareGuard: DeviceThermalAndMemoryGuard
    private let maxIterations: Int

    public init(
        runtime: any OnDeviceSLMRuntime = DeterministicOnDeviceSLM(),
        registry: LocalToolRegistry = .defaultMobileSuite(),
        hardwareGuard: DeviceThermalAndMemoryGuard = DeviceThermalAndMemoryGuard(),
        maxIterations: Int = 5
    ) {
        self.runtime = runtime
        self.registry = registry
        self.hardwareGuard = hardwareGuard
        self.maxIterations = maxIterations
    }

    public func run(
        userPrompt: String,
        telemetry: DeviceHardwareTelemetry = DeviceHardwareTelemetry()
    ) async throws -> OnDeviceAgentResult {
        let budget = try hardwareGuard.computeBudget(for: telemetry)
        let tools = await registry.definitions()
        var steps: [AgentTrajectoryStep] = []
        var seenCalls: Set<String> = []

        for index in 0..<maxIterations {
            let output = try await runtime.generateNextStep(
                userPrompt: userPrompt,
                availableTools: tools,
                history: steps,
                budget: budget
            )

            switch output {
            case .finalAnswer(let thought, let answer):
                steps.append(AgentTrajectoryStep(stepIndex: index, thought: thought))
                return OnDeviceAgentResult(
                    backend: runtime.backendKind,
                    budget: budget,
                    answer: answer,
                    steps: steps
                )

            case .toolCall(let thought, let call):
                let signature = "\(call.name):\(call.arguments.keys.sorted().map { "\($0)=\(String(describing: call.arguments[$0]))" }.joined(separator: ","))"
                if !seenCalls.insert(signature).inserted {
                    throw OnDeviceSLMError.duplicateToolCallLoop(tool: call.name)
                }

                let observation: String
                do {
                    observation = try await registry.invoke(name: call.name, arguments: call.arguments)
                } catch OnDeviceSLMError.schemaValidationFailed(let tool, let reason) {
                    observation = "VALIDATION_ERROR[\(tool)]: \(reason)"
                }

                steps.append(
                    AgentTrajectoryStep(
                        stepIndex: index,
                        thought: thought,
                        toolCall: call,
                        observation: observation
                    )
                )
            }
        }

        throw OnDeviceSLMError.maxIterationsExceeded(maxIterations)
    }
}
