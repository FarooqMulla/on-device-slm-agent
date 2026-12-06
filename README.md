# On-Device SLM Agent (`on-device-slm-agent`)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) ![Swift 6](https://img.shields.io/badge/Swift-6-orange.svg) ![Kotlin 2.0](https://img.shields.io/badge/Kotlin-2.0-purple.svg) ![Platforms](https://img.shields.io/badge/platforms-iOS%20%7C%20Android-lightgrey.svg)

> **100% On-Device Mobile AI Agent Runtime for iOS (Swift 6) & Android (Kotlin):**  
> A cross-platform reference implementation for **On-Device AI Agents** powered by Small Language Models (SLMs) and typed local OS tool registries (`AppIntents` / `EventKit` on iOS, `AppFunctions` / `CalendarContract` on Android) with zero network egress, grammar-constrained streaming JSON repair, KV-cache context compaction, and dynamic thermal/RAM inference budgeting.

> **Status: reference implementation (v0.1.0).** The core logic is plain Swift (Foundation) and plain Kotlin (JVM) with unit tests. Platform integrations such as the small language model runtimes, AppIntents / EventKit and AppFunctions / CalendarContract are modeled as types and simulated in the tests; your app connects them to the real system APIs.
>
> **Free and open source:** released under the [MIT License](LICENSE), so you can use it in personal and commercial apps.

---

## Why Fully On-Device Agents?

Mobile users expect instant, private, offline-capable assistance over deeply sensitive personal data (calendar events, reminders, contacts, health metrics, local notes). Sending this data to cloud LLMs introduces privacy risk, network latency, and offline failure modes.

`on-device-slm-agent` solves the three hardest problems of running an agent loop directly on mobile silicon (Apple Neural Engine / Metal on iOS; Qualcomm Hexagon NPU / AICore on Android):

1. **Constrained ReAct Tool-Calling Loop:** Enforces strict parameter schema validation (`string`, `integer`, `boolean`, required flags), catches hallucinated tool arguments, and feeds structured `VALIDATION_ERROR` observations back into the SLM so it self-corrects without crashing.
2. **Dynamic Thermal & Memory Budgeting:** Reads live mobile hardware telemetry (`ProcessInfo.ThermalState` / `os_proc_available_memory` on iOS; `PowerManager.OnThermalStatusChangedListener` / `ActivityManager.MemoryInfo` on Android) to scale KV-cache context windows (`8192 → 4096 → 2048`), generation token budgets, and quantization (`8-bit → 4-bit`), or safely abort before triggering an OS jetsam/LMK kill.
3. **Loop & Runaway Protection:** Detects duplicate `(toolName, normalizedArguments)` calls and enforces a strict `maxIterations` ceiling to protect battery life.

---

## How & Why This Is Useful for Mobile (iOS & Android)

| Mobile Constraint / Challenge | What Happens with Naive Cloud Agents | How `on-device-slm-agent` Solves It on iOS & Android |
| :--- | :--- | :--- |
| **Zero-Connectivity Zones** (Airplanes, subways, elevators, roaming) | Agent completely fails with network timeout errors. | Runs 100% locally on Apple Neural Engine (`FoundationModels` / `MLX` / `CoreML`) and Android NPU (`Gemini Nano AICore` / `ExecuTorch`). |
| **Sensitive Personal Data** (Calendar, Contacts, HealthKit / Health Connect, Notes) | Raw personal records must be uploaded to external cloud servers. | Zero network egress: local tools execute in-process and observations never leave the device. |
| **Thermal Throttling & OS Jetsam / LMK Kills** | Unbounded KV-cache and 8-bit weights overheat the phone and trigger an immediate OS memory kill (`jetsam` on iOS, `LowMemoryKiller` on Android). | `DeviceThermalAndMemoryGuard` dynamically downscales KV context (`8192 → 4096 → 2048`), flips quantization (`8-bit → 4-bit`), and compacts older turns via `SLMContextWindowCompactor`. |
| **Small Model JSON Hallucinations** | 3B–4B quantized SLMs frequently emit truncated JSON or unclosed braces mid-stream, crashing the tool parser. | `GrammarConstrainedJSONRepair` extracts `<think>...</think>` reasoning traces, repairs truncated quotes/braces deterministically, and feeds schema errors back for self-correction. |

### Real-World Mobile Use Cases
- **Private Morning Briefing Assistant:** Reads `EventKit` / `CalendarContract`, overdue reminders, and `OnDeviceEpisodicMemory` user preferences at 7 AM while the phone is in Airplane Mode.
- **On-the-Go Triage & Smart Replies:** Selects task-specialized quantized LoRA adapters (`LoRAAdapterSelector`) in milliseconds with zero cloud token cost.

---

## 1. End-to-End Flow Diagram

```mermaid
%%{init: {'flowchart': {'curve': 'basis', 'nodeSpacing': 38, 'rankSpacing': 46}, 'theme': 'base', 'themeVariables': {'fontFamily': 'system-ui, -apple-system, sans-serif', 'lineColor': '#64748b'}}}%%
flowchart TD
    classDef entry fill:#0f172a,stroke:#38bdf8,stroke-width:2.5px,color:#f8fafc,rx:20,ry:20;
    classDef process fill:#1e293b,stroke:#818cf8,stroke-width:2px,color:#f8fafc,rx:14,ry:14;
    classDef guard fill:#1e1b4b,stroke:#f59e0b,stroke-width:2px,color:#fef3c7,rx:14,ry:14;
    classDef error fill:#3f1d2e,stroke:#f43f5e,stroke-width:2px,color:#ffe4e6,rx:14,ry:14;
    classDef success fill:#064e3b,stroke:#10b981,stroke-width:2.5px,color:#ecfdf5,rx:20,ry:20;

    User(["📱 Mobile User Prompt<br/>(Offline • Zero Network Egress)"]):::entry --> LoRA("🎯 LoRAAdapterSelector<br/>Select Quantized Q4 Domain Adapter"):::process
    LoRA --> Memory("🧠 OnDeviceEpisodicMemory<br/>Recall Top-K Personal Facts & Tags"):::process
    Memory --> Guard("🌡️ DeviceThermalAndMemoryGuard<br/>Inspect ThermalState & Available RAM"):::guard

    Guard -.->|"CRITICAL Thermal or RAM < 768 MB"| Halt(["🛑 Fail Fast & Protect App Process<br/>(Prevent iOS Jetsam / Android LMK Kill)"]):::error
    Guard ==>|"NOMINAL / FAIR / SERIOUS<br/>Compute SLMInferenceBudget"| Compactor("🗜️ SLMContextWindowCompactor<br/>Pin System Prompt • Evict Oldest Turns"):::process

    subgraph OnDeviceLoop["⚡ On-Device ReAct Loop (Apple Neural Engine & Android NPU)"]
        Compactor ==> SLM("🤖 OnDeviceSLMRuntime<br/>iOS: FoundationModels / MLX / CoreML<br/>Android: Gemini Nano AICore / ExecuTorch"):::process
        SLM ==> Repair("🔧 GrammarConstrainedJSONRepair<br/>Extract &lt;think&gt; Trace • Balance Truncated JSON"):::process
        Repair ==> Decision{"Next Action Type?"}:::guard

        Decision ==>|"ToolCall(name, args)"| Dedup{"Duplicate Call<br/>Signature?"}:::guard
        Dedup -.->|"Yes (Loop Detected)"| LoopAbort(["🛑 Throw duplicateToolCallLoop"]):::error
        Dedup ==>|"No (Unique Call)"| Schema{"Schema Valid?"}:::guard

        Schema -.->|"Missing / Wrong Type Arg"| SelfHeal("🔄 Self-Correction Observation<br/>Inject VALIDATION_ERROR for Next Turn"):::guard
        Schema ==>|"Valid Parameters"| ExecuteTool("🛠️ LocalToolRegistry<br/>EventKit / CalendarContract / Contacts"):::process

        ExecuteTool ==>|"Observation JSON"| Compactor
        SelfHeal -.-> Compactor
        Decision ==>|"FinalAnswer"| Output(["✅ OnDeviceAgentResult<br/>Synthesized Answer + Step Trajectory"]):::success
    end
```

---

## 2. Chronological Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as Mobile User
    participant Agent as OnDeviceReActAgent
    participant Guard as ThermalAndMemoryGuard
    participant Mem as EpisodicMemory + Compactor
    participant SLM as OnDeviceSLMRuntime (ANE / NPU)
    participant Repair as GrammarJSONRepair
    participant Tool as LocalToolRegistry (EventKit / CalendarContract)

    User->>Agent: run("Check my calendar for Design Sync today")
    Agent->>Guard: evaluateBudget(thermal=.serious, freeRAM=1600MB)
    Guard-->>Agent: SLMInferenceBudget(context=2048, maxGen=256, quant=4-bit)
    Agent->>Mem: recallTopK(prompt) + compact(turns, maxTokenBudget=2048)
    Mem-->>Agent: Retained Context Window (Pinned System + Latest Turns)

    loop ReAct Iteration (1..maxIterations)
        Agent->>SLM: generateNextAction(prompt, history, budget)
        SLM-->>Repair: Raw Stream: "<think>Need calendar tool</think>{\"tool\":\"calendar.search_events\",\"args\":{\"query\":\"Design"
        Repair-->>Agent: Repaired JSON + Extracted Reasoning Trace
        alt Schema Validation Fails (e.g. wrong type)
            Agent->>Tool: invoke(toolCall)
            Tool-->>Agent: Throws invalidArgumentType
            Agent->>Agent: Append "VALIDATION_ERROR[...]" Observation for Self-Correction
        else Schema Valid
            Agent->>Tool: invoke("calendar.search_events", query="Design")
            Tool-->>Agent: Observation: [{"title":"Design Sync","start":"14:00"}]
        end
    end

    Agent->>SLM: generateNextAction(with Tool Observation)
    SLM-->>Agent: FinalAnswer("You have Design Sync today at 2:00 PM.")
    Agent-->>User: OnDeviceAgentResult(answer, steps, budgetUsed)
```

---

## 3. Video Walkthrough & Visualization Explanation

![On-Device SLM Agent Animated Walkthrough](assets/walkthrough.gif)

> 🎬 **Full HD Video Format:** [▶️ Watch / Download `assets/walkthrough.mp4` (1280×720 H.264 Video)](assets/walkthrough.mp4)

### Stage-by-Stage Video Walkthrough
1. **Stage 1 — LoRA & Episodic Recall (`LoRAAdapterSelector` + `OnDeviceEpisodicMemory`):** Selects the domain-specific `4-bit` quantized LoRA adapter (`calendar_productivity_q4`) and retrieves the user's top-K personal memories (`"Prefers 9 AM standup"`) in Airplane Mode with `0` bytes of network egress.
2. **Stage 2 — Hardware Thermal & RAM Guard (`DeviceThermalAndMemoryGuard`):** Detects `.serious` thermal pressure and automatically downscales the KV-cache context window from `8192` to `2048` tokens and switches to `4-bit` weights so the mobile OS never kills the app via `jetsam` (iOS) or `LowMemoryKiller` (Android).
3. **Stage 3 — Sliding-Window KV Compaction (`SLMContextWindowCompactor`):** Evicts the oldest dialogue turns while keeping the `isPinned = true` system prompt and tool schemas locked in context.
4. **Stage 4 — Grammar-Constrained Streaming JSON Repair (`GrammarConstrainedJSONRepair`):** Strips `<think>...</think>` reasoning traces from the raw SLM stream and closes truncated JSON quotes/braces before validating against `LocalToolRegistry`.
5. **Stage 5 — Synthesized On-Device Answer (`OnDeviceReActAgent`):** Executes `calendar.search_events` locally, verifies zero duplicate tool loops, and returns the final synthesized answer on screen.

---

## Repository Structure

```text
on-device-slm-agent/
├── README.md
├── Package.swift                                    # Swift Package Manager manifest (sources live in ios/)
├── .gitignore
├── validate.sh                                   # Runs both iOS & Android test suites
├── ios/
│   ├── Package.swift                             # Swift 6.0 Package (iOS 17+ / macOS 14+)
│   ├── Sources/OnDeviceSLMAgent/
│   │   ├── OnDeviceSLMAgent.swift                # Core ReAct loop, Thermal/RAM guard, Tool Registry
│   │   └── AdvancedSLMSubsystems.swift           # Grammar JSON repair, KV compactor, Episodic memory, LoRA selector
│   └── Tests/OnDeviceSLMAgentTests/
│       └── OnDeviceSLMAgentTests.swift           # Swift Testing (@Test) suite
└── android/
    ├── settings.gradle.kts
    ├── build.gradle.kts                          # Kotlin 2.0.21 + JUnit 5
    ├── gradlew
    ├── src/main/kotlin/dev/mobileagents/ondeviceslm/
    │   ├── OnDeviceSLMAgent.kt                   # Core ReAct loop, Thermal/RAM guard, Tool Registry
    │   └── AdvancedSLMSubsystems.kt              # Grammar JSON repair, KV compactor, Episodic memory, LoRA selector
    └── src/test/kotlin/dev/mobileagents/ondeviceslm/
        └── OnDeviceSLMAgentTest.kt               # Kotlin unit test suite
```

---

## Platform Parity Matrix

| Capability | iOS (`OnDeviceSLMAgent` - Swift 6) | Android (`dev.mobileagents.ondeviceslm` - Kotlin) |
| :--- | :--- | :--- |
| **Supported SLM Backends** | `appleFoundationModels`, `mlxSwift`, `llamaCpp`, `coreML` | `GEMINI_NANO_AICORE`, `EXECUTORCH`, `ONNX_RUNTIME_GENAI`, `LLAMA_CPP_JNI` |
| **Hardware Guard** | `DeviceThermalAndMemoryGuard` (`nominal`..`critical`) | `DeviceThermalAndMemoryGuard` (`NOMINAL`..`CRITICAL`) |
| **Tool Registry** | `actor LocalToolRegistry` (Swift Concurrency safe) | `LocalToolRegistry` with `LocalToolDefinition` |
| **Schema Self-Correction** | Feeds `VALIDATION_ERROR[tool]` into trajectory | Feeds `VALIDATION_ERROR[tool]` into trajectory |
| **Loop Detection** | Normalized call signature set + `maxIterations` | Normalized call signature set + `maxIterations` |

---

## Installation

### iOS (Swift Package Manager)

In Xcode, choose **File > Add Package Dependencies** and enter `https://github.com/FarooqMulla/on-device-slm-agent.git`, or add it to `Package.swift`:

```swift
dependencies: [
    .package(url: "https://github.com/FarooqMulla/on-device-slm-agent.git", branch: "main")
],
targets: [
    .target(name: "YourApp", dependencies: [
        .product(name: "OnDeviceSLMAgent", package: "on-device-slm-agent")
    ])
]
```

### Android (Gradle)

The Kotlin module is a plain JVM library, so any Android or Kotlin project can use it. Until it is published to a Maven repository, clone this repo next to your project and include it as a composite build:

```kotlin
// settings.gradle.kts
includeBuild("../on-device-slm-agent/android")

// app/build.gradle.kts
dependencies {
    implementation("dev.mobileagents:on-device-slm-agent:0.1.0")
}
```

---

## Quick Start

### iOS (Swift)

```swift
import OnDeviceSLMAgent

let agent = OnDeviceReActAgent(
    runtime: DeterministicOnDeviceSLM(backendKind: .appleFoundationModels),
    registry: .defaultMobileSuite(),
    hardwareGuard: DeviceThermalAndMemoryGuard(minimumMemoryMB: 768)
)

let result = try await agent.run(
    userPrompt: "Check my calendar for the Design meeting today",
    telemetry: DeviceHardwareTelemetry(thermalLevel: .nominal, availableMemoryMB: 4096)
)

print(result.answer)
// Completed on-device using calendar.search_events: [{"title":"Design Sync","start":"2026-12-01T14:00:00Z","limit":3}]
```

### Android (Kotlin)

```kotlin
import dev.mobileagents.ondeviceslm.*

val agent = OnDeviceReActAgent(
    runtime = DeterministicOnDeviceSLM(SLMBackendKind.GEMINI_NANO_AICORE),
    registry = LocalToolRegistry.defaultMobileSuite(),
    hardwareGuard = DeviceThermalAndMemoryGuard(minimumMemoryMB = 768)
)

val result = agent.run(
    userPrompt = "Check my calendar for the Design meeting today",
    telemetry = DeviceHardwareTelemetry(thermalLevel = DeviceThermalLevel.NOMINAL, availableMemoryMB = 4096)
)

println(result.answer)
```

---

## Validation

Run the unified validation script from the repository root to build and run unit tests for **both iOS and Android**:

```bash
./validate.sh
```

Or validate each platform individually:

- **iOS (Swift Package Manager):**
  ```bash
  cd ios && xcrun swift test
  ```
- **Android (Gradle / Kotlin):**
  ```bash
  cd android && ./gradlew test
  ```

### What the Validation Suite Verifies
1. **End-to-End Local ReAct Tool Execution:** Prompts the agent for calendar/reminder tasks, verifies tool invocation, and asserts synthesized final answers.
2. **Thermal & Memory Guardrails:** Verifies context-window downscaling (`8192 → 2048` tokens, `8-bit → 4-bit`) under `.serious` thermal state and immediate rejection under `.critical` thermal state or `<768 MB` free memory.
3. **Schema Self-Correction:** Injects a hallucinated integer argument where a string is required, verifies that `VALIDATION_ERROR` is returned as a step observation, and confirms the SLM repairs the tool call on the next turn.
4. **Infinite Loop Prevention:** Verifies that repeated identical tool calls throw `duplicateToolCallLoop`.

---

## License

This project is free and open source under the [MIT License](LICENSE). You may use, copy, modify, merge, publish, distribute, sublicense and sell copies of the software, including in commercial apps, as long as the copyright notice and license text are kept. The software is provided "as is", without warranty of any kind.

## Contributing

Issues and pull requests are welcome. Please run `./validate.sh` before opening a pull request so both the Swift and Kotlin test suites pass.
