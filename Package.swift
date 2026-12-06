// swift-tools-version: 6.0
import PackageDescription

// Root manifest so the package can be added by URL with Swift Package Manager.
// The sources live in ios/; ios/Package.swift is kept for local development there.

let package = Package(
    name: "OnDeviceSLMAgent",
    platforms: [
        .iOS(.v17),
        .macOS(.v14)
    ],
    products: [
        .library(
            name: "OnDeviceSLMAgent",
            targets: ["OnDeviceSLMAgent"]
        )
    ],
    targets: [
        .target(
            name: "OnDeviceSLMAgent",
            path: "ios/Sources/OnDeviceSLMAgent"
        ),
        .testTarget(
            name: "OnDeviceSLMAgentTests",
            dependencies: ["OnDeviceSLMAgent"],
            path: "ios/Tests/OnDeviceSLMAgentTests"
        )
    ]
)
