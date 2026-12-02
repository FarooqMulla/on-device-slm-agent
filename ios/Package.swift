// swift-tools-version: 6.0
import PackageDescription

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
            name: "OnDeviceSLMAgent"
        ),
        .testTarget(
            name: "OnDeviceSLMAgentTests",
            dependencies: ["OnDeviceSLMAgent"]
        )
    ]
)
