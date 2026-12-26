// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "iltp-nemotron-edge",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "iltp-nemotron-edge", targets: ["NemotronEdge"]),
    ],
    dependencies: [
        .package(
            url: "https://github.com/FluidInference/FluidAudio.git",
            revision: "00a9aa771900ea09c485659663be31019e293e47"
        ),
        .package(url: "https://github.com/vapor/vapor.git", from: "4.115.1"),
        .package(url: "https://github.com/swiftlang/swift-testing.git", from: "0.12.0"),
    ],
    targets: [
        .executableTarget(
            name: "NemotronEdge",
            dependencies: [
                "TranscriptStability",
                .product(name: "FluidAudio", package: "FluidAudio"),
                .product(name: "Vapor", package: "vapor"),
            ]
        ),
        .target(name: "TranscriptStability"),
        .testTarget(
            name: "NemotronEdgeTests",
            dependencies: [
                "TranscriptStability",
                .product(name: "Testing", package: "swift-testing"),
            ]
        ),
    ]
)
