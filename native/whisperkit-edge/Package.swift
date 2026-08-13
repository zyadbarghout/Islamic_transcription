// swift-tools-version: 5.10

import PackageDescription

let package = Package(
    name: "iltp-whisperkit-edge",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "iltp-whisperkit-edge", targets: ["WhisperKitEdge"]),
    ],
    dependencies: [
        .package(path: "../../models/argmax-oss-swift"),
        .package(url: "https://github.com/vapor/vapor.git", from: "4.115.1"),
    ],
    targets: [
        .executableTarget(
            name: "WhisperKitEdge",
            dependencies: [
                .product(name: "WhisperKit", package: "argmax-oss-swift"),
                .product(name: "Vapor", package: "vapor"),
            ]
        ),
    ]
)
