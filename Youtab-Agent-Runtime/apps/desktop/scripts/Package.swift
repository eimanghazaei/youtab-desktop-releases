// swift-tools-version: 5.9
import PackageDescription

// Build the actual migration helper for macOS and CodeQL. The other scripts
// belong to Electron packaging and must never be linked into this executable.
let package = Package(
    name: "YoutabMigration",
    platforms: [.macOS(.v13)],
    targets: [
        .executableTarget(
            name: "YoutabMigration",
            path: ".",
            sources: ["migrate-macos.swift"]
        )
    ]
)
