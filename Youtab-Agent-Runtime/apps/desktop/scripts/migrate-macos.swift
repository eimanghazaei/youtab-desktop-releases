// One-time migration for the known legacy Mac release. Never run its updater.
// Build on the Mac with swiftc. Pass the current app and a mounted, read-only
// Developer ID release. Application Support and the Runtime home stay in place.
import AppKit
import Darwin

struct Rejection: Error, CustomStringConvertible {
    let description: String
    init(_ reason: String) { description = reason }
}

func check(_ condition: Bool, _ why: String) throws {
    if !condition { throw Rejection(why) }
}

func run(_ executable: String, _ arguments: [String]) throws -> String {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: executable)
    process.arguments = arguments
    process.environment = ["PATH": "/usr/bin:/bin:/usr/sbin:/sbin"]
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    try process.run()
    let bytes = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    try check(process.terminationStatus == 0, "Failed verification or copy: \(executable)")
    return String(decoding: bytes, as: UTF8.self)
}

func verify(_ app: URL, legacy: Bool) throws {
    let id = "com.youtab.youtab-agent-runtime"
    let hash = legacy ? "69ba7d0e5998bcb1fb5f37d3339710b29fbe3546" : "546e8aff24dfc38d099850d4ddf85cc262f07eaa"
    let version = legacy ? "0.17.0" : "0.22.12"
    try check(app.resolvingSymlinksInPath().path == app.path, "Unexpected link")
    var flags = ["--verify", "--deep", "--strict"]
    if !legacy {
        flags.append("-R=anchor apple generic and identifier \"\(id)\" and certificate leaf[subject.OU] = \"S39F367RCN\" and certificate leaf[field.1.2.840.113635.100.6.1.13] exists")
    }
    _ = try run("/usr/bin/codesign", flags + [app.path])
    let fields = try run("/usr/bin/codesign", ["-dvvv", app.path]).components(separatedBy: "\n")
    try check(fields.contains("CDHash=" + hash) && fields.contains("Identifier=" + id), "Wrong release identity")
    let info = app.appendingPathComponent("Contents/Info.plist")
    let actual = try run("/usr/bin/plutil", ["-extract", "CFBundleShortVersionString", "raw", info.path])
    try check(actual.trimmingCharacters(in: .whitespacesAndNewlines) == version, "Version mismatch")
    if !legacy { _ = try run("/usr/sbin/spctl", ["-a", "-t", "execute", app.path]) }
}

// RENAME_SWAP is atomic on APFS. The previous application remains in a
// private recovery directory, including if post-swap verification fails.
func exchange(_ a: URL, _ b: URL) throws {
    try check(renamex_np(a.path, b.path, UInt32(RENAME_SWAP)) == 0, "Atomic exchange unavailable")
}

func migrate() throws {
    try check(CommandLine.arguments.count == 3 && geteuid() != 0, "Run as the owning user with two app paths")
    let paths = CommandLine.arguments.dropFirst().map { URL(fileURLWithPath: $0).standardizedFileURL }
    let old = paths[0], new = paths[1]
    try check(old.lastPathComponent == "Youtab.app" && new.lastPathComponent == "Youtab.app" && old != new, "Invalid paths")
    try verify(old, legacy: true)
    try verify(new, legacy: false)
    let recovery = old.deletingLastPathComponent().appendingPathComponent(".youtab-recovery-" + UUID().uuidString)
    let staged = recovery.appendingPathComponent("Previous.bundle")
    let fm = FileManager.default
    try fm.createDirectory(at: recovery, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
    let candidate = recovery.appendingPathComponent("Youtab.app")
    _ = try run("/usr/bin/ditto", [new.path, candidate.path])
    try verify(candidate, legacy: false)
    try verify(old, legacy: true)
    try check(NSRunningApplication.runningApplications(withBundleIdentifier: "com.youtab.youtab-agent-runtime").isEmpty, "Quit Youtab first")
    try exchange(old, candidate)
    do {
        try verify(old, legacy: false)
        try verify(candidate, legacy: true)
        try fm.moveItem(at: candidate, to: staged)
    } catch {
        try exchange(old, candidate)
        throw error
    }
    print("Verified 0.17.0 -> 0.22.12. Recovery:", staged.path)
}
do { try migrate() } catch {
    FileHandle.standardError.write(Data("Migration stopped: \(error)\n".utf8))
    exit(1)
}
