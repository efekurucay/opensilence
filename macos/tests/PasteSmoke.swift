import AppKit
import ApplicationServices

private final class Fixture: NSObject, NSApplicationDelegate, NSTextViewDelegate {
    let directory: URL
    private var window: NSWindow?
    private var text: NSTextView?
    private var timer: Timer?
    private var command = ""

    init(_ directory: URL) { self.directory = directory }

    func applicationDidFinishLaunching(_ note: Notification) {
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 360, height: 150),
                              styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.title = "OpenSilence insertion test"
        let editor = NSTextView(frame: window.contentView!.bounds)
        editor.autoresizingMask = [.width, .height]
        editor.string = "Answer: "
        editor.delegate = self
        window.contentView = editor
        window.center()
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(editor)
        editor.setSelectedRange(NSRange(location: 8, length: 0))
        NSApp.activate(ignoringOtherApps: true)
        self.window = window
        text = editor
        report()
        timer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in self?.poll() }
    }

    func textDidChange(_ notification: Notification) { report() }

    private func report() {
        try? text?.string.write(to: directory.appendingPathComponent("visible.txt"),
                                atomically: true, encoding: .utf8)
    }

    private func poll() {
        guard let next = try? String(contentsOf: directory.appendingPathComponent("action"), encoding: .utf8),
              next != command else { return }
        command = next
        if next == "move" {
            text?.setSelectedRange(NSRange(location: 0, length: 0))
            try? "moved".write(to: directory.appendingPathComponent("ack"), atomically: true, encoding: .utf8)
        }
    }
}

@main
struct PasteSmoke {
    static func main() throws {
        if CommandLine.arguments.count == 3 && CommandLine.arguments[1] == "fixture" {
            let application = NSApplication.shared
            let fixture = Fixture(URL(fileURLWithPath: CommandLine.arguments[2]))
            application.setActivationPolicy(.regular)
            application.delegate = fixture
            withExtendedLifetime(fixture) { application.run() }
            return
        }
        guard AXIsProcessTrusted() else { throw AppError("The smoke test host needs Accessibility permission.") }
        let previous = NSWorkspace.shared.frontmostApplication
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("opensilence-paste-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false,
                                                attributes: [.posixPermissions: 0o700])
        let fixture = Process()
        fixture.executableURL = URL(fileURLWithPath: CommandLine.arguments[0])
        fixture.arguments = ["fixture", directory.path]
        try fixture.run()
        defer {
            if fixture.isRunning { fixture.terminate() }
            _ = previous?.activate()
            try? FileManager.default.removeItem(at: directory)
        }
        func waitFor(_ predicate: () -> Bool) throws {
            let deadline = Date().addingTimeInterval(6)
            while !predicate() && Date() < deadline {
                RunLoop.main.run(until: Date().addingTimeInterval(0.05))
            }
            if !predicate() { throw AppError("The editor fixture did not reach the expected state.") }
        }
        let visible = directory.appendingPathComponent("visible.txt")
        try waitFor {
            NSWorkspace.shared.frontmostApplication?.processIdentifier == fixture.processIdentifier
                && (try? String(contentsOf: visible, encoding: .utf8)) == "Answer: "
                && TextTarget.focused(fixture.processIdentifier) != nil
        }
        guard let target = TextTarget.current(), target.pid == fixture.processIdentifier,
              target.paste("silent input") else {
            throw AppError("The native insertion helper could not address the fixture editor.")
        }
        try waitFor { (try? String(contentsOf: visible, encoding: .utf8)) == "Answer: silent input" }
        guard let beforeMove = TextTarget.current(), beforeMove.selection != nil else {
            throw AppError("The test editor did not expose its selection.")
        }
        try "move".write(to: directory.appendingPathComponent("action"), atomically: true, encoding: .utf8)
        try waitFor { FileManager.default.fileExists(atPath: directory.appendingPathComponent("ack").path) }
        guard !beforeMove.paste("unexpected text") else {
            throw AppError("Insertion was accepted after the selection changed.")
        }
        print("Insertion reached the focused editor, and moving the caret blocked a stale insertion.")
    }
}
