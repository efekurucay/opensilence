import AppKit
import ApplicationServices
import WebKit

private final class Fixture: NSObject, NSApplicationDelegate, NSTextViewDelegate, WKScriptMessageHandler {
    let directory: URL
    let useWeb: Bool
    private var window: NSWindow?
    private var text: NSTextView?
    private var web: WKWebView?
    private var timer: Timer?
    private var command = ""
    private var displayed = ""

    init(_ directory: URL, useWeb: Bool) {
        self.directory = directory
        self.useWeb = useWeb
    }

    func applicationDidFinishLaunching(_ note: Notification) {
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 360, height: 150),
                              styleMask: [.titled, .closable], backing: .buffered, defer: false)
        window.title = "OpenSilence insertion test"
        if useWeb {
            let menu = NSMenu()
            let edit = NSMenuItem()
            menu.addItem(edit)
            let commands = NSMenu(title: "Edit")
            commands.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
            menu.setSubmenu(commands, for: edit)
            NSApp.mainMenu = menu
            let configuration = WKWebViewConfiguration()
            configuration.userContentController.add(self, name: "fixture")
            let editor = WKWebView(frame: window.contentView!.bounds, configuration: configuration)
            web = editor
            window.contentView = editor
            editor.loadHTMLString("""
                <!doctype html>
                <meta charset="utf-8">
                <textarea autofocus aria-label="Fixture editor">Answer: </textarea>
                <script>
                  window.field = document.querySelector("textarea");
                  function report() { webkit.messageHandlers.fixture.postMessage(field.value); }
                  field.oninput = report;
                  field.focus();
                  field.setSelectionRange(field.value.length, field.value.length);
                  report();
                  setInterval(report, 100);
                </script>
                """, baseURL: nil)
        } else {
            let editor = NSTextView(frame: window.contentView!.bounds)
            editor.autoresizingMask = [.width, .height]
            editor.string = "Answer: "
            editor.delegate = self
            text = editor
            window.contentView = editor
        }
        window.center()
        window.makeKeyAndOrderFront(nil)
        if let text {
            window.makeFirstResponder(text)
            text.setSelectedRange(NSRange(location: 8, length: 0))
            report(text.string)
        }
        if let web { window.makeFirstResponder(web) }
        NSApp.activate(ignoringOtherApps: true)
        self.window = window
        timer = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in self?.poll() }
    }

    func textDidChange(_ notification: Notification) {
        if let value = text?.string { report(value) }
    }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        if let value = message.body as? String { report(value) }
    }

    private func report(_ value: String) {
        guard value != displayed else { return }
        displayed = value
        try? value.write(to: directory.appendingPathComponent("visible.txt"), atomically: true, encoding: .utf8)
    }

    private func poll() {
        guard let next = try? String(contentsOf: directory.appendingPathComponent("action"), encoding: .utf8),
              next != command else { return }
        command = next
        guard next == "move" || next == "end" else { return }
        let ack = directory.appendingPathComponent("ack")
        if let text {
            let index = next == "move" ? 0 : (text.string as NSString).length
            text.setSelectedRange(NSRange(location: index, length: 0))
            try? next.write(to: ack, atomically: true, encoding: .utf8)
        } else {
            let index = next == "move" ? "0" : "field.value.length"
            web?.evaluateJavaScript("field.focus(); field.setSelectionRange(\(index), \(index));") { _, error in
                if error == nil { try? next.write(to: ack, atomically: true, encoding: .utf8) }
            }
        }
    }
}

@main
struct PasteSmoke {
    static func main() throws {
        if CommandLine.arguments.count == 3 && ["fixture", "web-fixture"].contains(CommandLine.arguments[1]) {
            let application = NSApplication.shared
            let fixture = Fixture(URL(fileURLWithPath: CommandLine.arguments[2]),
                                  useWeb: CommandLine.arguments[1] == "web-fixture")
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
        let useWeb = CommandLine.arguments.contains("--web")
        fixture.arguments = [useWeb ? "web-fixture" : "fixture", directory.path]
        try fixture.run()
        defer {
            RunLoop.main.run(until: Date().addingTimeInterval(0.7))
            if fixture.isRunning { fixture.terminate() }
            _ = previous?.activate()
            try? FileManager.default.removeItem(at: directory)
        }
        func waitFor(_ stage: String, _ predicate: () -> Bool) throws {
            let deadline = Date().addingTimeInterval(6)
            while !predicate() && Date() < deadline {
                RunLoop.main.run(until: Date().addingTimeInterval(0.05))
            }
            if !predicate() {
                let value = try? String(contentsOf: directory.appendingPathComponent("visible.txt"), encoding: .utf8)
                throw AppError("The editor fixture did not reach \(stage). Visible value: \(String(reflecting: value)).")
            }
        }
        let visible = directory.appendingPathComponent("visible.txt")
        try waitFor("the focused editor") {
            NSWorkspace.shared.frontmostApplication?.processIdentifier == fixture.processIdentifier
                && (try? String(contentsOf: visible, encoding: .utf8)) == "Answer: "
                && TextTarget.focused(fixture.processIdentifier) != nil
        }
        guard let target = TextTarget.current(), target.pid == fixture.processIdentifier,
              target.paste("silent input") else {
            throw AppError("The native insertion helper could not address the fixture editor.")
        }
        try waitFor("the initial insertion") {
            (try? String(contentsOf: visible, encoding: .utf8)) == "Answer: silent input"
        }
        guard let beforeMove = TextTarget.current(), beforeMove.selection != nil else {
            throw AppError("The test editor did not expose its selection.")
        }
        try "move".write(to: directory.appendingPathComponent("action"), atomically: true, encoding: .utf8)
        try waitFor("the moved caret") {
            FileManager.default.fileExists(atPath: directory.appendingPathComponent("ack").path)
        }
        guard !beforeMove.paste("unexpected text") else {
            throw AppError("Insertion was accepted after the selection changed.")
        }
        try "end".write(to: directory.appendingPathComponent("action"), atomically: true, encoding: .utf8)
        try waitFor("the end caret") {
            (try? String(contentsOf: directory.appendingPathComponent("ack"), encoding: .utf8)) == "end"
        }
        guard TextTarget.current()?.paste("next phrase", joiningWords: true) == true else {
            throw AppError("The native insertion helper could not append a phrase.")
        }
        try waitFor("the separated appended phrase") {
            (try? String(contentsOf: visible, encoding: .utf8)) == "Answer: silent input next phrase"
        }
        print("Insertion reached the editor, protected moved selections and separated adjacent words.")
    }
}
