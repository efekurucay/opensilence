import AppKit
import AVFoundation
import ApplicationServices
import Darwin
import Foundation
import UniformTypeIdentifiers

final class AppController: NSObject, NSApplicationDelegate {
    private enum Phase { case setup, installing, loading, ready, starting, recording, processing, failed }

    private struct Take {
        let id: String
        let mode: RecognitionMode
        let target: TextTarget?
        let hold: Bool
    }

    private let defaults = UserDefaults.standard
    private let files = FileManager.default
    private let shortcut = GlobalShortcut()
    private let camera = Camera()
    private lazy var setup = SetupWindow(controller: self)
    private lazy var hud = CaptureStatus()
    private let bar = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private let menu = NSMenu()

    private var phase: Phase = .setup
    private var detail = ""
    private var registered = false
    private var active: Take?
    private var timeout: DispatchWorkItem?
    private var hideHUD: DispatchWorkItem?
    private var engine: Engine?
    private var engineID: UUID?
    private var engineTimeout: DispatchWorkItem?
    private var installer: Process?
    private var installLogBuffer = ""
    private var lastText = ""
    private var commandMode = false
    private var trainingLabel: String?
    private var holdDown = false

    private var resources: URL { Bundle.main.resourceURL! }
    private let support = URL.applicationSupportDirectory.appendingPathComponent("OpenSilence", isDirectory: true)
    private var runtime: URL { support.appendingPathComponent("Runtime", isDirectory: true) }
    private var commands: URL { support.appendingPathComponent("Commands", isDirectory: true) }
    private var logURL: URL { support.appendingPathComponent("setup.log") }
    private var installed: Bool {
        files.fileExists(atPath: runtime.appendingPathComponent(".ready").path)
            && files.isExecutableFile(atPath: runtime.appendingPathComponent(".venv/bin/python").path)
    }
    private var automaticPaste: Bool { defaults.object(forKey: "automaticPaste") as? Bool ?? true }
    private var automaticCommands: Bool { defaults.bool(forKey: "automaticCommands") }
    private var cameraAllowed: Bool { AVCaptureDevice.authorizationStatus(for: .video) == .authorized }

    func applicationDidFinishLaunching(_ notification: Notification) {
        signal(SIGPIPE, SIG_IGN)
        bar.menu = menu
        shortcut.toggle = { [weak self] in self?.toggle() }
        shortcut.beganHold = { [weak self] in self?.beginFromHold() ?? false }
        shortcut.endedHold = { [weak self] cancel in
            guard let self else { return }
            self.holdDown = false
            if self.active?.hold == true { self.finish(cancel: cancel) }
        }
        registered = shortcut.register()
        if defaults.bool(forKey: "holdToDictate") { _ = shortcut.enableHold(true) }
        camera.onFirstFrame = { [weak self] id in self?.cameraStarted(id) }
        camera.onFailure = { [weak self] id, message in self?.cameraFailed(id, message: message) }
        NotificationCenter.default.addObserver(self, selector: #selector(refreshPermissions),
                                               name: NSApplication.didBecomeActiveNotification, object: nil)
        NSWorkspace.shared.notificationCenter.addObserver(self, selector: #selector(retryHold),
            name: NSWorkspace.didActivateApplicationNotification, object: nil)
        if installed { startEngine() }
        else {
            render()
            showSetup()
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        timeout?.cancel()
        hideHUD?.cancel()
        engineTimeout?.cancel()
        engine?.shutdown()
        if installer?.isRunning == true { installer?.terminate() }
    }

    private func update(_ state: Phase, _ text: String = "") {
        phase = state
        detail = text
        render()
    }

    private func render() {
        let icon: String
        let headline: String
        switch phase {
        case .setup: icon = "waveform"; headline = "Set up the visual model"
        case .installing: icon = "arrow.down.circle"; headline = "Installing local runtime"
        case .loading: icon = "ellipsis.circle"; headline = "Loading the visual model"
        case .ready: icon = "waveform"; headline = "Ready"
        case .starting: icon = "video"; headline = "Starting the camera"
        case .recording: icon = "record.circle.fill"; headline = "Recording silent speech"
        case .processing: icon = "ellipsis.circle"; headline = "Transcribing"
        case .failed: icon = "exclamationmark.circle"; headline = "OpenSilence needs attention"
        }
        if let button = bar.button {
            let image = NSImage(systemSymbolName: icon, accessibilityDescription: "OpenSilence")
            image?.isTemplate = phase != .recording
            button.image = image
            button.contentTintColor = phase == .recording ? .systemRed : nil
            button.toolTip = headline
        }

        menu.removeAllItems()
        let heading = NSMenuItem(title: headline, action: nil, keyEquivalent: "")
        heading.isEnabled = false
        menu.addItem(heading)
        if !detail.isEmpty {
            let line = NSMenuItem(title: String(detail.prefix(110)), action: nil, keyEquivalent: "")
            line.isEnabled = false
            menu.addItem(line)
        }
        if !registered {
            let line = NSMenuItem(title: "⌘⇧Space is unavailable. Use this menu to record.", action: nil, keyEquivalent: "")
            line.isEnabled = false
            menu.addItem(line)
        }
        menu.addItem(.separator())
        if phase == .ready {
            let action = trainingLabel.map { "Record example for “\($0)”" } ?? "Start silent recording"
            item(action, #selector(toggle))
        } else if phase == .starting || phase == .recording {
            item("Finish recording", #selector(toggle))
            item("Cancel recording", #selector(cancelRecording))
        } else if phase == .setup || phase == .failed {
            item("Model Setup…", #selector(showSetup))
        }
        item("English Dictation", #selector(useDictation)).state = !commandMode && trainingLabel == nil ? .on : .off
        item("Personal Commands", #selector(useCommands)).state = commandMode && trainingLabel == nil ? .on : .off
        item("Teach a Command…", #selector(teach))
        if !lastText.isEmpty { item("Copy Last Result", #selector(copyLast)) }
        menu.addItem(.separator())
        item("Settings…", #selector(showSetup))
        item("Command Examples", #selector(showCommands))
        item("Load Research CTC Head…", #selector(chooseHead))
        if defaults.string(forKey: "ctcHead") != nil {
            item("Use Standard Dictation Model", #selector(clearHead))
        }
        item("Open Documentation", #selector(openDocs))
        item("Quit OpenSilence", #selector(quit)).keyEquivalent = "q"

        if setup.window.isVisible {
            setup.headline.stringValue = headline
            setup.detail.stringValue = detail.isEmpty
                ? (installed ? "The model is stored locally." : "First setup downloads about 1.5 GB. Keep OpenSilence open while it installs.")
                : detail
            setup.model.title = phase == .installing ? "Cancel Setup" : installed && phase == .failed
                ? "Repair Runtime" : installed ? "Load Model" : "Download Model"
            setup.model.isEnabled = phase == .setup || phase == .failed || phase == .installing
            setup.camera.title = cameraAllowed ? "Camera Allowed" : "Allow Camera"
            setup.camera.isEnabled = !cameraAllowed
            setup.accessibility.title = AXIsProcessTrusted() ? "Accessibility Allowed" : "Allow Accessibility"
            setup.accessibility.isEnabled = !AXIsProcessTrusted()
            setup.hold.state = defaults.bool(forKey: "holdToDictate") ? .on : .off
            setup.paste.state = automaticPaste ? .on : .off
            setup.pasteCommands.state = automaticCommands ? .on : .off
            setup.pasteCommands.isEnabled = automaticPaste
        }
    }

    @discardableResult
    private func item(_ title: String, _ action: Selector) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
        item.target = self
        menu.addItem(item)
        return item
    }

    @objc private func refreshPermissions() {
        retryHold()
        render()
    }

    @objc private func retryHold() {
        if defaults.bool(forKey: "holdToDictate") { _ = shortcut.enableHold(true) }
    }

    @objc func showSetup() {
        setup.window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        render()
    }

    @objc func requestCamera() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] _ in
                DispatchQueue.main.async { self?.render() }
            }
        case .denied, .restricted:
            openSettings("Privacy_Camera")
        default:
            render()
        }
    }

    @objc func requestAccessibility() {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        if !AXIsProcessTrustedWithOptions([key: true] as CFDictionary) {
            openSettings("Privacy_Accessibility")
        }
        render()
    }

    private func openSettings(_ anchor: String) {
        if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(anchor)") {
            NSWorkspace.shared.open(url)
        }
    }

    @objc func changeHold(_ sender: NSButton) {
        let enabled = sender.state == .on
        defaults.set(enabled, forKey: "holdToDictate")
        if !shortcut.enableHold(enabled) { requestAccessibility() }
    }

    @objc func changePaste(_ sender: NSButton) {
        defaults.set(sender.state == .on, forKey: "automaticPaste")
        if sender.state == .on && !AXIsProcessTrusted() { requestAccessibility() }
        render()
    }

    @objc func changePasteCommands(_ sender: NSButton) {
        defaults.set(sender.state == .on, forKey: "automaticCommands")
    }

    private func ensureDirectories() throws {
        for path in [support, commands] {
            try files.createDirectory(at: path, withIntermediateDirectories: true,
                                      attributes: [.posixPermissions: 0o700])
        }
    }

    private func logHandle() throws -> FileHandle {
        try ensureDirectories()
        if !files.fileExists(atPath: logURL.path) {
            files.createFile(atPath: logURL.path, contents: nil, attributes: [.posixPermissions: 0o600])
        }
        let handle = try FileHandle(forWritingTo: logURL)
        try handle.seekToEnd()
        return handle
    }

    @objc func installOrStart() {
        if phase == .installing {
            installer?.terminate()
            return
        }
        let repair = installed && phase == .failed
        if installed && !repair {
            startEngine()
            return
        }
        guard installer == nil else { return }
        do {
            let log = try logHandle()
            let process = Process()
            let progress = Pipe()
            installLogBuffer = ""
            process.executableURL = URL(fileURLWithPath: "/bin/bash")
            process.arguments = [resources.appendingPathComponent("install-runtime.sh").path,
                                 resources.path, runtime.path]
            if repair { process.arguments! += ["repair"] }
            process.standardOutput = progress
            process.standardError = log
            progress.fileHandleForReading.readabilityHandler = { [weak self] pipe in
                let data = pipe.availableData
                if data.isEmpty { pipe.readabilityHandler = nil }
                else if let text = String(data: data, encoding: .utf8) {
                    DispatchQueue.main.async { self?.installProgress(text) }
                }
            }
            process.terminationHandler = { [weak self] process in
                let successful = process.terminationStatus == 0
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.installer = nil
                    if successful && self.installed { self.startEngine() }
                    else { self.update(.failed, "Setup stopped. Review the log, then retry.") }
                }
            }
            installer = process
            try process.run()
            update(.installing, "Preparing the local model and Python runtime…")
        } catch {
            installer = nil
            update(.failed, error.localizedDescription)
        }
    }

    private func installProgress(_ chunk: String) {
        guard phase == .installing else { return }
        installLogBuffer += chunk
        while let end = installLogBuffer.firstIndex(of: "\n") {
            detail = String(installLogBuffer[..<end])
            installLogBuffer.removeSubrange(...end)
        }
        render()
    }

    private func startEngine() {
        guard installed else { update(.setup); return }
        guard engine == nil, installer == nil else { return }
        let id = UUID()
        do {
            let log = try logHandle()
            let head = defaults.string(forKey: "ctcHead").map { URL(fileURLWithPath: $0) }
            let engine = Engine(runtime: runtime, resources: resources, commands: commands, log: log, head: head,
                                receive: { [weak self] event in
                                    guard self?.engineID == id else { return }
                                    self?.receive(event)
                                },
                                onExit: { [weak self] code in self?.engineExited(id, code: code) })
            self.engine = engine
            engineID = id
            try engine.launch()
            update(.loading, "The model stays ready between recordings.")
            let work = DispatchWorkItem { [weak self] in
                guard let self, self.engineID == id, self.phase == .loading else { return }
                self.engine?.shutdown()
                self.update(.failed, "The model took too long to load. Open Settings to repair it.")
            }
            engineTimeout = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 70, execute: work)
        } catch {
            engine = nil
            engineID = nil
            update(.failed, error.localizedDescription)
        }
    }

    private func engineExited(_ id: UUID, code: Int32) {
        guard id == engineID else { return }
        engineTimeout?.cancel()
        engine = nil
        engineID = nil
        if let take = active { camera.stop(take.id, cancel: true) }
        active = nil
        timeout?.cancel()
        if phase != .failed { update(.failed, "The recognizer stopped (\(code)). Reload it from Settings.") }
        dismissHUD()
    }

    @objc private func toggle() {
        if active != nil { finish(cancel: false); return }
        _ = begin(hold: false)
    }

    private func beginFromHold() -> Bool {
        let began = begin(hold: true)
        holdDown = began
        return began
    }

    private func begin(hold: Bool) -> Bool {
        guard phase == .ready, let engine else {
            if phase == .setup || phase == .failed { showSetup() }
            return false
        }
        guard cameraAllowed else {
            showSetup()
            requestCamera()
            return false
        }
        let label = trainingLabel ?? ""
        let mode: RecognitionMode = trainingLabel != nil ? .enroll : commandMode ? .commands : .dictation
        let id = UUID().uuidString
        active = Take(id: id, mode: mode, target: mode == .enroll ? nil : TextTarget.current(), hold: hold)
        update(.starting)
        showHUD("Starting the camera", "video")
        camera.start(CaptureRequest(id: id, mode: mode, label: label), engine: engine)
        let startup = DispatchWorkItem { [weak self] in
            guard let self, self.active?.id == id, self.phase == .starting else { return }
            self.cameraFailed(id, message: "The camera took too long to start.")
        }
        timeout = startup
        DispatchQueue.main.asyncAfter(deadline: .now() + 12, execute: startup)
        return true
    }

    private func cameraStarted(_ id: String) {
        guard active?.id == id, phase == .starting else { return }
        update(.recording)
        showHUD("Mouth your phrase", "record.circle.fill", .systemRed)
        timeout?.cancel()
        let work = DispatchWorkItem { [weak self] in
            guard self?.active?.id == id else { return }
            self?.finish(cancel: false)
        }
        timeout = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 10, execute: work)
    }

    private func cameraFailed(_ id: String, message: String) {
        guard active?.id == id else { return }
        timeout?.cancel()
        active = nil
        camera.stop(id, cancel: true)
        update(.ready, message)
        flash("Camera unavailable", "exclamationmark.circle")
    }

    @objc private func cancelRecording() { finish(cancel: true) }

    private func finish(cancel: Bool) {
        guard let take = active, phase == .starting || phase == .recording else { return }
        timeout?.cancel()
        let shouldCancel = cancel || phase == .starting
        camera.stop(take.id, cancel: shouldCancel)
        if shouldCancel {
            active = nil
            update(.ready, "Recording cancelled.")
            dismissHUD()
        } else {
            update(.processing)
            showHUD("Transcribing", "ellipsis")
            let work = DispatchWorkItem { [weak self] in
                guard let self, self.active?.id == take.id, self.phase == .processing else { return }
                self.active = nil
                self.engine?.shutdown()
                self.update(.failed, "Transcription timed out. Reload the model from Settings.")
                self.flash("Transcription timed out", "exclamationmark.circle")
            }
            timeout = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 45, execute: work)
        }
    }

    private func receive(_ response: EngineEvent) {
        if response.event == .ready {
            engineTimeout?.cancel()
            let device = response.device == "mps" ? "Metal" : "CPU"
            update(.ready, "Video only · \(device)")
            return
        }
        if response.event == .fatal {
            engineTimeout?.cancel()
            update(.failed, response.message ?? "The recognizer could not start.")
            dismissHUD()
            return
        }
        guard let take = active, response.id == take.id else { return }
        timeout?.cancel()
        active = nil
        if response.event == .error {
            update(.ready, response.message ?? "The take could not be recognized.")
            flash("Try another take", "arrow.counterclockwise")
            return
        }
        guard response.event == .result else { update(.ready); dismissHUD(); return }
        if take.mode == .enroll {
            let label = response.label ?? "command"
            update(.ready, "Saved “\(label)”. Record another example or select Personal Commands.")
            flash("Example saved", "checkmark")
            return
        }
        let raw = (response.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let text = take.mode == .dictation ? formatDictation(raw) : raw
        guard !text.isEmpty else {
            update(.ready, "No text recognized. Face the camera and try again.")
            flash("No result", "waveform")
            return
        }
        lastText = text
        let insertMode = take.mode == .dictation || automaticCommands
        let inserted = automaticPaste && insertMode && !holdDown && take.target?.paste(text) == true
        update(.ready, inserted ? "Sent to the editor." : "Result ready. Choose Copy Last Result.")
        flash(inserted ? "Sent to editor" : "Result ready to copy", inserted ? "checkmark" : "doc.on.doc")
    }

    private func showHUD(_ message: String, _ symbol: String, _ color: NSColor = .labelColor) {
        hideHUD?.cancel()
        hud.show(message, symbol: symbol, color: color)
    }

    private func flash(_ message: String, _ symbol: String) {
        showHUD(message, symbol)
        let work = DispatchWorkItem { [weak self] in self?.hud.hide() }
        hideHUD = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.8, execute: work)
    }

    private func dismissHUD() {
        hideHUD?.cancel()
        hud.hide()
    }

    @objc private func useDictation() {
        commandMode = false
        trainingLabel = nil
        render()
    }

    @objc private func useCommands() {
        commandMode = true
        trainingLabel = nil
        render()
    }

    @objc private func teach() {
        guard phase == .ready else { showSetup(); return }
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "Teach a personal command"
        alert.informativeText = "Enter the exact text you want inserted. After saving, use ⌘⇧Space to silently mouth the phrase and again to finish. Record several examples for at least two distinct commands."
        alert.addButton(withTitle: "Continue")
        alert.addButton(withTitle: "Cancel")
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 315, height: 26))
        field.placeholderString = "For example, müziği aç"
        alert.accessoryView = field
        alert.window.initialFirstResponder = field
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        let value = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !value.isEmpty else { return }
        trainingLabel = value
        update(.ready, "Recording examples for “\(value)”.")
    }

    @objc private func copyLast() {
        guard !lastText.isEmpty else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(lastText, forType: .string)
    }

    @objc private func showCommands() {
        do {
            try ensureDirectories()
            NSWorkspace.shared.open(commands)
        } catch { update(.failed, error.localizedDescription) }
    }

    @objc func showLog() {
        if files.fileExists(atPath: logURL.path) { NSWorkspace.shared.open(logURL) }
    }

    @objc private func chooseHead() {
        guard active == nil, installer == nil else { return }
        NSApp.activate(ignoringOtherApps: true)
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "npz") ?? .data]
        panel.prompt = "Load"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        defaults.set(url.path, forKey: "ctcHead")
        reloadEngine()
    }

    @objc private func clearHead() {
        guard active == nil, installer == nil else { return }
        defaults.removeObject(forKey: "ctcHead")
        reloadEngine()
    }

    private func reloadEngine() {
        engineTimeout?.cancel()
        engineID = nil
        engine?.shutdown()
        engine = nil
        startEngine()
    }

    @objc private func openDocs() {
        NSWorkspace.shared.open(URL(string: "https://github.com/efekurucay/opensilence/blob/main/docs/macos.md")!)
    }

    @objc private func quit() { NSApp.terminate(nil) }
}

func formatDictation(_ text: String) -> String {
    guard let first = text.first, text == text.uppercased() else { return text }
    let sentence = String(first).uppercased() + text.dropFirst().lowercased()
    return sentence.replacingOccurrences(of: "\\bi\\b", with: "I", options: .regularExpression)
}
