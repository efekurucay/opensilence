import AppKit
import AVFoundation
import ApplicationServices
import Darwin
import Foundation
import UniformTypeIdentifiers

final class AppController: NSObject, NSApplicationDelegate, NSMenuDelegate {
    private enum Phase { case setup, installing, loading, ready, starting, recording, processing, failed }

    private struct Take {
        let id: String
        let mode: RecognitionMode
        let target: TextTarget?
        let hold: Bool
        let reviewOnly: Bool
        let isPractice: Bool
    }

    private let defaults = UserDefaults.standard
    private let files = FileManager.default
    private let shortcut = GlobalShortcut()
    private let camera = Camera()
    private lazy var setup = SetupWindow(controller: self)
    private lazy var hud = CaptureStatus()
    private let bar = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
    private let menu = NSMenu()
    private let cameras = NSMenu(title: "Camera")

    private var phase: Phase = .setup
    private var detail = ""
    private var active: Take?
    private var timeout: DispatchWorkItem?
    private var hideHUD: DispatchWorkItem?
    private var engine: Engine?
    private var engineID: UUID?
    private var engineTimeout: DispatchWorkItem?
    private lazy var installer = RuntimeInstaller(resources: resources, runtime: runtime)
    private var pendingRepair = false
    private var lastText = ""
    private var lastAlternatives: [String] = []
    private var lastDictationCandidates: [String] = []
    private let dictationChoices = DictationChoices()
    private var draftTarget: TextTarget?
    private var commandMode = false
    private var trainingLabel: String?
    private var commandCount: Int?
    private var commandLabels: [String] = []
    private var practice: PracticeRound?
    private var practiceReport: String?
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
    private var automaticPaste: Bool { defaults.bool(forKey: "automaticPaste") }
    private var automaticCommands: Bool { defaults.bool(forKey: "automaticCommands") }
    private var elasticCommands: Bool { defaults.bool(forKey: "elasticCommands") }
    private var cameraAllowed: Bool { AVCaptureDevice.authorizationStatus(for: .video) == .authorized }
    private var cameraID: String? { defaults.string(forKey: "cameraID") }

    func applicationDidFinishLaunching(_ notification: Notification) {
        signal(SIGPIPE, SIG_IGN)
        bar.menu = menu
        cameras.delegate = self
        updateCameraMenu([])
        shortcut.toggle = { [weak self] in self?.toggle() }
        shortcut.chooseDraft = { [weak self] index in self?.chooseDraft(index) }
        shortcut.beganHold = { [weak self] in self?.beginFromHold() ?? false }
        shortcut.endedHold = { [weak self] cancel in
            guard let self else { return }
            self.holdDown = false
            if self.active?.hold == true { self.finish(cancel: cancel) }
        }
        let preferred = DictationShortcut(rawValue: defaults.integer(forKey: "dictationShortcut"))
        for choice in ([preferred].compactMap { $0 } + DictationShortcut.allCases) {
            if shortcut.register(choice) { break }
        }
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
        installer.cancel()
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
        if shortcut.binding == nil {
            let line = NSMenuItem(title: "Shortcut unavailable. Use this menu to record.", action: nil, keyEquivalent: "")
            line.isEnabled = false
            menu.addItem(line)
        }
        menu.addItem(.separator())
        if phase == .ready {
            let action = practice?.prompt.map { "Practice · \($0.instruction)" }
                ?? trainingLabel.map { "Record example for “\($0)”" } ?? "Start silent recording"
            let key = shortcut.binding.map { " (\($0.title))" } ?? ""
            item(action + key, #selector(toggle))
        } else if phase == .starting || phase == .recording {
            item("Finish recording", #selector(toggle))
            item("Cancel recording", #selector(cancelRecording))
        } else if phase == .setup || phase == .failed {
            item("Model Setup…", #selector(showSetup))
        }
        if practice != nil {
            item("End Practice", #selector(endPractice))
        } else {
            item("English Dictation", #selector(useDictation)).state = !commandMode && trainingLabel == nil ? .on : .off
            let progress = commandCount.map { $0 < 2 ? " (\($0)/2 taught)" : "" } ?? ""
            item("Personal Commands" + progress, #selector(useCommands)).state =
                commandMode && trainingLabel == nil ? .on : .off
            if commandMode {
                item("Match Varying Command Pace (Review Only)", #selector(changeCommandMatcher)).state =
                    elasticCommands ? .on : .off
            }
            item("Teach a Command…", #selector(teach))
            if phase == .ready && commandLabels.count >= 2 {
                item("Practice Personal Commands…", #selector(startPractice))
            }
        }
        if practiceReport != nil { item("Last Practice Results…", #selector(showPracticeResults)) }
        if !lastText.isEmpty {
            item("Copy Last Result", #selector(copyLast))
            item("Review Last Result…", #selector(reviewLast))
        }
        menu.addItem(.separator())
        let cameraMenu = NSMenuItem(title: "Camera", action: nil, keyEquivalent: "")
        cameraMenu.submenu = cameras
        menu.addItem(cameraMenu)
        item("Settings…", #selector(showSetup))
        item("Command Examples", #selector(showCommands))
        item("Load Research CTC Head…", #selector(chooseHead))
        if defaults.string(forKey: "ctcHead") != nil {
            item("Use Standard Dictation Model", #selector(clearHead))
        }
        item("Open Documentation", #selector(openDocs))
        item("Quit OpenSilence", #selector(quit)).keyEquivalent = "q"

        if setup.window.isVisible {
            if let choice = shortcut.binding {
                setup.shortcut.selectItem(withTag: choice.rawValue)
            } else {
                setup.shortcut.select(nil)
            }
            setup.headline.stringValue = headline
            setup.detail.stringValue = detail.isEmpty
                ? (installed ? "The model is stored locally." : "First setup downloads about 1.5 GB. Keep OpenSilence open while it installs.")
                : detail
            setup.model.title = phase == .installing ? "Cancel Setup" : installed && phase == .failed
                ? "Repair Runtime" : installed ? "Load Model" : "Download Model"
            setup.model.isEnabled = phase == .setup || phase == .failed || phase == .installing
            setup.camera.title = cameraAllowed ? "Camera Allowed" : "Allow Camera"
            setup.camera.isEnabled = !cameraAllowed
            let accessibilityAllowed = AXIsProcessTrusted()
            setup.accessibility.title = accessibilityAllowed ? "Accessibility Allowed" : "Request Accessibility…"
            setup.accessibility.isEnabled = !accessibilityAllowed
            setup.accessibilityHelp.isHidden = accessibilityAllowed || setup.accessibilityHelp.stringValue.isEmpty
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

    func menuWillOpen(_ menu: NSMenu) {
        if menu === cameras { updateCameraMenu(Camera.devices()) }
    }

    private func updateCameraMenu(_ devices: [AVCaptureDevice]) {
        cameras.removeAllItems()
        func add(_ title: String, id: String?) {
            let item = NSMenuItem(title: title, action: #selector(selectCamera(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = id
            item.state = id == cameraID ? .on : .off
            cameras.addItem(item)
        }
        add("System Default", id: nil)
        for device in devices {
            add(device.localizedName, id: device.uniqueID)
        }
        if let cameraID, !devices.contains(where: { $0.uniqueID == cameraID }) {
            cameras.addItem(.separator())
            let unavailable = NSMenuItem(title: "Selected camera unavailable", action: nil, keyEquivalent: "")
            unavailable.state = .on
            cameras.addItem(unavailable)
        }
    }

    @objc private func selectCamera(_ sender: NSMenuItem) {
        if let id = sender.representedObject as? String { defaults.set(id, forKey: "cameraID") }
        else { defaults.removeObject(forKey: "cameraID") }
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
        if AXIsProcessTrustedWithOptions([key: true] as CFDictionary) {
            retryHold()
        } else {
            let version = ProcessInfo.processInfo.operatingSystemVersion
            let panel = version.majorVersion == 27 && version.minorVersion < 3
                ? "Device Control and Data Access" : "Accessibility"
            setup.accessibilityHelp.stringValue =
                "In System Settings → Privacy & Security → \(panel), allow OpenSilence. Add it from Applications if it is missing."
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
        if shortcut.enableHold(enabled) {
            render()
        } else {
            requestAccessibility()
        }
    }

    @objc func changeShortcut(_ sender: NSPopUpButton) {
        guard let choice = DictationShortcut(rawValue: sender.selectedTag()) else { return }
        if shortcut.register(choice) {
            defaults.set(choice.rawValue, forKey: "dictationShortcut")
            render()
        } else {
            render()
            setup.detail.stringValue = "\(choice.title) is unavailable. Choose a different shortcut."
        }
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
            installer.cancel()
            return
        }
        let repair = installed && phase == .failed
        if installed && !repair {
            startEngine()
            return
        }
        guard !installer.isBusy else { return }
        if repair, let engine {
            pendingRepair = true
            engine.shutdown()
            update(.failed, "Waiting for the recognizer to stop before repair…")
            return
        }
        do {
            try installer.start(repair: repair, log: logHandle()) { [weak self] line in
                guard let self, self.phase == .installing else { return }
                self.detail = line
                self.render()
            } finished: { [weak self] status in
                guard let self else { return }
                if status == 0 && self.installed { self.startEngine() }
                else if status == 130 || status == 143 { self.update(.setup, "Setup cancelled.") }
                else { self.update(.failed, "Setup stopped. Review the log, then retry.") }
            }
            update(.installing, "Preparing the local model and Python runtime…")
        } catch {
            update(.failed, error.localizedDescription)
        }
    }

    private func startEngine() {
        guard installed else { update(.setup); return }
        guard engine == nil, !installer.isBusy else { return }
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
        if pendingRepair {
            pendingRepair = false
            installOrStart()
        }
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
        let isPractice = practice != nil
        let mode: RecognitionMode = isPractice ? .commands
            : trainingLabel != nil ? .enroll : commandMode ? .commands : .dictation
        if mode == .commands, let commandCount, commandCount < 2 {
            explainMissingCommands(commandCount)
            return false
        }
        if mode != .enroll && !isPractice {
            lastText = ""
            lastAlternatives = []
            lastDictationCandidates = []
        }
        let id = UUID().uuidString
        let useDTW = mode == .commands && elasticCommands
        active = Take(id: id, mode: mode, target: mode == .enroll || isPractice ? nil : TextTarget.current(),
                      hold: hold, reviewOnly: useDTW, isPractice: isPractice)
        update(.starting)
        showHUD("Starting the camera", "video")
        camera.start(CaptureRequest(id: id, mode: mode, label: label, cameraID: cameraID,
                                    commandMatcher: useDTW ? "dtw" : "shift"), engine: engine)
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
        showHUD("Finding your face", "viewfinder")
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
            commandCount = response.commandCount
            commandLabels = response.commandLabels ?? []
            let device = response.device == "mps" ? "Metal" : "CPU"
            update(.ready, response.message ?? "Video only · \(device)")
            return
        }
        if response.event == .fatal {
            engineTimeout?.cancel()
            update(.failed, response.message ?? "The recognizer could not start.")
            dismissHUD()
            return
        }
        guard let take = active, response.id == take.id else { return }
        if response.event == .tracking {
            guard phase == .recording, let visible = response.faceVisible else { return }
            if visible {
                showHUD(practice?.prompt?.instruction ?? "Mouth your phrase", "record.circle.fill", .systemRed)
            } else {
                showHUD("Face the camera", "viewfinder")
            }
            return
        }
        timeout?.cancel()
        active = nil
        if take.isPractice, response.event == .result || response.event == .error {
            let text = response.text ?? ""
            let outcome: PracticeRound.Outcome = response.event == .error ? .unusable
                : text.isEmpty ? .rejected : .recognized(text)
            gradePractice(outcome, hint: response.hint)
            return
        }
        if response.event == .error {
            update(.ready, response.message ?? "The take could not be recognized.")
            flash(response.hint ?? "Recording could not be processed", "arrow.counterclockwise", duration: 2.6)
            return
        }
        guard response.event == .result else { update(.ready); dismissHUD(); return }
        if take.mode == .enroll {
            let label = response.label ?? "command"
            commandCount = response.commandCount
            commandLabels = response.commandLabels ?? []
            let count = response.examplesForLabel ?? 1
            let progress = count == 1 ? "1 example" : "\(count) examples"
            let next = commandCount == 1 ? "Teach a different phrase to start." : "Personal Commands is ready."
            update(.ready, "“\(label)” · \(progress). \(next)")
            flash("Saved · \(progress)", "checkmark")
            return
        }
        let raw = (response.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let text = take.mode == .dictation ? formatDictation(raw) : raw
        guard !text.isEmpty else {
            update(.ready, response.message ?? "No text recognized. Face the camera and try again.")
            flash(response.hint ?? "No result", "waveform")
            return
        }
        let alternatives = (response.alternatives ?? []).map(formatDictation)
        var seen = Set<String>()
        let candidates = ([text] + alternatives).filter { !$0.isEmpty && seen.insert($0).inserted }
        lastDictationCandidates = take.mode == .dictation ? candidates : []
        let ranked = take.mode == .dictation ? dictationChoices.ranked(candidates) : candidates
        lastText = ranked.first ?? text
        lastAlternatives = Array(ranked.dropFirst())
        let limitedMotion = response.requiresReview == true
        let insertMode = take.mode == .dictation || automaticCommands
        let inserted = automaticPaste && insertMode && !holdDown && !take.reviewOnly && !limitedMotion
            && take.target?.paste(lastText, joiningWords: take.mode == .dictation) == true
        if !inserted, take.mode == .dictation, !holdDown, let target = take.target, target.isCurrent,
           shortcut.registerDraftKeys(count: ranked.count) {
            update(.ready, "Draft ready. Choose a numbered candidate.")
            showDraftChoices(ranked, target: target)
            return
        }
        if limitedMotion {
            update(.ready, "Limited mouth movement. Check the draft in Review Last Result.")
            flash("Review draft in the menu", "doc.on.doc")
        } else {
            update(.ready, inserted ? "Sent to the editor." : "Draft ready. Choose Review Last Result.")
            flash(inserted ? "Sent to editor" : "Draft ready in the menu", inserted ? "checkmark" : "doc.on.doc")
        }
    }

    private func showHUD(_ message: String, _ symbol: String, _ color: NSColor = .labelColor) {
        hideHUD?.cancel()
        clearDraftTarget()
        hud.show(message, symbol: symbol, color: color)
    }

    private func showDraftChoices(_ candidates: [String], target: TextTarget) {
        hideHUD?.cancel()
        draftTarget = target
        hud.show("Choose text to insert", symbol: "list.number", candidates: Array(candidates.prefix(3)))
        let work = DispatchWorkItem { [weak self] in
            self?.dismissHUD()
            self?.update(.ready, "Draft ready. Choose Review Last Result.")
        }
        hideHUD = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 20, execute: work)
    }

    private func clearDraftTarget() {
        draftTarget = nil
        shortcut.clearDraftKeys()
    }

    private func chooseDraft(_ index: Int) {
        let candidates = [lastText] + lastAlternatives
        guard phase == .ready, !holdDown, let target = draftTarget, candidates.indices.contains(index) else { return }
        let selected = candidates[index]
        let inserted = target.paste(selected, joiningWords: true)
        if inserted { dictationChoices.remember(selected, from: lastDictationCandidates) }
        lastAlternatives = candidates.filter { $0 != selected }
        lastText = selected
        update(.ready, inserted ? "Sent to the editor." : "Editor focus changed. Your choice is still available to copy.")
        flash(inserted ? "Sent to editor" : "Draft ready in the menu", inserted ? "checkmark" : "doc.on.doc")
    }

    private func flash(_ message: String, _ symbol: String, duration: TimeInterval = 1.8) {
        showHUD(message, symbol)
        let work = DispatchWorkItem { [weak self] in self?.hud.hide() }
        hideHUD = work
        DispatchQueue.main.asyncAfter(deadline: .now() + duration, execute: work)
    }

    private func dismissHUD() {
        hideHUD?.cancel()
        clearDraftTarget()
        hud.hide()
    }

    @objc private func useDictation() {
        commandMode = false
        trainingLabel = nil
        render()
    }

    @objc private func useCommands() {
        guard phase == .ready else { return }
        if let commandCount, commandCount < 2 {
            explainMissingCommands(commandCount)
            return
        }
        commandMode = true
        trainingLabel = nil
        render()
    }

    private func explainMissingCommands(_ count: Int) {
        update(.ready, "\(count) of 2 distinct commands taught. Choose Teach a Command and enter a different phrase.")
        flash(count == 0 ? "Teach two different commands" : "Teach a second command", "plus.circle")
    }

    @objc private func startPractice() {
        guard phase == .ready, commandLabels.count >= 2 else { return }
        let round = PracticeRound(labels: Array(commandLabels.shuffled().prefix(4)))
        guard let first = round.prompt else { return }
        practice = round
        update(.ready, "Practice \(round.progress) · \(first.instruction)")
        flash("Practice ready · Press \(shortcut.binding?.title ?? "Record")", "checkmark")
    }

    @objc private func endPractice() {
        guard let round = practice else { return }
        practice = nil
        if active?.isPractice == true && (phase == .starting || phase == .recording) {
            finish(cancel: true)
        }
        if phase == .ready { update(.ready, "Practice ended · \(round.completed) takes") }
    }

    private func gradePractice(_ outcome: PracticeRound.Outcome, hint: String?) {
        guard var round = practice else { update(.ready); dismissHUD(); return }
        let feedback = round.record(outcome, hint: hint)
        if let next = round.prompt {
            practice = round
            update(.ready, "\(feedback) · Next \(round.progress): \(next.instruction)")
            flash(feedback, "list.bullet")
        } else {
            practice = nil
            practiceReport = round.summary
            update(.ready, "Practice complete. Choose Last Practice Results.")
            flash("\(feedback) · Practice finished", "checkmark", duration: 3)
        }
    }

    @objc private func showPracticeResults() {
        guard let practiceReport else { return }
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "Personal Commands practice"
        alert.informativeText = practiceReport
        alert.addButton(withTitle: "Done")
        alert.runModal()
    }

    @objc private func changeCommandMatcher() {
        defaults.set(!elasticCommands, forKey: "elasticCommands")
        render()
    }

    @objc private func teach() {
        guard phase == .ready else { showSetup(); return }
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "Teach a personal command"
        alert.informativeText = "Enter the exact text you want inserted. Use your recording shortcut or the OpenSilence menu to start and finish. Record several examples for at least two distinct commands."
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

    @objc private func reviewLast() {
        guard !lastText.isEmpty else { return }
        dismissHUD()
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "Review last result"
        alert.addButton(withTitle: "Copy")
        alert.addButton(withTitle: "Close")
        let draft = DraftReview(text: lastText, alternatives: lastAlternatives)
        alert.accessoryView = draft
        alert.window.initialFirstResponder = draft.editor
        guard alert.runModal() == .alertFirstButtonReturn else { return }
        let text = draft.editor.string.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        dictationChoices.remember(text, from: lastDictationCandidates)
        lastText = text
        lastAlternatives.removeAll()
        copyLast()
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
        guard active == nil, !installer.isBusy else { return }
        NSApp.activate(ignoringOtherApps: true)
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "npz") ?? .data]
        panel.prompt = "Load"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        defaults.set(url.path, forKey: "ctcHead")
        reloadEngine()
    }

    @objc private func clearHead() {
        guard active == nil, !installer.isBusy else { return }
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
