import AppKit

final class SetupWindow {
    let window: NSWindow
    let headline = NSTextField(labelWithString: "")
    let detail = NSTextField(wrappingLabelWithString: "")
    let model = NSButton(title: "", target: nil, action: nil)
    let camera = NSButton(title: "", target: nil, action: nil)
    let accessibility = NSButton(title: "", target: nil, action: nil)
    let accessibilityHelp = NSTextField(wrappingLabelWithString: "")
    let shortcut = NSPopUpButton()
    let hold = NSButton(checkboxWithTitle: "Hold right Command to dictate", target: nil, action: nil)
    let paste = NSButton(checkboxWithTitle: "Automatically insert unreviewed results", target: nil, action: nil)
    let pasteCommands = NSButton(checkboxWithTitle: "Insert personal commands automatically", target: nil, action: nil)
    let log = NSButton(title: "Show Setup Log", target: nil, action: nil)

    init(controller: AppController) {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 500, height: 540),
                          styleMask: [.titled, .closable, .miniaturizable], backing: .buffered,
                          defer: false)
        window.title = "OpenSilence"
        window.isReleasedWhenClosed = false
        window.center()

        let title = NSTextField(labelWithString: "OpenSilence")
        title.font = .systemFont(ofSize: 31, weight: .semibold)
        let instructions = NSTextField(wrappingLabelWithString:
            "Press the recording shortcut to start and finish. Wait for the recording indicator before mouthing a phrase.")
        instructions.textColor = .secondaryLabelColor
        let shortcutLabel = NSTextField(labelWithString: "Recording shortcut")
        shortcut.setAccessibilityLabel("Recording shortcut")
        let shortcuts = NSStackView(views: [shortcutLabel, shortcut])
        shortcuts.spacing = 10
        for choice in DictationShortcut.allCases {
            shortcut.addItem(withTitle: choice.title)
            shortcut.lastItem?.tag = choice.rawValue
        }
        shortcut.target = controller
        shortcut.action = #selector(AppController.changeShortcut(_:))
        let privacy = NSTextField(wrappingLabelWithString:
            "The camera runs during a take. Recognition stays on this Mac. Free dictation is experimental and uses an English research model.")
        privacy.font = .systemFont(ofSize: 12)
        privacy.textColor = .secondaryLabelColor
        headline.font = .systemFont(ofSize: 14, weight: .semibold)
        detail.font = .systemFont(ofSize: 12)
        detail.textColor = .secondaryLabelColor
        detail.maximumNumberOfLines = 3
        accessibilityHelp.font = .systemFont(ofSize: 12)
        accessibilityHelp.textColor = .secondaryLabelColor
        accessibilityHelp.isHidden = true

        let permissions = NSStackView(views: [camera, accessibility])
        permissions.orientation = .horizontal
        permissions.spacing = 10
        let setup = NSStackView(views: [model, log])
        setup.orientation = .horizontal
        setup.spacing = 10
        let stack = NSStackView(views: [title, instructions, headline, detail, setup, permissions, accessibilityHelp, paste,
                                        pasteCommands, shortcuts, hold, privacy])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 12
        stack.edgeInsets = NSEdgeInsets(top: 24, left: 25, bottom: 24, right: 25)
        stack.setCustomSpacing(20, after: instructions)
        stack.setCustomSpacing(17, after: permissions)
        stack.setCustomSpacing(17, after: hold)
        let root = NSView()
        root.addSubview(stack)
        stack.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            stack.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            stack.topAnchor.constraint(equalTo: root.topAnchor),
            stack.bottomAnchor.constraint(lessThanOrEqualTo: root.bottomAnchor),
            instructions.widthAnchor.constraint(equalToConstant: 448),
            detail.widthAnchor.constraint(equalToConstant: 448),
            accessibilityHelp.widthAnchor.constraint(equalToConstant: 448),
            privacy.widthAnchor.constraint(equalToConstant: 448),
        ])
        window.contentView = root

        bind(model, controller, #selector(AppController.installOrStart))
        bind(camera, controller, #selector(AppController.requestCamera))
        bind(accessibility, controller, #selector(AppController.requestAccessibility))
        bind(hold, controller, #selector(AppController.changeHold(_:)))
        bind(paste, controller, #selector(AppController.changePaste(_:)))
        bind(pasteCommands, controller, #selector(AppController.changePasteCommands(_:)))
        bind(log, controller, #selector(AppController.showLog))
        model.keyEquivalent = "\r"
    }

    private func bind(_ button: NSButton, _ controller: AppController, _ action: Selector) {
        button.target = controller
        button.action = action
    }
}

final class DraftReview: NSView {
    let editor = NSTextView(frame: NSRect(x: 0, y: 0, width: 354, height: 112))
    private let choices: [String]

    init(text: String, alternatives: [String]) {
        choices = [text] + alternatives
        let height: CGFloat = alternatives.isEmpty ? 112 : 148
        super.init(frame: NSRect(x: 0, y: 0, width: 354, height: height))
        let scroll = NSScrollView(frame: editor.frame)
        scroll.hasVerticalScroller = true
        scroll.borderType = .bezelBorder
        editor.autoresizingMask = [.width]
        editor.textContainerInset = NSSize(width: 8, height: 8)
        editor.font = .systemFont(ofSize: 15)
        editor.string = text
        scroll.documentView = editor
        addSubview(scroll)
        if !alternatives.isEmpty {
            let picker = NSPopUpButton(frame: NSRect(x: 0, y: 120, width: 354, height: 25))
            picker.setAccessibilityLabel("Draft alternatives")
            for (index, choice) in choices.enumerated() {
                let preview = choice.count > 50 ? String(choice.prefix(49)) + "…" : choice
                picker.addItem(withTitle: "\(index + 1). \(preview)")
            }
            picker.target = self
            picker.action = #selector(selectDraft(_:))
            addSubview(picker)
        }
    }

    required init?(coder: NSCoder) { nil }

    @objc private func selectDraft(_ sender: NSPopUpButton) {
        guard choices.indices.contains(sender.indexOfSelectedItem) else { return }
        editor.string = choices[sender.indexOfSelectedItem]
    }
}

final class CaptureStatus {
    private let panel: NSPanel
    private let title = NSTextField(labelWithString: "")
    private let signal = NSImageView()
    private let choices = (1...3).map { _ in NSTextField(labelWithString: "") }

    init() {
        panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 290, height: 46),
                        styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .floating
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .ignoresCycle]
        panel.ignoresMouseEvents = true
        let material = NSVisualEffectView()
        material.material = .hudWindow
        material.state = .active
        material.wantsLayer = true
        material.layer?.cornerRadius = 14
        material.layer?.masksToBounds = true
        let heading = NSStackView(views: [signal, title])
        heading.spacing = 9
        heading.alignment = .centerY
        for choice in choices {
            choice.font = .systemFont(ofSize: 13)
            choice.lineBreakMode = .byTruncatingTail
        }
        let stack = NSStackView(views: [heading] + choices)
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 6
        title.font = .systemFont(ofSize: 13, weight: .semibold)
        title.lineBreakMode = .byTruncatingTail
        signal.imageScaling = .scaleProportionallyDown
        material.addSubview(stack)
        stack.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            stack.centerXAnchor.constraint(equalTo: material.centerXAnchor),
            stack.centerYAnchor.constraint(equalTo: material.centerYAnchor),
            stack.leadingAnchor.constraint(greaterThanOrEqualTo: material.leadingAnchor, constant: 15),
            stack.trailingAnchor.constraint(lessThanOrEqualTo: material.trailingAnchor, constant: -15),
            signal.widthAnchor.constraint(equalToConstant: 15),
            signal.heightAnchor.constraint(equalToConstant: 15),
        ])
        panel.contentView = material
    }

    func show(_ message: String, symbol: String, color: NSColor = .labelColor, candidates: [String] = []) {
        title.stringValue = message
        signal.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
        signal.contentTintColor = color
        for (index, choice) in choices.enumerated() {
            choice.isHidden = !candidates.indices.contains(index)
            if !choice.isHidden { choice.stringValue = "⌘⌥\(index + 1)   \(candidates[index])" }
        }
        panel.setContentSize(NSSize(width: candidates.isEmpty ? 290 : 480,
                                    height: 46 + 22 * candidates.count))
        if let screen = NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) ?? NSScreen.main {
            let visible = screen.visibleFrame
            panel.setFrameOrigin(NSPoint(x: visible.midX - panel.frame.width / 2, y: visible.minY + 60))
        }
        panel.orderFrontRegardless()
    }

    func hide() { panel.orderOut(nil) }
}
