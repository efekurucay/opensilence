import AppKit
import ApplicationServices
import Carbon

final class GlobalShortcut {
    var toggle: (() -> Void)?
    var beganHold: (() -> Bool)?
    var endedHold: ((Bool) -> Void)?
    private var hotkey: EventHotKeyRef?
    private var handler: EventHandlerRef?
    private var globalMonitor: Any?
    private var localMonitor: Any?
    private var pending: DispatchWorkItem?
    private var holding = false
    private var armed = false

    func register() -> Bool {
        let id = EventHotKeyID(signature: 0x4F534C4E, id: 1)
        var event = EventTypeSpec(eventClass: OSType(kEventClassKeyboard),
                                  eventKind: UInt32(kEventHotKeyPressed))
        let status = InstallEventHandler(GetApplicationEventTarget(), { _, event, context in
            guard let event, let context else { return OSStatus(eventNotHandledErr) }
            var pressed = EventHotKeyID()
            let result = GetEventParameter(event, EventParamName(kEventParamDirectObject),
                                           EventParamType(typeEventHotKeyID), nil,
                                           MemoryLayout<EventHotKeyID>.size, nil, &pressed)
            guard result == noErr, pressed.signature == 0x4F534C4E, pressed.id == 1 else {
                return OSStatus(eventNotHandledErr)
            }
            let shortcut = Unmanaged<GlobalShortcut>.fromOpaque(context).takeUnretainedValue()
            shortcut.cancelHold()
            shortcut.toggle?()
            return noErr
        }, 1, &event, Unmanaged.passUnretained(self).toOpaque(), &handler)
        guard status == noErr else { return false }
        return RegisterEventHotKey(UInt32(kVK_Space), UInt32(cmdKey | shiftKey), id,
                                   GetApplicationEventTarget(), 0, &hotkey) == noErr
    }

    func enableHold(_ enabled: Bool) -> Bool {
        if !enabled {
            if let globalMonitor { NSEvent.removeMonitor(globalMonitor) }
            if let localMonitor { NSEvent.removeMonitor(localMonitor) }
            globalMonitor = nil
            localMonitor = nil
            cancelHold()
            return true
        }
        if globalMonitor != nil { return true }
        guard AXIsProcessTrusted() else { return false }
        let mask: NSEvent.EventTypeMask = [.flagsChanged, .keyDown]
        globalMonitor = NSEvent.addGlobalMonitorForEvents(matching: mask) { [weak self] event in
            self?.monitor(event)
        }
        guard globalMonitor != nil else { return false }
        localMonitor = NSEvent.addLocalMonitorForEvents(matching: mask) { [weak self] event in
            self?.monitor(event)
            return event
        }
        return true
    }

    private func monitor(_ event: NSEvent) {
        guard event.type == .flagsChanged else {
            if armed { cancelHold() }
            return
        }
        if event.keyCode != UInt16(kVK_RightCommand) {
            if armed { cancelHold() }
            return
        }
        // The device-specific modifier bit distinguishes right from left Command.
        let isDown = event.modifierFlags.rawValue & 0x10 != 0
        if !isDown {
            pending?.cancel()
            pending = nil
            armed = false
            if holding {
                holding = false
                endedHold?(false)
            }
            return
        }
        let other: NSEvent.ModifierFlags = [.control, .option, .shift, .function]
        guard event.modifierFlags.intersection(other).isEmpty, !armed else { return }
        armed = true
        let work = DispatchWorkItem { [weak self] in
            guard let self, self.armed else { return }
            self.holding = self.beganHold?() ?? false
        }
        pending = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.23, execute: work)
    }

    private func cancelHold() {
        pending?.cancel()
        pending = nil
        armed = false
        if holding {
            holding = false
            endedHold?(true)
        }
    }

    deinit {
        _ = enableHold(false)
        if let hotkey { UnregisterEventHotKey(hotkey) }
        if let handler { RemoveEventHandler(handler) }
    }
}

struct TextTarget {
    let pid: pid_t
    let element: AXUIElement?
    let selection: CFTypeRef?

    static func focused(_ pid: pid_t) -> AXUIElement? {
        var result: CFTypeRef?
        let app = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(app, 0.15)
        guard AXUIElementCopyAttributeValue(app, kAXFocusedUIElementAttribute as CFString,
                                             &result) == .success,
              let result, CFGetTypeID(result) == AXUIElementGetTypeID() else { return nil }
        return (result as! AXUIElement)
    }

    static func current() -> TextTarget? {
        guard let app = NSWorkspace.shared.frontmostApplication,
              app.processIdentifier != ProcessInfo.processInfo.processIdentifier else { return nil }
        let element = AXIsProcessTrusted() ? focused(app.processIdentifier) : nil
        return TextTarget(pid: app.processIdentifier, element: element,
                          selection: element.flatMap { attribute($0, kAXSelectedTextRangeAttribute) })
    }

    private static func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else { return nil }
        return value
    }

    private func verifiedElement() -> AXUIElement? {
        guard AXIsProcessTrusted(),
              NSWorkspace.shared.frontmostApplication?.processIdentifier == pid,
              let element, let current = Self.focused(pid), CFEqual(element, current) else { return nil }
        AXUIElementSetMessagingTimeout(current, 0.15)
        guard (Self.attribute(current, kAXSubroleAttribute) as? String) != kAXSecureTextFieldSubrole else {
            return nil
        }
        if let selection {
            guard let latest = Self.attribute(current, kAXSelectedTextRangeAttribute),
                  CFEqual(selection, latest) else { return nil }
        }
        return current
    }

    func paste(_ text: String) -> Bool {
        guard let current = verifiedElement() else { return false }
        var canInsert: DarwinBoolean = false
        if AXUIElementIsAttributeSettable(current, kAXSelectedTextAttribute as CFString, &canInsert) == .success,
           canInsert.boolValue,
           verifiedElement() != nil,
           AXUIElementSetAttributeValue(current, kAXSelectedTextAttribute as CFString, text as CFString) == .success {
            return true
        }
        let role = Self.attribute(current, kAXRoleAttribute) as? String
        guard [kAXTextFieldRole, kAXTextAreaRole, kAXComboBoxRole].contains(role ?? "") else { return false }

        let pasteboard = NSPasteboard.general
        let originalChange = pasteboard.changeCount
        var snapshot: [NSPasteboardItem] = []
        var snapshotSize = 0
        for item in pasteboard.pasteboardItems ?? [] {
            let saved = NSPasteboardItem()
            for type in item.types {
                guard !type.rawValue.localizedCaseInsensitiveContains("filepromise"),
                      let data = item.data(forType: type) else { return false }
                snapshotSize += data.count
                guard snapshotSize <= 16 * 1024 * 1024, saved.setData(data, forType: type) else { return false }
            }
            snapshot.append(saved)
        }
        guard let source = CGEventSource(stateID: .privateState),
              let down = CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(kVK_ANSI_V), keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(kVK_ANSI_V), keyDown: false),
              verifiedElement() != nil, pasteboard.changeCount == originalChange
        else { return false }
        pasteboard.clearContents()
        guard pasteboard.setString(text, forType: .string) else {
            if !snapshot.isEmpty { pasteboard.writeObjects(snapshot) }
            return false
        }
        let change = pasteboard.changeCount
        down.flags = .maskCommand
        up.flags = .maskCommand
        down.postToPid(pid)
        up.postToPid(pid)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) {
            guard pasteboard.changeCount == change else { return }
            pasteboard.clearContents()
            if !snapshot.isEmpty { pasteboard.writeObjects(snapshot) }
        }
        return true
    }
}
