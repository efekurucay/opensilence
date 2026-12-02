import AVFoundation
import Foundation

enum RecognitionMode: String, Encodable {
    case dictation, commands, enroll
}

struct EngineEvent: Decodable {
    enum Kind: String, Decodable {
        case ready, tracking, result, error, fatal, cancelled
    }

    let event: Kind
    let id: String?
    let device: String?
    let message: String?
    let hint: String?
    let text: String?
    let alternatives: [String]?
    let label: String?
    let commandCount: Int?
    let commandLabels: [String]?
    let examplesForLabel: Int?
    let faceVisible: Bool?
    let requiresReview: Bool?
}

final class Engine {
    let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private var pending = Data()
    private let receive: (EngineEvent) -> Void
    private let onExit: (Int32) -> Void

    init(runtime: URL, resources: URL, commands: URL, log: FileHandle,
         head: URL?, receive: @escaping (EngineEvent) -> Void,
         onExit: @escaping (Int32) -> Void) {
        self.receive = receive
        self.onExit = onExit
        process.executableURL = runtime.appendingPathComponent(".venv/bin/python")
        process.arguments = ["-B", "-P", "-m", "opensilence.macos_worker", "--runtime", runtime.path,
                             "--commands", commands.path]
        if let head { process.arguments! += ["--ctc-head", head.path] }
        var environment = ProcessInfo.processInfo.environment
        environment.removeValue(forKey: "PYTHONHOME")
        environment["PYTHONPATH"] = resources.appendingPathComponent("python").path
        environment["PYTHONNOUSERSITE"] = "1"
        environment["PYTHONUNBUFFERED"] = "1"
        process.environment = environment
        process.standardInput = input
        process.standardOutput = output
        process.standardError = log
    }

    func launch() throws {
        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            self?.read(data)
        }
        process.terminationHandler = { [weak self] process in
            DispatchQueue.main.async { self?.onExit(process.terminationStatus) }
        }
        do { try process.run() }
        catch {
            output.fileHandleForReading.readabilityHandler = nil
            throw error
        }
    }

    private func read(_ chunk: Data) {
        pending.append(chunk)
        while let end = pending.firstIndex(of: 10) {
            let line = pending[..<end]
            pending.removeSubrange(...end)
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            guard let object = try? decoder.decode(EngineEvent.self, from: line) else { continue }
            DispatchQueue.main.async { [weak self] in self?.receive(object) }
        }
        if pending.count > 1_048_576 { pending.removeAll() }
    }

    func control(_ object: [String: Any]) throws {
        var packet = Data()
        packet.append(74)
        packet.append(try JSONSerialization.data(withJSONObject: object))
        try send(packet)
    }

    func frame(_ buffer: CVPixelBuffer, elapsed: Double) throws {
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        let stride = CVPixelBufferGetBytesPerRow(buffer)
        guard width <= 1920, height <= 1080, stride <= Int(UInt16.max),
              15 + height * stride <= 8 * 1024 * 1024 else {
            throw AppError("The camera returned an unsupported frame size.")
        }
        guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else {
            throw AppError("The camera frame could not be read.")
        }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let address = CVPixelBufferGetBaseAddress(buffer) else {
            throw AppError("The camera frame was empty.")
        }
        var packet = Data(capacity: 15 + height * stride)
        packet.append(70)
        packet.appendInteger(elapsed.bitPattern)
        packet.appendInteger(UInt16(width))
        packet.appendInteger(UInt16(height))
        packet.appendInteger(UInt16(stride))
        packet.append(address.assumingMemoryBound(to: UInt8.self), count: height * stride)
        try send(packet)
    }

    private func send(_ packet: Data) throws {
        var length = Data()
        length.appendInteger(UInt32(packet.count))
        let pipe = input.fileHandleForWriting
        try pipe.write(contentsOf: length)
        try pipe.write(contentsOf: packet)
    }

    func shutdown() {
        output.fileHandleForReading.readabilityHandler = nil
        if process.isRunning { process.terminate() }
    }
}

private extension Data {
    mutating func appendInteger<T: FixedWidthInteger>(_ integer: T) {
        var value = integer.bigEndian
        Swift.withUnsafeBytes(of: &value) { append(contentsOf: $0) }
    }
}

struct AppError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}
