import CoreMotion
import Darwin
import Foundation

struct MotionStatus: Encodable {
    let available: Bool
    let authorization: String
}

struct MotionSample: Encodable {
    let timestamp: TimeInterval
    let received: TimeInterval
    let location: String?
    let values: [Double]
}

@main
struct HeadphoneMotion {
    static func main() throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard arguments == ["--check"] || arguments == ["--stream"] else {
            fail("Usage: OpenSilenceMotion --check | --stream", status: 64)
        }

        let manager = CMHeadphoneMotionManager()
        let authorization = CMHeadphoneMotionManager.authorizationStatus()
        if arguments == ["--check"] {
            try write(MotionStatus(available: manager.isDeviceMotionAvailable,
                                   authorization: authorizationName(authorization)))
            return
        }

        guard authorization == .authorized || authorization == .notDetermined else {
            fail("Headphone motion access is \(authorizationName(authorization)).")
        }
        guard manager.isDeviceMotionAvailable else {
            fail("Headphone motion is unavailable. Connect supported headphones and put them on.")
        }

        let loop = CFRunLoopGetMain()
        signal(SIGPIPE, SIG_IGN)
        signal(SIGTERM, SIG_IGN)
        signal(SIGINT, SIG_IGN)
        let termination = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        let interrupt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        let input = FileHandle.standardInput
        let output = FileHandle.standardOutput
        var outputStatus = stat()
        var outputFlags: Int32?
        if fstat(output.fileDescriptor, &outputStatus) == 0, outputStatus.st_mode & S_IFMT == S_IFIFO {
            // The lifecycle controls share the main run loop with motion callbacks.
            // A slow pipe reader must not block EOF or signal handling.
            let flags = fcntl(output.fileDescriptor, F_GETFL)
            guard flags >= 0, fcntl(output.fileDescriptor, F_SETFL, flags | O_NONBLOCK) == 0 else {
                fail("Could not configure the headphone motion output pipe.")
            }
            outputFlags = flags
        }

        var stopping = false
        let stop = {
            guard !stopping else { return }
            stopping = true
            CFRunLoopStop(loop)
        }
        input.readabilityHandler = { handle in
            if handle.availableData.isEmpty {
                DispatchQueue.main.async(execute: stop)
            }
        }
        termination.setEventHandler(handler: stop)
        interrupt.setEventHandler(handler: stop)
        termination.resume()
        interrupt.resume()

        var streamError: String?
        manager.startDeviceMotionUpdates(to: .main) { sample, error in
            if let error {
                streamError = error.localizedDescription
                stop()
                return
            }
            guard !stopping, let sample else { return }
            let received = ProcessInfo.processInfo.systemUptime
            let rotation = sample.rotationRate
            let acceleration = sample.userAcceleration
            let values = [rotation.x, rotation.y, rotation.z,
                          acceleration.x, acceleration.y, acceleration.z]
            guard sample.timestamp.isFinite, received.isFinite, values.allSatisfy(\.isFinite) else { return }
            let location: String?
            switch sample.sensorLocation {
            case .headphoneLeft: location = "left"
            case .headphoneRight: location = "right"
            default: location = nil
            }
            let record = MotionSample(timestamp: sample.timestamp, received: received,
                                      location: location, values: values)
            guard let data = try? encode(record) else { return }
            let written = data.withUnsafeBytes { Darwin.write(output.fileDescriptor, $0.baseAddress, $0.count) }
            if written == data.count { return }
            if written < 0 && (errno == EAGAIN || errno == EINTR) { return }
            if written >= 0 || errno != EPIPE {
                streamError = "Could not write a headphone motion sample."
            }
            stop()
        }

        withExtendedLifetime((termination, interrupt)) { CFRunLoopRun() }
        manager.stopDeviceMotionUpdates()
        input.readabilityHandler = nil
        if let outputFlags {
            _ = fcntl(output.fileDescriptor, F_SETFL, outputFlags)
        }
        if let streamError { fail(streamError) }
    }

    static func authorizationName(_ status: CMAuthorizationStatus) -> String {
        switch status {
        case .notDetermined: return "notDetermined"
        case .restricted: return "restricted"
        case .denied: return "denied"
        case .authorized: return "authorized"
        @unknown default: return "unknown"
        }
    }

    static func encode<Record: Encodable>(_ record: Record) throws -> Data {
        var data = try JSONEncoder().encode(record)
        data.append(10)
        return data
    }

    static func write<Record: Encodable>(_ record: Record) throws {
        try FileHandle.standardOutput.write(contentsOf: encode(record))
    }

    static func fail(_ message: String, status: Int32 = 2) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        exit(status)
    }
}
