import AVFoundation
import Foundation

struct CaptureRequest {
    let id: String
    let mode: RecognitionMode
    let label: String
    let cameraID: String?
    let commandMatcher: String

    var message: [String: String] {
        ["op": "begin", "id": id, "mode": mode.rawValue, "label": label, "command_matcher": commandMatcher]
    }
}

final class Camera: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let sessionQueue = DispatchQueue(label: "app.opensilence.camera")
    private let frameQueue = DispatchQueue(label: "app.opensilence.frames")
    private var session: AVCaptureSession?
    private var observer: NSObjectProtocol?
    private var interruption: NSObjectProtocol?
    private var active: (request: CaptureRequest, engine: Engine, origin: TimeInterval?)?
    var onFirstFrame: ((String) -> Void)?
    var onFailure: ((String, String) -> Void)?

    static func devices() -> [AVCaptureDevice] {
        AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInWideAngleCamera, .external, .continuityCamera],
                                         mediaType: .video, position: .unspecified).devices
    }

    private static func device(_ id: String?) throws -> AVCaptureDevice {
        if let id {
            guard let selected = devices().first(where: { $0.uniqueID == id }) else {
                throw AppError("The selected camera is unavailable. Choose another from the Camera menu.")
            }
            return selected
        }
        guard let camera = AVCaptureDevice.systemPreferredCamera ?? AVCaptureDevice.default(for: .video) else {
            throw AppError("Connect a Mac camera and try again.")
        }
        return camera
    }

    func start(_ request: CaptureRequest, engine: Engine) {
        sessionQueue.async { [self] in
            do {
                guard self.session == nil else { throw AppError("The camera is busy.") }
                let device = try Self.device(request.cameraID)
                let input = try AVCaptureDeviceInput(device: device)
                let session = AVCaptureSession()
                if session.canSetSessionPreset(.vga640x480) { session.sessionPreset = .vga640x480 }
                let output = AVCaptureVideoDataOutput()
                output.alwaysDiscardsLateVideoFrames = true
                output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
                output.setSampleBufferDelegate(self, queue: self.frameQueue)
                guard session.canAddInput(input), session.canAddOutput(output) else {
                    throw AppError("The camera format is unavailable.")
                }
                session.addInput(input)
                session.addOutput(output)
                try self.frameQueue.sync {
                    try engine.control(request.message)
                    self.active = (request, engine, nil)
                }
                self.session = session
                self.observer = NotificationCenter.default.addObserver(
                    forName: AVCaptureSession.runtimeErrorNotification, object: session, queue: nil
                ) { [weak self] note in
                    let error = note.userInfo?[AVCaptureSessionErrorKey] as? Error
                    self?.fail(request.id, error?.localizedDescription ?? "The camera stopped.")
                }
                self.interruption = NotificationCenter.default.addObserver(
                    forName: AVCaptureSession.wasInterruptedNotification, object: session, queue: nil
                ) { [weak self] _ in self?.fail(request.id, "The camera was interrupted.") }
                session.startRunning()
                if !session.isRunning { self.fail(request.id, "The camera could not start.") }
            } catch {
                self.fail(request.id, error.localizedDescription)
            }
        }
    }

    func stop(_ id: String, cancel: Bool) {
        sessionQueue.async {
            self.end(id, cancel: cancel)
        }
    }

    private func end(_ id: String, cancel: Bool) {
        let matched = frameQueue.sync {
            guard let take = active, take.request.id == id else { return false }
            active = nil
            do { try take.engine.control(["op": cancel ? "cancel" : "finish", "id": id]) }
            catch { fail(id, error.localizedDescription) }
            return true
        }
        if matched {
            if let observer { NotificationCenter.default.removeObserver(observer) }
            if let interruption { NotificationCenter.default.removeObserver(interruption) }
            observer = nil
            interruption = nil
            if let session, session.isRunning { session.stopRunning() }
            session = nil
        }
    }

    private func fail(_ id: String, _ message: String) {
        DispatchQueue.main.async { [weak self] in self?.onFailure?(id, message) }
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard var take = active, let buffer = CMSampleBufferGetImageBuffer(sample) else { return }
        let now = CMSampleBufferGetPresentationTimeStamp(sample).seconds
        guard now.isFinite else { return }
        if take.origin == nil {
            take.origin = now
            active = take
            let id = take.request.id
            DispatchQueue.main.async { [weak self] in self?.onFirstFrame?(id) }
        }
        let elapsed = now - (take.origin ?? now)
        guard elapsed >= 0 && elapsed <= 11.5 else { return }
        do { try take.engine.frame(buffer, elapsed: elapsed) }
        catch {
            let id = take.request.id
            sessionQueue.async { self.end(id, cancel: true) }
            fail(id, error.localizedDescription)
        }
    }
}
