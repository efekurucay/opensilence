import AVFoundation
import Foundation

private final class Outcome {
    var result: EngineEvent?
    var error: Error?
    var frames = 0
}

@main
struct EngineSmoke {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count == 6, let start = Double(args[4]), let duration = Double(args[5]),
              start >= 0, (0.5...10).contains(duration) else {
            throw AppError("Usage: EngineSmoke RUNTIME RESOURCES VIDEO START_SECONDS DURATION_SECONDS")
        }
        let resources = URL(fileURLWithPath: args[2])
        let video = URL(fileURLWithPath: args[3])
        let outcome = Outcome()
        var engine: Engine!
        engine = Engine(runtime: URL(fileURLWithPath: args[1]), resources: resources,
                        commands: FileManager.default.temporaryDirectory, log: .standardError, head: nil,
                        receive: { event in
                            switch event.event {
                            case .ready:
                                let liveEngine = engine!
                                Task.detached {
                                    do {
                                        let count = try await replay(video, start: start, duration: duration,
                                                                     through: liveEngine)
                                        await MainActor.run { outcome.frames = count }
                                    } catch {
                                        await MainActor.run { outcome.error = error }
                                    }
                                }
                            case .result:
                                outcome.result = event
                            case .error, .fatal:
                                outcome.error = AppError(event.message ?? "Recognition failed.")
                            default:
                                break
                            }
                        }, onExit: { status in
                            if outcome.result == nil && outcome.error == nil {
                                outcome.error = AppError("Worker exited with status \(status).")
                            }
                        })
        try engine.launch()
        defer { engine.shutdown() }
        let deadline = Date().addingTimeInterval(90)
        while (outcome.result == nil || outcome.frames == 0) && outcome.error == nil && Date() < deadline {
            RunLoop.main.run(until: Date().addingTimeInterval(0.05))
        }
        if let error = outcome.error { throw error }
        guard let text = outcome.result?.text, !text.isEmpty, outcome.frames > 0 else {
            throw AppError("The worker did not return text from the fixture.")
        }
        print("Native frame pipe decoded \(outcome.frames) frames into \(text.split(separator: " ").count) words.")
    }

    private static func replay(_ file: URL, start: Double, duration: Double,
                               through engine: Engine) async throws -> Int {
        let asset = AVURLAsset(url: file)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw AppError("The fixture has no video track.")
        }
        let reader = try AVAssetReader(asset: asset)
        reader.timeRange = CMTimeRange(start: CMTime(seconds: start, preferredTimescale: 600),
                                       duration: CMTime(seconds: duration, preferredTimescale: 600))
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        ])
        reader.add(output)
        guard reader.startReading() else { throw reader.error ?? AppError("Fixture reading failed.") }
        try engine.control(["op": "begin", "id": "fixture", "mode": "dictation"])
        var count = 0
        while let sample = output.copyNextSampleBuffer() {
            if let frame = CMSampleBufferGetImageBuffer(sample) {
                let time = CMSampleBufferGetPresentationTimeStamp(sample).seconds - start
                try engine.frame(frame, elapsed: max(0, time))
                count += 1
            }
        }
        if reader.status == .failed { throw reader.error ?? AppError("Fixture reading failed.") }
        try engine.control(["op": "finish", "id": "fixture"])
        return count
    }
}
