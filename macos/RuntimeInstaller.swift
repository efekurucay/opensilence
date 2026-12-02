import Foundation

final class RuntimeInstaller {
    private let resources: URL
    private let runtime: URL
    private var process: Process?
    private var buffer = Data()

    init(resources: URL, runtime: URL) {
        self.resources = resources
        self.runtime = runtime
    }

    var isBusy: Bool { process != nil }

    func start(repair: Bool, log: FileHandle, progress: @escaping (String) -> Void,
               finished: @escaping (Int32) -> Void) throws {
        guard !isBusy else { return }

        let process = Process()
        let output = Pipe()
        let script = resources.appendingPathComponent("install-runtime.sh")
        buffer.removeAll()
        process.executableURL = URL(fileURLWithPath: "/bin/bash")
        process.arguments = [script.path, resources.path, runtime.path] + (repair ? ["repair"] : [])
        process.standardOutput = output
        process.standardError = log
        output.fileHandleForReading.readabilityHandler = { [weak self] pipe in
            let bytes = pipe.availableData
            if bytes.isEmpty {
                pipe.readabilityHandler = nil
            } else {
                DispatchQueue.main.async {
                    self?.read(bytes, progress)
                }
            }
        }
        process.terminationHandler = { [weak self] ended in
            DispatchQueue.main.async {
                self?.process = nil
                finished(ended.terminationStatus)
            }
        }
        self.process = process
        do { try process.run() }
        catch {
            output.fileHandleForReading.readabilityHandler = nil
            self.process = nil
            throw error
        }
    }

    private func read(_ bytes: Data, _ progress: (String) -> Void) {
        buffer.append(bytes)
        while let end = buffer.firstIndex(of: 10) {
            progress(String(decoding: buffer[..<end], as: UTF8.self))
            buffer.removeSubrange(...end)
        }
    }

    func cancel() {
        if process?.isRunning == true { process?.terminate() }
    }
}
