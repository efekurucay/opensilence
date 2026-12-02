import Foundation

struct PracticeRound {
    enum Prompt: Equatable {
        case phrase(String)
        case still
        case unregistered

        var instruction: String {
            switch self {
            case .phrase(let phrase): return "Mouth “\(phrase)”"
            case .still: return "Keep your mouth still"
            case .unregistered: return "Mouth an untaught phrase"
            }
        }
    }

    enum Outcome {
        case recognized(String)
        case rejected
        case unusable
    }

    private let prompts: [Prompt]
    private(set) var completed = 0
    private(set) var correct = 0
    private(set) var wrong = 0
    private(set) var missed = 0
    private(set) var unusable = 0
    private(set) var falseAccepts = 0
    private(set) var controlsRejected = 0
    private(set) var unregisteredAccepted = 0
    private(set) var unregisteredRejected = 0
    private var captureIssues: [String: Int] = [:]
    private let phraseCount: Int

    init(labels: [String]) {
        let phrases = labels.map(Prompt.phrase)
        phraseCount = 2 * phrases.count
        prompts = phrases + [.still, .unregistered] + phrases.reversed() + [.unregistered]
    }

    var prompt: Prompt? { completed < prompts.count ? prompts[completed] : nil }
    var progress: String { "\(completed + 1)/\(prompts.count)" }

    var summary: String {
        let still = falseAccepts > 0 ? "accepted" : controlsRejected > 0 ? "rejected" : "unusable"
        var lines = [
            "Taught phrases: \(correct)/\(phraseCount) correct, \(wrong) wrong, \(missed) missed",
            "Still-mouth control: \(still)",
            "Untaught phrases: \(unregisteredAccepted) accepted, \(unregisteredRejected) rejected",
            "Unusable takes: \(unusable)",
        ]
        for (issue, count) in captureIssues.sorted(by: { $0.key < $1.key }) {
            lines.append("\(issue) · \(count)")
        }
        return lines.joined(separator: "\n")
    }

    mutating func record(_ outcome: Outcome, hint: String? = nil) -> String {
        guard let prompt else { return "Practice complete" }
        completed += 1
        switch (prompt, outcome) {
        case (_, .unusable):
            unusable += 1
            return captureFeedback(hint, fallback: "Take unusable")
        case (.still, .recognized):
            falseAccepts += 1
            return "Still control accepted"
        case (.still, .rejected):
            controlsRejected += 1
            return "Still control rejected"
        case (.unregistered, .recognized):
            unregisteredAccepted += 1
            return "Untaught phrase accepted"
        case (.unregistered, .rejected):
            unregisteredRejected += 1
            return "Untaught phrase rejected"
        case (.phrase(let expected), .recognized(let predicted)) where expected == predicted:
            correct += 1
            return "Correct"
        case (.phrase, .recognized):
            wrong += 1
            return "Wrong command"
        case (.phrase, .rejected):
            missed += 1
            return captureFeedback(hint, fallback: "No command recognized")
        }
    }

    private mutating func captureFeedback(_ hint: String?, fallback: String) -> String {
        guard let hint else { return fallback }
        captureIssues[hint, default: 0] += 1
        return hint
    }
}
