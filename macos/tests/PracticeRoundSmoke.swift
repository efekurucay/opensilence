@main
struct PracticeRoundSmoke {
    static func main() {
        var round = PracticeRound(labels: ["yeni not", "müziği durdur"])
        precondition(round.prompt == .phrase("yeni not"))
        precondition(round.record(.recognized("yeni not")) == "Correct")
        precondition(round.record(.recognized("yeni not")) == "Wrong command")
        precondition(round.prompt == .still)
        precondition(round.record(.recognized("yeni not")) == "Still control accepted")
        precondition(round.record(.rejected) == "Untaught phrase rejected")
        precondition(round.record(.rejected, hint: "Not enough lip movement") == "Not enough lip movement")
        precondition(round.record(.unusable, hint: "Face tracking lost") == "Face tracking lost")
        precondition(round.record(.recognized("yeni not")) == "Untaught phrase accepted")
        precondition(round.prompt == nil)
        precondition(round.summary.contains("Taught phrases: 1/4 correct, 1 wrong, 1 missed"))
        precondition(round.summary.contains("Untaught phrases: 1 accepted, 1 rejected"))
        precondition(round.summary.contains("Unusable takes: 1"))
        precondition(round.summary.contains("Not enough lip movement · 1"))
        precondition(round.summary.contains("Face tracking lost · 1"))

        var second = PracticeRound(labels: ["first", "second"])
        _ = second.record(.recognized("first"))
        _ = second.record(.recognized("second"))
        precondition(second.record(.rejected, hint: "Not enough lip movement") == "Still control rejected")
        precondition(second.controlsRejected == 1)
        precondition(!second.summary.contains("Not enough lip movement"))
        print("Practice round correctly scores known, unknown and unusable takes.")
    }
}
