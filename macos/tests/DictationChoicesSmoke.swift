import Foundation

@main
struct DictationChoicesSmoke {
    static func main() {
        let suite = "OpenSilence.DictationChoicesSmoke.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }

        let choices = DictationChoices(defaults: defaults)
        let candidates = ["Can you open the nose", "Can you open the door", "Can you open the doors"]
        precondition(choices.ranked(candidates) == candidates)

        choices.remember(candidates[1], from: candidates)
        let reopened = DictationChoices(defaults: UserDefaults(suiteName: suite)!)
        let preferred = [candidates[1], candidates[0], candidates[2]]
        precondition(reopened.ranked(candidates) == preferred)

        let withoutPreferred = [candidates[0], candidates[2]]
        precondition(reopened.ranked(withoutPreferred) == withoutPreferred)
        let differentFirst = [candidates[2], candidates[1], candidates[0]]
        precondition(reopened.ranked(differentFirst) == differentFirst)

        reopened.remember("Can you open it", from: candidates)
        precondition(reopened.ranked(candidates) == preferred)
        reopened.remember(candidates[0], from: [candidates[0]])
        precondition(reopened.ranked(candidates) == preferred)
        reopened.remember(candidates[0], from: candidates)
        precondition(reopened.ranked(candidates) == candidates)
        print("Dictation choices passed.")
    }
}
