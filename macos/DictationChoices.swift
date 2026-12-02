import Foundation

struct DictationChoices {
    private let defaults: UserDefaults
    private let key = "dictationChoices"

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
    }

    func ranked(_ candidates: [String]) -> [String] {
        guard let first = candidates.first,
              let preferred = preferences.first(where: { $0["first"] == first })?["preferred"],
              candidates.contains(preferred) else { return candidates }
        return [preferred] + candidates.filter { $0 != preferred }
    }

    func remember(_ selected: String, from candidates: [String]) {
        guard let first = candidates.first, candidates.contains(selected), candidates.count > 1 else { return }
        var entries = preferences.filter { $0["first"] != first }
        if selected != first { entries.insert(["first": first, "preferred": selected], at: 0) }
        defaults.set(Array(entries.prefix(100)), forKey: key)
    }

    private var preferences: [[String: String]] {
        defaults.array(forKey: key) as? [[String: String]] ?? []
    }
}
