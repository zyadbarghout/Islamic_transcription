import Foundation

/// Converts revisable decoder hypotheses into an append-only stable stream.
///
/// A token advances only after it appears at the same frontier position in two
/// consecutive audio snapshots. A correction at the frontier therefore costs
/// one snapshot of latency but can never suppress all later words.
public struct StableTranscriptFrontier {
    public private(set) var previousRawTokens: [String] = []
    public private(set) var committedTokens: [String] = []

    public init() {}

    public mutating func observe(_ text: String) -> String? {
        let currentTokens = text.split(whereSeparator: { $0.isWhitespace })
            .map(String.init)
        guard !currentTokens.isEmpty else { return nil }

        let previousStableCount = committedTokens.count
        if !previousRawTokens.isEmpty {
            var frontier = committedTokens.count
            let maximum = min(previousRawTokens.count, currentTokens.count)
            while frontier < maximum,
                  previousRawTokens[frontier] == currentTokens[frontier] {
                committedTokens.append(currentTokens[frontier])
                frontier += 1
            }
        }
        previousRawTokens = currentTokens

        guard committedTokens.count > previousStableCount else { return nil }
        return committedTokens.joined(separator: " ")
    }
}
