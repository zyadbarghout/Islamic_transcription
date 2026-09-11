import Testing
@testable import TranscriptStability

@Test("a revised first token delays one snapshot instead of freezing")
func revisedFirstTokenRecovers() {
    var frontier = StableTranscriptFrontier()

    #expect(frontier.observe("ونعوذ") == nil)
    #expect(frontier.observe("وَنَعُوذ بالله") == nil)
    #expect(frontier.observe("وَنَعُوذ بالله من") == "وَنَعُوذ بالله")
    #expect(frontier.observe("وَنَعُوذ بالله من شرور") == "وَنَعُوذ بالله من")
}

@Test("already committed text remains append-only across a tail correction")
func tailCorrectionRemainsMonotonic() {
    var frontier = StableTranscriptFrontier()
    let hypotheses = [
        "إن الحمد",
        "إن الحمد لله",
        "إن الحمد لله نحمد",
        "إن الحمد لله نحمده ونستعين",
        "إن الحمد لله نحمده ونستعينه ونستغفره",
        "إن الحمد لله نحمده ونستعينه ونستغفره ونعوذ بالله",
    ]
    let stable = hypotheses.compactMap { frontier.observe($0) }

    #expect(stable.count >= 4)
    for pair in zip(stable, stable.dropFirst()) {
        #expect(pair.1.hasPrefix(pair.0))
    }
    #expect(stable.last == "إن الحمد لله نحمده ونستعينه ونستغفره")
}
