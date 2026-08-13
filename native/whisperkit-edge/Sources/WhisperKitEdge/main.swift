import CoreML
import Foundation
import Vapor
@preconcurrency import WhisperKit

private let sampleRate = 16_000

private struct EdgeConfiguration {
    let host: String
    let port: Int
    let modelPath: String?
    let modelName: String
    let cacheRoot: URL
    let tokenizerPath: URL?
    let audioCompute: MLComputeUnits
    let textCompute: MLComputeUnits
    let minimumAudioSamples: Int
    let updateAudioSamples: Int

    init(environment: [String: String] = ProcessInfo.processInfo.environment) throws {
        host = environment["WHISPERKIT_HOST"] ?? "127.0.0.1"
        port = Int(environment["WHISPERKIT_PORT"] ?? "50060") ?? 50060
        let configuredModel = environment["WHISPERKIT_MODEL_PATH"]
        modelPath = configuredModel.flatMap {
            FileManager.default.fileExists(atPath: $0) ? $0 : nil
        }
        modelName = environment["WHISPERKIT_MODEL"] ?? "large-v3-v20240930_626MB"
        cacheRoot = URL(
            fileURLWithPath: environment["WHISPERKIT_CACHE_ROOT"]
                ?? FileManager.default.homeDirectoryForCurrentUser
                    .appendingPathComponent(".cache/iltp-whisperkit").path
        )
        tokenizerPath = environment["WHISPERKIT_TOKENIZER_PATH"].map(URL.init(fileURLWithPath:))
        audioCompute = Self.computeUnits(environment["WHISPERKIT_AUDIO_COMPUTE_UNITS"] ?? "cpuAndNeuralEngine")
        textCompute = Self.computeUnits(environment["WHISPERKIT_TEXT_COMPUTE_UNITS"] ?? "cpuAndNeuralEngine")
        let initialSeconds = max(0.5, Double(environment["WHISPERKIT_STREAM_INITIAL_SECONDS"] ?? "0.9") ?? 0.9)
        let updateSeconds = max(0.25, Double(environment["WHISPERKIT_STREAM_UPDATE_SECONDS"] ?? "0.4") ?? 0.4)
        minimumAudioSamples = Int(initialSeconds * Double(sampleRate))
        updateAudioSamples = Int(updateSeconds * Double(sampleRate))
    }

    private static func computeUnits(_ value: String) -> MLComputeUnits {
        switch value.lowercased() {
        case "all": return .all
        case "cpuonly": return .cpuOnly
        case "cpuandgpu": return .cpuAndGPU
        default: return .cpuAndNeuralEngine
        }
    }
}

private struct StreamCommand: Decodable {
    let type: String
    let utteranceId: String?
    let language: String?
    let prompt: String?
    let pcm: String?

    enum CodingKeys: String, CodingKey {
        case type
        case utteranceId = "utterance_id"
        case language
        case prompt
        case pcm
    }
}

private struct StreamEvent: Encodable, Sendable {
    let type: String
    let utteranceId: String?
    let text: String?
    let stableText: String?
    let revision: Int?
    let decodeMilliseconds: Int?
    let audioMilliseconds: Int?
    let detail: String?

    enum CodingKeys: String, CodingKey {
        case type
        case utteranceId = "utterance_id"
        case text
        case stableText = "stable_text"
        case revision
        case decodeMilliseconds = "decode_ms"
        case audioMilliseconds = "audio_ms"
        case detail
    }

    static func ready() -> Self {
        .init(type: "ready", utteranceId: nil, text: nil, stableText: nil, revision: nil, decodeMilliseconds: nil, audioMilliseconds: nil, detail: nil)
    }

    static func error(_ detail: String, utteranceId: String? = nil) -> Self {
        .init(type: "error", utteranceId: utteranceId, text: nil, stableText: nil, revision: nil, decodeMilliseconds: nil, audioMilliseconds: nil, detail: detail)
    }
}

private struct DecodeRequest: @unchecked Sendable {
    let samples: [Float]
    let options: DecodingOptions
    let priority: Int
    let enqueuedAt: ContinuousClock.Instant
    let progress: TranscriptionCallback?
    let continuation: CheckedContinuation<[TranscriptionResult], Error>
}

/// Owns the Core ML pipeline and guarantees that only one Whisper decode uses it
/// at a time. New live work may enter the queue while a decode is awaiting Core ML.
private actor DecodeScheduler {
    private let whisperKit: WhisperKit
    private var queue: [DecodeRequest] = []
    private var running = false
    private let clock = ContinuousClock()

    init(whisperKit: WhisperKit) {
        self.whisperKit = whisperKit
    }

    func promptTokens(_ prompt: String?) -> [Int]? {
        guard let prompt, !prompt.isEmpty, let tokenizer = whisperKit.tokenizer else { return nil }
        return tokenizer.encode(text: " " + String(prompt.prefix(800)))
            .filter { $0 < tokenizer.specialTokens.specialTokenBegin }
    }

    func transcribe(
        samples: [Float],
        options: DecodingOptions,
        priority: Int,
        progress: TranscriptionCallback?
    ) async throws -> [TranscriptionResult] {
        try await withCheckedThrowingContinuation { continuation in
            queue.append(
                DecodeRequest(
                    samples: samples,
                    options: options,
                    priority: priority,
                    enqueuedAt: clock.now,
                    progress: progress,
                    continuation: continuation
                )
            )
            if !running {
                running = true
                Task { await self.runQueue() }
            }
        }
    }

    private func nextRequest() -> DecodeRequest? {
        guard !queue.isEmpty else { return nil }
        // A final that has waited for 800 ms wins; otherwise a live partial wins.
        // This keeps the reviewer responsive without starving accurate finals.
        let overdueFinal = queue.enumerated()
            .filter { $0.element.priority > 0 && $0.element.enqueuedAt.duration(to: clock.now) >= .milliseconds(800) }
            .min { $0.element.enqueuedAt < $1.element.enqueuedAt }
        if let overdueFinal {
            return queue.remove(at: overdueFinal.offset)
        }
        let bestIndex = queue.indices.min { left, right in
            let lhs = queue[left]
            let rhs = queue[right]
            if lhs.priority != rhs.priority { return lhs.priority < rhs.priority }
            return lhs.enqueuedAt < rhs.enqueuedAt
        } ?? queue.startIndex
        return queue.remove(at: bestIndex)
    }

    private func runQueue() async {
        while let request = nextRequest() {
            do {
                let result = try await whisperKit.transcribe(
                    audioArray: request.samples,
                    decodeOptions: request.options,
                    callback: request.progress
                )
                request.continuation.resume(returning: result)
            } catch {
                request.continuation.resume(throwing: error)
            }
        }
        running = false
    }
}

private actor UtteranceStream {
    typealias Emitter = @Sendable (StreamEvent) -> Void

    private let id: String
    private let language: String
    private let scheduler: DecodeScheduler
    private let emitter: Emitter
    private let minimumAudioSamples: Int
    private let updateAudioSamples: Int
    private let promptTokens: [Int]?

    private var samples: [Float] = []
    private var lastDecodeSampleCount = 0
    private var revision = 0
    private var decodeLoopRunning = false
    private var finalRequested = false
    private var closed = false
    private var confirmedWords: [WordTiming] = []
    private var lastAgreedWords: [WordTiming] = []
    private var previousWords: [WordTiming] = []
    private var lastAgreedSeconds: Float = 0
    private var previousText = ""
    private var stableText = ""

    init(
        id: String,
        language: String,
        promptTokens: [Int]?,
        scheduler: DecodeScheduler,
        minimumAudioSamples: Int,
        updateAudioSamples: Int,
        emitter: @escaping Emitter
    ) {
        self.id = id
        self.language = language
        self.promptTokens = promptTokens
        self.scheduler = scheduler
        self.minimumAudioSamples = minimumAudioSamples
        self.updateAudioSamples = updateAudioSamples
        self.emitter = emitter
    }

    func appendPCM16(_ data: Data) {
        guard !closed, !finalRequested, data.count >= 2 else { return }
        data.withUnsafeBytes { rawBuffer in
            let bytes = rawBuffer.bindMemory(to: UInt8.self)
            samples.reserveCapacity(samples.count + bytes.count / 2)
            var index = 0
            while index + 1 < bytes.count {
                let value = UInt16(bytes[index]) | (UInt16(bytes[index + 1]) << 8)
                samples.append(Float(Int16(bitPattern: value)) / 32768.0)
                index += 2
            }
        }
        scheduleIfNeeded()
    }

    func commit() {
        guard !closed else { return }
        finalRequested = true
        scheduleIfNeeded(force: true)
    }

    func discard() {
        closed = true
        samples.removeAll(keepingCapacity: false)
    }

    private func scheduleIfNeeded(force: Bool = false) {
        guard !decodeLoopRunning else { return }
        let enoughInitial = samples.count >= minimumAudioSamples
        let enoughNew = samples.count - lastDecodeSampleCount >= updateAudioSamples
        guard force || (enoughInitial && (lastDecodeSampleCount == 0 || enoughNew)) else { return }
        decodeLoopRunning = true
        Task { await self.decodeLoop() }
    }

    private func decodeLoop() async {
        while !closed {
            let shouldFinalize = finalRequested
            let enoughInitial = samples.count >= minimumAudioSamples
            let enoughNew = samples.count - lastDecodeSampleCount >= updateAudioSamples
            guard shouldFinalize || (enoughInitial && (lastDecodeSampleCount == 0 || enoughNew)) else {
                decodeLoopRunning = false
                return
            }

            let snapshot = samples
            lastDecodeSampleCount = snapshot.count
            revision += 1
            let currentRevision = revision
            let confirmedPrefix = joinedWords(confirmedWords)
            let agreedPrefix = joinedWords(lastAgreedWords)
            let prefixForProgress = confirmedPrefix + agreedPrefix
            var options = DecodingOptions(
                task: .transcribe,
                language: language,
                temperature: 0,
                temperatureFallbackCount: shouldFinalize ? 2 : 1,
                topK: 1,
                usePrefillPrompt: true,
                skipSpecialTokens: true,
                // The live API exposes VAD utterance boundaries, not word
                // timestamps. Skipping timestamp-token decoding removes work
                // from every rolling hypothesis while text-prefix agreement
                // still provides a conservative stable prefix.
                withoutTimestamps: true,
                wordTimestamps: false,
                clipTimestamps: [],
                promptTokens: promptTokens,
                prefixTokens: nil,
                compressionRatioThreshold: 2.4,
                logProbThreshold: -1.0,
                noSpeechThreshold: 0.6,
                concurrentWorkerCount: 1
            )
            if !lastAgreedWords.isEmpty {
                options.usePrefillPrompt = true
            }
            let decodeStarted = ContinuousClock.now
            let emitter = self.emitter
            let utteranceId = self.id
            let audioMilliseconds = snapshot.count * 1000 / sampleRate
            var progress: TranscriptionCallback?
            if !shouldFinalize {
                progress = { update in
                    let text = (prefixForProgress + update.text)
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !text.isEmpty else { return true }
                    emitter(
                        StreamEvent(
                            type: "partial",
                            utteranceId: utteranceId,
                            text: text,
                            stableText: confirmedPrefix.trimmingCharacters(in: .whitespacesAndNewlines),
                            revision: currentRevision,
                            decodeMilliseconds: nil,
                            audioMilliseconds: audioMilliseconds,
                            detail: nil
                        )
                    )
                    return true
                }
            }

            do {
                let results = try await scheduler.transcribe(
                    samples: snapshot,
                    options: options,
                    priority: shouldFinalize ? 1 : 0,
                    progress: progress
                )
                let merged = TranscriptionUtilities.mergeTranscriptionResults(results)
                let decodeMilliseconds = Int(decodeStarted.duration(to: .now).components.seconds * 1000)
                    + Int(decodeStarted.duration(to: .now).components.attoseconds / 1_000_000_000_000_000)
                if shouldFinalize {
                    // Partials clip already stable audio, but the authoritative
                    // final decodes the full in-memory utterance. This avoids a
                    // word being duplicated or dropped at the stable boundary.
                    let text = merged.text.trimmingCharacters(in: .whitespacesAndNewlines)
                    emitter(
                        StreamEvent(
                            type: "final",
                            utteranceId: id,
                            text: text,
                            stableText: text,
                            revision: currentRevision,
                            decodeMilliseconds: decodeMilliseconds,
                            audioMilliseconds: audioMilliseconds,
                            detail: nil
                        )
                    )
                    closed = true
                    samples.removeAll(keepingCapacity: false)
                    decodeLoopRunning = false
                    return
                }
                applyPartial(merged)
                let text = currentDisplayText(fallback: merged.text)
                emitter(
                    StreamEvent(
                        type: "partial",
                        utteranceId: id,
                        text: text,
                        stableText: stableText,
                        revision: currentRevision,
                        decodeMilliseconds: decodeMilliseconds,
                        audioMilliseconds: audioMilliseconds,
                        detail: nil
                    )
                )
            } catch {
                emitter(.error(error.localizedDescription, utteranceId: id))
                if shouldFinalize {
                    closed = true
                    samples.removeAll(keepingCapacity: false)
                    decodeLoopRunning = false
                    return
                }
            }
        }
        decodeLoopRunning = false
    }

    private func applyPartial(_ result: TranscriptionResult) {
        let hypothesisWords = result.allWords.filter { $0.start >= lastAgreedSeconds }
        if !hypothesisWords.isEmpty, !previousWords.isEmpty {
            let common = TranscriptionUtilities.findLongestCommonPrefix(previousWords, hypothesisWords)
            if common.count >= 2 {
                confirmedWords.append(contentsOf: common.dropLast(2))
                lastAgreedWords = Array(common.suffix(2))
                if let first = lastAgreedWords.first {
                    lastAgreedSeconds = first.start
                }
            }
        } else if hypothesisWords.isEmpty {
            let normalizedCurrent = words(result.text)
            let normalizedPrevious = words(previousText)
            let commonCount = zip(normalizedPrevious, normalizedCurrent)
                .prefix { $0.caseInsensitiveCompare($1) == .orderedSame }
                .count
            if commonCount > 2 {
                stableText = normalizedCurrent.prefix(commonCount - 2).joined(separator: " ")
            }
        }
        previousWords = hypothesisWords.filter { $0.start >= lastAgreedSeconds }
        previousText = result.text
        let wordStable = joinedWords(confirmedWords).trimmingCharacters(in: .whitespacesAndNewlines)
        if !wordStable.isEmpty { stableText = wordStable }
    }

    private func currentDisplayText(fallback: String) -> String {
        guard !previousWords.isEmpty else {
            return fallback.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return (joinedWords(confirmedWords) + joinedWords(previousWords))
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private func joinedWords(_ values: [WordTiming]) -> String {
        values.map(\.word).joined()
    }

    private func words(_ value: String) -> [String] {
        value.split(whereSeparator: \ .isWhitespace).map(String.init)
    }
}

private actor StreamConnection {
    typealias Emitter = @Sendable (StreamEvent) -> Void

    private let scheduler: DecodeScheduler
    private let minimumAudioSamples: Int
    private let updateAudioSamples: Int
    private let emitter: Emitter
    private var utterances: [String: UtteranceStream] = [:]

    init(
        scheduler: DecodeScheduler,
        minimumAudioSamples: Int,
        updateAudioSamples: Int,
        emitter: @escaping Emitter
    ) {
        self.scheduler = scheduler
        self.minimumAudioSamples = minimumAudioSamples
        self.updateAudioSamples = updateAudioSamples
        self.emitter = emitter
    }

    func handle(_ command: StreamCommand) async {
        guard let utteranceId = command.utteranceId, !utteranceId.isEmpty else {
            emitter(.error("utterance_id is required"))
            return
        }
        switch command.type {
        case "start":
            if let previous = utterances.removeValue(forKey: utteranceId) {
                await previous.discard()
            }
            let promptTokens = await scheduler.promptTokens(command.prompt)
            let streamEmitter: Emitter = { [emitter] event in
                emitter(event)
                if event.type == "final" {
                    Task { await self.finished(utteranceId) }
                }
            }
            utterances[utteranceId] = UtteranceStream(
                id: utteranceId,
                language: command.language ?? "ar",
                promptTokens: promptTokens,
                scheduler: scheduler,
                minimumAudioSamples: minimumAudioSamples,
                updateAudioSamples: updateAudioSamples,
                emitter: streamEmitter
            )
        case "audio":
            guard let stream = utterances[utteranceId],
                  let encoded = command.pcm,
                  let data = Data(base64Encoded: encoded)
            else {
                emitter(.error("audio arrived before start or had invalid PCM", utteranceId: utteranceId))
                return
            }
            await stream.appendPCM16(data)
        case "commit":
            guard let stream = utterances[utteranceId] else {
                emitter(.error("unknown utterance", utteranceId: utteranceId))
                return
            }
            await stream.commit()
        case "discard":
            if let stream = utterances.removeValue(forKey: utteranceId) {
                await stream.discard()
            }
        default:
            emitter(.error("unsupported command: \(command.type)", utteranceId: utteranceId))
        }
    }

    func close() async {
        let active = utterances.values
        utterances.removeAll()
        for stream in active { await stream.discard() }
    }

    private func finished(_ utteranceId: String) {
        utterances.removeValue(forKey: utteranceId)
    }
}

@main
private struct WhisperKitEdgeMain {
    static func main() async throws {
        let configuration = try EdgeConfiguration()
        let computeOptions = ModelComputeOptions(
            audioEncoderCompute: configuration.audioCompute,
            textDecoderCompute: configuration.textCompute
        )
        let whisperConfiguration = WhisperKitConfig(
            model: configuration.modelPath == nil ? "openai*\(configuration.modelName)" : nil,
            downloadBase: configuration.cacheRoot,
            modelFolder: configuration.modelPath,
            tokenizerFolder: configuration.tokenizerPath,
            computeOptions: computeOptions,
            verbose: false,
            logLevel: .error,
            prewarm: false,
            load: true,
            download: configuration.modelPath == nil
        )
        let whisperKit = try await WhisperKit(whisperConfiguration)
        let scheduler = DecodeScheduler(whisperKit: whisperKit)

        var environment = try Environment.detect()
        try LoggingSystem.bootstrap(from: &environment)
        let app = try await Application.make(environment)
        app.http.server.configuration.hostname = configuration.host
        app.http.server.configuration.port = configuration.port

        app.get("health") { _ async -> [String: String] in
            [
                "status": "ok",
                "streaming_pcm": "true",
                "model_loaded": "true",
            ]
        }
        app.webSocket("v1", "audio", "stream", maxFrameSize: .init(integerLiteral: 1 << 20)) { _, socket in
            let encoder = JSONEncoder()
            let emitter: StreamConnection.Emitter = { event in
                guard let data = try? encoder.encode(event),
                      let text = String(data: data, encoding: .utf8)
                else { return }
                socket.send(text)
            }
            let connection = StreamConnection(
                scheduler: scheduler,
                minimumAudioSamples: configuration.minimumAudioSamples,
                updateAudioSamples: configuration.updateAudioSamples,
                emitter: emitter
            )
            emitter(.ready())
            let (commands, commandContinuation) = AsyncStream<StreamCommand>.makeStream()
            socket.onText { _, text in
                do {
                    let command = try JSONDecoder().decode(StreamCommand.self, from: Data(text.utf8))
                    commandContinuation.yield(command)
                } catch {
                    emitter(.error("invalid command: \(error.localizedDescription)"))
                }
            }
            socket.onClose.whenComplete { _ in
                commandContinuation.finish()
            }
            Task {
                for await command in commands {
                    await connection.handle(command)
                }
                await connection.close()
            }
        }

        app.logger.notice("WhisperKit PCM edge ready on \(configuration.host):\(configuration.port)")
        try await app.execute()
        try await app.asyncShutdown()
    }
}
