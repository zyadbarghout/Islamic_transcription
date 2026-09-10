import CoreML
import FluidAudio
import Foundation
import TranscriptStability
import Vapor

private let sampleRate = 16_000

private struct EdgeConfiguration {
    let host: String
    let port: Int
    let language: String
    let chunkMilliseconds: Int
    let managerPoolSize: Int
    let modelRoot: URL
    let modelPath: URL?

    init(environment: [String: String] = ProcessInfo.processInfo.environment) {
        host = environment["NEMOTRON_HOST"] ?? "127.0.0.1"
        port = Int(environment["NEMOTRON_PORT"] ?? "50062") ?? 50062
        language = environment["NEMOTRON_LANGUAGE"] ?? "ar-AR"
        chunkMilliseconds = Int(environment["NEMOTRON_CHUNK_MS"] ?? "560") ?? 560
        managerPoolSize = min(
            2,
            max(1, Int(environment["NEMOTRON_MANAGER_POOL_SIZE"] ?? "2") ?? 2)
        )
        modelRoot = URL(
            fileURLWithPath: environment["NEMOTRON_MODEL_ROOT"]
                ?? FileManager.default.homeDirectoryForCurrentUser
                    .appendingPathComponent(".cache/iltp-nemotron").path
        )
        modelPath = environment["NEMOTRON_MODEL_PATH"].flatMap { path in
            FileManager.default.fileExists(atPath: path)
                ? URL(fileURLWithPath: path, isDirectory: true)
                : nil
        }
    }
}

private struct StreamCommand: Decodable {
    let type: String
    let utteranceId: String?
    let language: String?
    let pcm: String?

    enum CodingKeys: String, CodingKey {
        case type
        case utteranceId = "utterance_id"
        case language
        case pcm
    }
}

private struct StableTokenEvent: Encodable, Sendable {
    let text: String
    let startSeconds: Double
    let endSeconds: Double
    let stable: Bool
    let posterior: Double?

    enum CodingKeys: String, CodingKey {
        case text
        case startSeconds = "start_seconds"
        case endSeconds = "end_seconds"
        case stable
        case posterior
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
    let processedSampleOffset: Int?
    let firstTokenMilliseconds: Int?
    let firstStableTokenMilliseconds: Int?
    let chunkInferenceMilliseconds: Int?
    let endpointToFinalMilliseconds: Int?
    let tokenPosteriorMean: Double?
    let tokenPosteriorP20: Double?
    let tokenPosteriorMin: Double?
    let audioCoverageRatio: Double?
    let transcriptRevisionRate: Double?
    let stableTokens: [StableTokenEvent]?
    let detail: String?

    enum CodingKeys: String, CodingKey {
        case type
        case utteranceId = "utterance_id"
        case text
        case stableText = "stable_text"
        case revision
        case decodeMilliseconds = "decode_ms"
        case audioMilliseconds = "audio_ms"
        case processedSampleOffset = "processed_sample_offset"
        case firstTokenMilliseconds = "first_token_ms"
        case firstStableTokenMilliseconds = "first_stable_token_ms"
        case chunkInferenceMilliseconds = "chunk_inference_ms"
        case endpointToFinalMilliseconds = "endpoint_to_final_ms"
        case tokenPosteriorMean = "token_posterior_mean"
        case tokenPosteriorP20 = "token_posterior_p20"
        case tokenPosteriorMin = "token_posterior_min"
        case audioCoverageRatio = "audio_coverage_ratio"
        case transcriptRevisionRate = "transcript_revision_rate"
        case stableTokens = "stable_tokens"
        case detail
    }

    static func ready() -> Self {
        .init(type: "ready", utteranceId: nil, text: nil, stableText: nil,
              revision: nil, decodeMilliseconds: nil, audioMilliseconds: nil,
              processedSampleOffset: nil,
              firstTokenMilliseconds: nil, firstStableTokenMilliseconds: nil,
              chunkInferenceMilliseconds: nil, endpointToFinalMilliseconds: nil,
              tokenPosteriorMean: nil, tokenPosteriorP20: nil,
              tokenPosteriorMin: nil, audioCoverageRatio: nil,
              transcriptRevisionRate: nil, stableTokens: nil, detail: nil)
    }

    static func error(_ detail: String, utteranceId: String? = nil) -> Self {
        .init(type: "error", utteranceId: utteranceId, text: nil, stableText: nil,
              revision: nil, decodeMilliseconds: nil, audioMilliseconds: nil,
              processedSampleOffset: nil,
              firstTokenMilliseconds: nil, firstStableTokenMilliseconds: nil,
              chunkInferenceMilliseconds: nil, endpointToFinalMilliseconds: nil,
              tokenPosteriorMean: nil, tokenPosteriorP20: nil,
              tokenPosteriorMin: nil, audioCoverageRatio: nil,
              transcriptRevisionRate: nil, stableTokens: nil, detail: detail)
    }

    static func streamStarted(_ utteranceId: String) -> Self {
        .init(type: "stream.started", utteranceId: utteranceId, text: nil,
              stableText: nil, revision: nil, decodeMilliseconds: nil,
              audioMilliseconds: 0, processedSampleOffset: 0,
              firstTokenMilliseconds: nil,
              firstStableTokenMilliseconds: nil,
              chunkInferenceMilliseconds: nil,
              endpointToFinalMilliseconds: nil, tokenPosteriorMean: nil,
              tokenPosteriorP20: nil, tokenPosteriorMin: nil,
              audioCoverageRatio: nil, transcriptRevisionRate: nil,
              stableTokens: nil, detail: nil)
    }

    static func streamDiscarded(_ utteranceId: String) -> Self {
        .init(type: "stream.discarded", utteranceId: utteranceId, text: nil,
              stableText: nil, revision: nil, decodeMilliseconds: nil,
              audioMilliseconds: nil, processedSampleOffset: nil,
              firstTokenMilliseconds: nil, firstStableTokenMilliseconds: nil,
              chunkInferenceMilliseconds: nil,
              endpointToFinalMilliseconds: nil, tokenPosteriorMean: nil,
              tokenPosteriorP20: nil, tokenPosteriorMin: nil,
              audioCoverageRatio: nil, transcriptRevisionRate: nil,
              stableTokens: nil, detail: nil)
    }

    static func chunkProgress(
        _ utteranceId: String,
        audioMilliseconds: Int,
        inferenceMilliseconds: Int
    ) -> Self {
        .init(type: "chunk.progress", utteranceId: utteranceId, text: nil,
              stableText: nil, revision: nil,
              decodeMilliseconds: inferenceMilliseconds,
              audioMilliseconds: audioMilliseconds,
              processedSampleOffset: audioMilliseconds * sampleRate / 1000,
              firstTokenMilliseconds: nil, firstStableTokenMilliseconds: nil,
              chunkInferenceMilliseconds: inferenceMilliseconds,
              endpointToFinalMilliseconds: nil, tokenPosteriorMean: nil,
              tokenPosteriorP20: nil, tokenPosteriorMin: nil,
              audioCoverageRatio: nil, transcriptRevisionRate: nil,
              stableTokens: nil, detail: nil)
    }
}

private actor ModelStore {
    let shared: SharedNemotronMultilingualModels
    let language: String
    private var availableManagers: [StreamingNemotronMultilingualAsrManager] = []
    private struct Waiter {
        let id: UUID
        let continuation: CheckedContinuation<StreamingNemotronMultilingualAsrManager, Error>
    }
    private var waiters: [Waiter] = []

    init(configuration: EdgeConfiguration) async throws {
        language = configuration.language
        let mlConfiguration = MLModelConfiguration()
        mlConfiguration.computeUnits = .cpuAndNeuralEngine
        if let path = configuration.modelPath {
            shared = try await StreamingNemotronMultilingualAsrManager.preloadShared(
                from: path,
                configuration: mlConfiguration
            )
        } else {
            shared = try await StreamingNemotronMultilingualAsrManager.downloadAndPreloadShared(
                languageCode: configuration.language,
                chunkMs: configuration.chunkMilliseconds,
                to: configuration.modelRoot,
                configuration: mlConfiguration
            )
        }
        var managers: [StreamingNemotronMultilingualAsrManager] = []
        for _ in 0..<configuration.managerPoolSize {
            let manager = StreamingNemotronMultilingualAsrManager()
            try await manager.loadFromShared(shared)
            await manager.setLanguage(configuration.language)
            managers.append(manager)
        }
        availableManagers = managers
    }

    func checkout(language requestedLanguage: String?) async throws
        -> StreamingNemotronMultilingualAsrManager
    {
        let manager: StreamingNemotronMultilingualAsrManager
        if let ready = availableManagers.popLast() {
            manager = ready
        } else {
            let waiterID = UUID()
            manager = try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    if Task.isCancelled {
                        continuation.resume(throwing: CancellationError())
                    } else {
                        waiters.append(.init(id: waiterID, continuation: continuation))
                    }
                }
            } onCancel: {
                Task { await self.cancelWaiter(waiterID) }
            }
        }
        if Task.isCancelled {
            await release(manager)
            throw CancellationError()
        }
        await manager.reset()
        let selected = requestedLanguage?.hasPrefix("ar") == true ? "ar-AR" : language
        await manager.setLanguage(selected)
        return manager
    }

    private func cancelWaiter(_ id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = waiters.remove(at: index)
        waiter.continuation.resume(throwing: CancellationError())
    }

    func release(_ manager: StreamingNemotronMultilingualAsrManager) async {
        await manager.reset()
        if waiters.isEmpty {
            availableManagers.append(manager)
        } else {
            waiters.removeFirst().continuation.resume(returning: manager)
        }
    }
}

private actor UtteranceStream {
    typealias Emitter = @Sendable (StreamEvent) -> Void

    private let id: String
    private let manager: StreamingNemotronMultilingualAsrManager
    private let models: ModelStore
    private let emitter: Emitter
    private let started = ContinuousClock.now
    private var samplesReceived = 0
    private var samplesProcessed = 0
    private var revision = 0
    // Nemotron may revise the newest token as more audio arrives. Treating
    // every complete partial as an append-only prefix freezes the live UI at
    // the first revision. Keep a one-chunk hypothesis history instead and
    // advance only the token frontier that agrees across two audio snapshots.
    private var transcriptFrontier = StableTranscriptFrontier()
    private var lastEmittedStableText = ""
    private var lastEmittedRawText = ""
    private var firstTokenMilliseconds: Int?
    private var firstStableTokenMilliseconds: Int?
    private var closed = false
    private var released = false
    private var pendingPCM = Data()
    private let inferenceFrameBytes: Int

    init(id: String, manager: StreamingNemotronMultilingualAsrManager,
         models: ModelStore, chunkMilliseconds: Int, emitter: @escaping Emitter) {
        self.id = id
        self.manager = manager
        self.models = models
        self.emitter = emitter
        inferenceFrameBytes = sampleRate * 2 * chunkMilliseconds / 1000
    }

    func appendPCM16(_ data: Data) async {
        guard !closed, data.count >= 2 else { return }
        samplesReceived += data.count / 2
        pendingPCM.append(data)
        while pendingPCM.count >= inferenceFrameBytes {
            let frame = Data(pendingPCM.prefix(inferenceFrameBytes))
            pendingPCM.removeFirst(inferenceFrameBytes)
            await processPCM16(frame)
        }
    }

    private func processPCM16(_ data: Data) async {
        var samples: [Float] = []
        samples.reserveCapacity(data.count / 2)
        data.withUnsafeBytes { rawBuffer in
            let bytes = rawBuffer.bindMemory(to: UInt8.self)
            var index = 0
            while index + 1 < bytes.count {
                let value = UInt16(bytes[index]) | (UInt16(bytes[index + 1]) << 8)
                samples.append(Float(Int16(bitPattern: value)) / 32768.0)
                index += 2
            }
        }
        let chunkStarted = ContinuousClock.now
        do {
            _ = try await manager.process(samples: samples)
            samplesProcessed += samples.count
            let chunkMs = milliseconds(from: chunkStarted, to: .now)
            emitter(.chunkProgress(
                id,
                audioMilliseconds: samplesProcessed * 1000 / sampleRate,
                inferenceMilliseconds: chunkMs
            ))
            let partial = await manager.getPartialTranscript()
            let timings = await manager.getTokenTimings()
            emitStabilizedPartial(
                partial,
                timings: timings,
                chunkInferenceMilliseconds: chunkMs
            )
        } catch {
            emitter(.error(error.localizedDescription, utteranceId: id))
        }
    }

    func commit() async {
        guard !closed else { return }
        closed = true
        let endpoint = ContinuousClock.now
        do {
            if !pendingPCM.isEmpty {
                let remainder = pendingPCM
                pendingPCM.removeAll(keepingCapacity: false)
                await processPCM16(remainder)
            }
            let result = try await manager.finishWithTokenTimings()
            let final = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let probabilities = result.timings
                .map(\.confidence)
                .filter { $0.isFinite && $0 >= 0 && $0 <= 1 }
                .sorted()
            let posteriorMean = probabilities.isEmpty
                ? nil
                : Double(probabilities.reduce(0, +)) / Double(probabilities.count)
            let posteriorP20 = probabilities.isEmpty
                ? nil
                : Double(probabilities[min(
                    probabilities.count - 1,
                    Int(Double(probabilities.count - 1) * 0.20)
                )])
            let posteriorMin = probabilities.first.map(Double.init)
            let audioSeconds = Double(samplesReceived) / Double(sampleRate)
            let coveredSeconds: Double
            if let first = result.timings.first, let last = result.timings.last {
                coveredSeconds = max(0, last.endTime - first.startTime)
            } else {
                coveredSeconds = 0
            }
            let coverage = audioSeconds > 0
                ? min(1, coveredSeconds / audioSeconds)
                : nil
            let revisionRate = audioSeconds > 0
                ? Double(revision) / audioSeconds
                : nil
            let stableTokens = Self.stableTokenEvents(
                text: final,
                timings: result.timings
            )
            let endpointFinalMilliseconds = milliseconds(from: endpoint, to: .now)
            revision += 1
            emitter(
                StreamEvent(
                    type: "final", utteranceId: id, text: final,
                    stableText: final, revision: revision,
                    // Streaming inference happens while audio arrives. The
                    // user-visible final latency is the tail after commit,
                    // not the full wall duration of the utterance.
                    decodeMilliseconds: endpointFinalMilliseconds,
                    audioMilliseconds: samplesReceived * 1000 / sampleRate,
                    processedSampleOffset: samplesReceived,
                    firstTokenMilliseconds: firstTokenMilliseconds,
                    firstStableTokenMilliseconds: firstStableTokenMilliseconds,
                    chunkInferenceMilliseconds: nil,
                    endpointToFinalMilliseconds: endpointFinalMilliseconds,
                    tokenPosteriorMean: posteriorMean,
                    tokenPosteriorP20: posteriorP20,
                    tokenPosteriorMin: posteriorMin,
                    audioCoverageRatio: coverage,
                    transcriptRevisionRate: revisionRate,
                    stableTokens: stableTokens,
                    detail: nil
                )
            )
        } catch {
            emitter(.error(error.localizedDescription, utteranceId: id))
        }
        await releaseManager()
    }

    func discard() async {
        closed = true
        pendingPCM.removeAll(keepingCapacity: false)
        await releaseManager()
    }

    private func releaseManager() async {
        guard !released else { return }
        released = true
        await models.release(manager)
    }

    private func emitStabilizedPartial(
        _ raw: String,
        timings: [TokenTiming] = [],
        chunkInferenceMilliseconds: Int? = nil
    ) {
        guard !closed else { return }
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        if firstTokenMilliseconds == nil {
            firstTokenMilliseconds = milliseconds(from: started, to: .now)
        }
        let observedStableText = transcriptFrontier.observe(text)
        let stableText = observedStableText ?? lastEmittedStableText
        // No word is shown until it has survived a later 560 ms decode. This
        // keeps the UI calm while still allowing it to progress after a tail
        // correction instead of suppressing the rest of the utterance.
        guard stableText != lastEmittedStableText || text != lastEmittedRawText else {
            return
        }
        if observedStableText != nil && firstStableTokenMilliseconds == nil {
            firstStableTokenMilliseconds = milliseconds(from: started, to: .now)
        }
        lastEmittedRawText = text
        lastEmittedStableText = stableText
        let stableTokens = Self.stableTokenEvents(
            text: stableText,
            timings: timings
        )
        revision += 1
        emitter(
            StreamEvent(
                type: "partial", utteranceId: id, text: text,
                stableText: stableText, revision: revision,
                decodeMilliseconds: chunkInferenceMilliseconds,
                audioMilliseconds: samplesProcessed * 1000 / sampleRate,
                processedSampleOffset: samplesProcessed,
                firstTokenMilliseconds: firstTokenMilliseconds,
                firstStableTokenMilliseconds: firstStableTokenMilliseconds,
                chunkInferenceMilliseconds: chunkInferenceMilliseconds,
                endpointToFinalMilliseconds: nil, tokenPosteriorMean: nil,
                tokenPosteriorP20: nil, tokenPosteriorMin: nil,
                audioCoverageRatio: nil, transcriptRevisionRate: nil,
                stableTokens: stableTokens,
                detail: nil
            )
        )
    }

    private static func stableTokenEvents(
        text: String,
        timings: [TokenTiming]
    ) -> [StableTokenEvent] {
        let visibleWords = text.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        guard !visibleWords.isEmpty, !timings.isEmpty else { return [] }

        struct WordAccumulator {
            var start: Double
            var end: Double
            var probabilities: [Double]
        }
        var groups: [WordAccumulator] = []
        for timing in timings {
            let piece = timing.token
            if piece.isEmpty || piece == "<blank>" || piece == "<pad>" { continue }
            let startsWord = piece.hasPrefix("▁") || piece.hasPrefix(" ") || groups.isEmpty
            let probability = Double(timing.confidence)
            if startsWord {
                groups.append(
                    WordAccumulator(
                        start: timing.startTime,
                        end: timing.endTime,
                        probabilities: probability.isFinite ? [probability] : []
                    )
                )
            } else if !groups.isEmpty {
                groups[groups.count - 1].end = timing.endTime
                if probability.isFinite {
                    groups[groups.count - 1].probabilities.append(probability)
                }
            }
        }
        let count = min(visibleWords.count, groups.count)
        return (0..<count).map { index in
            let group = groups[index]
            let posterior = group.probabilities.isEmpty
                ? nil
                : group.probabilities.reduce(0, +) / Double(group.probabilities.count)
            return StableTokenEvent(
                text: visibleWords[index],
                startSeconds: group.start,
                endSeconds: group.end,
                stable: true,
                posterior: posterior
            )
        }
    }

    private func milliseconds(
        from start: ContinuousClock.Instant,
        to end: ContinuousClock.Instant
    ) -> Int {
        let duration = start.duration(to: end).components
        return Int(duration.seconds * 1000)
            + Int(duration.attoseconds / 1_000_000_000_000_000)
    }
}

private actor StreamConnection {
    typealias Emitter = @Sendable (StreamEvent) -> Void
    private let models: ModelStore
    private let chunkMilliseconds: Int
    private let emitter: Emitter
    private var utterances: [String: UtteranceStream] = [:]
    private var finishing: [String: Task<Void, Never>] = [:]
    private struct PendingStart {
        let token: UUID
        let task: Task<Void, Never>
    }
    private var pendingStarts: [String: PendingStart] = [:]

    init(models: ModelStore, chunkMilliseconds: Int, emitter: @escaping Emitter) {
        self.models = models
        self.chunkMilliseconds = chunkMilliseconds
        self.emitter = emitter
    }

    func handle(_ command: StreamCommand) async {
        guard let id = command.utteranceId, !id.isEmpty else {
            emitter(.error("utterance_id is required"))
            return
        }
        switch command.type {
        case "start":
            if let pending = pendingStarts.removeValue(forKey: id) {
                pending.task.cancel()
            }
            if let previous = utterances.removeValue(forKey: id) {
                await previous.discard()
            }
            let token = UUID()
            let task = Task {
                do {
                    let manager = try await models.checkout(language: command.language)
                    await self.installStart(id: id, token: token, manager: manager)
                } catch is CancellationError {
                    return
                } catch {
                    emitter(.error(error.localizedDescription, utteranceId: id))
                }
            }
            pendingStarts[id] = .init(token: token, task: task)
        case "audio":
            guard let stream = utterances[id], let encoded = command.pcm,
                  let data = Data(base64Encoded: encoded) else {
                emitter(.error("audio arrived before start or had invalid PCM", utteranceId: id))
                return
            }
            await stream.appendPCM16(data)
        case "commit":
            guard let stream = utterances.removeValue(forKey: id) else {
                emitter(.error("unknown utterance", utteranceId: id))
                return
            }
            // Finishing may run Core ML decoder tail work for long enough that
            // awaiting it here blocks the actor from accepting the next start
            // and audio commands. The model store already owns two managers,
            // so finish the old utterance on one while capture immediately
            // begins on the other.
            let task = Task { await stream.commit() }
            finishing[id] = task
            Task {
                await task.value
                self.finishCompleted(id)
            }
        case "discard":
            if let pending = pendingStarts.removeValue(forKey: id) {
                pending.task.cancel()
                await pending.task.value
            }
            if let stream = utterances.removeValue(forKey: id) { await stream.discard() }
            emitter(.streamDiscarded(id))
        default:
            emitter(.error("unsupported command: \(command.type)", utteranceId: id))
        }
    }

    func close() async {
        let active = Array(utterances.values)
        let pending = Array(finishing.values)
        let starts = pendingStarts.values.map(\.task)
        utterances.removeAll()
        finishing.removeAll()
        pendingStarts.removeAll()
        for task in starts { task.cancel() }
        for stream in active { await stream.discard() }
        for task in pending { await task.value }
        for task in starts { await task.value }
    }

    private func installStart(
        id: String,
        token: UUID,
        manager: StreamingNemotronMultilingualAsrManager
    ) async {
        guard pendingStarts[id]?.token == token, !Task.isCancelled else {
            await models.release(manager)
            return
        }
        pendingStarts.removeValue(forKey: id)
        utterances[id] = UtteranceStream(
            id: id, manager: manager, models: models,
            chunkMilliseconds: chunkMilliseconds, emitter: emitter
        )
        emitter(.streamStarted(id))
    }

    private func finishCompleted(_ id: String) {
        finishing.removeValue(forKey: id)
    }
}

@main
private struct NemotronEdgeMain {
    static func main() async throws {
        // The Python edge owns VAD. FluidAudio reads this once at startup;
        // leaving it at zero prevents double-gating quiet word endings.
        setenv("FLUIDAUDIO_VAD_RMS_THRESHOLD", "0", 1)
        let configuration = EdgeConfiguration()
        let models = try await ModelStore(configuration: configuration)
        var environment = try Environment.detect()
        try LoggingSystem.bootstrap(from: &environment)
        let app = try await Application.make(environment)
        app.http.server.configuration.hostname = configuration.host
        app.http.server.configuration.port = configuration.port

        app.get("health") { _ async -> [String: String] in
            ["status": "ok", "streaming_pcm": "true", "model_resident": "true",
             "chunk_ms": String(configuration.chunkMilliseconds),
             "language": configuration.language,
             "manager_pool_size": String(configuration.managerPoolSize)]
        }
        app.webSocket("v1", "audio", "stream", maxFrameSize: .init(integerLiteral: 1 << 20)) { _, socket in
            let encoder = JSONEncoder()
            let emitter: StreamConnection.Emitter = { event in
                guard let data = try? encoder.encode(event),
                      let text = String(data: data, encoding: .utf8) else { return }
                socket.send(text)
            }
            let connection = StreamConnection(
                models: models,
                chunkMilliseconds: configuration.chunkMilliseconds,
                emitter: emitter
            )
            emitter(.ready())
            let (commands, continuation) = AsyncStream<StreamCommand>.makeStream()
            socket.onText { _, text in
                do {
                    continuation.yield(try JSONDecoder().decode(StreamCommand.self, from: Data(text.utf8)))
                } catch {
                    emitter(.error("invalid command: \(error.localizedDescription)"))
                }
            }
            socket.onClose.whenComplete { _ in continuation.finish() }
            Task {
                for await command in commands { await connection.handle(command) }
                await connection.close()
            }
        }
        app.logger.notice("Nemotron PCM edge ready on \(configuration.host):\(configuration.port)")
        try await app.execute()
        try await app.asyncShutdown()
    }
}
