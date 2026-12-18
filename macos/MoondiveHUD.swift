import AppKit
import ApplicationServices
import AVFoundation
import Carbon.HIToolbox
import Foundation
import Speech

// MARK: - Thread-Safe Timestamped File Logger (~/.moondive/hud.log)

final class HudLogger: @unchecked Sendable {
    static let shared = HudLogger()
    static let logPath = NSHomeDirectory() + "/.moondive/hud.log"

    private let lock = NSLock()
    private let formatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss.SSS"
        return f
    }()

    private init() {
        try? FileManager.default.createDirectory(
            atPath: NSHomeDirectory() + "/.moondive",
            withIntermediateDirectories: true
        )
        if !FileManager.default.fileExists(atPath: Self.logPath) {
            FileManager.default.createFile(atPath: Self.logPath, contents: nil)
        }
        write(tag: "HUD", "================ Moondive session started (pid \(getpid())) ================")
    }

    func write(tag: String, _ message: String) {
        let ts = lock.withLock { formatter.string(from: Date()) }
        let line = "[\(ts)] [\(tag)] \(message)\n"
        guard let data = line.data(using: .utf8) else { return }
        lock.withLock {
            if let fh = FileHandle(forWritingAtPath: Self.logPath) {
                _ = try? fh.seekToEnd()
                fh.write(data)
                try? fh.close()
            }
        }
    }
}

// MARK: - Full-Screen Click-Through Overlay (Invisible to ScreenCaptureKit via sharingType = .none)

final class ClickRipple {
    let point: NSPoint
    let color: NSColor
    let startTime: CFTimeInterval
    let duration: CFTimeInterval = 0.55

    init(point: NSPoint, color: NSColor) {
        self.point = point
        self.color = color
        self.startTime = CACurrentMediaTime()
    }
}

final class OverlayView: NSView {
    var activeBorderColor: NSColor? = nil
    var ripples: [ClickRipple] = []
    private var timer: Timer?

    override var isFlipped: Bool { false }

    func setActiveState(_ state: String) {
        switch state {
        case "thinking":
            activeBorderColor = NSColor(calibratedRed: 0.38, green: 0.48, blue: 1.0, alpha: 0.72)
        case "acting":
            activeBorderColor = NSColor(calibratedRed: 1.0, green: 0.68, blue: 0.22, alpha: 0.85)
        case "listening":
            activeBorderColor = NSColor(calibratedRed: 1.0, green: 0.28, blue: 0.36, alpha: 0.80)
        default:
            activeBorderColor = nil
        }
        needsDisplay = true
    }

    func addRipple(quartzX: Double, quartzY: Double, kind: String) {
        guard let screen = window?.screen ?? NSScreen.main else { return }
        let appKitY = screen.frame.maxY - quartzY
        let pt = NSPoint(x: quartzX - screen.frame.minX, y: appKitY - screen.frame.minY)
        let color: NSColor = (kind == "double_click" || kind == "drag")
            ? NSColor(calibratedRed: 1.0, green: 0.45, blue: 0.2, alpha: 1.0)
            : NSColor(calibratedRed: 0.35, green: 0.72, blue: 1.0, alpha: 1.0)
        ripples.append(ClickRipple(point: pt, color: color))
        startAnimationTimer()
        needsDisplay = true
    }

    private func startAnimationTimer() {
        guard timer == nil else { return }
        timer = Timer.scheduledTimer(withTimeInterval: 1.0 / 60.0, repeats: true) { [weak self] _ in
            guard let self else { return }
            let now = CACurrentMediaTime()
            self.ripples.removeAll { now - $0.startTime >= $0.duration }
            self.needsDisplay = true
            if self.ripples.isEmpty {
                self.timer?.invalidate()
                self.timer = nil
            }
        }
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.clear.setFill()
        dirtyRect.fill()

        if let border = activeBorderColor {
            let inset = bounds.insetBy(dx: 2.0, dy: 2.0)
            let path = NSBezierPath(roundedRect: inset, xRadius: 12, yRadius: 12)
            path.lineWidth = 4.0
            border.setStroke()
            path.stroke()
        }

        let now = CACurrentMediaTime()
        for ripple in ripples {
            let t = CGFloat(min(1.0, max(0.0, (now - ripple.startTime) / ripple.duration)))
            let radius = 8.0 + t * 30.0
            let alpha = (1.0 - t) * 0.9
            let rect = NSRect(
                x: ripple.point.x - radius,
                y: ripple.point.y - radius,
                width: radius * 2,
                height: radius * 2
            )
            let ring = NSBezierPath(ovalIn: rect)
            ring.lineWidth = max(1.5, 4.0 * (1.0 - t))
            ripple.color.withAlphaComponent(alpha).setStroke()
            ring.stroke()

            let dotRect = NSRect(x: ripple.point.x - 4, y: ripple.point.y - 4, width: 8, height: 8)
            ripple.color.withAlphaComponent(alpha).setFill()
            NSBezierPath(ovalIn: dotRect).fill()
        }
    }
}

final class OverlayWindowController {
    let window: NSWindow
    let overlayView: OverlayView

    init() {
        let frame = NSScreen.main?.frame ?? NSRect(x: 0, y: 0, width: 1710, height: 1107)
        window = NSWindow(
            contentRect: frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        window.level = .screenSaver
        window.isOpaque = false
        window.backgroundColor = .clear
        window.ignoresMouseEvents = true
        window.hasShadow = false
        window.sharingType = .none
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        overlayView = OverlayView(frame: NSRect(origin: .zero, size: frame.size))
        window.contentView = overlayView
        window.orderFrontRegardless()
    }
}

// MARK: - Native macOS 26 SpeechAnalyzer Local Streaming Voice Engine

@available(macOS 26.0, *)
@MainActor
final class LocalVoiceEngine {
    private var audioEngine: AVAudioEngine?
    private var analyzer: SpeechAnalyzer?
    private var inputContinuation: AsyncStream<AnalyzerInput>.Continuation?
    private var resultsTask: Task<Void, Never>?
    private var isListening = false
    private var latestPartial = ""

    var onPartial: ((String) -> Void)?
    var onFinal: ((String) -> Void)?
    var onStateChange: ((Bool, String?) -> Void)?

    var active: Bool { isListening }

    func toggle() {
        if isListening {
            stop(commitPending: true)
        } else {
            Task { await start() }
        }
    }

    func start() async {
        guard !isListening else { return }

        let granted = await AVCaptureDevice.requestAccess(for: .audio)
        guard granted else {
            onStateChange?(false, "Microphone permission denied")
            return
        }

        let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: "en_US"))
            ?? Locale(identifier: "en_US")
        let transcriber = SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: [.volatileResults, .fastResults],
            attributeOptions: []
        )

        do {
            if let installReq = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                onStateChange?(false, "Downloading Apple Speech model…")
                try await installReq.downloadAndInstall()
            }

            let engine = AVAudioEngine()
            let inputNode = engine.inputNode
            let hwFormat = inputNode.outputFormat(forBus: 0)
            guard let targetFormat = await SpeechAnalyzer.bestAvailableAudioFormat(
                compatibleWith: [transcriber],
                considering: hwFormat
            ) else {
                onStateChange?(false, "No compatible SpeechAnalyzer audio format")
                return
            }

            guard let converter = AVAudioConverter(from: hwFormat, to: targetFormat) else {
                onStateChange?(false, "Failed to create audio format converter")
                return
            }

            let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream()
            let speechAnalyzer = SpeechAnalyzer(
                modules: [transcriber],
                options: SpeechAnalyzer.Options(priority: .userInitiated, modelRetention: .processLifetime)
            )
            try await speechAnalyzer.prepareToAnalyze(in: targetFormat)

            inputNode.installTap(onBus: 0, bufferSize: 2048, format: hwFormat) { buffer, _ in
                let ratio = targetFormat.sampleRate / hwFormat.sampleRate
                let outCapacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio + 64)
                guard let converted = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCapacity) else {
                    return
                }
                var error: NSError?
                var supplied = false
                let status = converter.convert(to: converted, error: &error) { _, outStatus in
                    if supplied {
                        outStatus.pointee = .noDataNow
                        return nil
                    }
                    supplied = true
                    outStatus.pointee = .haveData
                    return buffer
                }
                if status != .error && converted.frameLength > 0 {
                    continuation.yield(AnalyzerInput(buffer: converted))
                }
            }

            engine.prepare()
            try engine.start()

            self.audioEngine = engine
            self.analyzer = speechAnalyzer
            self.inputContinuation = continuation
            self.latestPartial = ""
            self.isListening = true
            self.onStateChange?(true, "Listening (Apple SpeechAnalyzer)…")

            try await speechAnalyzer.start(inputSequence: stream)

            resultsTask = Task { [weak self] in
                do {
                    for try await result in transcriber.results {
                        let text = String(result.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !text.isEmpty else { continue }
                        await MainActor.run {
                            guard let self else { return }
                            if result.isFinal {
                                self.latestPartial = ""
                                self.onFinal?(text)
                            } else {
                                self.latestPartial = text
                                self.onPartial?(text)
                            }
                        }
                    }
                } catch {
                    await MainActor.run {
                        self?.onStateChange?(false, "Voice error: \(error.localizedDescription)")
                    }
                }
            }
        } catch {
            stop(commitPending: false)
            onStateChange?(false, "Voice init failed: \(error.localizedDescription)")
        }
    }

    func stop(commitPending: Bool) {
        let pending = latestPartial
        latestPartial = ""
        isListening = false

        audioEngine?.inputNode.removeTap(onBus: 0)
        audioEngine?.stop()
        audioEngine = nil

        inputContinuation?.finish()
        inputContinuation = nil

        let currentAnalyzer = analyzer
        analyzer = nil
        resultsTask?.cancel()
        resultsTask = nil

        Task {
            try? await currentAnalyzer?.finalizeAndFinishThroughEndOfInput()
        }

        onStateChange?(false, nil)
        if commitPending && !pending.isEmpty {
            onFinal?(pending)
        }
    }
}

// MARK: - Continuous Parakeet TDT 0.6B v3 16kHz PCM Capture + Pre-Roll RMS VAD

@MainActor
final class ParakeetAudioCapture {
    private var audioEngine: AVAudioEngine?
    private let sampleLock = NSLock()
    private var preRoll: [Float] = []
    private var utteranceSamples: [Float] = []
    private var isListening = false
    private var inSpeech = false
    private var speechStartTime: CFTimeInterval = 0
    private var lastSpeechTime: CFTimeInterval = 0

    private let preRollLimit = 5_600       // 0.35s @ 16kHz so first syllables are never clipped
    private let maxUtteranceSamples = 16_000 * 25
    private let speechStartRms: Float = 0.015
    private let speechKeepRms: Float = 0.010
    private let silenceHangoverSec: CFTimeInterval = 0.60
    private let minSpeechSec: CFTimeInterval = 0.22
    private let maxUtteranceSec: CFTimeInterval = 22.0

    var streamToRustVad = true
    var onAudioChunkPcm16: (@Sendable (String) -> Void)?
    var onAudioFlush: (() -> Void)?
    var onUtterancePcm: ((String) -> Void)?
    var onStateChange: ((Bool, String?) -> Void)?
    var onSpeechActivity: ((Bool) -> Void)?

    var active: Bool { isListening }

    func toggle() {
        if isListening {
            stop(flushCurrent: true)
        } else {
            Task { await start() }
        }
    }

    func start() async {
        guard !isListening else { return }
        let granted = await AVCaptureDevice.requestAccess(for: .audio)
        guard granted else {
            onStateChange?(false, "Microphone permission denied")
            return
        }

        let engine = AVAudioEngine()
        let inputNode = engine.inputNode
        let hwFormat = inputNode.outputFormat(forBus: 0)
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        ), let converter = AVAudioConverter(from: hwFormat, to: targetFormat) else {
            onStateChange?(false, "Failed to configure 16kHz PCM capture")
            return
        }

        sampleLock.withLock {
            preRoll.removeAll(keepingCapacity: true)
            preRoll.reserveCapacity(preRollLimit + 2048)
            utteranceSamples.removeAll(keepingCapacity: true)
            utteranceSamples.reserveCapacity(16_000 * 10)
        }

        inSpeech = false
        speechStartTime = 0
        lastSpeechTime = 0
        isListening = true
        let modeLabel = streamToRustVad
            ? "Listening (Parakeet + Silero VAD)…"
            : "Listening continuously (Parakeet TDT v3)…"
        HudLogger.shared.write(tag: "VAD", "mic started streamToRustVad=\(streamToRustVad)")
        onStateChange?(true, modeLabel)

        let directStream = streamToRustVad
        let sendPcm16 = onAudioChunkPcm16

        inputNode.installTap(onBus: 0, bufferSize: 480, format: hwFormat) { [weak self] buffer, _ in
            let ratio = 16_000.0 / hwFormat.sampleRate
            let outCapacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio + 64)
            guard let converted = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: outCapacity) else {
                return
            }
            var error: NSError?
            var supplied = false
            let status = converter.convert(to: converted, error: &error) { _, outStatus in
                if supplied {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                supplied = true
                outStatus.pointee = .haveData
                return buffer
            }
            guard status != .error,
                  converted.frameLength > 0,
                  let ptr = converted.floatChannelData?[0]
            else { return }

            let count = Int(converted.frameLength)
            if directStream, let sendPcm16 {
                var pcm16 = [Int16](repeating: 0, count: count)
                for i in 0..<count {
                    let clamped = max(-1.0, min(1.0, ptr[i]))
                    pcm16[i] = Int16((clamped * 32767.0).rounded()).littleEndian
                }
                let b64 = pcm16.withUnsafeBufferPointer { buf in
                    Data(buffer: buf).base64EncodedString()
                }
                sendPcm16(b64)
                return
            }

            let chunk = Array(UnsafeBufferPointer(start: ptr, count: count))
            var sumSq: Float = 0
            for i in 0..<count {
                let s = ptr[i]
                sumSq += s * s
            }
            let rms = sqrt(sumSq / Float(max(1, count)))

            DispatchQueue.main.async { [weak self] in
                guard let self, self.isListening else { return }
                self.processChunk(chunk, rms: rms)
            }
        }

        do {
            engine.prepare()
            try engine.start()
            self.audioEngine = engine
        } catch {
            stop(flushCurrent: false)
            onStateChange?(false, "Mic start failed: \(error.localizedDescription)")
        }
    }

    private func processChunk(_ chunk: [Float], rms: Float) {
        guard isListening else { return }
        let now = CACurrentMediaTime()

        if !inSpeech {
            if rms >= speechStartRms {
                inSpeech = true
                speechStartTime = now
                lastSpeechTime = now
                HudLogger.shared.write(tag: "VAD", String(format: "speech start rms=%.4f preRoll=%d", rms, preRoll.count))
                sampleLock.withLock {
                    utteranceSamples.removeAll(keepingCapacity: true)
                    utteranceSamples.append(contentsOf: preRoll)
                    utteranceSamples.append(contentsOf: chunk)
                    preRoll.removeAll(keepingCapacity: true)
                }
                onSpeechActivity?(true)
            } else {
                sampleLock.withLock {
                    preRoll.append(contentsOf: chunk)
                    if preRoll.count > preRollLimit {
                        preRoll.removeFirst(preRoll.count - preRollLimit)
                    }
                }
            }
            return
        }

        // Currently inside an active spoken utterance
        sampleLock.withLock {
            if utteranceSamples.count < maxUtteranceSamples {
                utteranceSamples.append(contentsOf: chunk)
            }
        }

        if rms >= speechKeepRms {
            lastSpeechTime = now
        }

        let silentFor = now - lastSpeechTime
        let speechDur = lastSpeechTime - speechStartTime
        let totalDur = now - speechStartTime

        if silentFor >= silenceHangoverSec || totalDur >= maxUtteranceSec {
            let shouldEmit = speechDur >= minSpeechSec
            HudLogger.shared.write(
                tag: "VAD",
                String(
                    format: "speech end speechDur=%.2fs totalDur=%.2fs silentFor=%.2fs emit=%@",
                    speechDur, totalDur, silentFor, shouldEmit ? "yes" : "no"
                )
            )
            flushCurrentUtterance(emit: shouldEmit)
        }
    }

    private func flushCurrentUtterance(emit: Bool) {
        inSpeech = false
        let samples = sampleLock.withLock {
            let copy = utteranceSamples
            utteranceSamples.removeAll(keepingCapacity: true)
            return copy
        }
        onSpeechActivity?(false)

        guard emit, samples.count >= 4000 else { return }
        let data = samples.withUnsafeBufferPointer { buf in
            Data(buffer: buf)
        }
        HudLogger.shared.write(
            tag: "VAD",
            String(format: "sending utterance samples=%d (%.2fs) bytes=%d", samples.count, Double(samples.count) / 16000.0, data.count)
        )
        onUtterancePcm?(data.base64EncodedString())
    }

    func stop(flushCurrent: Bool) {
        guard isListening else { return }
        let wasInSpeech = inSpeech
        isListening = false
        inSpeech = false
        audioEngine?.inputNode.removeTap(onBus: 0)
        audioEngine?.stop()
        audioEngine = nil

        let samples = sampleLock.withLock {
            let copy = utteranceSamples
            utteranceSamples.removeAll(keepingCapacity: true)
            preRoll.removeAll(keepingCapacity: true)
            return copy
        }

        onStateChange?(false, "Mic muted (⌥⇧Space to resume)")
        if flushCurrent {
            if streamToRustVad {
                onAudioFlush?()
            } else if wasInSpeech && samples.count >= 4000 {
                let data = samples.withUnsafeBufferPointer { buf in
                    Data(buffer: buf)
                }
                onUtterancePcm?(data.base64EncodedString())
            }
        }
    }
}

// MARK: - Rust Agent NDJSON Bridge

final class AgentBridge: @unchecked Sendable {
    private var process: Process?
    private var stdinPipe: Pipe?
    private var stdoutPipe: Pipe?
    private var buffer = Data()
    private let writeLock = NSLock()

    var onEvent: (([String: Any]) -> Void)?
    var onExit: ((Int32) -> Void)?

    func start(binaryPath: String, workingDir: String) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: binaryPath)
        proc.currentDirectoryURL = URL(fileURLWithPath: workingDir)
        proc.arguments = ["agent"]

        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        outPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            self?.consume(chunk)
        }

        errPipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            if let text = String(data: chunk, encoding: .utf8) {
                for line in text.split(separator: "\n", omittingEmptySubsequences: true) {
                    HudLogger.shared.write(tag: "AGENT", String(line))
                }
            }
        }

        proc.terminationHandler = { [weak self] p in
            DispatchQueue.main.async {
                self?.onExit?(p.terminationStatus)
            }
        }

        do {
            try proc.run()
            self.process = proc
            self.stdinPipe = inPipe
            self.stdoutPipe = outPipe
        } catch {
            DispatchQueue.main.async {
                self.onEvent?(["ev": "error", "message": "Failed to launch moondive agent: \(error)"])
            }
        }
    }

    private func consume(_ chunk: Data) {
        buffer.append(chunk)
        while let range = buffer.range(of: Data([0x0A])) {
            let lineData = buffer.subdata(in: 0..<range.lowerBound)
            buffer.removeSubrange(0..<range.upperBound)
            guard !lineData.isEmpty,
                  let line = String(data: lineData, encoding: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any]
            else { continue }
            if (obj["ev"] as? String) != "delta" {
                HudLogger.shared.write(tag: "IPC<-", line)
            }
            DispatchQueue.main.async { [weak self] in
                self?.onEvent?(obj)
            }
        }
    }

    func send(_ payload: [String: Any]) {
        guard let pipe = stdinPipe,
              var data = try? JSONSerialization.data(withJSONObject: payload)
        else { return }
        if let cmd = payload["cmd"] as? String {
            if cmd == "audio_chunk" {
                // High-frequency streaming PCM chunks are intentionally omitted from hud.log.
            } else if cmd == "transcribe_audio", let b64 = payload["pcm_b64"] as? String {
                HudLogger.shared.write(tag: "IPC->", "cmd=transcribe_audio b64_len=\(b64.count)")
            } else if let summary = String(data: data, encoding: .utf8) {
                HudLogger.shared.write(tag: "IPC->", summary)
            }
        }
        data.append(0x0A)
        writeLock.withLock {
            try? pipe.fileHandleForWriting.write(contentsOf: data)
        }
    }

    func sendAudioPcm16(_ b64: String) {
        guard let pipe = stdinPipe else { return }
        var line = Data("@A:".utf8)
        line.append(Data(b64.utf8))
        line.append(0x0A)
        writeLock.withLock {
            try? pipe.fileHandleForWriting.write(contentsOf: line)
        }
    }

    func stop() {
        send(["cmd": "quit"])
        process?.terminate()
        process = nil
    }
}

// MARK: - Floating Non-Activating Glass HUD Panel

final class HudPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }
}

@MainActor
final class MoondiveAppDelegate: NSObject, NSApplicationDelegate, NSTextFieldDelegate {
    private var statusItem: NSStatusItem!
    private var hudPanel: HudPanel!
    private var overlay: OverlayWindowController!
    private let bridge = AgentBridge()
    private var voiceEngine: LocalVoiceEngine?
    private var parakeetCapture: ParakeetAudioCapture?
    private var useParakeet = false
    private var parakeetAvailable = false
    private var didAutoStartMic = false
    private var sttToggleItem: NSMenuItem!

    private var isVoiceLive: Bool {
        (parakeetCapture?.active ?? false) || (voiceEngine?.active ?? false)
    }

    private var statusDot: NSView!
    private var statusLabel: NSTextField!
    private var metricsLabel: NSTextField!
    private var promptField: NSTextField!
    private var micButton: NSButton!
    private var stopButton: NSButton!
    private var confirmBar: NSView!
    private var confirmLabel: NSTextField!

    private var currentState = "connecting"
    private var streamingText = ""
    private var hotKeyToggleRef: EventHotKeyRef?
    private var hotKeyVoiceRef: EventHotKeyRef?
    private var previousApp: NSRunningApplication?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        overlay = OverlayWindowController()
        setupStatusBar()
        setupHudPanel()
        setupVoiceEngine()
        registerGlobalHotKeys()
        launchAgent()
    }

    func applicationWillTerminate(_ notification: Notification) {
        voiceEngine?.stop(commitPending: false)
        parakeetCapture?.stop(flushCurrent: false)
        bridge.stop()
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        hudPanel.orderFrontRegardless()
        return true
    }

    private func setupStatusBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let button = statusItem.button {
            button.image = NSImage(systemSymbolName: "bolt.circle.fill", accessibilityDescription: "Moondive")
            button.image?.isTemplate = true
        }
        let menu = NSMenu()
        menu.addItem(withTitle: "Toggle HUD (⌥Space)", action: #selector(toggleHud), keyEquivalent: "")
        menu.addItem(withTitle: "Toggle Voice (⌥⇧Space)", action: #selector(toggleVoice), keyEquivalent: "")
        sttToggleItem = NSMenuItem(
            title: "STT Engine: Apple SpeechAnalyzer",
            action: #selector(toggleSttEngine),
            keyEquivalent: ""
        )
        menu.addItem(sttToggleItem)
        menu.addItem(NSMenuItem.separator())
        menu.addItem(withTitle: "Stop Active Task", action: #selector(stopTask), keyEquivalent: "")
        menu.addItem(withTitle: "Reset Session Context", action: #selector(resetContext), keyEquivalent: "")
        menu.addItem(withTitle: "Open Logs (~/.moondive/hud.log)", action: #selector(openLogs), keyEquivalent: "")
        menu.addItem(withTitle: "Check / Grant Permissions", action: #selector(requestPermissions), keyEquivalent: "")
        menu.addItem(NSMenuItem.separator())
        menu.addItem(withTitle: "Quit Moondive", action: #selector(quitApp), keyEquivalent: "q")
        statusItem.menu = menu
    }

    private func setupHudPanel() {
        let screen = NSScreen.main?.visibleFrame ?? NSRect(x: 0, y: 0, width: 1440, height: 900)
        let width: CGFloat = 620
        let height: CGFloat = 114
        let origin = NSPoint(x: screen.midX - width / 2, y: screen.minY + 34)

        hudPanel = HudPanel(
            contentRect: NSRect(origin: origin, size: NSSize(width: width, height: height)),
            styleMask: [.nonactivatingPanel, .borderless, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        hudPanel.level = .statusBar
        hudPanel.hidesOnDeactivate = false
        hudPanel.isFloatingPanel = true
        hudPanel.isOpaque = false
        hudPanel.backgroundColor = .clear
        hudPanel.hasShadow = true
        hudPanel.isMovableByWindowBackground = true
        hudPanel.sharingType = .none
        hudPanel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]

        let root = NSVisualEffectView(frame: NSRect(x: 0, y: 0, width: width, height: height))
        root.material = .hudWindow
        root.blendingMode = .behindWindow
        root.state = .active
        root.wantsLayer = true
        root.layer?.cornerRadius = 16
        root.layer?.masksToBounds = true
        root.layer?.borderWidth = 1.0
        root.layer?.borderColor = NSColor.white.withAlphaComponent(0.16).cgColor
        hudPanel.contentView = root

        statusDot = NSView(frame: NSRect(x: 16, y: height - 29, width: 10, height: 10))
        statusDot.wantsLayer = true
        statusDot.layer?.cornerRadius = 5
        statusDot.layer?.backgroundColor = NSColor.systemYellow.cgColor
        root.addSubview(statusDot)

        statusLabel = NSTextField(labelWithString: "Connecting to OpenAI Responses WS…")
        statusLabel.frame = NSRect(x: 34, y: height - 33, width: 350, height: 18)
        statusLabel.font = NSFont.systemFont(ofSize: 12, weight: .medium)
        statusLabel.textColor = NSColor.labelColor
        statusLabel.lineBreakMode = .byTruncatingTail
        root.addSubview(statusLabel)

        metricsLabel = NSTextField(labelWithString: "⌥Space HUD · ⌥⇧Space Mic")
        metricsLabel.frame = NSRect(x: 386, y: height - 33, width: 194, height: 18)
        metricsLabel.alignment = .right
        metricsLabel.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
        metricsLabel.textColor = NSColor.secondaryLabelColor
        root.addSubview(metricsLabel)

        let closeBtn = NSButton(title: "×", target: self, action: #selector(quitApp))
        closeBtn.frame = NSRect(x: width - 32, y: height - 34, width: 20, height: 20)
        closeBtn.isBordered = false
        closeBtn.font = NSFont.systemFont(ofSize: 15, weight: .semibold)
        closeBtn.contentTintColor = NSColor.secondaryLabelColor
        closeBtn.toolTip = "Quit Moondive"
        root.addSubview(closeBtn)

        promptField = NSTextField(frame: NSRect(x: 16, y: 18, width: 454, height: 34))
        promptField.placeholderString = "Ask Moondive… (type while running to steer mid-turn)"
        promptField.font = NSFont.systemFont(ofSize: 14, weight: .regular)
        promptField.isBezeled = false
        promptField.drawsBackground = true
        promptField.backgroundColor = NSColor.black.withAlphaComponent(0.24)
        promptField.textColor = NSColor.white
        promptField.focusRingType = .none
        promptField.wantsLayer = true
        promptField.layer?.cornerRadius = 9
        promptField.delegate = self
        root.addSubview(promptField)

        micButton = NSButton(title: "Mic", target: self, action: #selector(toggleVoice))
        micButton.frame = NSRect(x: 478, y: 18, width: 60, height: 34)
        micButton.bezelStyle = .rounded
        root.addSubview(micButton)

        stopButton = NSButton(title: "Stop", target: self, action: #selector(stopTask))
        stopButton.frame = NSRect(x: 544, y: 18, width: 60, height: 34)
        stopButton.bezelStyle = .rounded
        stopButton.contentTintColor = .systemRed
        root.addSubview(stopButton)

        // Inline confirmation overlay bar (hidden unless safety/destructive gate fires)
        confirmBar = NSView(frame: NSRect(x: 12, y: 12, width: width - 24, height: 46))
        confirmBar.wantsLayer = true
        confirmBar.layer?.cornerRadius = 10
        confirmBar.layer?.backgroundColor = NSColor(calibratedRed: 0.45, green: 0.12, blue: 0.10, alpha: 0.96).cgColor
        confirmBar.isHidden = true

        confirmLabel = NSTextField(labelWithString: "Confirm action?")
        confirmLabel.frame = NSRect(x: 12, y: 14, width: 416, height: 18)
        confirmLabel.font = NSFont.systemFont(ofSize: 12, weight: .semibold)
        confirmLabel.textColor = .white
        confirmLabel.lineBreakMode = .byTruncatingTail
        confirmBar.addSubview(confirmLabel)

        let allowBtn = NSButton(title: "Allow", target: self, action: #selector(allowConfirm))
        allowBtn.frame = NSRect(x: 436, y: 9, width: 72, height: 28)
        allowBtn.bezelStyle = .rounded
        allowBtn.contentTintColor = .systemGreen
        confirmBar.addSubview(allowBtn)

        let denyBtn = NSButton(title: "Deny", target: self, action: #selector(denyConfirm))
        denyBtn.frame = NSRect(x: 514, y: 9, width: 72, height: 28)
        denyBtn.bezelStyle = .rounded
        denyBtn.contentTintColor = .systemRed
        confirmBar.addSubview(denyBtn)

        root.addSubview(confirmBar)
        hudPanel.orderFrontRegardless()
    }

    private func setupVoiceEngine() {
        let engine = LocalVoiceEngine()
        engine.onPartial = { [weak self] text in
            self?.promptField.stringValue = text
            self?.statusLabel.stringValue = "Hearing: \(text)"
        }
        engine.onFinal = { [weak self] text in
            guard let self else { return }
            self.promptField.stringValue = ""
            self.submitPromptOrSteer(text)
        }
        engine.onStateChange = { [weak self] listening, msg in
            guard let self else { return }
            self.micButton.title = listening ? "Live" : "Mic"
            self.micButton.contentTintColor = listening ? .systemRed : nil
            self.refreshVisualState()
            if let msg {
                self.statusLabel.stringValue = msg
            }
        }
        self.voiceEngine = engine

        let pk = ParakeetAudioCapture()
        let bridgeRef = self.bridge
        pk.onAudioChunkPcm16 = { b64 in
            bridgeRef.sendAudioPcm16(b64)
        }
        pk.onAudioFlush = { [weak self] in
            self?.bridge.send(["cmd": "audio_flush"])
        }
        pk.onUtterancePcm = { [weak self] b64 in
            guard let self else { return }
            if NSApp.isActive {
                self.previousApp?.activate(options: [])
            }
            self.statusLabel.stringValue = "Transcribing (Parakeet)…"
            self.bridge.send([
                "cmd": "transcribe_audio",
                "pcm_b64": b64,
                "auto_submit": true,
            ])
        }
        pk.onSpeechActivity = { [weak self] speaking in
            guard let self, self.parakeetCapture?.active == true else { return }
            if speaking {
                self.statusDot.layer?.backgroundColor = NSColor.systemRed.cgColor
                self.overlay.overlayView.setActiveState("listening")
                if self.currentState == "idle" {
                    self.statusLabel.stringValue = "Hearing you…"
                }
            } else {
                self.refreshVisualState()
            }
        }
        pk.onStateChange = { [weak self] listening, msg in
            guard let self else { return }
            self.micButton.title = listening ? "Live" : "Mic"
            self.micButton.contentTintColor = listening ? .systemRed : nil
            self.refreshVisualState()
            if let msg {
                self.statusLabel.stringValue = msg
            }
        }
        self.parakeetCapture = pk
    }

    private func refreshVisualState() {
        if currentState == "thinking" || currentState == "acting" {
            updateStateDot(currentState)
            overlay.overlayView.setActiveState(currentState)
        } else if isVoiceLive {
            statusDot.layer?.backgroundColor = NSColor.systemRed.cgColor
            overlay.overlayView.setActiveState("listening")
        } else {
            updateStateDot(currentState)
            overlay.overlayView.setActiveState(currentState)
        }
    }

    private func startActiveVoiceIfNeeded() {
        guard !isVoiceLive else { return }
        if useParakeet {
            Task { await parakeetCapture?.start() }
        } else {
            Task { await voiceEngine?.start() }
        }
    }

    private func launchAgent() {
        let bundleBin = Bundle.main.executableURL?
            .deletingLastPathComponent()
            .appendingPathComponent("moondive")
            .path
        let repoRoot = Bundle.main.bundleURL
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .path
        let devBin = repoRoot + "/target/release/moondive"
        let binPath = (bundleBin != nil && FileManager.default.isExecutableFile(atPath: bundleBin!))
            ? bundleBin!
            : devBin
        let workDir = FileManager.default.fileExists(atPath: repoRoot + "/.env")
            ? repoRoot
            : FileManager.default.currentDirectoryPath

        bridge.onEvent = { [weak self] ev in
            self?.handleAgentEvent(ev)
        }
        bridge.onExit = { [weak self] code in
            self?.statusLabel.stringValue = "Agent exited (code \(code)). Check OPENAI_API_KEY in .env."
            self?.updateStateDot("error")
        }
        bridge.start(binaryPath: binPath, workingDir: workDir)
    }

    private func handleAgentEvent(_ ev: [String: Any]) {
        guard let kind = ev["ev"] as? String else { return }
        switch kind {
        case "ready":
            currentState = "idle"
            let model = ev["model"] as? String ?? "gpt-6.1-terra"
            let tier = ev["tier"] as? String ?? "fast"
            let permScreen = ev["perm_screen"] as? Bool ?? true
            let permAx = ev["perm_ax"] as? Bool ?? true
            parakeetAvailable = ev["stt_parakeet"] as? Bool ?? false
            if parakeetAvailable {
                useParakeet = true
                sttToggleItem.title = "STT Engine: Parakeet TDT v3 (Local ONNX)"
            }
            let sttTag = useParakeet ? "Parakeet" : "Apple Speech"
            if !permScreen || !permAx {
                var missing: [String] = []
                if !permScreen { missing.append("Screen Recording") }
                if !permAx { missing.append("Accessibility") }
                HudLogger.shared.write(tag: "HUD", "missing permissions: \(missing.joined(separator: ", "))")
                statusLabel.stringValue = "Needs \(missing.joined(separator: " + ")) — use ⚡ menu → Check Permissions"
                updateStateDot("error")
            } else {
                HudLogger.shared.write(tag: "HUD", "all permissions OK (screen=true ax=true)")
                statusLabel.stringValue = "Ready (\(model) · \(tier) · \(sttTag))"
                refreshVisualState()
            }
            if !parakeetAvailable && !didAutoStartMic {
                didAutoStartMic = true
                startActiveVoiceIfNeeded()
            }

        case "stt_ready":
            let sileroVad = ev["silero_vad"] as? Bool ?? false
            let smartTurn = ev["smart_turn"] as? Bool ?? false
            parakeetAvailable = true
            useParakeet = true
            parakeetCapture?.streamToRustVad = sileroVad
            sttToggleItem.title = smartTurn
                ? "STT Engine: Parakeet + Smart Turn v3.2"
                : (sileroVad
                    ? "STT Engine: Parakeet TDT v3 + Silero VAD"
                    : "STT Engine: Parakeet TDT v3 (Local ONNX)")
            statusLabel.stringValue = smartTurn
                ? "Parakeet + Smart Turn v3.2 ready — listening…"
                : (sileroVad
                    ? "Parakeet + Silero VAD ready — listening…"
                    : "Parakeet ready — listening…")
            if !didAutoStartMic {
                didAutoStartMic = true
                startActiveVoiceIfNeeded()
            }

        case "vad":
            let vstate = ev["state"] as? String ?? ""
            let prob = ev["turn_prob"] as? Double ?? 0.0
            let pct = Int((prob * 100.0).rounded())
            switch vstate {
            case "speaking":
                statusDot.layer?.backgroundColor = NSColor.systemRed.cgColor
                overlay.overlayView.setActiveState("listening")
                if currentState == "idle" {
                    statusLabel.stringValue = "Hearing you…"
                }
            case "waiting":
                statusDot.layer?.backgroundColor = NSColor.systemYellow.cgColor
                if currentState == "idle" {
                    statusLabel.stringValue = "Waiting for you to finish (turn \(pct)%)…"
                }
            case "transcribing":
                if NSApp.isActive {
                    previousApp?.activate(options: [])
                }
                if currentState == "idle" {
                    statusLabel.stringValue = "Transcribing (turn \(pct)%)…"
                }
            case "discarded":
                refreshVisualState()
                if currentState == "idle" {
                    statusLabel.stringValue = "Ignored partial thought (turn \(pct)%) — listening…"
                }
            default:
                break
            }

        case "transcript":
            let text = ev["text"] as? String ?? ""
            let ms = Int(ev["ms"] as? Double ?? 0)
            if !text.isEmpty {
                statusLabel.stringValue = "Heard (\(ms)ms): \(text)"
            } else if isVoiceLive {
                statusLabel.stringValue = "Listening continuously (Parakeet TDT v3)…"
            }

        case "state":
            let st = ev["state"] as? String ?? "idle"
            currentState = st
            refreshVisualState()
            if st == "thinking" {
                streamingText = ""
                statusLabel.stringValue = "Thinking…"
            } else if st == "acting" {
                statusLabel.stringValue = "Driving desktop…"
            } else if let note = ev["note"] as? String {
                statusLabel.stringValue = note
            }

        case "delta":
            if let text = ev["text"] as? String {
                streamingText += text
                let cleaned = streamingText
                    .replacingOccurrences(of: "\n", with: " ")
                    .trimmingCharacters(in: .whitespaces)
                statusLabel.stringValue = cleaned
            }

        case "action":
            let label = ev["label"] as? String ?? "action"
            let actionKind = ev["kind"] as? String ?? ""
            statusLabel.stringValue = "→ \(label)"
            if let x = ev["x"] as? Double, let y = ev["y"] as? Double {
                overlay.overlayView.addRipple(quartzX: x, quartzY: y, kind: actionKind)
            }

        case "metrics":
            let total = Int(ev["total_ms"] as? Double ?? 0)
            let ttft = Int(ev["ttft_ms"] as? Double ?? 0)
            let cache = Int(ev["cache_pct"] as? Double ?? 0)
            let step = ev["step"] as? Int ?? 0
            metricsLabel.stringValue = "s\(step) · \(total)ms (ttft \(ttft)) · \(cache)% cache"

        case "confirm_request":
            let reason = ev["reason"] as? String ?? "Confirm sensitive action"
            confirmLabel.stringValue = reason
            confirmBar.isHidden = false
            hudPanel.orderFrontRegardless()

        case "done":
            confirmBar.isHidden = true
            let text = (ev["text"] as? String ?? "Done.").trimmingCharacters(in: .whitespacesAndNewlines)
            statusLabel.stringValue = text.isEmpty ? "Done." : text

        case "aborted":
            confirmBar.isHidden = true
            let reason = ev["reason"] as? String ?? "Stopped"
            statusLabel.stringValue = "Stopped (\(reason))"

        case "error":
            confirmBar.isHidden = true
            let msg = ev["message"] as? String ?? "Unknown error"
            statusLabel.stringValue = "Error: \(msg)"
            updateStateDot("error")

        default:
            break
        }
    }

    private func updateStateDot(_ state: String) {
        let color: NSColor
        switch state {
        case "idle": color = .systemGreen
        case "thinking": color = .systemIndigo
        case "acting": color = .systemOrange
        case "error": color = .systemRed
        default: color = .systemYellow
        }
        statusDot.layer?.backgroundColor = color.cgColor
    }

    private func submitPromptOrSteer(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if NSApp.isActive {
            previousApp?.activate(options: [])
        }
        if currentState == "thinking" || currentState == "acting" {
            statusLabel.stringValue = "Steering: \(trimmed)"
            bridge.send(["cmd": "steer", "text": trimmed])
        } else {
            statusLabel.stringValue = "Running: \(trimmed)"
            bridge.send(["cmd": "prompt", "text": trimmed])
        }
    }

    func control(_ control: NSControl, textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
        if commandSelector == #selector(NSResponder.insertNewline(_:)) {
            let text = promptField.stringValue
            promptField.stringValue = ""
            submitPromptOrSteer(text)
            return true
        }
        if commandSelector == #selector(NSResponder.cancelOperation(_:)) {
            hudPanel.orderOut(nil)
            previousApp?.activate(options: [])
            return true
        }
        return false
    }

    // MARK: - Actions

    @objc func toggleHud() {
        if hudPanel.isVisible && hudPanel.isKeyWindow {
            hudPanel.orderOut(nil)
            previousApp?.activate(options: [])
        } else {
            if let front = NSWorkspace.shared.frontmostApplication, front.processIdentifier != getpid() {
                previousApp = front
            }
            hudPanel.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            hudPanel.makeFirstResponder(promptField)
        }
    }

    @objc func toggleVoice() {
        if !hudPanel.isVisible {
            hudPanel.orderFrontRegardless()
        }
        if let front = NSWorkspace.shared.frontmostApplication, front.processIdentifier != getpid() {
            previousApp = front
        }
        if useParakeet {
            parakeetCapture?.toggle()
        } else {
            voiceEngine?.toggle()
        }
    }

    @objc func toggleSttEngine() {
        let wasLive = isVoiceLive
        if useParakeet {
            parakeetCapture?.stop(flushCurrent: false)
            useParakeet = false
            sttToggleItem.title = "STT Engine: Apple SpeechAnalyzer"
            statusLabel.stringValue = "Switched STT -> Apple SpeechAnalyzer"
            if wasLive {
                Task { await voiceEngine?.start() }
            }
        } else if parakeetAvailable {
            voiceEngine?.stop(commitPending: false)
            useParakeet = true
            sttToggleItem.title = "STT Engine: Parakeet TDT v3 (Local ONNX)"
            statusLabel.stringValue = "Switched STT -> Parakeet TDT v3"
            if wasLive {
                Task { await parakeetCapture?.start() }
            }
        } else {
            statusLabel.stringValue = "Run `moondive stt setup` to install Parakeet TDT v3"
        }
    }

    @objc func stopTask() {
        confirmBar.isHidden = true
        bridge.send(["cmd": "abort"])
    }

    @objc func resetContext() {
        bridge.send(["cmd": "reset"])
    }

    @objc func openLogs() {
        NSWorkspace.shared.open(URL(fileURLWithPath: HudLogger.logPath))
    }

    @objc func requestPermissions() {
        HudLogger.shared.write(tag: "HUD", "manual permission check requested")
        if !CGPreflightScreenCaptureAccess() {
            CGRequestScreenCaptureAccess()
        }
        if !AXIsProcessTrusted() {
            let opts = ["AXTrustedCheckOptionPrompt": true] as CFDictionary
            _ = AXIsProcessTrustedWithOptions(opts)
        }
    }

    @objc func allowConfirm() {
        confirmBar.isHidden = true
        bridge.send(["cmd": "confirm", "allow": true])
    }

    @objc func denyConfirm() {
        confirmBar.isHidden = true
        bridge.send(["cmd": "confirm", "allow": false])
    }

    @objc func quitApp() {
        NSApp.terminate(nil)
    }

    // MARK: - Carbon Global HotKeys (Option+Space & Option+Shift+Space)

    private func registerGlobalHotKeys() {
        var eventSpec = EventTypeSpec(
            eventClass: OSType(kEventClassKeyboard),
            eventKind: UInt32(kEventHotKeyPressed)
        )
        let selfPtr = Unmanaged.passUnretained(self).toOpaque()
        InstallEventHandler(
            GetApplicationEventTarget(),
            { _, event, userData -> OSStatus in
                guard let userData, let event else { return noErr }
                var hotKeyID = EventHotKeyID()
                GetEventParameter(
                    event,
                    EventParamName(kEventParamDirectObject),
                    EventParamType(typeEventHotKeyID),
                    nil,
                    MemoryLayout<EventHotKeyID>.size,
                    nil,
                    &hotKeyID
                )
                let delegate = Unmanaged<MoondiveAppDelegate>.fromOpaque(userData).takeUnretainedValue()
                DispatchQueue.main.async {
                    if hotKeyID.id == 1 {
                        delegate.toggleHud()
                    } else if hotKeyID.id == 2 {
                        delegate.toggleVoice()
                    }
                }
                return noErr
            },
            1,
            &eventSpec,
            selfPtr,
            nil
        )

        let sig: OSType = 0x4D44_5645 // 'MDVE'
        RegisterEventHotKey(
            UInt32(kVK_Space),
            UInt32(optionKey),
            EventHotKeyID(signature: sig, id: 1),
            GetApplicationEventTarget(),
            0,
            &hotKeyToggleRef
        )
        RegisterEventHotKey(
            UInt32(kVK_Space),
            UInt32(optionKey | shiftKey),
            EventHotKeyID(signature: sig, id: 2),
            GetApplicationEventTarget(),
            0,
            &hotKeyVoiceRef
        )
    }
}

MainActor.assumeIsolated {
    let app = NSApplication.shared
    let delegate = MoondiveAppDelegate()
    app.delegate = delegate
    app.run()
}
