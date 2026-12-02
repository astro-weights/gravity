// gravity-click: `gravity click "INSTRUCTION"` (macOS only).
// Screenshot the main display, ask a running Granite Vision server (llama-server, OpenAI API) for
// the bounding box of the UI element, show a red dot at its centre, and click there only after
// you press Enter on an empty line. Build: swiftc -O -target arm64-apple-macos13.3 gravity-click.swift
//
// Exit codes: 0 done (or --dry-run/--show), 1 cancelled, 2 usage or no server, 3 permission missing,
// 4 the model reply holds no box.
//
// The only code that posts mouse events is click(at:), reached from the Enter handler in main.
// --dry-run and --show return before the Enter prompt; no other path calls click(at:).
import AppKit
import ApplicationServices
import CoreGraphics
import Foundation

// ---- model <-> screen mapping: all tunables live here --------------------------------------------
let FRAME = 1000.0  // the model answers in 0...FRAME, x first
let PROMPT = "Find the UI element for this instruction: \"{q}\". Output its bounding box as [x1, y1, x2, y2] with coordinates normalized to 0-1000. Output only the box."
let ENTER_TIMEOUT = 60.0  // seconds to wait for Enter before cancelling

/// Model point (0...FRAME) -> pixels of the W x H screenshot. No affine on purpose.
func toImagePx(_ xm: Double, _ ym: Double, _ W: Double, _ H: Double) -> (Double, Double) {
    let x = xm / FRAME * W
    // tall169: constant chosen post-hoc on base outputs (Research VG0)
    let y = H > W ? ym / FRAME * W * 16 / 9 : ym / FRAME * H
    return (min(max(x, 0), W - 1), min(max(y, 0), H - 1))
}

// ---- plumbing ------------------------------------------------------------------------------------
func fail(_ code: Int32, _ msg: String) -> Never {
    FileHandle.standardError.write(Data("gravity click: \(msg)\n".utf8))
    exit(code)
}

let usage = """
usage: gravity click [options] "INSTRUCTION"

Takes a screenshot of the main display, asks a running Granite Vision server where
INSTRUCTION is, shows a red dot there, and clicks only after you press Enter on an empty
line. Anything else, EOF or \(Int(ENTER_TIMEOUT)) s of silence cancels (exit 1).

  --url URL        the server (default http://127.0.0.1:9931); start one with
                   gravity serve -m MODEL.gguf --mmproj MMPROJ.gguf
  --dry-run        print the result as one JSON line; no overlay, no click
  --show SECONDS   show the red dot that long, then exit; never clicks
  --image PNG      use this image instead of a screenshot (tests)
  --scale S        pixels per screen point (tests, with --image)
  --help           this text

Needs Screen Recording permission for your terminal app, and permission to post mouse events to
click (Accessibility; System & App Protection Override on macOS 27.3 and later).
"""

var instruction: String?
var url = "http://127.0.0.1:9931"
var imagePath: String?
var scaleOverride: Double?
var dryRun = false
var showSeconds: Double?

var argv = CommandLine.arguments.dropFirst()
func value(_ opt: String) -> String {
    guard let v = argv.popFirst() else { fail(2, "\(opt) needs a value") }
    return v
}
func number(_ opt: String) -> Double {
    guard let d = Double(value(opt)), d > 0 else { fail(2, "\(opt) needs a number above 0") }
    return d
}
while let a = argv.popFirst() {
    switch a {
    case "--help", "-h": print(usage); exit(0)
    case "--url": url = value(a)
    case "--image": imagePath = value(a)
    case "--scale": scaleOverride = number(a)
    case "--show": showSeconds = number(a)
    case "--dry-run": dryRun = true
    default:
        if a.hasPrefix("-") { fail(2, "unknown option '\(a)' (see gravity click --help)") }
        if instruction != nil { fail(2, "one INSTRUCTION only; quote it") }
        instruction = a
    }
}
guard let instruction else { fail(2, "INSTRUCTION missing (see gravity click --help)") }

// The click path (no --dry-run, no --show) confirms with Enter, which must come from a person at a
// terminal: piped stdin could click with nobody there. Checked first, before any screen or model work.
if !dryRun && showSeconds == nil && isatty(STDIN_FILENO) == 0 {
    fail(2, "needs a terminal to confirm the click; use --dry-run or --show")
}

// ---- permissions: check and explain, never request -------------------------------------------------
func needAccessibility() {
    // the click posts CGEvents: PostEvent access is the real requirement. macOS 27 moved it from
    // Accessibility (where AXIsProcessTrusted stays false) to System & App Protection Override.
    if CGPreflightPostEventAccess() || AXIsProcessTrusted() { return }
    // macOS 27.3 only lists an app there after it asks, so ask (the standard system request; the
    // user still switches it on). Only reached on the click path, never with --dry-run or --show.
    _ = CGRequestPostEventAccess()
    fail(3, "clicking needs permission to post mouse events. macOS was just asked: open System Settings > Privacy & Security > System & App Protection Override (Accessibility before macOS 27), switch your terminal app on, restart it, and run this again.")
}

if imagePath == nil && !CGPreflightScreenCaptureAccess() {
    fail(3, "no Screen Recording permission. Open System Settings > Privacy & Security > Screen Recording, enable your terminal app, then restart it.")
}

// ---- screenshot ----------------------------------------------------------------------------------
let shot: String
if let p = imagePath {
    shot = p
} else {
    shot = NSTemporaryDirectory() + "gravity-click-\(getpid()).png"
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    p.arguments = ["-x", "-m", "-t", "png", shot]
    do { try p.run() } catch { fail(3, "cannot run screencapture: \(error.localizedDescription)") }
    p.waitUntilExit()
    if p.terminationStatus != 0 { fail(3, "screencapture failed (is Screen Recording enabled for your terminal?)") }
}
guard let png = FileManager.default.contents(atPath: shot),
      let src = CGImageSourceCreateWithData(png as CFData, nil),
      let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
      let pw = props[kCGImagePropertyPixelWidth] as? Double,
      let ph = props[kCGImagePropertyPixelHeight] as? Double, pw > 0, ph > 0
else { fail(2, "cannot read a PNG from \(shot)") }
if imagePath == nil { try? FileManager.default.removeItem(atPath: shot) }  // the bytes are in memory

// ---- model call ----------------------------------------------------------------------------------
let body: [String: Any] = [
    "messages": [["role": "user", "content": [
        ["type": "image_url", "image_url": ["url": "data:image/png;base64," + png.base64EncodedString()]],
        ["type": "text", "text": PROMPT.replacingOccurrences(of: "{q}", with: instruction)],
    ]]],
    "temperature": 0,
    "max_tokens": 64,
]
let noServer = "no server at \(url); start one with gravity serve -m MODEL.gguf --mmproj MMPROJ.gguf (see docs)"
guard let endpoint = URL(string: url.hasSuffix("/") ? url + "v1/chat/completions" : url + "/v1/chat/completions"),
      let payload = try? JSONSerialization.data(withJSONObject: body)
else { fail(2, "bad --url '\(url)'") }
var req = URLRequest(url: endpoint, timeoutInterval: 300)
req.httpMethod = "POST"
req.setValue("application/json", forHTTPHeaderField: "Content-Type")
req.httpBody = payload

var respData: Data?
var respErr: Error?
var respCode = 0
let done = DispatchSemaphore(value: 0)
URLSession.shared.dataTask(with: req) { d, r, e in
    respData = d; respErr = e; respCode = (r as? HTTPURLResponse)?.statusCode ?? 0
    done.signal()
}.resume()
done.wait()
if let e = respErr {
    let code = (e as? URLError)?.code
    fail(2, code == .cannotConnectToHost || code == .cannotFindHost
        ? noServer : "request to \(url) failed: \(e.localizedDescription)")
}
guard respCode == 200, let rd = respData,
      let obj = try? JSONSerialization.jsonObject(with: rd) as? [String: Any],
      let choice = (obj["choices"] as? [[String: Any]])?.first,
      let reply = (choice["message"] as? [String: Any])?["content"] as? String
else { fail(2, "server at \(url) answered HTTP \(respCode) without a chat reply") }

// first four numbers = box [x1, y1, x2, y2]; click at its centre
let nums = try! NSRegularExpression(pattern: #"-?\d+(?:\.\d+)?"#)
    .matches(in: reply, range: NSRange(reply.startIndex..., in: reply))
    .compactMap { Double(String(reply[Range($0.range, in: reply)!])) }
if nums.count < 4 {
    print(reply)
    fail(4, "no box [x1, y1, x2, y2] in the reply above")
}
let xm = (nums[0] + nums[2]) / 2, ym = (nums[1] + nums[3]) / 2
let (ix, iy) = toImagePx(xm, ym, pw, ph)

// ---- pixels -> points ----------------------------------------------------------------------------
// primary display (screens[0], origin of the CGEvent space), not NSScreen.main (the focused one)
let screenFrame = NSScreen.screens.first?.frame ?? CGRect(x: 0, y: 0, width: pw, height: ph)
let scale = scaleOverride ?? pw / Double(screenFrame.width)
let point = CGPoint(x: ix / scale, y: iy / scale)

if dryRun {
    let out: [String: Any] = [
        "reply": reply, "box": Array(nums[0..<4]), "model": [xm, ym], "image_px": [ix, iy],
        "image_size": [pw, ph], "scale": scale, "point": [point.x, point.y],
    ]
    let j = try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys, .withoutEscapingSlashes])
    print(String(decoding: j, as: UTF8.self))
    exit(0)
}

// ---- overlay -------------------------------------------------------------------------------------
final class Dot: NSView {
    var at = CGPoint.zero
    override var isFlipped: Bool { true }  // view coordinates are points from the top left
    override func draw(_ dirtyRect: NSRect) {
        NSColor.white.setFill()
        NSBezierPath(ovalIn: NSRect(x: at.x - 14, y: at.y - 14, width: 28, height: 28)).fill()
        NSColor.red.setFill()
        NSBezierPath(ovalIn: NSRect(x: at.x - 12, y: at.y - 12, width: 24, height: 24)).fill()
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let view = Dot(frame: NSRect(origin: .zero, size: screenFrame.size))
view.at = point
let win = NSWindow(contentRect: screenFrame, styleMask: .borderless, backing: .buffered, defer: false)
win.isOpaque = false
win.backgroundColor = .clear
win.hasShadow = false
win.ignoresMouseEvents = true
win.level = .screenSaver
win.collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary]
win.contentView = view
win.orderFrontRegardless()

let pt = "(\(Int(point.x.rounded())), \(Int(point.y.rounded())))"
print("\"\(instruction)\" -> \(pt)")

if let secs = showSeconds {
    DispatchQueue.main.asyncAfter(deadline: .now() + secs) { exit(0) }
    app.run()
    exit(0)
}

// ---- the click: reached only from the Enter handler below ----------------------------------------
func click(at p: CGPoint) {
    let src = CGEventSource(stateID: .hidSystemState)
    for (type, name) in [(CGEventType.mouseMoved, "move"), (.leftMouseDown, "down"), (.leftMouseUp, "up")] {
        guard let e = CGEvent(mouseEventSource: src, mouseType: type, mouseCursorPosition: p, mouseButton: .left)
        else { fail(2, "cannot create the \(name) event") }
        e.post(tap: .cghidEventTap)
        usleep(30_000)
    }
}

needAccessibility()  // before the prompt, so Enter is never pressed in vain
tcflush(STDIN_FILENO, TCIFLUSH)  // drop Enter typed while the model was thinking
print("Click at \(pt)? Press Enter to click, anything else to cancel.")
Thread.detachNewThread {
    let line = readLine(strippingNewline: true)
    DispatchQueue.main.async {
        guard let line, line.isEmpty else { print("cancelled"); exit(1) }
        win.orderOut(nil)
        needAccessibility()
        click(at: point)
        exit(0)
    }
}
DispatchQueue.main.asyncAfter(deadline: .now() + ENTER_TIMEOUT) { print("timed out; cancelled"); exit(1) }
app.run()
