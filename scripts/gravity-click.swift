// gravity-click: `gravity click "INSTRUCTION"` (macOS only), shipped as "Gravity Click.app".
// Screenshot the main display, ask a running Granite Vision server (llama-server, OpenAI API) for
// the bounding box of the UI element, show a red dot with a label at its centre, and click there only
// after you press Return on the dot (Esc cancels). Build the app: scripts/build-gravity-click-app.sh
// (a bare binary: swiftc -O -target arm64-apple-macos13.3 gravity-click.swift).
//
// Runs as a bundle so macOS charges Screen Recording and mouse-event permission to "Gravity Click"
// and not to the terminal that started it. scripts/gravity launches it with `open`, which cannot
// return an exit code, so --result FILE receives it (every exit goes through finish()).
//
// Exit codes: 0 done (or --dry-run/--show), 1 cancelled, 2 usage or no server, 3 permission missing,
// 4 the model reply holds no box.
//
// The only code that posts mouse events is click(at:), reached from the Return handler in main.
// --dry-run and --show return before the key monitor exists; no other path calls click(at:).
// Nothing here reads stdin or synthesizes key events.
import AppKit
import ApplicationServices
import CoreGraphics
import Foundation

// ---- model <-> screen mapping: all tunables live here --------------------------------------------
let FRAME = 1000.0  // the model answers in 0...FRAME, x first
/// What a model family is asked and how its answer reads (Research's validated settings). Picked from
/// the server's model name (GET /v1/models: "qwen" in it -> qwen, else granite) unless --profile;
/// --preset picks among a profile's presets, the first listed is its default.
struct Profile {
    let name: String
    let preset: String     // fast, balanced or precise (Qwen); the first listed for a name is its default
    let prompt: String     // {q} = the instruction; sent after the image, no system message
    let numbers: Int       // 4: box [x1, y1, x2, y2], click at its centre; 2: point (x, y)
    let tall169: Bool      // tall-screen y rule, measured on Granite only
    let zoom: Bool         // default when neither --zoom nor --no-zoom is given
    let zoomFraction: Double  // zoom crop: this fraction of the screenshot's width and height, upscaled
    let zoomNative: Double?   // instead: a crop this many pixels square of the full-size screenshot,
    let zoomMagnify: Int      // sent this many times larger (LANCZOS), 1 = native size
    let maxSide: Double?   // longest side sent; bigger screenshots are scaled down (LANCZOS)
    let noThinking: Bool   // chat template kwarg enable_thinking=false, else the reply is reasoning
}
let PROFILES = [
    // Granite Vision 5.0 (+ g1 adapter): Research VG0/a33u
    Profile(name: "granite", preset: "precise",
            prompt: "Find the UI element for this instruction: \"{q}\". Output its bounding box as [x1, y1, x2, y2] with coordinates normalized to 0-1000. Output only the box.",
            numbers: 4, tall169: true, zoom: true, zoomFraction: 0.33, zoomNative: nil, zoomMagnify: 1, maxSide: nil, noThinking: false),
    // Qwen3.5-4B zero-shot: Research GB1b/GB1d/GB1e. Times per click on an M3 Pro, 3024x1964 screen.
    // fast (default, c1280.n1024): pass 1 at 1280 px, then a 1024 px native crop. ScreenSpot-Pro 0.523, ~8.3 s
    Profile(name: "qwen", preset: "fast",
            prompt: "Where should I click to: \"{q}\"? Output the click point as (x, y) with coordinates normalized to 0-1000. Output only the point.",
            numbers: 2, tall169: false, zoom: true, zoomFraction: 0.5, zoomNative: 1024, zoomMagnify: 1, maxSide: 1280, noThinking: true),
    // balanced (c1920.r512x2): pass 1 at 1920 px, then a 512 px crop magnified 2x. 0.609, ~13.7 s
    Profile(name: "qwen", preset: "balanced",
            prompt: "Where should I click to: \"{q}\"? Output the click point as (x, y) with coordinates normalized to 0-1000. Output only the point.",
            numbers: 2, tall169: false, zoom: true, zoomFraction: 0.5, zoomNative: 512, zoomMagnify: 2, maxSide: 1920, noThinking: true),
    // precise (a50u): pass 1 up to 3200 px, then half the screen upscaled to the sent size. 0.671, ~40.6 s
    Profile(name: "qwen", preset: "precise",
            prompt: "Where should I click to: \"{q}\"? Output the click point as (x, y) with coordinates normalized to 0-1000. Output only the point.",
            numbers: 2, tall169: false, zoom: true, zoomFraction: 0.5, zoomNative: nil, zoomMagnify: 1, maxSide: 3200, noThinking: true),
]
let ENTER_TIMEOUT = 60.0  // seconds to wait for Enter before cancelling
// stale-dot check: before clicking, this many points around the dot are captured again and compared
// with the screenshot the model saw; a mean RGB difference (0-255) above STALE_MAX_DIFF cancels.
// Calibration knob: raise it if animated screens cancel too often, lower it if moved windows slip by.
let STALE_REGION = 48.0
let STALE_MAX_DIFF = 10.0
// zoom (Research a33u for Granite, ScreenSpot-Pro +11.6 pp with g1; a50u for Qwen, +13.0 pp): second
// pass on a crop of profile.zoomFraction of the screenshot, centred on the first answer, clamped inside
// it, upscaled to the size pass 1 sent (one resize); same prompt. --no-zoom skips it.

/// Model point (0...FRAME) -> pixels of the W x H screenshot. No affine on purpose.
func toImagePx(_ xm: Double, _ ym: Double, _ W: Double, _ H: Double, tall169: Bool) -> (Double, Double) {
    let x = xm / FRAME * W
    // tall169: constant chosen post-hoc on base outputs (Research VG0)
    let y = tall169 && H > W ? ym / FRAME * W * 16 / 9 : ym / FRAME * H
    return (min(max(x, 0), W - 1), min(max(y, 0), H - 1))
}

/// Mean absolute RGB difference (0-255) of two images, both drawn into one 32 x 32 grid.
func meanDiff(_ a: CGImage, _ b: CGImage) -> Double {
    let n = 32
    func grid(_ i: CGImage) -> [UInt8] {
        var buf = [UInt8](repeating: 0, count: n * n * 4)
        let ctx = CGContext(data: &buf, width: n, height: n, bitsPerComponent: 8, bytesPerRow: n * 4,
                            space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.draw(i, in: CGRect(x: 0, y: 0, width: n, height: n))
        return buf
    }
    let ga = grid(a), gb = grid(b)
    var sum = 0
    for i in 0..<ga.count where i % 4 != 3 { sum += abs(Int(ga[i]) - Int(gb[i])) }
    return Double(sum) / Double(n * n * 3)
}
/// Pillow's Image.resize((ow, oh), LANCZOS) for 8-bit RGB, ported from Pillow's Resample.c: per axis,
/// weights sinc(t)·sinc(t/3) for -3 <= t < 3 around centre (i + 0.5)·in/out, normalised, rounded to
/// 22-bit fixed point; horizontal pass clipped to 0...255, then vertical pass. Bit-equal on purpose:
/// the --zoom gain was measured with PIL, and the model answers differently on other resamplers.
func pilLanczos(_ p: [UInt8], _ w: Int, _ h: Int, _ ow: Int, _ oh: Int) -> [UInt8] {
    let bits = 22
    func sinc(_ x: Double) -> Double { x == 0 ? 1 : sin(x * Double.pi) / (x * Double.pi) }
    func coeffs(_ n: Int, _ on: Int) -> [(lo: Int, k: [Int])] {
        let scale = Double(n) / Double(on), fs = max(scale, 1), support = 3 * fs, ss = 1 / fs
        return (0..<on).map { i in
            let c = (Double(i) + 0.5) * scale
            let lo = max(Int(c - support + 0.5), 0), hi = min(Int(c + support + 0.5), n)
            var ws = (lo..<hi).map { x -> Double in
                let t = (Double(x) - c + 0.5) * ss
                return -3 <= t && t < 3 ? sinc(t) * sinc(t / 3) : 0
            }
            let sum = ws.reduce(0, +)
            if sum != 0 { ws = ws.map { $0 / sum } }
            return (lo, ws.map { Int($0 < 0 ? -0.5 + $0 * Double(1 << bits) : 0.5 + $0 * Double(1 << bits)) })
        }
    }
    func clip8(_ v: Int) -> UInt8 { v <= 0 ? 0 : v >= 1 << (bits + 8) ? 255 : UInt8(v >> bits) }
    let half = 1 << (bits - 1), cx = coeffs(w, ow), cy = coeffs(h, oh)
    var tmp = [UInt8](repeating: 0, count: ow * h * 3), out = [UInt8](repeating: 0, count: ow * oh * 3)
    p.withUnsafeBufferPointer { p in tmp.withUnsafeMutableBufferPointer { tmp in
        for y in 0..<h { for (x, c) in cx.enumerated() { for ch in 0..<3 {
            var s = half
            for (j, k) in c.k.enumerated() { s += Int(p[(y * w + c.lo + j) * 3 + ch]) * k }
            tmp[(y * ow + x) * 3 + ch] = clip8(s)
        } } }
    } }
    tmp.withUnsafeBufferPointer { tmp in out.withUnsafeMutableBufferPointer { out in
        for (y, c) in cy.enumerated() { for x in 0..<ow { for ch in 0..<3 {
            var s = half
            for (j, k) in c.k.enumerated() { s += Int(tmp[((c.lo + j) * ow + x) * 3 + ch]) * k }
            out[(y * ow + x) * 3 + ch] = clip8(s)
        } } }
    } }
    return out
}
func loadImage(_ path: String) -> CGImage? {
    guard let s = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil) else { return nil }
    return CGImageSourceCreateImageAtIndex(s, 0, nil)
}

// ---- plumbing ------------------------------------------------------------------------------------
setvbuf(stdout, nil, _IONBF, 0)  // output is a file under `open`: show it as it happens
var resultPath: String?
/// The one way out: records the exit code in --result FILE (the wrapper waits for that file).
/// atomically: the file appears complete (temp file + rename), never empty.
func finish(_ code: Int32) -> Never {
    if let p = resultPath { try? "\(code)\n".write(toFile: p, atomically: true, encoding: .utf8) }
    exit(code)
}
/// gravity click removes the folder of --result when it ends (Ctrl-C, its 400 s timeout): nobody is
/// waiting for an answer any more, so this app must not click or keep a live overlay up.
func wrapperGone() -> Bool {
    guard let p = resultPath else { return false }
    return !FileManager.default.fileExists(atPath: (p as NSString).deletingLastPathComponent)
}
func fail(_ code: Int32, _ msg: String) -> Never {
    FileHandle.standardError.write(Data("gravity click: \(msg)\n".utf8))
    finish(code)
}

let usage = """
usage: gravity click [options] "INSTRUCTION"

Runs as the app "Gravity Click". Takes a screenshot of the main display, asks a running Granite
Vision server where INSTRUCTION is, and shows a red dot there. Press Return to click on the dot;
Esc, any other key or \(Int(ENTER_TIMEOUT)) s of silence cancels (exit 1).

  --url URL        the server (default http://127.0.0.1:9931); start one with
                   gravity serve -m MODEL.gguf --mmproj MMPROJ.gguf
  --dry-run        print the result as one JSON line; no overlay, no click
  --show SECONDS   show the red dot that long, then exit; never clicks
  --zoom, --no-zoom
                   ask a second time on a zoomed-in crop around the first answer (more precise
                   on small targets, about twice as slow), or ask once. Default: on
  --profile NAME   granite or qwen: how the model is asked and read (default: from the
                   server's model name)
  --preset NAME    qwen only, speed vs accuracy (M3 Pro): fast (default, about 8 s a click),
                   balanced (about 14 s) or precise (about 40 s)
  --image PNG      use this image instead of a screenshot (tests)
  --scale S        pixels per screen point (tests, with --image)
  --result FILE    write the exit code to FILE (gravity click sets this)
  --compare A.png B.png
                   print the stale-dot difference of two images; exit 0 same, 1 changed (tests)
  --help           this text

Permissions belong to "Gravity Click" in System Settings > Privacy & Security, not to your
terminal: Screen Recording, and to click, System & App Protection Override on macOS 27.3 and
later (Accessibility before). The first run asks for what is missing, opens System Settings and
exits 3; switch both on for "Gravity Click", then run gravity click again (no restart needed).
"""

var instruction: String?
var url = "http://127.0.0.1:9931"
var imagePath: String?
var scaleOverride: Double?
var dryRun = false
var zoomFlag: Bool?
var profileName: String?
var presetName: String?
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
    case "--help", "-h": print(usage); finish(0)
    case "--url": url = value(a)
    case "--image": imagePath = value(a)
    case "--result": resultPath = value(a)
    case "--compare":
        let pa = value(a), pb = value(a)
        guard let ia = loadImage(pa), let ib = loadImage(pb) else { fail(2, "cannot read \(pa) or \(pb)") }
        let d = meanDiff(ia, ib)
        print(String(format: "{\"diff\": %.2f, \"same\": %@}", d, d > STALE_MAX_DIFF ? "false" : "true"))
        finish(d > STALE_MAX_DIFF ? 1 : 0)
    case "--scale": scaleOverride = number(a)
    case "--show": showSeconds = number(a)
    case "--dry-run": dryRun = true
    case "--zoom": zoomFlag = true
    case "--no-zoom": zoomFlag = false
    case "--profile":
        let v = value(a)
        guard PROFILES.contains(where: { $0.name == v }) else { fail(2, "--profile is granite or qwen") }
        profileName = v
    case "--preset":
        let v = value(a)
        guard ["fast", "balanced", "precise"].contains(v) else { fail(2, "--preset is fast, balanced or precise") }
        presetName = v
    default:
        if a.hasPrefix("-") { fail(2, "unknown option '\(a)' (see gravity click --help)") }
        if instruction != nil { fail(2, "one INSTRUCTION only; quote it") }
        instruction = a
    }
}
guard let instruction else { fail(2, "INSTRUCTION missing (see gravity click --help)") }

// ---- permissions: all checked up front, so one visit to System Settings fixes everything ---------
let clicks = !dryRun && showSeconds == nil
func hasPostAccess() -> Bool {
    // the click posts CGEvents: PostEvent access is the real requirement. macOS 27 moved it from
    // Accessibility (where AXIsProcessTrusted stays false) to System & App Protection Override.
    CGPreflightPostEventAccess() || AXIsProcessTrusted()
}

if imagePath == nil {  // --image (tests) takes no screenshot: no permission code runs at all
    let needScreen = !CGPreflightScreenCaptureAccess()
    let needPost = clicks && !hasPostAccess()
    if needScreen || needPost {
        // macOS lists an app in those panes only after it asked; the user still switches them on
        if needScreen { _ = CGRequestScreenCaptureAccess() }
        if needPost { _ = CGRequestPostEventAccess() }
        let pane = "x-apple.systempreferences:com.apple.preference.security"
        let target = needScreen ? "Privacy_ScreenCapture" : "Privacy_Accessibility"
        if !(URL(string: pane + "?" + target).map { NSWorkspace.shared.open($0) } ?? false) {
            _ = URL(string: pane).map { NSWorkspace.shared.open($0) }
        }
        var toggles = [String]()
        if needScreen { toggles.append("Screen Recording") }
        if needPost { toggles.append("System & App Protection Override (Accessibility before macOS 27.3)") }
        fail(3, "Gravity Click needs permission. System Settings is open at Privacy & Security: switch \"Gravity Click\" on under \(toggles.joined(separator: " and ")). Then run gravity click again (no terminal restart needed).")
    }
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
    if p.terminationStatus != 0 { fail(3, "screencapture failed (is Screen Recording on for Gravity Click?)") }
}
guard let png = FileManager.default.contents(atPath: shot),
      let src = CGImageSourceCreateWithData(png as CFData, nil),
      let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
      let pw = props[kCGImagePropertyPixelWidth] as? Double,
      let ph = props[kCGImagePropertyPixelHeight] as? Double, pw > 0, ph > 0
else { fail(2, "cannot read a PNG from \(shot)") }
let shotImage = CGImageSourceCreateImageAtIndex(src, 0, nil)  // for the stale-dot check
if imagePath == nil { try? FileManager.default.removeItem(atPath: shot) }  // the bytes are in memory

// ---- server --------------------------------------------------------------------------------------
let noServer = "no server at \(url); start one with gravity serve -m MODEL.gguf --mmproj MMPROJ.gguf (see docs)"
/// GET (no body) or POST JSON to the server; the reply body, or exit 2.
func call(_ path: String, _ body: [String: Any]? = nil) -> Data {
    guard let u = URL(string: (url.hasSuffix("/") ? String(url.dropLast()) : url) + path) else { fail(2, "bad --url '\(url)'") }
    var req = URLRequest(url: u, timeoutInterval: 300)
    if let body {
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = try! JSONSerialization.data(withJSONObject: body)
    }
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
    guard respCode == 200, let rd = respData else { fail(2, "server at \(url) answered HTTP \(respCode) on \(path)") }
    return rd
}

let profile: Profile = {
    let name: String
    if let n = profileName {
        name = n
    } else {
        let models = (try? JSONSerialization.jsonObject(with: call("/v1/models"))) as? [String: Any]
        let id = ((models?["data"] as? [[String: Any]])?.first?["id"] as? String ?? "").lowercased()
        name = PROFILES.first { $0.name != "granite" && id.contains($0.name) }?.name ?? "granite"
    }
    // presets are Qwen's: any --preset with Granite is a mistake, not a no-op
    if presetName != nil && name == "granite" { fail(2, "--preset is for Qwen only") }
    let presets = PROFILES.filter { $0.name == name }
    guard let p = presetName.map({ n in presets.first { $0.preset == n } }) ?? presets.first
    else { fail(2, "no \(presetName!) preset for \(name)") }
    return p
}()
let zoom = zoomFlag ?? profile.zoom

/// One grounding question about a PNG; returns the reply text.
func ask(_ image: Data) -> String {
    var body: [String: Any] = [
        "messages": [["role": "user", "content": [
            ["type": "image_url", "image_url": ["url": "data:image/png;base64," + image.base64EncodedString()]],
            ["type": "text", "text": profile.prompt.replacingOccurrences(of: "{q}", with: instruction)],
        ]]],
        "temperature": 0,
        "max_tokens": 64,
    ]
    if profile.noThinking { body["chat_template_kwargs"] = ["enable_thinking": false] }
    guard let obj = (try? JSONSerialization.jsonObject(with: call("/v1/chat/completions", body))) as? [String: Any],
          let choice = (obj["choices"] as? [[String: Any]])?.first,
          let reply = (choice["message"] as? [String: Any])?["content"] as? String
    else { fail(2, "server at \(url) answered without a chat reply") }
    return reply
}
/// The profile's answer in a reply, as a point in 0...FRAME: the centre of the first box (first four
/// numbers) or the first point (first two). Reasoning between <think> tags is skipped.
func answer(_ reply: String) -> (nums: [Double], x: Double, y: Double)? {
    let r = reply.replacingOccurrences(of: #"<think>[\s\S]*?</think>"#, with: "", options: .regularExpression)
    let n = try! NSRegularExpression(pattern: #"-?\d+(?:\.\d+)?"#)
        .matches(in: r, range: NSRange(r.startIndex..., in: r))
        .compactMap { Double(String(r[Range($0.range, in: r)!])) }
    guard n.count >= profile.numbers else { return nil }
    return profile.numbers == 4 ? (Array(n[0..<4]), (n[0] + n[2]) / 2, (n[1] + n[3]) / 2) : (Array(n[0..<2]), n[0], n[1])
}

// ---- pixels ----------------------------------------------------------------------------------------
let W = Int(pw), H = Int(ph)
/// The screenshot as 8-bit RGB, pixels as stored: drawn into a context of the image's own RGB colour
/// space, so no colour matching (PIL ignores colour profiles too); alpha dropped like convert("RGB").
/// Decoded only for zoom or scaling down.
var decodedCache: (px: [UInt8], cs: CGColorSpace)?
func decoded() -> (px: [UInt8], cs: CGColorSpace) {
    if let d = decodedCache { return d }
    guard let full = CGImageSourceCreateImageAtIndex(src, 0, nil) else { fail(2, "cannot decode \(shot)") }
    let cs = full.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpace(name: CGColorSpace.sRGB)!
    // alpha: reread the same pixel bytes as "skip alpha", so drawing does not blend them onto black
    var opaque = full
    let alpha: [CGImageAlphaInfo] = [.last, .first, .premultipliedLast, .premultipliedFirst]
    if alpha.contains(full.alphaInfo), full.colorSpace?.model == .rgb, full.bitsPerComponent == 8, let prov = full.dataProvider {
        let skip: CGImageAlphaInfo = [.last, .premultipliedLast].contains(full.alphaInfo) ? .noneSkipLast : .noneSkipFirst
        let info = full.bitmapInfo.rawValue & ~CGBitmapInfo.alphaInfoMask.rawValue | skip.rawValue
        opaque = CGImage(width: W, height: H, bitsPerComponent: 8, bitsPerPixel: full.bitsPerPixel,
                         bytesPerRow: full.bytesPerRow, space: cs, bitmapInfo: CGBitmapInfo(rawValue: info),
                         provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent) ?? full
    }
    var rgbx = [UInt8](repeating: 0, count: W * H * 4)
    rgbx.withUnsafeMutableBytes { buf in
        let ctx = CGContext(data: buf.baseAddress, width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4,
                            space: cs, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.draw(opaque, in: CGRect(x: 0, y: 0, width: W, height: H))
    }
    var rgb = [UInt8](repeating: 0, count: W * H * 3)
    for i in 0..<(W * H) { for c in 0..<3 { rgb[i * 3 + c] = rgbx[i * 4 + c] } }
    decodedCache = (rgb, cs)
    return (rgb, cs)
}
/// 8-bit RGB pixels -> PNG, tagged with the colour space they came from (pixels unchanged).
func pngData(_ rgb: [UInt8], _ w: Int, _ h: Int, _ cs: CGColorSpace) -> Data {
    let out = NSMutableData()
    guard let prov = CGDataProvider(data: Data(rgb) as CFData),
          let img = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: w * 3, space: cs,
                            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: prov,
                            decode: nil, shouldInterpolate: false, intent: .defaultIntent),
          let dst = CGImageDestinationCreateWithData(out, "public.png" as CFString, 1, nil)
    else { fail(2, "cannot make a PNG") }
    CGImageDestinationAddImage(dst, img, nil)
    guard CGImageDestinationFinalize(dst) else { fail(2, "cannot make a PNG") }
    return out as Data
}

// ---- ask ------------------------------------------------------------------------------------------
// size sent: the screenshot as is, or scaled down (aspect kept) to the profile's longest side.
// Answers are 0...FRAME of the image sent, so they map onto the screenshot unchanged.
let shrink = profile.maxSide.map { min(1, $0 / max(pw, ph)) } ?? 1
// Python round() (half to even), as in Research's reference
let sw = Int((pw * shrink).rounded(.toNearestOrEven)), sh = Int((ph * shrink).rounded(.toNearestOrEven))
let reply = ask(shrink < 1 ? pngData(pilLanczos(decoded().px, W, H, sw, sh), sw, sh, decoded().cs) : png)
guard let first = answer(reply) else {
    print(reply)
    fail(4, profile.numbers == 4 ? "no box [x1, y1, x2, y2] in the reply above" : "no point (x, y) in the reply above")
}
let (xm, ym) = (first.x, first.y)
var (ix, iy) = toImagePx(xm, ym, pw, ph, tall169: profile.tall169)

// ---- second pass on a zoomed crop (Research a33u; default per profile) ---------------------------
var zoomInfo: Any = NSNull()
if zoom {
    // crop centre = pass-1 answer mapped plainly (no tall169), as in Research's reference that measured
    // the gain; tall169 stays for the pass-1 point used when pass 2 has no box
    let cw: Double, ch: Double, x0: Double, y0: Double
    if let side = profile.zoomNative {
        // as Research's capgrid.py n<side> / r<side>x2: centre clamped to 0...W, origin truncated
        let cx = min(max(xm / FRAME * pw, 0), pw), cy = min(max(ym / FRAME * ph, 0), ph)
        (cw, ch) = (min(side, pw), min(side, ph))
        x0 = min(max(cx - cw / 2, 0), pw - cw).rounded(.towardZero)
        y0 = min(max(cy - ch / 2, 0), ph - ch).rounded(.towardZero)
    } else {
        let cx = min(max(xm / FRAME * pw, 0), pw - 1), cy = min(max(ym / FRAME * ph, 0), ph - 1)
        (cw, ch) = ((profile.zoomFraction * pw).rounded(), (profile.zoomFraction * ph).rounded())
        x0 = min(max((cx - cw / 2).rounded(), 0), pw - cw)
        y0 = min(max((cy - ch / 2).rounded(), 0), ph - ch)
    }
    let cwi = Int(cw), chi = Int(ch), x0i = Int(x0), y0i = Int(y0), px = decoded().px
    var crop = [UInt8](repeating: 0, count: cwi * chi * 3)
    for y in 0..<chi { for x in 0..<cwi { for c in 0..<3 {
        crop[(y * cwi + x) * 3 + c] = px[((y0i + y) * W + x0i + x) * 3 + c]
    } } }
    // native crop: its own pixels, or magnified (capgrid.py r<side>x2). Otherwise one resize, straight to
    // the size pass 1 sent (the screenshot, or its capped size), as in Research's reference (gb1b.py)
    let m = profile.zoomMagnify
    let out = profile.zoomNative == nil ? pngData(pilLanczos(crop, cwi, chi, sw, sh), sw, sh, decoded().cs)
        : m == 1 ? pngData(crop, cwi, chi, decoded().cs)
        : pngData(pilLanczos(crop, cwi, chi, cwi * m, chi * m), cwi * m, chi * m, decoded().cs)
    if let f = ProcessInfo.processInfo.environment["GRAVITY_CLICK_ZOOM_DUMP"] { try? out.write(to: URL(fileURLWithPath: f)) }
    let reply2 = ask(out)
    var info: [String: Any] = ["crop": [x0, y0, cw, ch], "reply": reply2]
    // no box on the second pass: keep the first answer
    if let z = answer(reply2) {
        ix = min(max(x0 + z.x / FRAME * cw, 0), pw - 1)
        iy = min(max(y0 + z.y / FRAME * ch, 0), ph - 1)
        info["model"] = [z.x, z.y]
    }
    zoomInfo = info
}

// ---- pixels -> points ----------------------------------------------------------------------------
// primary display (screens[0], origin of the CGEvent space), not NSScreen.main (the focused one)
let screenFrame = NSScreen.screens.first?.frame ?? CGRect(x: 0, y: 0, width: pw, height: ph)
let scale = scaleOverride ?? pw / Double(screenFrame.width)
let point = CGPoint(x: ix / scale, y: iy / scale)

if dryRun {
    let out: [String: Any] = [
        "reply": reply, "profile": profile.name, "preset": profile.preset, "box": profile.numbers == 4 ? first.nums : NSNull(), "model": [xm, ym], "image_px": [ix, iy], "zoom": zoomInfo,
        "image_size": [pw, ph], "scale": scale, "point": [point.x, point.y],
    ]
    let j = try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys, .withoutEscapingSlashes])
    print(String(decoding: j, as: UTF8.self))
    finish(0)
}

// ---- overlay -------------------------------------------------------------------------------------
final class Dot: NSView {
    var at = CGPoint.zero
    let text = NSAttributedString(string: "Return: click   Esc: cancel", attributes: [
        .font: NSFont.systemFont(ofSize: 13, weight: .semibold), .foregroundColor: NSColor.white])
    override var isFlipped: Bool { true }  // view coordinates are points from the top left
    override func draw(_ dirtyRect: NSRect) {
        NSColor.white.setFill()
        NSBezierPath(ovalIn: NSRect(x: at.x - 14, y: at.y - 14, width: 28, height: 28)).fill()
        NSColor.red.setFill()
        NSBezierPath(ovalIn: NSRect(x: at.x - 12, y: at.y - 12, width: 24, height: 24)).fill()
        // white text on a dark rounded rect: readable on light and dark screens; left of the dot at the right edge
        let ts = text.size(), w = ts.width + 20, h = ts.height + 10
        let x = at.x + 22 + w > bounds.width ? at.x - 22 - w : at.x + 22
        let r = NSRect(x: x, y: min(max(at.y - h / 2, 4), bounds.height - h - 4), width: w, height: h)
        let box = NSBezierPath(roundedRect: r, xRadius: 8, yRadius: 8)
        NSColor(white: 0.1, alpha: 0.9).setFill()
        box.fill()
        NSColor(white: 1, alpha: 0.6).setStroke()
        box.stroke()
        text.draw(at: NSPoint(x: r.minX + 10, y: r.minY + 5))
    }
}
/// A borderless window refuses key status by default; without it Return would never arrive.
final class OverlayWindow: NSWindow { override var canBecomeKey: Bool { true } }

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let view = Dot(frame: NSRect(origin: .zero, size: screenFrame.size))
view.at = point
let win = OverlayWindow(contentRect: screenFrame, styleMask: .borderless, backing: .buffered, defer: false)
win.isOpaque = false
win.backgroundColor = .clear
win.hasShadow = false
win.ignoresMouseEvents = true
win.level = .screenSaver
win.collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary]
win.contentView = view

let pt = "(\(Int(point.x.rounded())), \(Int(point.y.rounded())))"
print("\"\(instruction)\" -> \(pt)")
print("Return on the dot to click, Esc to cancel")

// the wrapper may have gone while the model was thinking: no overlay, no keyboard focus, no click
if wrapperGone() { finish(1) }
Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { _ in
    if wrapperGone() { finish(1) }
}

if let secs = showSeconds {
    win.orderFrontRegardless()
    DispatchQueue.main.asyncAfter(deadline: .now() + secs) { finish(0) }
    app.run()
    finish(0)
}

// ---- stale-dot check ------------------------------------------------------------------------------
/// Return can come a minute after the screenshot. Capture the area under the dot again (overlay
/// already hidden) and compare it with the same area of the screenshot the model saw. Any doubt
/// (capture fails) counts as changed: nothing is clicked.
func screenChanged() -> String? {
    usleep(150_000)  // let the window server drop the overlay
    let r = CGRect(x: point.x - STALE_REGION / 2, y: point.y - STALE_REGION / 2, width: STALE_REGION, height: STALE_REGION)
        .intersection(CGRect(origin: .zero, size: screenFrame.size)).integral
    let f = NSTemporaryDirectory() + "gravity-click-\(getpid())-check.png"
    defer { try? FileManager.default.removeItem(atPath: f) }
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    p.arguments = ["-x", "-R", "\(Int(r.minX)),\(Int(r.minY)),\(Int(r.width)),\(Int(r.height))", "-t", "png", f]
    guard (try? p.run()) != nil else { return "cannot check the screen again" }
    p.waitUntilExit()
    let then = shotImage?.cropping(to: CGRect(x: r.minX * scale, y: r.minY * scale,
                                              width: r.width * scale, height: r.height * scale))
    guard p.terminationStatus == 0, let now = loadImage(f), let then else { return "cannot check the screen again" }
    let d = meanDiff(then, now)
    return d > STALE_MAX_DIFF ? String(format: "the screen under the dot changed since the screenshot (difference %.1f)", d) : nil
}

// ---- the click: reached only from the Return handler below ---------------------------------------
func click(at p: CGPoint) {
    let src = CGEventSource(stateID: .hidSystemState)
    for (type, name) in [(CGEventType.mouseMoved, "move"), (.leftMouseDown, "down"), (.leftMouseUp, "up")] {
        guard let e = CGEvent(mouseEventSource: src, mouseType: type, mouseCursorPosition: p, mouseButton: .left)
        else { fail(2, "cannot create the \(name) event") }
        e.post(tap: .cghidEventTap)
        usleep(30_000)
    }
}

app.activate(ignoringOtherApps: true)
let shownAt = ProcessInfo.processInfo.systemUptime  // same clock as NSEvent.timestamp
win.makeKeyAndOrderFront(nil)
// Return arms on a fresh key down and clicks on the matching key up, so the key is already released
// when the app exits and Return never reaches the app that was just clicked. Esc or any other key
// cancels on key down.
var returnDown = false
NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { e in
    let isReturn = e.keyCode == 36 || e.keyCode == 76  // Return, keypad Enter
    if e.type == .keyUp {
        guard returnDown && isReturn else { return nil }
        win.orderOut(nil)
        if wrapperGone() { finish(1) }
        if !hasPostAccess() { fail(3, "permission to post mouse events is gone; nothing was clicked") }
        if let why = screenChanged() { print("\(why); nothing clicked"); finish(1) }
        click(at: point)
        finish(0)
    }
    // keys typed before the dot appeared, and held-down keys, never count
    if e.isARepeat || e.timestamp < shownAt { return nil }
    guard isReturn else { print("cancelled"); finish(1) }
    returnDown = true
    return nil
}
// Activation can be refused (cooperative since macOS 14): then Return would go to another app and
// the dot would lie. Give it a moment, then insist on being the key window.
DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
    if !(NSApp.isActive && win.isKeyWindow) { print("could not take keyboard focus; nothing clicked"); finish(1) }
}
DispatchQueue.main.asyncAfter(deadline: .now() + ENTER_TIMEOUT) { print("timed out; cancelled"); finish(1) }
app.run()
