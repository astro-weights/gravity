// gravity-click core: screenshot PNG -> model -> point. No CLI, overlay, click, exit or print: callers
// (main.swift, or another program that compiles this file) map ClickError to their own exit.
import CoreGraphics
import Foundation
import ImageIO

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

/// What went wrong; `code` is the exit code gravity click reports for it.
enum ClickError: Error {
    case input(String)  // exit 2: bad input, no server, bad server answer
    case unparsable(reply: String, message: String)  // exit 4: the model reply holds no box or point
    var code: Int32 {
        switch self {
        case .input: return 2
        case .unparsable: return 4
        }
    }
    var message: String {
        switch self {
        case .input(let m): return m
        case .unparsable(_, let m): return m
        }
    }
}

/// A redirect would carry the screenshot and the API key to a host the user never allowed: refuse all.
final class NoRedirect: NSObject, URLSessionTaskDelegate {
    func urlSession(_ s: URLSession, task: URLSessionTask, willPerformHTTPRedirection r: HTTPURLResponse,
                    newRequest: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) { completionHandler(nil) }
}
let session = URLSession(configuration: .ephemeral, delegate: NoRedirect(), delegateQueue: nil)

/// The llama-server (OpenAI API) to ask. With `apiKey`, every request carries `Authorization: Bearer KEY`.
struct Server {
    var url: String
    var apiKey: String?

    var noServer: String { "no server at \(url); start one with gravity serve -m MODEL.gguf --mmproj MMPROJ.gguf (see docs)" }

    /// GET (no body) or POST JSON to the server; the reply body.
    func call(_ path: String, _ body: [String: Any]? = nil) throws -> Data {
        guard let u = URL(string: (url.hasSuffix("/") ? String(url.dropLast()) : url) + path) else { throw ClickError.input("bad server URL '\(url)'") }
        var req = URLRequest(url: u, timeoutInterval: 300)
        if let k = apiKey, !k.isEmpty { req.setValue("Bearer \(k)", forHTTPHeaderField: "Authorization") }
        if let body {
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try! JSONSerialization.data(withJSONObject: body)
        }
        var respData: Data?
        var respErr: Error?
        var respCode = 0
        let done = DispatchSemaphore(value: 0)
        session.dataTask(with: req) { d, r, e in
            respData = d; respErr = e; respCode = (r as? HTTPURLResponse)?.statusCode ?? 0
            done.signal()
        }.resume()
        done.wait()
        if let e = respErr {
            let code = (e as? URLError)?.code
            throw ClickError.input(code == .cannotConnectToHost || code == .cannotFindHost
                ? noServer : "request to \(url) failed: \(e.localizedDescription)")
        }
        guard respCode == 200, let rd = respData else { throw ClickError.input("server at \(url) answered HTTP \(respCode) on \(path)") }
        return rd
    }
}

// ---- where screenshots may go ----------------------------------------------------------------------
/// OpenAI-style base URLs end in /v1 and gravity adds /v1/... itself: drop trailing "/" and "/v1".
func normalizeServerURL(_ u: String) -> String {
    var s = u
    while s.hasSuffix("/") { s.removeLast() }
    if s.hasSuffix("/v1") { s.removeLast(3) }
    while s.hasSuffix("/") { s.removeLast() }
    return s
}
/// Loopback address or localhost; the same rule as local_host() in scripts/gravity (lower-case host, no brackets).
func isLocalHost(_ h: String) -> Bool {
    h.isEmpty || h == "localhost" || h == "::1" || h.range(of: #"^127\.[0-9.]*\.[0-9.]*\.[0-9.]*$"#, options: .regularExpression) != nil
}
/// "scheme://host:port" of a server URL (port filled in for http and https), and whether it is this machine.
/// nil: no host. scripts/gravity builds the same string, because the wrapper writes what this file reads.
func serverOrigin(_ url: String) -> (origin: String, local: Bool)? {
    guard let u = URL(string: url), let scheme = u.scheme?.lowercased(), let h = u.host?.lowercased(), !h.isEmpty else { return nil }
    let port = u.port ?? (scheme == "http" ? 80 : scheme == "https" ? 443 : nil)
    return ("\(scheme)://\(h.contains(":") ? "[\(h)]" : h)" + (port.map { ":\($0)" } ?? ""), isLocalHost(h))
}
/// File of the servers the user allowed to get screenshots, one origin per line.
func remoteHostsFile() -> String {
    let c = ProcessInfo.processInfo.environment["GRAVITY_CONFIG_DIR"] ?? ""
    return (c.isEmpty ? NSHomeDirectory() + "/Library/Application Support/gravity" : c) + "/remote-hosts"
}
func remoteAllowed(_ origin: String) -> Bool {
    ((try? String(contentsOfFile: remoteHostsFile(), encoding: .utf8)) ?? "")
        .split(whereSeparator: \.isNewline).contains { $0.trimmingCharacters(in: .whitespaces) == origin }
}

/// The profile for a run: `name` (granite or qwen) or, if nil, from the server's model name; `preset`
/// picks among the profile's presets, else the first listed.
func pickProfile(server: Server, name: String?, preset: String?) throws -> Profile {
    let pname: String
    if let n = name {
        pname = n
    } else {
        let data = try server.call("/v1/models")
        let models = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        let id = ((models?["data"] as? [[String: Any]])?.first?["id"] as? String ?? "").lowercased()
        pname = PROFILES.first { $0.name != "granite" && id.contains($0.name) }?.name ?? "granite"
    }
    // presets are Qwen's: any --preset with Granite is a mistake, not a no-op
    if preset != nil && pname == "granite" { throw ClickError.input("--preset is for Qwen only") }
    let presets = PROFILES.filter { $0.name == pname }
    guard let p = preset.map({ n in presets.first { $0.preset == n } }) ?? presets.first
    else { throw ClickError.input("no \(preset!) preset for \(pname)") }
    return p
}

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

/// Pixel size of a PNG (or any image ImageIO reads), nil if unreadable.
func imageSize(_ png: Data) -> (w: Double, h: Double)? {
    guard let src = CGImageSourceCreateWithData(png as CFData, nil),
          let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
          let pw = props[kCGImagePropertyPixelWidth] as? Double,
          let ph = props[kCGImagePropertyPixelHeight] as? Double, pw > 0, ph > 0
    else { return nil }
    return (pw, ph)
}

/// The image as 8-bit RGB, pixels as stored: drawn into a context of the image's own RGB colour
/// space, so no colour matching (PIL ignores colour profiles too); alpha dropped like convert("RGB").
func decodePixels(_ png: Data, _ W: Int, _ H: Int) throws -> (px: [UInt8], cs: CGColorSpace) {
    guard let src = CGImageSourceCreateWithData(png as CFData, nil),
          let full = CGImageSourceCreateImageAtIndex(src, 0, nil) else { throw ClickError.input("cannot decode the image") }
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
    return (rgb, cs)
}
/// 8-bit RGB pixels -> PNG, tagged with the colour space they came from (pixels unchanged).
func pngData(_ rgb: [UInt8], _ w: Int, _ h: Int, _ cs: CGColorSpace) throws -> Data {
    let out = NSMutableData()
    guard let prov = CGDataProvider(data: Data(rgb) as CFData),
          let img = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: w * 3, space: cs,
                            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: prov,
                            decode: nil, shouldInterpolate: false, intent: .defaultIntent),
          let dst = CGImageDestinationCreateWithData(out, "public.png" as CFString, 1, nil)
    else { throw ClickError.input("cannot make a PNG") }
    CGImageDestinationAddImage(dst, img, nil)
    guard CGImageDestinationFinalize(dst) else { throw ClickError.input("cannot make a PNG") }
    return out as Data
}

/// One grounding question about a PNG; returns the reply text.
func ask(_ image: Data, instruction: String, server: Server, profile: Profile) throws -> String {
    var body: [String: Any] = [
        "messages": [["role": "user", "content": [
            ["type": "image_url", "image_url": ["url": "data:image/png;base64," + image.base64EncodedString()]],
            ["type": "text", "text": profile.prompt.replacingOccurrences(of: "{q}", with: instruction)],
        ]]],
        "temperature": 0,
        "max_tokens": 64,
    ]
    if profile.noThinking { body["chat_template_kwargs"] = ["enable_thinking": false] }
    let data = try server.call("/v1/chat/completions", body)
    guard let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
          let choice = (obj["choices"] as? [[String: Any]])?.first,
          let reply = (choice["message"] as? [String: Any])?["content"] as? String
    else { throw ClickError.input("server at \(server.url) answered without a chat reply") }
    return reply
}
/// The profile's answer in a reply, as a point in 0...FRAME: the centre of the first box (first four
/// numbers) or the first point (first two). Reasoning between <think> tags is skipped.
func answer(_ reply: String, _ profile: Profile) -> (nums: [Double], x: Double, y: Double)? {
    let r = reply.replacingOccurrences(of: #"<think>[\s\S]*?</think>"#, with: "", options: .regularExpression)
    let n = try! NSRegularExpression(pattern: #"-?\d+(?:\.\d+)?"#)
        .matches(in: r, range: NSRange(r.startIndex..., in: r))
        .compactMap { Double(String(r[Range($0.range, in: r)!])) }
    guard n.count >= profile.numbers else { return nil }
    return profile.numbers == 4 ? (Array(n[0..<4]), (n[0] + n[2]) / 2, (n[1] + n[3]) / 2) : (Array(n[0..<2]), n[0], n[1])
}

/// Size sent in pass 1: the screenshot as is, or scaled down (aspect kept) to the profile's longest side.
/// Answers are 0...FRAME of the image sent, so they map onto the screenshot unchanged.
func sentSize(_ pw: Double, _ ph: Double, maxSide: Double?) -> (w: Int, h: Int, shrunk: Bool) {
    let shrink = maxSide.map { min(1, $0 / max(pw, ph)) } ?? 1
    // Python round() (half to even), as in Research's reference
    return (Int((pw * shrink).rounded(.toNearestOrEven)), Int((ph * shrink).rounded(.toNearestOrEven)), shrink < 1)
}

/// Zoom crop (x0, y0, w, h) in screenshot pixels around the pass-1 model point (xm, ym). Crop centre =
/// the answer mapped plainly (no tall169), as in Research's reference that measured the gain.
func zoomCrop(_ xm: Double, _ ym: Double, _ pw: Double, _ ph: Double, _ profile: Profile) -> (x0: Double, y0: Double, cw: Double, ch: Double) {
    if let side = profile.zoomNative {
        // as Research's capgrid.py n<side> / r<side>x2: centre clamped to 0...W, origin truncated
        let cx = min(max(xm / FRAME * pw, 0), pw), cy = min(max(ym / FRAME * ph, 0), ph)
        let (cw, ch) = (min(side, pw), min(side, ph))
        return (min(max(cx - cw / 2, 0), pw - cw).rounded(.towardZero), min(max(cy - ch / 2, 0), ph - ch).rounded(.towardZero), cw, ch)
    }
    let cx = min(max(xm / FRAME * pw, 0), pw - 1), cy = min(max(ym / FRAME * ph, 0), ph - 1)
    let (cw, ch) = ((profile.zoomFraction * pw).rounded(), (profile.zoomFraction * ph).rounded())
    return (min(max((cx - cw / 2).rounded(), 0), pw - cw), min(max((cy - ch / 2).rounded(), 0), ph - ch), cw, ch)
}

/// Second pass of a zoomed locate.
struct ZoomInfo {
    var crop: [Double]     // x0, y0, w, h in screenshot pixels
    var reply: String
    var model: [Double]?   // pass-2 answer (0...FRAME of the crop); nil: no box, pass 1 stands
}
/// Everything a grounding run learned.
struct Located {
    var reply: String          // pass-1 reply text
    var profile: Profile
    var nums: [Double]         // pass-1 numbers: the box, or the point
    var model: [Double]        // pass-1 point, 0...FRAME
    var imagePx: [Double]      // final point in screenshot pixels
    var zoom: ZoomInfo?
    var imageSize: [Double]    // screenshot width, height in pixels
}

/// Screenshot PNG + instruction -> the point to click, in screenshot pixels. Asks the model once, and
/// a second time on a zoomed crop if `zoom` (Research a33u for Granite, ScreenSpot-Pro +11.6 pp with g1;
/// a50u for Qwen, +13.0 pp): a crop of profile.zoomFraction of the screenshot centred on the first
/// answer, clamped inside it, upscaled to the size pass 1 sent (one resize); same prompt. `zoomDump`: write the pass-2 image to this path.
func locate(png: Data, instruction: String, server: Server, profile: Profile, zoom: Bool,
            zoomDump: String? = nil) throws -> Located {
    guard let size = imageSize(png) else { throw ClickError.input("cannot read a PNG") }
    let (pw, ph) = size
    let W = Int(pw), H = Int(ph)
    var cache: (px: [UInt8], cs: CGColorSpace)?  // decoded only for zoom or scaling down
    func decoded() throws -> (px: [UInt8], cs: CGColorSpace) {
        if let c = cache { return c }
        let d = try decodePixels(png, W, H)
        cache = d
        return d
    }
    let (sw, sh, shrunk) = sentSize(pw, ph, maxSide: profile.maxSide)
    let reply = try ask(shrunk ? pngData(pilLanczos(decoded().px, W, H, sw, sh), sw, sh, decoded().cs) : png,
                        instruction: instruction, server: server, profile: profile)
    guard let first = answer(reply, profile) else {
        throw ClickError.unparsable(reply: reply, message: profile.numbers == 4
            ? "no box [x1, y1, x2, y2] in the reply above" : "no point (x, y) in the reply above")
    }
    let (xm, ym) = (first.x, first.y)
    var (ix, iy) = toImagePx(xm, ym, pw, ph, tall169: profile.tall169)

    var zoomInfo: ZoomInfo?
    if zoom {
        let (x0, y0, cw, ch) = zoomCrop(xm, ym, pw, ph, profile)
        let cwi = Int(cw), chi = Int(ch), x0i = Int(x0), y0i = Int(y0), px = try decoded().px
        var crop = [UInt8](repeating: 0, count: cwi * chi * 3)
        for y in 0..<chi { for x in 0..<cwi { for c in 0..<3 {
            crop[(y * cwi + x) * 3 + c] = px[((y0i + y) * W + x0i + x) * 3 + c]
        } } }
        // native crop: its own pixels, or magnified (capgrid.py r<side>x2). Otherwise one resize, straight to
        // the size pass 1 sent (the screenshot, or its capped size), as in Research's reference (gb1b.py)
        let m = profile.zoomMagnify
        let out = try profile.zoomNative == nil ? pngData(pilLanczos(crop, cwi, chi, sw, sh), sw, sh, decoded().cs)
            : m == 1 ? pngData(crop, cwi, chi, decoded().cs)
            : pngData(pilLanczos(crop, cwi, chi, cwi * m, chi * m), cwi * m, chi * m, decoded().cs)
        if let f = zoomDump { try? out.write(to: URL(fileURLWithPath: f)) }
        let reply2 = try ask(out, instruction: instruction, server: server, profile: profile)
        var info = ZoomInfo(crop: [x0, y0, cw, ch], reply: reply2, model: nil)
        // no box on the second pass: keep the first answer
        if let z = answer(reply2, profile) {
            ix = min(max(x0 + z.x / FRAME * cw, 0), pw - 1)
            iy = min(max(y0 + z.y / FRAME * ch, 0), ph - 1)
            info.model = [z.x, z.y]
        }
        zoomInfo = info
    }
    return Located(reply: reply, profile: profile, nums: first.nums, model: [xm, ym], imagePx: [ix, iy],
                   zoom: zoomInfo, imageSize: [pw, ph])
}
