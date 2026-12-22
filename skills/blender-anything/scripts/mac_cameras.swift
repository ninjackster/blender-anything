// Helper for mac_cameras.py, which compiles and runs it. Two jobs:
//   prepare IN.txt OUT_DIR   upright sRGB copies of photos (HEIC, JPEG, PNG) with only the lens kept, no location
//   solve FRAMES OUT_DIR ORDER   Apple's photogrammetry: poses.json and a rough mesh. ORDER: sequential or unordered
import CoreGraphics
import Foundation
import ImageIO
import RealityKit

func fail(_ s: String) -> Never { FileHandle.standardError.write((s + "\n").data(using: .utf8)!); exit(1) }

/// One line per photo: source path, tab, name to write.
func prepare(_ list: String, _ out: URL) throws {
    var info: [String: [String: Any]] = [:]
    for line in try String(contentsOfFile: list, encoding: .utf8).split(separator: "\n") {
        let p = line.components(separatedBy: "\t")
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: p[0]) as CFURL, nil) else { fail("cannot read \(p[0])") }
        let opt: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: 4032]
        guard let im = CGImageSourceCreateThumbnailAtIndex(src, CGImageSourceGetPrimaryImageIndex(src), opt as CFDictionary),
              let g = CGContext(data: nil, width: im.width, height: im.height, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { fail("cannot read \(p[0])") }
        g.draw(im, in: CGRect(x: 0, y: 0, width: im.width, height: im.height))
        let props = CGImageSourceCopyPropertiesAtIndex(src, CGImageSourceGetPrimaryImageIndex(src), nil) as? [CFString: Any]
        let exif = props?[kCGImagePropertyExifDictionary] as? [CFString: Any]
        let dst = CGImageDestinationCreateWithURL(out.appendingPathComponent(p[1]) as CFURL, "public.jpeg" as CFString, 1, nil)!
        CGImageDestinationAddImage(dst, g.makeImage()!, [kCGImageDestinationLossyCompressionQuality: 0.95] as CFDictionary)
        if !CGImageDestinationFinalize(dst) { fail("cannot write \(p[1])") }
        info[p[1]] = ["w": im.width, "h": im.height, "f35": (exif?[kCGImagePropertyExifFocalLenIn35mmFilm] as? NSNumber)?.doubleValue ?? 0]
    }
    try JSONSerialization.data(withJSONObject: info).write(to: out.appendingPathComponent("photos_info.json"))
}

func solve(_ frames: URL, _ out: URL, _ inOrder: Bool) async throws {
    guard PhotogrammetrySession.isSupported else { fail("this Mac cannot run Apple's photogrammetry") }
    var c = PhotogrammetrySession.Configuration(); c.sampleOrdering = inOrder ? .sequential : .unordered; c.featureSensitivity = .high; c.isObjectMaskingEnabled = false
    if #available(macOS 15, *) { c.ignoreBoundingBox = true }                      // a room, not an object on a table
    let mesh = out.appendingPathComponent("mesh", isDirectory: true); try FileManager.default.createDirectory(at: mesh, withIntermediateDirectories: true)
    let s = try PhotogrammetrySession(input: frames, configuration: c); var placed = false
    try s.process(requests: [.poses, .modelFile(url: mesh, detail: .reduced)])
    for try await o in s.outputs {
        switch o {
        case .requestComplete(_, .poses(let p)):
            var d: [String: [Float]] = [:]
            for (k, v) in p.posesBySample { if let u = p.urlsBySample[k] { let q = v.rotation.vector; d[u.lastPathComponent] = [v.translation.x, v.translation.y, v.translation.z, q.x, q.y, q.z, q.w] } }
            try JSONSerialization.data(withJSONObject: d).write(to: out.appendingPathComponent("poses.json")); placed = true
        case .requestError(let r, let e): if case .poses = r { fail("Apple's photogrammetry could not place the frames: \(e)") } else { print("no mesh: \(e)") }
        case .processingComplete: if !placed { fail("Apple's photogrammetry returned no cameras") }; return
        default: break
        }
    }
}

let a = CommandLine.arguments
if a.count < 4 { fail("usage: prepare LIST OUT | solve FRAMES OUT ORDER") }
let out = URL(fileURLWithPath: a[3], isDirectory: true)
if a[1] == "prepare" { try prepare(a[2], out) } else { try await solve(URL(fileURLWithPath: a[2], isDirectory: true), out, a.last == "sequential") }
