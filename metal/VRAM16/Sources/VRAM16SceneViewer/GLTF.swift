import Foundation
import simd
import ImageIO
import CoreGraphics

/// Minimal glTF 2.0 loader for streaming tests: triangle meshes, node hierarchies (TRS or matrix),
/// interleaved or tightly packed accessors, .gltf (external or data: URIs) and .glb, and PBR
/// metallic-roughness materials. Geometry is flattened into one vertex/index buffer in world space.
struct GLTFScene {
    struct Material {
        var baseColorFactor = SIMD4<Float>(1, 1, 1, 1)
        var baseColorTexture: Int?
        var normalTexture: Int?
        var metallicRoughnessTexture: Int?
        var alphaMask = false
        var alphaBlend = false
        var alphaCutoff: Float = 0.5
        var doubleSided = false
        var name = ""
    }
    struct Draw {
        var firstIndex: Int
        var indexCount: Int
        var material: Int
        var boundsMin: SIMD3<Float>
        var boundsMax: SIMD3<Float>
    }
    enum ImageSource { case file(URL), data(Data) }

    /// 12 floats per vertex: position (3), normal (3), tangent (4), uv (2)
    var vertices: [Float] = []
    var indices: [UInt32] = []
    var draws: [Draw] = []
    var materials: [Material] = []
    /// texture index -> image index
    var textureImage: [Int] = []
    var images: [ImageSource] = []
    var boundsMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
    var boundsMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
}

enum GLTFError: Error, CustomStringConvertible {
    case invalid(String)
    var description: String { if case let .invalid(m) = self { return "glTF: \(m)" }; return "glTF error" }
}

func loadGLTF(_ url: URL) throws -> GLTFScene {
    let fileData = try Data(contentsOf: url)
    var json: [String: Any]
    var glbBin: Data?
    if fileData.starts(with: [0x67, 0x6C, 0x54, 0x46]) { // "glTF" binary container
        func u32(_ o: Int) -> Int { Int(fileData.subdata(in: o..<(o + 4)).withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) }) }
        var off = 12
        var jsonData: Data?
        while off + 8 <= fileData.count {
            let len = u32(off), type = u32(off + 4)
            let chunk = fileData.subdata(in: (off + 8)..<(off + 8 + len))
            if type == 0x4E4F534A { jsonData = chunk } else if type == 0x004E4942 { glbBin = chunk }
            off += 8 + len
        }
        guard let j = jsonData, let obj = try JSONSerialization.jsonObject(with: j) as? [String: Any] else {
            throw GLTFError.invalid("GLB without a JSON chunk")
        }
        json = obj
    } else {
        guard let obj = try JSONSerialization.jsonObject(with: fileData) as? [String: Any] else {
            throw GLTFError.invalid("not a JSON object")
        }
        json = obj
    }
    let base = url.deletingLastPathComponent()

    func arr(_ k: String) -> [[String: Any]] { json[k] as? [[String: Any]] ?? [] }
    func int(_ d: [String: Any], _ k: String) -> Int? { (d[k] as? NSNumber)?.intValue }
    func floats(_ d: [String: Any], _ k: String) -> [Float]? { (d[k] as? [NSNumber])?.map(\.floatValue) }

    // Buffers
    func loadURI(_ uri: String) throws -> Data {
        if uri.hasPrefix("data:") {
            guard let comma = uri.firstIndex(of: ","), let d = Data(base64Encoded: String(uri[uri.index(after: comma)...])) else {
                throw GLTFError.invalid("bad data URI")
            }
            return d
        }
        let path = uri.removingPercentEncoding ?? uri
        guard !path.hasPrefix("/"), !path.split(separator: "/").contains("..") else {
            throw GLTFError.invalid("URI escapes the scene folder: \(uri)")
        }
        return try Data(contentsOf: base.appendingPathComponent(path), options: .mappedIfSafe)
    }
    var buffers: [Data] = []
    for b in arr("buffers") {
        if let uri = b["uri"] as? String { buffers.append(try loadURI(uri)) }
        else if let bin = glbBin { buffers.append(bin) }
        else { throw GLTFError.invalid("buffer without data") }
    }
    let views = arr("bufferViews")
    let accessors = arr("accessors")

    func componentCount(_ type: String) -> Int {
        ["SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16][type] ?? 0
    }
    func componentSize(_ ct: Int) -> Int { [5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4][ct] ?? 0 }

    /// Reads accessor `i` as floats (normalized integer types are converted)
    func readFloats(_ i: Int) throws -> (values: [Float], comps: Int) {
        let a = accessors[i]
        guard a["sparse"] == nil else { throw GLTFError.invalid("sparse accessors are not supported") }
        let ct = int(a, "componentType") ?? 0, count = int(a, "count") ?? 0
        let comps = componentCount(a["type"] as? String ?? ""), csize = componentSize(ct)
        guard comps > 0, csize > 0, let vi = int(a, "bufferView") else { throw GLTFError.invalid("unsupported accessor \(i)") }
        let v = views[vi]
        let data = buffers[int(v, "buffer") ?? 0]
        let start = (int(v, "byteOffset") ?? 0) + (int(a, "byteOffset") ?? 0)
        let stride = int(v, "byteStride") ?? comps * csize
        let normalized = (a["normalized"] as? Bool) ?? false
        var out = [Float](repeating: 0, count: count * comps)
        data.withUnsafeBytes { raw in
            for e in 0..<count {
                for c in 0..<comps {
                    let o = start + e * stride + c * csize
                    let f: Float
                    switch ct {
                    case 5126: f = raw.loadUnaligned(fromByteOffset: o, as: Float.self)
                    case 5121: let x = Float(raw.loadUnaligned(fromByteOffset: o, as: UInt8.self)); f = normalized ? x / 255 : x
                    case 5123: let x = Float(raw.loadUnaligned(fromByteOffset: o, as: UInt16.self)); f = normalized ? x / 65535 : x
                    case 5120: let x = Float(raw.loadUnaligned(fromByteOffset: o, as: Int8.self)); f = normalized ? max(x / 127, -1) : x
                    case 5122: let x = Float(raw.loadUnaligned(fromByteOffset: o, as: Int16.self)); f = normalized ? max(x / 32767, -1) : x
                    default: f = Float(raw.loadUnaligned(fromByteOffset: o, as: UInt32.self))
                    }
                    out[e * comps + c] = f
                }
            }
        }
        return (out, comps)
    }
    func readIndices(_ i: Int) throws -> [UInt32] {
        let a = accessors[i]
        let ct = int(a, "componentType") ?? 0, count = int(a, "count") ?? 0
        guard let vi = int(a, "bufferView") else { throw GLTFError.invalid("index accessor without a view") }
        let v = views[vi]
        let data = buffers[int(v, "buffer") ?? 0]
        let start = (int(v, "byteOffset") ?? 0) + (int(a, "byteOffset") ?? 0)
        let csize = componentSize(ct)
        let stride = int(v, "byteStride") ?? csize
        return data.withUnsafeBytes { raw in
            (0..<count).map { e in
                let o = start + e * stride
                switch ct {
                case 5121: return UInt32(raw.loadUnaligned(fromByteOffset: o, as: UInt8.self))
                case 5123: return UInt32(raw.loadUnaligned(fromByteOffset: o, as: UInt16.self))
                default: return raw.loadUnaligned(fromByteOffset: o, as: UInt32.self)
                }
            }
        }
    }

    var scene = GLTFScene()

    // Materials
    for m in arr("materials") {
        var mat = GLTFScene.Material()
        mat.name = m["name"] as? String ?? ""
        let pbr = m["pbrMetallicRoughness"] as? [String: Any] ?? [:]
        if let f = floats(pbr, "baseColorFactor"), f.count == 4 { mat.baseColorFactor = SIMD4(f[0], f[1], f[2], f[3]) }
        mat.baseColorTexture = (pbr["baseColorTexture"] as? [String: Any]).flatMap { int($0, "index") }
        mat.metallicRoughnessTexture = (pbr["metallicRoughnessTexture"] as? [String: Any]).flatMap { int($0, "index") }
        mat.normalTexture = (m["normalTexture"] as? [String: Any]).flatMap { int($0, "index") }
        let mode = m["alphaMode"] as? String ?? "OPAQUE"
        mat.alphaMask = mode == "MASK"
        mat.alphaBlend = mode == "BLEND"
        mat.alphaCutoff = (m["alphaCutoff"] as? NSNumber)?.floatValue ?? 0.5
        mat.doubleSided = (m["doubleSided"] as? Bool) ?? false
        scene.materials.append(mat)
    }
    if scene.materials.isEmpty { scene.materials.append(GLTFScene.Material()) }

    // Textures and images
    for t in arr("textures") {
        guard let src = int(t, "source") else { throw GLTFError.invalid("texture without an image source (extensions unsupported)") }
        scene.textureImage.append(src)
    }
    for img in arr("images") {
        if let uri = img["uri"] as? String {
            if uri.hasPrefix("data:") { scene.images.append(.data(try loadURI(uri))) }
            else {
                let path = uri.removingPercentEncoding ?? uri
                guard !path.hasPrefix("/"), !path.split(separator: "/").contains("..") else {
                    throw GLTFError.invalid("image URI escapes the scene folder: \(uri)")
                }
                scene.images.append(.file(base.appendingPathComponent(path)))
            }
        } else if let vi = int(img, "bufferView") {
            let v = views[vi]
            let data = buffers[int(v, "buffer") ?? 0]
            let start = int(v, "byteOffset") ?? 0, len = int(v, "byteLength") ?? 0
            scene.images.append(.data(data.subdata(in: start..<(start + len))))
        } else {
            throw GLTFError.invalid("image without data")
        }
    }

    // Nodes: flatten the hierarchy into world-space geometry
    let nodes = arr("nodes")
    let meshes = arr("meshes")
    func localMatrix(_ n: [String: Any]) -> simd_float4x4 {
        if let m = floats(n, "matrix"), m.count == 16 {
            return simd_float4x4(columns: (SIMD4(m[0], m[1], m[2], m[3]), SIMD4(m[4], m[5], m[6], m[7]),
                                           SIMD4(m[8], m[9], m[10], m[11]), SIMD4(m[12], m[13], m[14], m[15])))
        }
        var t = matrix_identity_float4x4
        if let tr = floats(n, "translation"), tr.count == 3 { t.columns.3 = SIMD4(tr[0], tr[1], tr[2], 1) }
        var r = matrix_identity_float4x4
        if let q = floats(n, "rotation"), q.count == 4 { r = simd_float4x4(simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3])) }
        var s = matrix_identity_float4x4
        if let sc = floats(n, "scale"), sc.count == 3 { s.columns.0.x = sc[0]; s.columns.1.y = sc[1]; s.columns.2.z = sc[2] }
        return t * r * s
    }

    func addMesh(_ meshIndex: Int, _ world: simd_float4x4) throws {
        let normalMatrix = simd_float3x3(world.columns.0.xyz, world.columns.1.xyz, world.columns.2.xyz).inverse.transpose
        let flip: Float = simd_float3x3(world.columns.0.xyz, world.columns.1.xyz, world.columns.2.xyz).determinant < 0 ? -1 : 1
        for p in meshes[meshIndex]["primitives"] as? [[String: Any]] ?? [] {
            guard (int(p, "mode") ?? 4) == 4 else { continue } // triangles only
            guard let attrs = p["attributes"] as? [String: Any], let posI = int(attrs, "POSITION") else { continue }
            let pos = try readFloats(posI)
            let n = pos.values.count / 3
            let nrm = try int(attrs, "NORMAL").map { try readFloats($0).values }
            let tan = try int(attrs, "TANGENT").map { try readFloats($0).values }
            let uv = try int(attrs, "TEXCOORD_0").map { try readFloats($0).values }
            let baseVertex = UInt32(scene.vertices.count / 12)
            var bmin = SIMD3<Float>(repeating: .greatestFiniteMagnitude), bmax = -bmin
            scene.vertices.reserveCapacity(scene.vertices.count + n * 12)
            for v in 0..<n {
                let wp = world * SIMD4(pos.values[v * 3], pos.values[v * 3 + 1], pos.values[v * 3 + 2], 1)
                let p3 = wp.xyz
                bmin = simd_min(bmin, p3); bmax = simd_max(bmax, p3)
                var nn = SIMD3<Float>(0, 1, 0)
                if let nrm { nn = simd_normalize(normalMatrix * SIMD3(nrm[v * 3], nrm[v * 3 + 1], nrm[v * 3 + 2])) }
                var tt = SIMD4<Float>(1, 0, 0, 1)
                if let tan {
                    let t3 = simd_float3x3(world.columns.0.xyz, world.columns.1.xyz, world.columns.2.xyz) * SIMD3(tan[v * 4], tan[v * 4 + 1], tan[v * 4 + 2])
                    tt = SIMD4(simd_length(t3) > 0 ? simd_normalize(t3) : SIMD3(1, 0, 0), tan[v * 4 + 3] * flip)
                }
                let u = uv.map { SIMD2($0[v * 2], $0[v * 2 + 1]) } ?? .zero
                scene.vertices += [p3.x, p3.y, p3.z, nn.x, nn.y, nn.z, tt.x, tt.y, tt.z, tt.w, u.x, u.y]
            }
            let idx = try int(p, "indices").map { try readIndices($0) } ?? (0..<UInt32(n)).map { $0 }
            let first = scene.indices.count
            scene.indices += idx.map { $0 + baseVertex }
            scene.draws.append(GLTFScene.Draw(firstIndex: first, indexCount: idx.count,
                                              material: min(int(p, "material") ?? 0, scene.materials.count - 1),
                                              boundsMin: bmin, boundsMax: bmax))
            scene.boundsMin = simd_min(scene.boundsMin, bmin)
            scene.boundsMax = simd_max(scene.boundsMax, bmax)
        }
    }

    func visit(_ nodeIndex: Int, _ parent: simd_float4x4, depth: Int) throws {
        guard depth < 64 else { throw GLTFError.invalid("node hierarchy too deep (cycle?)") }
        let n = nodes[nodeIndex]
        let world = parent * localMatrix(n)
        if let m = int(n, "mesh") { try addMesh(m, world) }
        for c in (n["children"] as? [NSNumber]) ?? [] { try visit(c.intValue, world, depth: depth + 1) }
    }
    let scenes = arr("scenes")
    let roots: [Int] = scenes.isEmpty ? Array(0..<nodes.count)
        : ((scenes[int(json, "scene") ?? 0]["nodes"] as? [NSNumber]) ?? []).map(\.intValue)
    for r in roots { try visit(r, matrix_identity_float4x4, depth: 0) }
    guard !scene.draws.isEmpty else { throw GLTFError.invalid("no triangle geometry found") }
    return scene
}

extension SIMD4 where Scalar == Float {
    var xyz: SIMD3<Float> { SIMD3(x, y, z) }
}

/// Decodes an image to tightly packed RGBA8 (row 0 = top), premultiplied alpha.
func decodeImageRGBA8(_ source: GLTFScene.ImageSource) -> (pixels: [UInt8], width: Int, height: Int)? {
    let src: CGImageSource?
    switch source {
    case let .file(url): src = CGImageSourceCreateWithURL(url as CFURL, nil)
    case let .data(d): src = CGImageSourceCreateWithData(d as CFData, nil)
    }
    guard let s = src, let img = CGImageSourceCreateImageAtIndex(s, 0, [kCGImageSourceShouldCache: false] as CFDictionary) else { return nil }
    let w = img.width, h = img.height
    var pixels = [UInt8](repeating: 0, count: w * h * 4)
    let ok: Bool = pixels.withUnsafeMutableBytes { buf in
        guard let ctx = CGContext(data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
        ctx.interpolationQuality = .none
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        return true
    }
    return ok ? (pixels, w, h) : nil
}

/// 2x2 box-filtered mip chain (level 0 first), each level tightly packed RGBA8
func buildMipChain(_ level0: [UInt8], width: Int, height: Int) -> [(pixels: [UInt8], width: Int, height: Int)] {
    var chain = [(level0, width, height)]
    var (cur, w, h) = (level0, width, height)
    while w > 1 || h > 1 {
        let nw = max(1, w / 2), nh = max(1, h / 2)
        var next = [UInt8](repeating: 0, count: nw * nh * 4)
        cur.withUnsafeBufferPointer { s in
            next.withUnsafeMutableBufferPointer { d in
                for y in 0..<nh {
                    let y0 = min(h - 1, y * 2), y1 = min(h - 1, y * 2 + 1)
                    for x in 0..<nw {
                        let x0 = min(w - 1, x * 2), x1 = min(w - 1, x * 2 + 1)
                        for c in 0..<4 {
                            let sum = Int(s[(y0 * w + x0) * 4 + c]) + Int(s[(y0 * w + x1) * 4 + c])
                                    + Int(s[(y1 * w + x0) * 4 + c]) + Int(s[(y1 * w + x1) * 4 + c])
                            d[(y * nw + x) * 4 + c] = UInt8((sum + 2) / 4)
                        }
                    }
                }
            }
        }
        chain.append((next, nw, nh))
        (cur, w, h) = (next, nw, nh)
    }
    return chain
}
