import Foundation
import Metal
import FastCollision

public struct FcdConfigC {
    public var backend: Int32
    public var query_radius: Float
    public var max_vt_pairs: UInt32
    public var max_ee_pairs: UInt32
    public var hash_stride: UInt32
    public var bvh_stride: UInt32
    public var meshlet_high_recall: UInt32
    public var bvh_top_k: UInt32
}

public struct FcdDetectStatsC {
    public var vt_count: UInt32
    public var ee_count: UInt32
    public var gpu_ms: Double
}

final class FcdBox {
    let engine: FastCollisionEngine
    init(_ engine: FastCollisionEngine) { self.engine = engine }
}

@_cdecl("fcd_default_config")
public func fcd_default_config(_ backend: Int32, _ queryRadius: Float, _ outCfg: UnsafeMutableRawPointer?) {
    guard let outCfg = outCfg else { return }
    outCfg.storeBytes(of: FcdConfigC(
        backend: backend,
        query_radius: queryRadius > 0 ? queryRadius : 0.0075,
        max_vt_pairs: 0,
        max_ee_pairs: 0,
        hash_stride: 2,
        bvh_stride: 1,
        meshlet_high_recall: 0,
        bvh_top_k: 0
    ), as: FcdConfigC.self)
}

@_cdecl("fcd_create")
public func fcd_create(
    _ restPositions: UnsafePointer<Float>?,
    _ vertexCount: UInt32,
    _ faces: UnsafePointer<UInt32>?,
    _ faceCount: UInt32,
    _ configRaw: UnsafeRawPointer?
) -> UnsafeMutableRawPointer? {
    guard let restPositions = restPositions, let faces = faces,
          vertexCount > 0, faceCount > 0,
          let device = MTLCreateSystemDefaultDevice() else {
        return nil
    }
    let posArr = Array(UnsafeBufferPointer(start: restPositions, count: Int(vertexCount) * 3))
    let faceArr = Array(UnsafeBufferPointer(start: faces, count: Int(faceCount) * 3))
    // CollisionMesh traps on a face index past the vertex arrays; a C caller gets NULL instead.
    guard CollisionMesh.facesAreInRange(faceArr, vertexCount: Int(vertexCount)) else { return nil }
    let mesh = CollisionMesh(restPositions: posArr, faces: faceArr)

    var cfg = CollisionConfig()
    if let raw = configRaw {
        let c = raw.load(as: FcdConfigC.self)
        cfg.backend = CollisionBackend(rawValue: c.backend) ?? .stKnn
        cfg.queryRadius = c.query_radius > 0 ? c.query_radius : 0.0075
        cfg.maxVtPairs = Int(c.max_vt_pairs)
        cfg.maxEePairs = Int(c.max_ee_pairs)
        cfg.hashStride = Int(c.hash_stride)
        cfg.bvhStride = max(1, Int(c.bvh_stride))
        cfg.meshletHighRecall = c.meshlet_high_recall != 0
        cfg.bvhTopK = Int(c.bvh_top_k)
    }

    guard let engine = try? FastCollisionEngine(device: device, mesh: mesh, config: cfg) else {
        return nil
    }
    return Unmanaged.passRetained(FcdBox(engine)).toOpaque()
}

@_cdecl("fcd_destroy")
public func fcd_destroy(_ ptr: UnsafeMutableRawPointer?) {
    guard let ptr = ptr else { return }
    Unmanaged<FcdBox>.fromOpaque(ptr).release()
}

@_cdecl("fcd_set_backend")
public func fcd_set_backend(_ ptr: UnsafeMutableRawPointer?, _ backend: Int32) {
    guard let ptr = ptr else { return }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    box.engine.config.backend = CollisionBackend(rawValue: backend) ?? .stKnn
}

@_cdecl("fcd_set_fast_budget")
public func fcd_set_fast_budget(_ ptr: UnsafeMutableRawPointer?, _ enabled: Int32) {
    guard let ptr = ptr else { return }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    box.engine.config.fastBudget = (enabled != 0)
}

@_cdecl("fcd_reset")
public func fcd_reset(_ ptr: UnsafeMutableRawPointer?) {
    guard let ptr = ptr else { return }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    box.engine.reset()
}

@_cdecl("fcd_get_pair_capacity")
public func fcd_get_pair_capacity(
    _ ptr: UnsafeRawPointer?,
    _ outMaxVt: UnsafeMutablePointer<UInt32>?,
    _ outMaxEe: UnsafeMutablePointer<UInt32>?
) {
    guard let ptr = ptr else {
        outMaxVt?.pointee = 0
        outMaxEe?.pointee = 0
        return
    }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    outMaxVt?.pointee = UInt32(box.engine.maxVtPairs)
    outMaxEe?.pointee = UInt32(box.engine.maxEePairs)
}

@_cdecl("fcd_get_result_capacity")
public func fcd_get_result_capacity(
    _ ptr: UnsafeRawPointer?,
    _ outMaxVt: UnsafeMutablePointer<UInt32>?,
    _ outMaxEe: UnsafeMutablePointer<UInt32>?
) {
    let engine = ptr.map { Unmanaged<FcdBox>.fromOpaque($0).takeUnretainedValue().engine }
    outMaxVt?.pointee = UInt32(engine?.resultVtCapacity ?? 0)
    outMaxEe?.pointee = UInt32(engine?.resultEeCapacity ?? 0)
}

@_cdecl("fcd_edge_count")
public func fcd_edge_count(_ ptr: UnsafeRawPointer?) -> UInt32 {
    guard let ptr = ptr else { return 0 }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    return UInt32(box.engine.mesh.edgeCount)
}

@_cdecl("fcd_get_edges")
public func fcd_get_edges(_ ptr: UnsafeRawPointer?, _ outEdges: UnsafeMutablePointer<UInt32>?) {
    guard let ptr = ptr, let outEdges = outEdges else { return }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    let edges = box.engine.mesh.edges
    edges.withUnsafeBufferPointer { buf in
        if let base = buf.baseAddress {
            outEdges.update(from: base, count: edges.count)
        }
    }
}

@_cdecl("fcd_detect")
public func fcd_detect(
    _ ptr: UnsafeMutableRawPointer?,
    _ positions: UnsafePointer<Float>?,
    _ queryRadius: Float,
    _ outVtV: UnsafeMutablePointer<UInt32>?,
    _ outVtF: UnsafeMutablePointer<UInt32>?,
    _ outEe0: UnsafeMutablePointer<UInt32>?,
    _ outEe1: UnsafeMutablePointer<UInt32>?,
    _ outStatsRaw: UnsafeMutableRawPointer?
) -> Int32 {
    guard let ptr else { return -1 }
    let engine = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue().engine
    return fcd_detect_sized(ptr, positions, queryRadius, outVtV, outVtF, outEe0, outEe1,
                            UInt32(engine.maxVtPairs), UInt32(engine.maxEePairs), outStatsRaw)
}

@_cdecl("fcd_detect_sized")
public func fcd_detect_sized(
    _ ptr: UnsafeMutableRawPointer?,
    _ positions: UnsafePointer<Float>?,
    _ queryRadius: Float,
    _ outVtV: UnsafeMutablePointer<UInt32>?,
    _ outVtF: UnsafeMutablePointer<UInt32>?,
    _ outEe0: UnsafeMutablePointer<UInt32>?,
    _ outEe1: UnsafeMutablePointer<UInt32>?,
    _ vtCapacity: UInt32,
    _ eeCapacity: UInt32,
    _ outStatsRaw: UnsafeMutableRawPointer?
) -> Int32 {
    guard let ptr = ptr, let positions = positions else { return -1 }
    let box = Unmanaged<FcdBox>.fromOpaque(ptr).takeUnretainedValue()
    let qR = queryRadius > 0 ? queryRadius : box.engine.config.queryRadius
    let r = box.engine.detectRaw(
        positionsPtr: positions,
        queryRadius: qR,
        outVtV: outVtV,
        outVtF: outVtF,
        outEe0: outEe0,
        outEe1: outEe1,
        vtOutputCapacity: Int(vtCapacity),
        eeOutputCapacity: Int(eeCapacity)
    )
    if let raw = outStatsRaw {
        raw.storeBytes(of: FcdDetectStatsC(
            vt_count: UInt32(r.vtCount),
            ee_count: UInt32(r.eeCount),
            gpu_ms: r.gpuMs
        ), as: FcdDetectStatsC.self)
    }
    return 0
}
