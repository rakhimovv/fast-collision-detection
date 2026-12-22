import Foundation
import Metal
import simd
import FastCollisionCore

public enum CollisionBackend: Int32 {
    /// Spatio-Temporal k-NN: Graph-JFA Top-K temporal propagation + lossy rotating hash sampler.
    case stKnn = 0
    /// 8-wide conservative FP16 Newton-style GPU BVH8 (3-dispatch fused refit + query).
    case bvh8 = 1
    /// Counting-sort uniform-grid spatial hash (exact baseline).
    case gridHash = 2
    /// meshlet-knn: exact meshlet-coherent Top-K discovery every few steps (and on fast motion),
    /// cheap Top-K re-verification in between; EE derived from VT, with samples on long edges.
    case meshletKnn = 3
    /// Signed Transport. Current-pose, four nearest eligible VT/EE per owner.
    /// Uses the original IDs on arbitrary triangle meshes. Rebuild on connectivity change.
    case signedTransport = 4
}

/// Optional per-body candidate filter for ST-kNN, Meshlet-kNN and Signed Transport.
public enum CollisionBodyFilter: Int32 {
    /// Unfiltered (default, zero overhead).
    case all = 0
    /// Same-body candidates only (`bodyIds[a] == bodyIds[b]`).
    case selfOnly = 1
    /// Cross-body candidates only (`bodyIds[a] != bodyIds[b]`).
    case externalOnly = 2
}

/// Spatial discovery operator used by `st-knn` (STNC).
public enum StDiscovery: Int32 {
    /// Default rotating lossy spatial hash.
    case hash = 0
    /// Scheduled Signed Transport discovery (Fast mode, full K fresh proposals per refresh).
    case signedTransport = 1
    /// Every-pose exact discrete per-owner Top-K Signed Transport seeded by STNC propagation.
    case signedTransportExact = 2
}

public struct CollisionConfig {
    public var backend: CollisionBackend
    public var queryRadius: Float
    public var maxVtPairs: Int
    public var maxEePairs: Int
    /// ST-kNN spatial discovery source (`.hash` by default).
    public var stDiscovery: StDiscovery
    /// ST-kNN: spatial discovery every N steps (2 = alternating, 1 = every step, 0 = no discovery).
    public var hashStride: Int
    /// BVH8: refit + query every N steps (1 = exact every step, 2 = 2-step amortized).
    public var bvhStride: Int
    /// BVH8: nearest candidates kept per query (0 = auto: 4 * bvhStride, capped at 16).
    /// Amortized steps reuse the last pair list, so it has to hold the contacts that
    /// become nearest before the next detection, not just the current nearest 4.
    /// Resolved when the engine is created: later changes to either field keep that Top-K.
    public var bvhTopK: Int
    /// BVH8 Tier-2 high-recall amortized mode (for `bvhStride > 1`): second-order full-window
    /// lookahead extrapolation on scheduled refreshes plus an O(V) GPU prediction-error CFL
    /// check (`||p - p_eval|| > 0.25r`) with indirect current-pose refresh on intermediate steps.
    public var bvhHighRecall: Bool
    /// Meshlet-kNN: false = Tier 3 fast default, true = Tier 2 high-recall (>= 99.5% EE crit).
    public var meshletHighRecall: Bool
    /// Metal Meshlet K=4 and K=8. Use high recall with direct edge discovery and
    /// earlier refresh under relative motion. Requires additional GPU memory.
    public var meshletSpatialDiscovery: Bool
    /// ST-kNN: use reduced Tier-3 fast propagation budget (fewer neighbor/frontier probes for max speed).
    public var fastBudget: Bool
    /// ST-kNN: nearest candidates kept per query (4 or 8; default 4).
    /// Also sets standalone Signed Transport Top-K when `signedTransportTopK == 0`.
    public var stTopK: Int
    /// Standalone Signed Transport Top-K (0 = inherit `stTopK`, or explicitly 4 or 8).
    public var signedTransportTopK: Int
    /// Optional per-body candidate filter (`.all` by default).
    public var bodyFilter: CollisionBodyFilter
    /// Retain up to K Signed Transport labels per owner and reproject them on the next pose.
    public var signedTransportReuse: Bool

    /// Resolved BVH8 top-K (4...16).
    public var resolvedBvhTopK: Int {
        Int(fcd_core_resolve_bvh_top_k(UInt32(max(0, bvhStride)), UInt32(max(0, bvhTopK))))
    }

    /// Resolved ST-kNN top-K (4 or 8).
    public var resolvedStTopK: Int {
        stTopK == 8 ? 8 : 4
    }

    /// Resolved standalone Signed Transport top-K (4 or 8).
    public var resolvedSignedTopK: Int {
        if signedTransportTopK == 8 { return 8 }
        if signedTransportTopK == 4 { return 4 }
        return resolvedStTopK
    }

    public init(
        backend: CollisionBackend = .stKnn,
        queryRadius: Float = 0.0075,
        maxVtPairs: Int = 0,
        maxEePairs: Int = 0,
        hashStride: Int = 2,
        bvhStride: Int = 1,
        bvhTopK: Int = 0,
        bvhHighRecall: Bool = false,
        meshletHighRecall: Bool = false,
        meshletSpatialDiscovery: Bool = false,
        fastBudget: Bool = false,
        stTopK: Int = 4,
        bodyFilter: CollisionBodyFilter = .all,
        signedTransportReuse: Bool = false,
        stDiscovery: StDiscovery = .hash,
        signedTransportTopK: Int = 0
    ) {
        self.backend = backend
        self.queryRadius = queryRadius
        self.maxVtPairs = maxVtPairs
        self.maxEePairs = maxEePairs
        self.stDiscovery = stDiscovery
        self.hashStride = hashStride
        self.bvhStride = bvhStride
        self.bvhTopK = bvhTopK
        self.bvhHighRecall = bvhHighRecall
        self.meshletHighRecall = meshletHighRecall
        self.meshletSpatialDiscovery = meshletSpatialDiscovery
        self.fastBudget = fastBudget
        self.stTopK = stTopK
        self.signedTransportTopK = signedTransportTopK
        self.bodyFilter = bodyFilter
        self.signedTransportReuse = signedTransportReuse
    }
}

public struct CollisionResult {
    public let vtV: [UInt32]
    public let vtF: [UInt32]
    public let ee0: [UInt32]
    public let ee1: [UInt32]
    public let gpuMs: Double
}

private struct GridHashParams {
    var vertexCount: UInt32 = 0
    var faceCount: UInt32 = 0
    var edgeCount: UInt32 = 0
    var maxVtPairs: UInt32 = 0
    var maxEePairs: UInt32 = 0
    var hashBuckets: UInt32 = 0
    var hashMask: UInt32 = 0
    var numBlocks: UInt32 = 0
    var invCellF: Float = 1.0
    var invCellE: Float = 1.0
    var queryRadiusSq: Float = 0.0075 * 0.0075
    var queryRadius: Float = 0.0075
    var faceEntryCap: UInt32 = 0
    var edgeEntryCap: UInt32 = 0
    var maxHalfExtentF: Float = 0.005
    var maxHalfExtentE: Float = 0.005
    var cellSizeF: Float = 0.015
    var cellSizeE: Float = 0.015
    var pad0: UInt32 = 0
    var pad1: UInt32 = 0
}

private struct Bvh8CflIndirectParams {
    var bottomTg: UInt32 = 0
    var upper0Tg: UInt32 = 0
    var upper1Tg: UInt32 = 0
    var queryTg: UInt32 = 0
}

/// Pluggable GPU self-collision detection engine. See CollisionBackend for the available methods.
/// Supports zero-copy encoding directly into a caller's `MTLComputeCommandEncoder` (zero overhead)
/// as well as a standalone `detect(positions:)` API for C/Python/tests.
public final class FastCollisionEngine {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let mesh: CollisionMesh
    public var config: CollisionConfig {
        didSet {
            // Force a new reference pose when re-entering a strided search or changing discovery mode.
            if oldValue.stDiscovery != config.stDiscovery ||
                (config.stDiscovery != .hash &&
                 (oldValue.backend != config.backend || oldValue.hashStride != config.hashStride)) {
                lastStRadius = 0
            }
            if oldValue.backend == .signedTransport && (config.backend != .signedTransport ||
                oldValue.signedTransportReuse != config.signedTransportReuse) {
                signedTransport?.reset()
            }
        }
    }
    /// Output limits for raw pointer copies. Swept GPU calls can use the space in their buffers.
    /// Explicit configuration limits also apply to Swift-owned CollisionResult arrays.
    public let maxVtPairs: Int
    public let maxEePairs: Int
    /// Maximum standalone result sizes, including both poses on a swept frame.
    public let resultVtCapacity: Int
    public let resultEeCapacity: Int
    /// Pairs the last standalone detect found before clamping to the output capacity.
    public private(set) var lastFoundVtCount = 0
    public private(set) var lastFoundEeCount = 0

    private let pipelines: CollisionPipelines
    /// BVH8 kernels for a `bvhStride` moved across 1 after init: only the swept refit writes the
    /// extrapolated positions that amortized queries read. Top-K stays the one the buffers hold.
    private lazy var otherSweepPipelines = try! CollisionPipelines.load(
        device: device, topK: pipelines.topK, stTopK: pipelines.stTopK, swept: !pipelines.swept, bodyFilter: pipelines.bodyFilter)

    private let bodyIds: [UInt32]?

    // Original-order topology, uploaded on first use: grid-hash binds all three, BVH8 binds
    // vertAdj8, and ST-kNN binds those it neither remaps nor packs to 16 bits.
    private lazy var bufFaces = Self.makeBuf(device, mesh.faces)
    private lazy var bufEdges = Self.makeBuf(device, mesh.edges)
    private lazy var bufVertAdj8 = Self.makeBuf(device, mesh.vertAdj8)

    private let stFanRecovery: Bool
    // ST-kNN state buffers (built on first use)
    private let hashBuckets: UInt32
    private var stKnn: StKnnWorkspace?
    /// Per-step packed geometry: 48 bytes per face, 32 per edge (StFaceGeo / StEdgeGeo in StKnn.metal).
    /// Only the GPU touches it and every ST-kNN step rewrites all of it, so the storage is private,
    /// left uninitialised, and allocated when ST-kNN first runs.
    private lazy var stGeoBuffers: (face: MTLBuffer, edge: MTLBuffer) = (
        device.makeBuffer(length: max(1, mesh.faceCount) * 48, options: .storageModePrivate)!,
        device.makeBuffer(length: max(1, mesh.edgeCount) * 32, options: .storageModePrivate)!
    )
    /// `stKnn.doHashFlag` may still hold a CFL-triggered refresh, or the record of a hash build,
    /// from an earlier step.
    private var stHashStateMayBeSet = false
    private var lastStRadius: Float = 0
    private var stU = FcdStParams()

    // BVH8 state buffers
    private var bvh8FaceU = FcdBvh8Params()
    private var bvh8EdgeU = FcdBvh8Params()
    private let bvh8FaceTotalNodes: UInt32
    private let bvh8EdgeTotalNodes: UInt32
    private let bufBvh8FastFlag: MTLBuffer
    // One midpoint output range per query, allocated on the first eligible swept step.
    private lazy var bvh8SweptRanges = Self.makeZeroBuf(device, max(1, mesh.vertexCount + mesh.edgeCount) * 8)
    private lazy var bvh8Buffers = Bvh8Buffers(
        device: device, mesh: mesh,
        faceU: bvh8FaceU, edgeU: bvh8EdgeU,
        faceTotalNodes: Int(bvh8FaceTotalNodes), edgeTotalNodes: Int(bvh8EdgeTotalNodes),
        topK: pipelines.topK
    )

    // GridHash state buffers (built lazily on first use)
    private let gridBuckets: UInt32
    private var gridU = GridHashParams()
    private lazy var gridHashBuffers = GridHashBuffers(device: device, mesh: mesh, hashBuckets: gridBuckets)

    private struct GridHashBuffers {
        let faceBoxes: MTLBuffer
        let edgeBoxes: MTLBuffer
        let faceCount: MTLBuffer
        let edgeCount: MTLBuffer
        let faceOffset: MTLBuffer
        let edgeOffset: MTLBuffer
        let faceCursor: MTLBuffer
        let edgeCursor: MTLBuffer
        let faceBlockSums: MTLBuffer
        let edgeBlockSums: MTLBuffer
        let faceSorted: MTLBuffer
        let edgeSorted: MTLBuffer
        let overflowCnt: MTLBuffer
        let faceOverflow: MTLBuffer
        let edgeOverflow: MTLBuffer
        let vertOrder: MTLBuffer
        let edgeOrder: MTLBuffer
        let prevVt: MTLBuffer
        let prevEe: MTLBuffer
        let faceEntryCap: UInt32
        let edgeEntryCap: UInt32

        func resetWarmStart() {
            memset(prevVt.contents(), 0xFF, prevVt.length)
            memset(prevEe.contents(), 0xFF, prevEe.length)
        }

        init(device: MTLDevice, mesh: CollisionMesh, hashBuckets: UInt32) {
            let v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount
            let gridBlocks = Int(hashBuckets) / 256
            let fCap = max(f * 6, 4096)
            let eCap = max(e * 6, 4096)
            faceEntryCap = UInt32(fCap)
            edgeEntryCap = UInt32(eCap)

            faceBoxes     = FastCollisionEngine.makeZeroBuf(device, max(1, f) * 48)
            edgeBoxes     = FastCollisionEngine.makeZeroBuf(device, max(1, e) * 32)
            faceCount     = FastCollisionEngine.makeZeroBuf(device, Int(hashBuckets) * 4)
            edgeCount     = FastCollisionEngine.makeZeroBuf(device, Int(hashBuckets) * 4)
            faceOffset    = FastCollisionEngine.makeZeroBuf(device, Int(hashBuckets) * 4)
            edgeOffset    = FastCollisionEngine.makeZeroBuf(device, Int(hashBuckets) * 4)
            faceCursor    = FastCollisionEngine.makeZeroBuf(device, Int(hashBuckets) * 4)
            edgeCursor    = FastCollisionEngine.makeZeroBuf(device, Int(hashBuckets) * 4)
            faceBlockSums = FastCollisionEngine.makeZeroBuf(device, max(1, gridBlocks) * 4)
            edgeBlockSums = FastCollisionEngine.makeZeroBuf(device, max(1, gridBlocks) * 4)
            faceSorted    = FastCollisionEngine.makeZeroBuf(device, fCap * 48)
            edgeSorted    = FastCollisionEngine.makeZeroBuf(device, eCap * 32)
            overflowCnt   = FastCollisionEngine.makeZeroBuf(device, 16)
            faceOverflow  = FastCollisionEngine.makeZeroBuf(device, max(1, f) * 48)
            edgeOverflow  = FastCollisionEngine.makeZeroBuf(device, max(1, e) * 32)
            prevVt        = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            prevEe        = FastCollisionEngine.makeZeroBuf(device, max(1, e) * 16)
            memset(prevVt.contents(), 0xFF, prevVt.length)
            memset(prevEe.contents(), 0xFF, prevEe.length)

            // Rest-pose Morton query order for VT/EE warp-coherent cell lookups.
            let rp = mesh.restPositions
            var minX: Float = 1e30, minY: Float = 1e30, minZ: Float = 1e30
            var maxX: Float = -1e30, maxY: Float = -1e30, maxZ: Float = -1e30
            for i in 0..<v {
                let x = rp[i * 3], y = rp[i * 3 + 1], z = rp[i * 3 + 2]
                if x < minX { minX = x }; if x > maxX { maxX = x }
                if y < minY { minY = y }; if y > maxY { maxY = y }
                if z < minZ { minZ = z }; if z > maxZ { maxZ = z }
            }
            let invX = 1.0 / max(maxX - minX, 1.0e-6)
            let invY = 1.0 / max(maxY - minY, 1.0e-6)
            let invZ = 1.0 / max(maxZ - minZ, 1.0e-6)
            func expand10(_ x: UInt32) -> UInt32 {
                var r = x & 0x3FF
                r = (r | (r << 16)) & 0x030000FF
                r = (r | (r << 8))  & 0x0300F00F
                r = (r | (r << 4))  & 0x030C30C3
                r = (r | (r << 2))  & 0x09249249
                return r
            }
            // Float.minimum/maximum drop a NaN (an extent past Float.max gives inf * 0), as fminf/fmaxf
            // do in the CUDA build; UInt32(NaN) traps.
            func morton(_ x: Float, _ y: Float, _ z: Float) -> UInt32 {
                let ix = UInt32(Float.minimum(Float.maximum((x - minX) * invX, 0.0), 1.0) * 1023.0)
                let iy = UInt32(Float.minimum(Float.maximum((y - minY) * invY, 0.0), 1.0) * 1023.0)
                let iz = UInt32(Float.minimum(Float.maximum((z - minZ) * invZ, 0.0), 1.0) * 1023.0)
                return expand10(ix) | (expand10(iy) << 1) | (expand10(iz) << 2)
            }
            var vKeys = [(UInt32, UInt32)]()
            vKeys.reserveCapacity(v)
            for i in 0..<v { vKeys.append((morton(rp[i * 3], rp[i * 3 + 1], rp[i * 3 + 2]), UInt32(i))) }
            vKeys.sort { $0.0 < $1.0 }
            vertOrder = FastCollisionEngine.makeBuf(device, vKeys.map { $0.1 })

            var eKeys = [(UInt32, UInt32)]()
            eKeys.reserveCapacity(e)
            for i in 0..<e {
                let a = Int(mesh.edges[i * 2]), b = Int(mesh.edges[i * 2 + 1])
                let mx = 0.5 * (rp[a * 3] + rp[b * 3])
                let my = 0.5 * (rp[a * 3 + 1] + rp[b * 3 + 1])
                let mz = 0.5 * (rp[a * 3 + 2] + rp[b * 3 + 2])
                eKeys.append((morton(mx, my, mz), UInt32(i)))
            }
            eKeys.sort { $0.0 < $1.0 }
            edgeOrder = FastCollisionEngine.makeBuf(device, eKeys.map { $0.1 })
        }
    }

    // meshlet-knn state (built lazily on first use)
    private var meshletKnn: MeshletKnn?
    private var signedTransport: SignedTransportWorkspace?
    private var signedDiscovery: (workspace: SignedTransportWorkspace, inverse: MTLBuffer)?
    private var signedExact: (workspace: SignedTransportWorkspace, inverse: MTLBuffer)?

    // Standalone (CPU/Python/C) scratch buffers, allocated by the first `detect` / `detectRaw`.
    private lazy var bufStandalonePos = Self.makeBuf(device, mesh.restPositions)
    private lazy var bufStandaloneVtV = Self.makeZeroBuf(device, resultVtCapacity * 4)
    private lazy var bufStandaloneVtF = Self.makeZeroBuf(device, resultVtCapacity * 4)
    private lazy var bufStandaloneEe0 = Self.makeZeroBuf(device, resultEeCapacity * 4)
    private lazy var bufStandaloneEe1 = Self.makeZeroBuf(device, resultEeCapacity * 4)
    private lazy var bufStandaloneCounters = Self.makeZeroBuf(device, 64)

    public private(set) var stepCounter: UInt32 = 0
    private var stDetectCount: UInt32 = 0
    private var bvhDetectCount: UInt32 = 0
    private var lastBvhDetectStep: UInt32 = 0
    private var lastBvhEvalStep: UInt32 = 0
    private var lastBvhRadius: Float = 0
    private var lastBvhHighMode: Bool = false
    private var lastBvhOutIds: [ObjectIdentifier] = []
    private var lastBvhMaxVt: UInt32 = 0
    private var lastBvhMaxEe: UInt32 = 0
    private var meshletDetectCount: UInt32 = 0
    private var lastMeshletDetectStep: UInt32 = 0

    private struct Bvh8Buffers {
        let faceVerts: MTLBuffer
        let edgeVerts: MTLBuffer
        let edgeChildMaxIDs: MTLBuffer
        let vertOrder: MTLBuffer
        let faceNodes: MTLBuffer
        let edgeNodes: MTLBuffer
        let pos4A: MTLBuffer
        let pos4B: MTLBuffer
        let predPos4: MTLBuffer
        let dummyPos4: MTLBuffer
        let dummySweptRanges: MTLBuffer
        let indirectArgs: MTLBuffer
        let faceScratchA: MTLBuffer
        let faceScratchB: MTLBuffer
        let edgeScratchA: MTLBuffer
        let edgeScratchB: MTLBuffer
        // Previous detection's Top-K ordered slots per VT / EE query (warm start), 0xFFFFFFFF = none.
        let prevVt: MTLBuffer
        let prevEe: MTLBuffer

        func resetWarmStart() {
            memset(prevVt.contents(), 0xFF, prevVt.length)
            memset(prevEe.contents(), 0xFF, prevEe.length)
        }

        init(device: MTLDevice, mesh: CollisionMesh,
             faceU: FcdBvh8Params, edgeU: FcdBvh8Params,
             faceTotalNodes: Int, edgeTotalNodes: Int, topK: Int) {
            let v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount
            prevVt = FastCollisionEngine.makeZeroBuf(device, max(1, v * topK) * 4)
            prevEe = FastCollisionEngine.makeZeroBuf(device, max(1, e * topK) * 4)
            memset(prevVt.contents(), 0xFF, prevVt.length)
            memset(prevEe.contents(), 0xFF, prevEe.length)

            // The edge records are followed by two uint4s per leaf, containing its
            // eight original IDs. Zero padding can never own a pair.
            let idVectors = 2 * Int(edgeU.levelCount.0)
            var edgeUCopy = edgeU
            let childMaxCount = Int(fcd_core_bvh8_edge_child_max_count(&edgeUCopy))
            var faceVerts = [UInt32](repeating: 0, count: f * 4)
            var edgeVerts = [UInt32](repeating: 0, count: (e + idVectors) * 4)
            var vertOrder = [UInt32](repeating: 0, count: v)
            var childMaxIDs = [UInt32](repeating: 0, count: childMaxCount)

            mesh.restPositions.withUnsafeBufferPointer { posBuf in
                mesh.faces.withUnsafeBufferPointer { faceBuf in
                    mesh.edges.withUnsafeBufferPointer { edgeBuf in
                        mesh.compIds.withUnsafeBufferPointer { compBuf in
                            faceVerts.withUnsafeMutableBufferPointer { fvBuf in
                                edgeVerts.withUnsafeMutableBufferPointer { evBuf in
                                    vertOrder.withUnsafeMutableBufferPointer { voBuf in
                                        childMaxIDs.withUnsafeMutableBufferPointer { cmBuf in
                                            fcd_core_build_bvh8_geometry_raw(
                                                posBuf.baseAddress, UInt32(v),
                                                faceBuf.baseAddress, UInt32(f),
                                                edgeBuf.baseAddress, UInt32(e),
                                                compBuf.baseAddress,
                                                faceU.numLevels, edgeU.numLevels,
                                                fvBuf.baseAddress,
                                                evBuf.baseAddress,
                                                voBuf.baseAddress,
                                                evBuf.baseAddress?.advanced(by: e * 4),
                                                cmBuf.baseAddress
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            self.faceVerts    = FastCollisionEngine.makeBuf(device, faceVerts)
            self.edgeVerts    = FastCollisionEngine.makeBuf(device, edgeVerts)
            edgeChildMaxIDs   = FastCollisionEngine.makeBuf(device, childMaxIDs)
            self.vertOrder    = FastCollisionEngine.makeBuf(device, vertOrder)
            // Each node stores 96 bytes of FP16 child bounds. Internal nodes also have
            // 192 bytes of FP32 child bounds in a contiguous array after the compact tree.
            func nodeBuffer(_ total: Int, leafCount: UInt32, storeRelativeBounds: Bool = false) -> MTLBuffer {
                let compactBytes = total * 96
                let wideBytes = (total - Int(leafCount)) * 192
                // Edge queries can select the relative compact tree after the 16-byte frame origin.
                let relativeBytes = storeRelativeBounds ? 16 + compactBytes : 0
                return FastCollisionEngine.makeZeroBuf(device, compactBytes + wideBytes + relativeBytes)
            }
            faceNodes    = nodeBuffer(faceTotalNodes, leafCount: faceU.levelCount.0)
            edgeNodes    = nodeBuffer(edgeTotalNodes, leafCount: edgeU.levelCount.0, storeRelativeBounds: true)
            pos4A        = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            pos4B        = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            predPos4     = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            dummyPos4    = FastCollisionEngine.makeZeroBuf(device, 16)
            dummySweptRanges = FastCollisionEngine.makeZeroBuf(device, 16)
            indirectArgs = FastCollisionEngine.makeZeroBuf(device, 64)
            var fScratchA: UInt32 = 1, fScratchB: UInt32 = 1
            var eScratchA: UInt32 = 1, eScratchB: UInt32 = 1
            fcd_core_bvh8_scratch_counts(UInt32(f), &fScratchA, &fScratchB)
            fcd_core_bvh8_scratch_counts(UInt32(e), &eScratchA, &eScratchB)
            faceScratchA = FastCollisionEngine.makeZeroBuf(device, Int(fScratchA) * MemoryLayout<FcdBvhBounds>.stride)
            faceScratchB = FastCollisionEngine.makeZeroBuf(device, Int(fScratchB) * MemoryLayout<FcdBvhBounds>.stride)
            edgeScratchA = FastCollisionEngine.makeZeroBuf(device, Int(eScratchA) * MemoryLayout<FcdBvhBounds>.stride)
            edgeScratchB = FastCollisionEngine.makeZeroBuf(device, Int(eScratchB) * MemoryLayout<FcdBvhBounds>.stride)
        }
    }

    /// Everything only ST-kNN binds: its topology (Morton-remapped for spatially incoherent meshes,
    /// 16-bit deltas when every neighbor offset fits), the lossy hash table, the temporal candidate
    /// ping-pong buffers and their per-step scratch. Built on the first ST-kNN step, or at creation
    /// when ST-kNN is selected, and kept across backend switches. Tables it keeps in the original
    /// order and that other backends also bind (faces, edges, vertAdj8) are the engine's copies.
    private final class StKnnWorkspace {
        let vertexCount: Int
        let edgeCount: Int
        let topK: Int
        let hashBuckets: UInt32

        // Adaptive Morton spatial remapping and 16-bit delta topology buffers.
        let remap: Bool
        let compactTopo: Bool
        let pos: MTLBuffer?
        let vertPerm: MTLBuffer?
        let facePerm: MTLBuffer?
        let edgePerm: MTLBuffer?
        let faces: MTLBuffer
        let edges: MTLBuffer
        let faceEdges: MTLBuffer
        let vertFace2: MTLBuffer
        let vertGraph8: MTLBuffer
        let vertAdj8: MTLBuffer
        let faceAdj4: MTLBuffer
        let edgeAdj8: MTLBuffer
        let bodyIds: MTLBuffer?

        // Hash table and temporal state
        let faceHashCount: MTLBuffer
        let faceHashSlots: MTLBuffer
        let vtCandA: MTLBuffer
        let vtCandB: MTLBuffer
        let eeCandA: MTLBuffer
        let eeCandB: MTLBuffer
        let vtRevA: MTLBuffer
        let vtRevB: MTLBuffer
        let eeRevA: MTLBuffer
        let eeRevB: MTLBuffer
        let prevPos4: MTLBuffer
        let doHashFlag: MTLBuffer
        let indirectArgs: MTLBuffer
        let longEdgeQueue: MTLBuffer

        /// A new workspace holds the state `reset()` restores. With `source` it binds that workspace's
        /// read-only tables (permutations, reordered faces and edges, adjacency, body labels) instead of
        /// building them; every buffer a kernel or `reset()` writes, `pos` included, is its own.
        init(device: MTLDevice, mesh: CollisionMesh, bodyIds: [UInt32]?, topK stK: Int, hashBuckets hb: UInt32,
             faces origFaces: () -> MTLBuffer, edges origEdges: () -> MTLBuffer, vertAdj8 origVertAdj8: () -> MTLBuffer,
             sharing source: StKnnWorkspace? = nil) {
            let v = mesh.vertexCount
            let f = mesh.faceCount
            let e = mesh.edgeCount
            vertexCount = v
            edgeCount = e
            topK = stK
            hashBuckets = hb

            faceHashCount = FastCollisionEngine.makeZeroBuf(device, Int(hb) * 2 * 4)
            faceHashSlots = FastCollisionEngine.makeZeroBuf(device, Int(hb) * 8 * 4)
            vtCandA       = FastCollisionEngine.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * stK)))
            vtCandB       = FastCollisionEngine.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * stK)))
            eeCandA       = FastCollisionEngine.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * stK)))
            eeCandB       = FastCollisionEngine.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * stK)))
            vtRevA        = FastCollisionEngine.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * stK)))
            vtRevB        = FastCollisionEngine.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, v * stK)))
            eeRevA        = FastCollisionEngine.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * stK)))
            eeRevB        = FastCollisionEngine.makeBuf(device, [UInt32](repeating: UInt32.max, count: max(1, e * stK)))
            prevPos4      = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 16)
            // [0..1] ping-pong CFL flags, [2] last build step, [3] its 1/cell (bits), [4] prev hash buf, [5] cur hash buf.
            doHashFlag    = FastCollisionEngine.makeZeroBuf(device, 24)
            // [0..1] ping-pong st_prop_ee_long indirect args.
            indirectArgs = FastCollisionEngine.makeBuf(device, [
                UInt32(0), 1, 1, 0,
                UInt32(0), 1, 1, 0
            ])
            longEdgeQueue = device.makeBuffer(length: max(1, e) * 4, options: .storageModePrivate)!

            if let src = source {
                remap = src.remap
                compactTopo = src.compactTopo
                pos = src.pos == nil ? nil : FastCollisionEngine.makeZeroBuf(device, max(1, v) * 12)
                vertPerm = src.vertPerm
                facePerm = src.facePerm
                edgePerm = src.edgePerm
                faces = src.faces
                edges = src.edges
                faceEdges = src.faceEdges
                vertFace2 = src.vertFace2
                vertGraph8 = src.vertGraph8
                vertAdj8 = src.vertAdj8
                faceAdj4 = src.faceAdj4
                edgeAdj8 = src.edgeAdj8
                self.bodyIds = src.bodyIds
                return
            }

            // Adaptive Morton re-indexing for spatially incoherent (ID-shuffled / unstructured)
            // single-scale meshes. Coherent meshes reuse the input arrays directly; heterogeneous
            // multi-scale meshes also skip remapping so wide faces remain spread across SIMDgroups.
            let longEdgeThresh = mesh.avgEdgeLen * 2.5
            let longEdgeThreshSq = longEdgeThresh * longEdgeThresh
            let rp = mesh.restPositions
            var edgeSpanSum: Double = 0
            var longEdgeCount = 0
            for i in 0..<e {
                let u0 = Int(mesh.edges[i * 2])
                let u1 = Int(mesh.edges[i * 2 + 1])
                edgeSpanSum += Double(abs(u0 - u1))
                let dx = rp[u0 * 3] - rp[u1 * 3]
                let dy = rp[u0 * 3 + 1] - rp[u1 * 3 + 1]
                let dz = rp[u0 * 3 + 2] - rp[u1 * 3 + 2]
                if dx * dx + dy * dy + dz * dz > longEdgeThreshSq {
                    longEdgeCount += 1
                }
            }
            let avgEdgeSpan = e > 0 ? edgeSpanSum / Double(e) : 0.0
            let multiScale = e > 0 && longEdgeCount * 100 >= e
            let incoherent = v >= 1024 && !multiScale && avgEdgeSpan > 4.0 * sqrt(Double(v))
            remap = incoherent

            let workVertAdj8: [UInt32]
            let workVertGraph8: [UInt32]
            let workFaceAdj4: [UInt32]
            let workEdgeAdj8: [UInt32]

            if incoherent {
                @inline(__always)
                func expandBits(_ x0: UInt32) -> UInt32 {
                    var x = x0 & 0x3FF
                    x = (x | (x << 16)) & 0x030000FF
                    x = (x | (x << 8))  & 0x0300F00F
                    x = (x | (x << 4))  & 0x030C30C3
                    x = (x | (x << 2))  & 0x09249249
                    return x
                }
                @inline(__always)
                func morton3D(_ x: Float, _ y: Float, _ z: Float) -> UInt32 {
                    let ix = UInt32(Float.minimum(Float.maximum(x * 1023.0, 0.0), 1023.0))
                    let iy = UInt32(Float.minimum(Float.maximum(y * 1023.0, 0.0), 1023.0))
                    let iz = UInt32(Float.minimum(Float.maximum(z * 1023.0, 0.0), 1023.0))
                    return (expandBits(ix) << 2) | (expandBits(iy) << 1) | expandBits(iz)
                }
                var minX = Float.greatestFiniteMagnitude, minY = minX, minZ = minX
                var maxX = -Float.greatestFiniteMagnitude, maxY = maxX, maxZ = maxX
                for i in 0..<v {
                    let x = rp[i * 3], y = rp[i * 3 + 1], z = rp[i * 3 + 2]
                    if x < minX { minX = x }; if x > maxX { maxX = x }
                    if y < minY { minY = y }; if y > maxY { maxY = y }
                    if z < minZ { minZ = z }; if z > maxZ { maxZ = z }
                }
                let invX = 1.0 / max(maxX - minX, 1.0e-6)
                let invY = 1.0 / max(maxY - minY, 1.0e-6)
                let invZ = 1.0 / max(maxZ - minZ, 1.0e-6)

                var vKeys = [(UInt64, UInt32)]()
                vKeys.reserveCapacity(v)
                for i in 0..<v {
                    let code = morton3D((rp[i * 3] - minX) * invX, (rp[i * 3 + 1] - minY) * invY, (rp[i * 3 + 2] - minZ) * invZ)
                    let key = (UInt64(mesh.compIds[i]) << 32) | UInt64(code)
                    vKeys.append((key, UInt32(i)))
                }
                vKeys.sort { $0.0 < $1.0 }
                let vPerm = vKeys.map { $0.1 }
                var vInv = [UInt32](repeating: 0, count: v)
                for newId in 0..<v { vInv[Int(vPerm[newId])] = UInt32(newId) }

                var fKeys = [(UInt64, UInt32)]()
                fKeys.reserveCapacity(f)
                for i in 0..<f {
                    let a = Int(mesh.faces[i * 3]), b = Int(mesh.faces[i * 3 + 1]), c = Int(mesh.faces[i * 3 + 2])
                    let cx = (rp[a * 3] + rp[b * 3] + rp[c * 3]) * (1.0 / 3.0)
                    let cy = (rp[a * 3 + 1] + rp[b * 3 + 1] + rp[c * 3 + 1]) * (1.0 / 3.0)
                    let cz = (rp[a * 3 + 2] + rp[b * 3 + 2] + rp[c * 3 + 2]) * (1.0 / 3.0)
                    let code = morton3D((cx - minX) * invX, (cy - minY) * invY, (cz - minZ) * invZ)
                    let key = (UInt64(mesh.compIds[a]) << 32) | UInt64(code)
                    fKeys.append((key, UInt32(i)))
                }
                fKeys.sort { $0.0 < $1.0 }
                let fPerm = fKeys.map { $0.1 }
                var fInv = [UInt32](repeating: 0, count: f)
                for newId in 0..<f { fInv[Int(fPerm[newId])] = UInt32(newId) }

                var eKeys = [(UInt64, UInt32)]()
                eKeys.reserveCapacity(e)
                for i in 0..<e {
                    let a = Int(mesh.edges[i * 2]), b = Int(mesh.edges[i * 2 + 1])
                    let mx = 0.5 * (rp[a * 3] + rp[b * 3])
                    let my = 0.5 * (rp[a * 3 + 1] + rp[b * 3 + 1])
                    let mz = 0.5 * (rp[a * 3 + 2] + rp[b * 3 + 2])
                    let code = morton3D((mx - minX) * invX, (my - minY) * invY, (mz - minZ) * invZ)
                    let key = (UInt64(mesh.compIds[a]) << 32) | UInt64(code)
                    eKeys.append((key, UInt32(i)))
                }
                eKeys.sort { $0.0 < $1.0 }
                let ePerm = eKeys.map { $0.1 }
                var eInv = [UInt32](repeating: 0, count: e)
                for newId in 0..<e { eInv[Int(ePerm[newId])] = UInt32(newId) }

                func remapTable(_ src: [UInt32], perm: [UInt32], valInv: [UInt32], stride: Int) -> [UInt32] {
                    let n = perm.count
                    var dst = [UInt32](repeating: UInt32.max, count: n * stride)
                    for newI in 0..<n {
                        let oldI = Int(perm[newI])
                        let sBase = oldI * stride
                        let dBase = newI * stride
                        for k in 0..<stride {
                            let val = src[sBase + k]
                            if val != UInt32.max { dst[dBase + k] = valInv[Int(val)] }
                        }
                    }
                    return dst
                }

                let mFaces     = remapTable(mesh.faces,      perm: fPerm, valInv: vInv, stride: 3)
                let mEdges     = remapTable(mesh.edges,      perm: ePerm, valInv: vInv, stride: 2)
                let mFaceEdges = remapTable(mesh.faceEdges,  perm: fPerm, valInv: eInv, stride: 3)
                let mVertFace2 = remapTable(mesh.vertFace2,  perm: vPerm, valInv: fInv, stride: 2)
                workVertAdj8   = remapTable(mesh.vertAdj8,   perm: vPerm, valInv: vInv, stride: 8)
                workVertGraph8 = remapTable(mesh.vertGraph8, perm: vPerm, valInv: vInv, stride: 8)
                workFaceAdj4   = remapTable(mesh.faceAdj4,   perm: fPerm, valInv: fInv, stride: 4)
                workEdgeAdj8   = remapTable(mesh.edgeAdj8,   perm: ePerm, valInv: eInv, stride: 8)

                pos       = FastCollisionEngine.makeZeroBuf(device, max(1, v) * 12)
                vertPerm  = FastCollisionEngine.makeBuf(device, vPerm)
                facePerm  = FastCollisionEngine.makeBuf(device, fPerm)
                edgePerm  = FastCollisionEngine.makeBuf(device, ePerm)
                faces     = FastCollisionEngine.makeBuf(device, mFaces)
                edges     = FastCollisionEngine.makeBuf(device, mEdges)
                faceEdges = FastCollisionEngine.makeBuf(device, mFaceEdges)
                vertFace2 = FastCollisionEngine.makeBuf(device, mVertFace2)
                if let ids = bodyIds {
                    var remappedBodies = [UInt32](repeating: 0, count: max(1, v))
                    for newI in 0..<v { remappedBodies[newI] = ids[Int(vPerm[newI])] }
                    self.bodyIds = FastCollisionEngine.makeBuf(device, remappedBodies)
                } else {
                    self.bodyIds = nil
                }
            } else {
                workVertAdj8   = mesh.vertAdj8
                workVertGraph8 = mesh.vertGraph8
                workFaceAdj4   = mesh.faceAdj4
                workEdgeAdj8   = mesh.edgeAdj8

                pos       = nil
                vertPerm  = nil
                facePerm  = nil
                edgePerm  = nil
                faces     = origFaces()
                edges     = origEdges()
                faceEdges = FastCollisionEngine.makeBuf(device, mesh.faceEdges)
                vertFace2 = FastCollisionEngine.makeBuf(device, mesh.vertFace2)
                self.bodyIds = bodyIds.map { FastCollisionEngine.makeBuf(device, $0) }
            }

            // Compact 16-bit delta-encoded topology tables when all neighbor offsets fit in Int16.
            func tryPackDelta16(_ src: [UInt32], count: Int, stride: Int) -> [Int16]? {
                var dst = [Int16](repeating: Int16.min, count: max(1, count * stride))
                for i in 0..<count {
                    let base = i * stride
                    for k in 0..<stride {
                        let val = src[base + k]
                        if val == UInt32.max { continue }
                        let diff = Int(val) - i
                        if diff < -32767 || diff > 32767 { return nil }
                        dst[base + k] = Int16(diff)
                    }
                }
                return dst
            }
            if let va16 = tryPackDelta16(workVertAdj8, count: v, stride: 8),
               let vg16 = tryPackDelta16(workVertGraph8, count: v, stride: 8),
               let fa16 = tryPackDelta16(workFaceAdj4, count: f, stride: 4),
               let ea16 = tryPackDelta16(workEdgeAdj8, count: e, stride: 8) {
                compactTopo = true
                vertAdj8   = FastCollisionEngine.makeBuf(device, va16)
                vertGraph8 = FastCollisionEngine.makeBuf(device, vg16)
                faceAdj4   = FastCollisionEngine.makeBuf(device, fa16)
                edgeAdj8   = FastCollisionEngine.makeBuf(device, ea16)
            } else {
                compactTopo = false
                vertAdj8   = incoherent ? FastCollisionEngine.makeBuf(device, workVertAdj8) : origVertAdj8()
                vertGraph8 = FastCollisionEngine.makeBuf(device, workVertGraph8)
                faceAdj4   = FastCollisionEngine.makeBuf(device, workFaceAdj4)
                edgeAdj8   = FastCollisionEngine.makeBuf(device, workEdgeAdj8)
            }
        }

        func reset() {
            let v = vertexCount
            let e = edgeCount
            let stK = topK
            memset(vtCandA.contents(), 0xFF, v * stK * 4)
            memset(vtCandB.contents(), 0xFF, v * stK * 4)
            memset(eeCandA.contents(), 0xFF, e * stK * 4)
            memset(eeCandB.contents(), 0xFF, e * stK * 4)
            memset(vtRevA.contents(), 0xFF, v * stK * 4)
            memset(vtRevB.contents(), 0xFF, v * stK * 4)
            memset(eeRevA.contents(), 0xFF, e * stK * 4)
            memset(eeRevB.contents(), 0xFF, e * stK * 4)
            memset(faceHashCount.contents(), 0, Int(hashBuckets) * 2 * 4)
            memset(doHashFlag.contents(), 0, 24)
            let indPtr = indirectArgs.contents().assumingMemoryBound(to: UInt32.self)
            for slot in 0..<2 {
                indPtr[slot * 4 + 0] = 0
                indPtr[slot * 4 + 1] = 1
                indPtr[slot * 4 + 2] = 1
                indPtr[slot * 4 + 3] = 0
            }
        }
    }

    private static func makeBuf<T>(_ device: MTLDevice, _ arr: [T]) -> MTLBuffer {
        let len = max(16, arr.count * MemoryLayout<T>.stride)
        let buf = device.makeBuffer(length: len, options: .storageModeShared)!
        if !arr.isEmpty {
            arr.withUnsafeBytes { raw in
                buf.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
            }
        }
        return buf
    }

    private static func makeZeroBuf(_ device: MTLDevice, _ bytes: Int) -> MTLBuffer {
        let len = max(16, bytes)
        let buf = device.makeBuffer(length: len, options: .storageModeShared)!
        memset(buf.contents(), 0, len)
        return buf
    }

    public convenience init(
        device: MTLDevice,
        queue: MTLCommandQueue? = nil,
        mesh: CollisionMesh,
        config: CollisionConfig = CollisionConfig(),
        bodyIds: [UInt32]? = nil
    ) throws {
        try self.init(device: device, queue: queue, mesh: mesh, config: config, bodyIds: bodyIds, stTopology: nil)
    }

    /// A new ST-kNN world on `source`'s rest mesh, for running many independent copies of one
    /// scene. It takes the configuration `source` has now (fast budget included), starts with empty
    /// temporal history, and has its own hash table, history, scratch positions and outputs. It
    /// shares only `source`'s read-only ST-kNN topology: the Morton permutations, the reordered
    /// faces and edges, and the adjacency tables. Either engine can be reset, switched to another
    /// backend or released first. Uses `source`'s device and, unless `queue` is given, its queue.
    /// Throws unless `source` runs ST-kNN. Create clones while no other thread uses `source`: one
    /// switched to ST-kNN without a step since builds its tables here.
    public convenience init(cloning source: FastCollisionEngine, queue: MTLCommandQueue? = nil) throws {
        guard source.config.backend == .stKnn else {
            throw NSError(domain: "FastCollision", code: 43,
                          userInfo: [NSLocalizedDescriptionKey: "Only an ST-kNN engine can be cloned"])
        }
        try self.init(device: source.device, queue: queue ?? source.queue, mesh: source.mesh,
                      config: source.config, bodyIds: source.bodyIds, stTopology: source.ensureStKnn())
    }

    private init(
        device: MTLDevice,
        queue: MTLCommandQueue?,
        mesh: CollisionMesh,
        config: CollisionConfig,
        bodyIds: [UInt32]?,
        stTopology: StKnnWorkspace?
    ) throws {
        // The rest pose orders every backend's primitives; a NaN or an infinity there traps in the
        // Morton quantization (grid-hash, meshlet-knn) or leaves st-knn with no usable cell size.
        guard CollisionMesh.positionsAreFinite(mesh.restPositions) else {
            throw NSError(domain: "FastCollision", code: 3,
                          userInfo: [NSLocalizedDescriptionKey: "CollisionMesh rest positions must be finite"])
        }
        let bodyFilter = config.bodyFilter
        if bodyFilter != .all {
            guard let ids = bodyIds, ids.count == mesh.vertexCount else {
                throw NSError(domain: "FastCollision", code: 4,
                              userInfo: [NSLocalizedDescriptionKey: "bodyIds must supply one label per vertex when bodyFilter != .all"])
            }
            for fi in 0..<mesh.faceCount {
                let a = ids[Int(mesh.faces[fi * 3])]
                let b = ids[Int(mesh.faces[fi * 3 + 1])]
                let c = ids[Int(mesh.faces[fi * 3 + 2])]
                if a != b || a != c {
                    throw NSError(domain: "FastCollision", code: 5,
                                  userInfo: [NSLocalizedDescriptionKey: "Each triangle must belong to a single body"])
                }
            }
            self.bodyIds = ids
        } else {
            self.bodyIds = nil
        }
        self.device = device
        self.queue = queue ?? device.makeCommandQueue()!
        self.mesh = mesh
        var normalizedConfig = config
        normalizedConfig.queryRadius = fcd_core_resolve_query_radius(config.queryRadius)
        self.config = normalizedConfig

        let v = mesh.vertexCount
        let f = mesh.faceCount
        let e = mesh.edgeCount
        let qR = normalizedConfig.queryRadius
        // Each VT/EE query emits up to K pairs (st-knn: resolvedStTopK, bvh8: resolvedBvhTopK >= 4; grid-hash is exact and stops at the cap).
        // Size for the larger regardless of the starting backend so a later backend
        // switch can't overflow; callers read the result via maxVtPairs / maxEePairs.
        let stK = normalizedConfig.resolvedStTopK
        // A full fan needs eight incident edges. Count once per topology.
        self.stFanRecovery = {
            guard stK == 8 else { return false }
            var degree = [UInt8](repeating: 0, count: v)
            for endpoint in mesh.edges {
                let i = Int(endpoint)
                degree[i] += 1
                if degree[i] == 8 { return true }
            }
            return false
        }()
        let topK = UInt32(max(normalizedConfig.resolvedBvhTopK, max(stK, normalizedConfig.resolvedSignedTopK)))
        self.maxVtPairs = Int(fcd_core_resolve_max_pairs(UInt32(v), UInt32(max(0, normalizedConfig.maxVtPairs)), topK))
        self.maxEePairs = Int(fcd_core_resolve_max_pairs(UInt32(e), UInt32(max(0, normalizedConfig.maxEePairs)), topK))
        // A fast swept frame can return two disjoint Top-K lists. The engine owns
        // these buffers; raw callers continue to copy at most their published limits.
        let sweptK = normalizedConfig.bvhStride > 1 ? 2 * normalizedConfig.resolvedBvhTopK : 0
        resultVtCapacity = normalizedConfig.maxVtPairs > 0 ? maxVtPairs : max(maxVtPairs, v * sweptK)
        resultEeCapacity = normalizedConfig.maxEePairs > 0 ? maxEePairs : max(maxEePairs, e * sweptK)

        pipelines = try CollisionPipelines.load(
            device: device, topK: normalizedConfig.resolvedBvhTopK, stTopK: stK,
            swept: normalizedConfig.bvhStride > 1, bodyFilter: bodyFilter
        )

        // ST-kNN hash table size; its buffers are built with the ST-kNN workspace.
        let hb = fcd_core_choose_hash_buckets(UInt32(f), UInt32(e))
        self.hashBuckets = hb

        stU.vertexCount = UInt32(v)
        stU.faceCount = UInt32(f)
        stU.edgeCount = UInt32(e)
        stU.maxVtPairs = UInt32(maxVtPairs)
        stU.maxEePairs = UInt32(maxEePairs)
        stU.hashBuckets = hb
        stU.hashMask = hb - 1
        stU.queryRadius = qR
        stU.invHashCell = fcd_core_compute_st_inv_hash_cell(qR, mesh.avgEdgeLen)

        // BVH8 layout (shared C++17 core)
        var fBvh8 = FcdBvh8Params()
        var eBvh8 = FcdBvh8Params()
        var fTotalNodes: UInt32 = 1
        var eTotalNodes: UInt32 = 1
        fcd_core_build_bvh8_layout(UInt32(f), UInt32(v), UInt32(maxVtPairs), qR, &fBvh8, &fTotalNodes)
        fcd_core_build_bvh8_layout(UInt32(e), UInt32(v), UInt32(maxEePairs), qR, &eBvh8, &eTotalNodes)
        self.bvh8FaceU = fBvh8
        self.bvh8EdgeU = eBvh8
        self.bvh8FaceTotalNodes = fTotalNodes
        self.bvh8EdgeTotalNodes = eTotalNodes

        bufBvh8FastFlag = Self.makeZeroBuf(device, 16)

        // GridHash parameters (buffers allocated lazily on first .gridHash use)
        let gridHB: UInt32 = (max(f, e) <= 8192) ? 16384 : 65536
        self.gridBuckets = gridHB
        let gridBlocks = Int(gridHB) / 256

        gridU.vertexCount = UInt32(v)
        gridU.faceCount = UInt32(f)
        gridU.edgeCount = UInt32(e)
        gridU.maxVtPairs = UInt32(maxVtPairs)
        gridU.maxEePairs = UInt32(maxEePairs)
        gridU.hashBuckets = gridHB
        gridU.hashMask = gridHB - 1
        gridU.numBlocks = UInt32(gridBlocks)
        let maxHEF = 0.75 * mesh.avgEdgeLen
        let maxHEE = 0.65 * mesh.avgEdgeLen
        let cF = qR + maxHEF
        let cE = qR + 2.0 * maxHEE
        gridU.invCellF = 1.0 / cF
        gridU.invCellE = 1.0 / cE
        gridU.queryRadiusSq = qR * qR
        gridU.queryRadius = qR
        gridU.maxHalfExtentF = maxHEF
        gridU.maxHalfExtentE = maxHEE
        gridU.cellSizeF = cF
        gridU.cellSizeE = cE

        // Build everything the selected backend binds in setup (BVH construction included). Another
        // backend allocates its buffers on its first step after a switch and keeps them afterwards.
        if config.backend == .bvh8 { _ = bufVertAdj8; _ = bvh8Buffers }
        if config.backend == .stKnn { _ = ensureStKnn(sharing: stTopology); _ = stGeoBuffers }
        if config.backend == .gridHash { _ = (bufFaces, bufEdges, bufVertAdj8); _ = gridHashBuffers }
        if config.backend == .signedTransport ||
            (config.backend == .stKnn && config.stDiscovery != .hash) {
            try prepareSignedTransport()
        }
        if config.backend == .meshletKnn { _ = try ensureMeshletKnn(queryRadius: config.queryRadius) }
    }

    private func ensureStKnn(sharing source: StKnnWorkspace? = nil) -> StKnnWorkspace {
        if let existing = stKnn { return existing }
        let built = StKnnWorkspace(
            device: device, mesh: mesh, bodyIds: bodyIds, topK: pipelines.stTopK, hashBuckets: hashBuckets,
            faces: { bufFaces }, edges: { bufEdges }, vertAdj8: { bufVertAdj8 }, sharing: source
        )
        stKnn = built
        return built
    }

    private func buildStInverse(_ st: StKnnWorkspace) throws -> MTLBuffer {
        let bytes = max(16, (mesh.vertexCount + mesh.faceCount + mesh.edgeCount) * 4)
        guard bytes <= device.maxBufferLength,
              let inverse = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw SignedTransportError.allocationFailed
        }
        var dst = inverse.contents().assumingMemoryBound(to: UInt32.self)
        for (perm, count) in [(st.vertPerm, mesh.vertexCount), (st.facePerm, mesh.faceCount),
                              (st.edgePerm, mesh.edgeCount)] {
            let ids = perm?.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0..<count { dst[Int(ids?[i] ?? UInt32(i))] = UInt32(i) }
            dst += count
        }
        return inverse
    }

    /// Optional preflight for a runtime backend switch. Throws on setup failure,
    /// leaving the active backend and its buffers intact. Construction preflights
    /// standalone Signed Transport and STNC Signed Transport discovery options.
    public func prepareSignedTransport() throws {
        if config.backend == .stKnn && config.stDiscovery == .signedTransport {
            if signedDiscovery == nil || signedDiscovery!.workspace.topK != pipelines.stTopK {
                let st = ensureStKnn()
                let workspace = try SignedTransportWorkspace(device: device, mesh: mesh,
                    bodyIds: bodyIds, bodyFilter: pipelines.bodyFilter,
                    topK: pipelines.stTopK, mode: .fastDiscovery)
                let inverse = try signedExact?.inverse ?? buildStInverse(st)
                signedDiscovery = (workspace, inverse)
            }
            return
        }
        if config.backend == .stKnn && config.stDiscovery == .signedTransportExact {
            if signedExact == nil || signedExact!.workspace.topK != pipelines.stTopK {
                let st = ensureStKnn()
                let workspace = try SignedTransportWorkspace(device: device, mesh: mesh,
                    bodyIds: bodyIds, bodyFilter: pipelines.bodyFilter,
                    topK: pipelines.stTopK, mode: .exactDiscovery)
                let inverse = try signedDiscovery?.inverse ?? buildStInverse(st)
                signedExact = (workspace, inverse)
            }
            return
        }
        let wantK = config.resolvedSignedTopK
        if signedTransport == nil || signedTransport!.topK != wantK {
            signedTransport = try SignedTransportWorkspace(device: device, mesh: mesh,
                bodyIds: bodyIds, bodyFilter: pipelines.bodyFilter,
                topK: wantK, mode: .standalone)
        }
        try signedTransport?.setReuse(config.signedTransportReuse)
    }

    /// Edge samples and cluster extents are sized for the build radius, so a smaller radius rebuilds;
    /// a larger one restarts temporal reuse with a full discovery step.
    private func ensureMeshletKnn(queryRadius: Float) throws -> MeshletKnn {
        let wantSpatial = config.meshletSpatialDiscovery && (pipelines.stTopK == 4 || pipelines.stTopK == 8)
        let wantHigh = config.meshletHighRecall || wantSpatial
        if let existing = meshletKnn, queryRadius >= existing.builtRadius,
           existing.builtHighRecall == wantHigh, existing.builtSpatial == wantSpatial {
            if queryRadius != existing.lastRadius { existing.reset() }
            return existing
        }
        let built = try MeshletKnn(
            device: device, mesh: mesh, queryRadius: queryRadius, highRecall: wantHigh, spatial: wantSpatial,
            topK: pipelines.stTopK, bodyIds: bodyIds, bodyFilter: pipelines.bodyFilter
        )
        meshletKnn = built
        return built
    }

    #if DEBUG
    // Match the CUDA regression's history with discovery disabled. A synchronous
    // detect after this reset reads A and retries the older tail in B.
    internal func seedStEdgeHistoryForTesting(previous: [UInt32], older: [UInt32]) {
        let st = ensureStKnn()
        precondition(config.backend == .stKnn && config.hashStride == 0 && pipelines.stTopK == 8 && !st.remap)
        reset()
        for (ids, buffer) in [(previous, st.eeCandA), (older, st.eeCandB)] {
            precondition(ids.count == mesh.edgeCount * 8 && !ids.isEmpty)
            precondition(ids.allSatisfy { $0 == UInt32.max || Int($0) < mesh.edgeCount })
            ids.withUnsafeBytes { bytes in
                buffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
            }
        }
        stDetectCount = 2
    }

    // Seed the VT histories so that the next detection is step 2. Other state stays as the last detection left it.
    internal func seedStVertexHistoryForTesting(previous: [UInt32], older: [UInt32]) {
        let st = ensureStKnn()
        precondition(config.backend == .stKnn && pipelines.stTopK == 8 && !st.remap)
        for (ids, buffer) in [(previous, st.vtCandA), (older, st.vtCandB)] {
            precondition(ids.count == mesh.vertexCount * 8 && !ids.isEmpty)
            precondition(ids.allSatisfy { $0 == UInt32.max || Int($0) < mesh.faceCount })
            ids.withUnsafeBytes { bytes in
                buffer.contents().copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
            }
        }
        stDetectCount = 2
    }
    #endif

    /// Reset temporal candidate caches (call on simulation reset / teleport).
    public func reset() {
        lastFoundVtCount = 0
        lastFoundEeCount = 0
        // An ST-kNN workspace that does not exist yet starts in this state when it is built.
        stKnn?.reset()
        signedTransport?.reset()
        memset(bufBvh8FastFlag.contents(), 0, 16)
        if config.backend == .bvh8 { bvh8Buffers.resetWarmStart() }
        if config.backend == .gridHash { gridHashBuffers.resetWarmStart() }
        stHashStateMayBeSet = false
        lastStRadius = 0
        meshletKnn?.reset()
        stepCounter = 0
        stDetectCount = 0
        bvhDetectCount = 0
        lastBvhDetectStep = 0
        lastBvhEvalStep = 0
        lastBvhRadius = 0
        lastBvhHighMode = false
        lastBvhOutIds.removeAll(keepingCapacity: true)
        lastBvhMaxVt = 0
        lastBvhMaxEe = 0
        meshletDetectCount = 0
        lastMeshletDetectStep = 0
    }

    /// Zero-copy GPU encoding directly into the caller's `MTLComputeCommandEncoder`.
    /// `counters` must hold `atomic_uint[0] = vtCount`, `atomic_uint[1] = eeCount`.
    /// Returns `false` when nothing was encoded (a skipped `bvhStride` step): the pair
    /// buffers and `counters` still hold the previous detection's results.
    @discardableResult
    public func encodeDetect(
        encoder enc: MTLComputeCommandEncoder,
        positions bufPos: MTLBuffer,
        queryRadius: Float? = nil,
        vtPairV: MTLBuffer,
        vtPairF: MTLBuffer,
        eePair0: MTLBuffer,
        eePair1: MTLBuffer,
        counters: MTLBuffer,
        maxVtPairs overrideMaxVt: Int? = nil,
        maxEePairs overrideMaxEe: Int? = nil,
        preserveCounters: Bool = false
    ) -> Bool {
        let v = mesh.vertexCount
        let f = mesh.faceCount
        let e = mesh.edgeCount
        let qR = (queryRadius ?? 0) > 0 ? queryRadius! : config.queryRadius
        let swept = config.backend == .bvh8 && config.bvhStride > 1
        // A Metal buffer describes its own capacity. Use spare room for the second
        // pose without increasing writes into a caller's original allocation.
        let vtCapacity = swept ? min(resultVtCapacity, min(vtPairV.length, vtPairF.length) / 4) : maxVtPairs
        let eeCapacity = swept ? min(resultEeCapacity, min(eePair0.length, eePair1.length) / 4) : maxEePairs
        if config.backend == .signedTransport {
            // As for meshletKnn, lazy setup after a switch must succeed on this
            // nonthrowing path. Clients can preflight via prepareSignedTransport().
            if signedTransport?.reuseEnabled != config.signedTransportReuse {
                do { try prepareSignedTransport() }
                catch { preconditionFailure("Signed Transport unavailable: \(error)") }
            }
            signedTransport!.encodeDetect(
                encoder: enc, positions: bufPos, queryRadius: qR,
                vtPairV: vtPairV, vtPairF: vtPairF, eePair0: eePair0, eePair1: eePair1,
                counters: counters, maxVtPairs: overrideMaxVt ?? vtCapacity,
                maxEePairs: overrideMaxEe ?? eeCapacity, preserveCounters: preserveCounters)
            stepCounter &+= 1
            return true
        }

        let maxVt = UInt32(overrideMaxVt ?? vtCapacity)
        let maxEe = UInt32(overrideMaxEe ?? eeCapacity)

        if config.backend == .meshletKnn {
            let step = stepCounter
            stepCounter &+= 1
            let mk = try! ensureMeshletKnn(queryRadius: qR)
            if meshletDetectCount > 0 && step &- lastMeshletDetectStep != 1 {
                mk.reset()
            }
            meshletDetectCount &+= 1
            lastMeshletDetectStep = step
            mk.encodeDetect(
                encoder: enc, positions: bufPos, queryRadius: qR,
                vtPairV: vtPairV, vtPairF: vtPairF, eePair0: eePair0, eePair1: eePair1,
                counters: counters, maxVtPairs: maxVt, maxEePairs: maxEe,
                preserveCounters: preserveCounters
            )
            return true
        }

        if config.backend == .bvh8 {
            let stride = max(1, config.bvhStride)
            let highMode = config.bvhHighRecall && stride > 1
            if highMode != lastBvhHighMode {
                bvhDetectCount = 0
                lastBvhHighMode = highMode
            }
            let curOutIds: [ObjectIdentifier] = [
                ObjectIdentifier(vtPairV), ObjectIdentifier(vtPairF),
                ObjectIdentifier(eePair0), ObjectIdentifier(eePair1),
                ObjectIdentifier(counters)
            ]
            let outChanged = lastBvhOutIds != curOutIds || maxVt > lastBvhMaxVt || maxEe > lastBvhMaxEe
            if highMode && (outChanged || preserveCounters) {
                bvhDetectCount = 0
            }
            if preserveCounters {
                // Accumulating into caller-prefixed buffers leaves offset entries in place;
                // never reuse those buffers as standalone cached output on a subsequent step.
                lastBvhOutIds = []
                lastBvhMaxVt = 0
                lastBvhMaxEe = 0
            } else {
                lastBvhOutIds = curOutIds
                lastBvhMaxVt = maxVt
                lastBvhMaxEe = maxEe
            }

            let step = stepCounter
            let bvh = bvh8Buffers
            let pipelines = (stride > 1) == self.pipelines.swept ? self.pipelines : otherSweepPipelines
            let fTg = (f + 511) / 512
            let eTg = (e + 511) / 512
            let vTg = (v + 511) / 512
            let qTgSize = 128
            var vtTgCount = UInt32((v + qTgSize - 1) / qTgSize)
            let eeTgCount = (e + qTgSize - 1) / qTgSize
            let psoQuery = qR < FCD_BVH8_BOX_TEST_RADIUS ? pipelines.psoBvh8QueryBothBox : pipelines.psoBvh8QueryBoth

            var bvhPingIdx: UInt32 = 0
            var runCflPass: Int32 = 0
            var isOddCflStep: Int32 = 0
            if highMode {
                _ = fcd_core_prepare_bvh8_high_step(
                    &stepCounter, &bvhDetectCount, &lastBvhDetectStep, &lastBvhEvalStep, &lastBvhRadius,
                    UInt32(stride), qR, maxVt, maxEe,
                    &bvh8FaceU, &bvh8EdgeU, &bvhPingIdx, &runCflPass, &isOddCflStep
                )
            } else {
                // Extrapolate from the previous BVH8 detection only when it ran exactly one stride ago.
                // After a detour through another backend its saved positions are many steps old,
                // so this detection starts cold like the first one.
                if (Int(step) % stride) == 0 && bvhDetectCount > 0 && step &- lastBvhDetectStep != UInt32(stride) {
                    bvhDetectCount = 0
                }
                guard fcd_core_prepare_bvh8_step(
                    &stepCounter, &bvhDetectCount, UInt32(stride), qR, maxVt, maxEe,
                    &bvh8FaceU, &bvh8EdgeU, &bvhPingIdx, &runCflPass
                ) != 0 else {
                    return false
                }
                lastBvhDetectStep = step
                lastBvhEvalStep = step
                lastBvhRadius = qR
            }

            if isOddCflStep != 0 {
                // Reuse step under Tier-2 high-recall BVH8: check max_v ||pos - predPos4|| > 0.25r on GPU
                // and conditionally refresh at the current pose via indirect dispatches (0 host sync).
                enc.setComputePipelineState(pipelines.psoBvh8CheckPredCfl)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                enc.setBuffer(bufPos, offset: 0, index: 1)
                enc.setBuffer(bvh.predPos4, offset: 0, index: 2)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: max(1, (v + 255) / 256), height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                var upperPasses = [(useAAsInput: Bool, params: FcdBvh8UpperParams, tgCount: Int)]()
                var startLvl: UInt32 = 3
                var useAAsInput = true
                var up = FcdBvh8UpperParams()
                var totalUpperTgs: UInt32 = 0
                while fcd_core_bvh8_upper_step(&bvh8FaceU, &bvh8EdgeU, startLvl, &up, &totalUpperTgs) != 0 {
                    upperPasses.append((useAAsInput: useAAsInput, params: up, tgCount: Int(totalUpperTgs)))
                    startLvl += 3
                    useAAsInput.toggle()
                }

                var cflU = Bvh8CflIndirectParams(
                    bottomTg: UInt32(fTg + eTg + vTg),
                    upper0Tg: upperPasses.count > 0 ? UInt32(upperPasses[0].tgCount) : 0,
                    upper1Tg: upperPasses.count > 1 ? UInt32(upperPasses[1].tgCount) : 0,
                    queryTg: vtTgCount + UInt32(eeTgCount)
                )
                enc.setComputePipelineState(pipelines.psoBvh8PrepareCflIndirect)
                enc.setBytes(&cflU, length: MemoryLayout<Bvh8CflIndirectParams>.stride, index: 0)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 1)
                enc.setBuffer(bvh.indirectArgs, offset: 0, index: 2)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                // Keep pos4A / pos4B untouched so the next scheduled even step still extrapolates across a full stride.
                // Bind distinct dummyPos4 at index 9 with FCD_BVH8_REFIT_SKIP_POS4 (zero buffer aliasing under MSL §5.2).
                var oddRefitFlags: UInt32 = UInt32(FCD_BVH8_REFIT_SKIP_POS4)
                    | (preserveCounters ? UInt32(FCD_BVH8_REFIT_PRESERVE_COUNTERS) : 0)
                enc.setComputePipelineState(pipelines.psoBvh8RefitBothBottom)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                enc.setBuffer(bufPos, offset: 0, index: 2)
                enc.setBuffer(bvh.faceVerts, offset: 0, index: 3)
                enc.setBuffer(bvh.edgeVerts, offset: 0, index: 4)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                enc.setBuffer(bvh.faceScratchA, offset: 0, index: 7)
                enc.setBuffer(bvh.edgeScratchA, offset: 0, index: 8)
                enc.setBuffer(bvh.dummyPos4, offset: 0, index: 9)
                enc.setBuffer(counters, offset: 0, index: 10)
                enc.setBuffer(bvh.pos4A, offset: 0, index: 11)
                enc.setBuffer(bvh.predPos4, offset: 0, index: 12)
                enc.setBuffer(bufBvh8FastFlag, offset: 8, index: 13)
                enc.setBytes(&oddRefitFlags, length: 4, index: 14)
                enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: 0,
                                         threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                for (pIdx, passInfo) in upperPasses.prefix(2).enumerated() {
                    var up = passInfo.params
                    let inA = passInfo.useAAsInput
                    enc.setComputePipelineState(pipelines.psoBvh8RefitBothUpper)
                    enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                    enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                    enc.setBytes(&up, length: MemoryLayout<FcdBvh8UpperParams>.stride, index: 2)
                    enc.setBuffer(inA ? bvh.faceScratchA : bvh.faceScratchB, offset: 0, index: 3)
                    enc.setBuffer(inA ? bvh.edgeScratchA : bvh.edgeScratchB, offset: 0, index: 4)
                    enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                    enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                    enc.setBuffer(inA ? bvh.faceScratchB : bvh.faceScratchA, offset: 0, index: 7)
                    enc.setBuffer(inA ? bvh.edgeScratchB : bvh.edgeScratchA, offset: 0, index: 8)
                    enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: (pIdx + 1) * 16,
                                             threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                    enc.memoryBarrier(scope: .buffers)
                }

                enc.setComputePipelineState(psoQuery)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                enc.setBytes(&vtTgCount, length: 4, index: 2)
                enc.setBuffer(bvh.predPos4, offset: 0, index: 3)
                enc.setBuffer(bvh.vertOrder, offset: 0, index: 4)
                enc.setBuffer(bvh.faceVerts, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeVerts, offset: 0, index: 6)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 7)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 8)
                enc.setBuffer(counters, offset: 0, index: 9)
                enc.setBuffer(vtPairV, offset: 0, index: 10)
                enc.setBuffer(vtPairF, offset: 0, index: 11)
                enc.setBuffer(eePair0, offset: 0, index: 12)
                enc.setBuffer(eePair1, offset: 0, index: 13)
                enc.setBuffer(bufVertAdj8, offset: 0, index: 14)
                enc.setBuffer(bvh.edgeChildMaxIDs, offset: 0, index: 15)
                enc.setBuffer(bvh.prevVt, offset: 0, index: 16)
                enc.setBuffer(bvh.prevEe, offset: 0, index: 17)
                var warmStart: UInt32 = 1
                enc.setBytes(&warmStart, length: 4, index: 18)
                enc.setBuffer(bvh.dummySweptRanges, offset: 0, index: 19)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 20)
                enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: 48,
                                         threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))
                return true
            }

            let ping = (bvhPingIdx == 0)
            let curPos4 = ping ? bvh.pos4A : bvh.pos4B
            let prevPos4 = ping ? bvh.pos4B : bvh.pos4A
            let fastFlagOffset = (runCflPass != 0) ? 0 : 8
            var refitFlags: UInt32 = (preserveCounters ? UInt32(FCD_BVH8_REFIT_PRESERVE_COUNTERS) : 0)
                | (highMode ? UInt32(FCD_BVH8_REFIT_FULL_LOOKAHEAD) : 0)

            enc.setComputePipelineState(pipelines.psoBvh8RefitBothBottom)
            enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
            enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
            enc.setBuffer(bufPos, offset: 0, index: 2)
            enc.setBuffer(bvh.faceVerts, offset: 0, index: 3)
            enc.setBuffer(bvh.edgeVerts, offset: 0, index: 4)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
            enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
            enc.setBuffer(bvh.faceScratchA, offset: 0, index: 7)
            enc.setBuffer(bvh.edgeScratchA, offset: 0, index: 8)
            enc.setBuffer(curPos4, offset: 0, index: 9)
            enc.setBuffer(counters, offset: 0, index: 10)
            enc.setBuffer(prevPos4, offset: 0, index: 11)
            enc.setBuffer(bvh.predPos4, offset: 0, index: 12)
            enc.setBuffer(bufBvh8FastFlag, offset: fastFlagOffset, index: 13)
            enc.setBytes(&refitFlags, length: 4, index: 14)
            enc.dispatchThreadgroups(MTLSize(width: fTg + eTg + vTg, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            var upperPasses = [(useAAsInput: Bool, params: FcdBvh8UpperParams, tgCount: Int)]()
            var startLvl: UInt32 = 3
            var useAAsInput = true
            var up = FcdBvh8UpperParams()
            var totalUpperTgs: UInt32 = 0
            while fcd_core_bvh8_upper_step(&bvh8FaceU, &bvh8EdgeU, startLvl, &up, &totalUpperTgs) != 0 {
                upperPasses.append((useAAsInput: useAAsInput, params: up, tgCount: Int(totalUpperTgs)))
                enc.setComputePipelineState(pipelines.psoBvh8RefitBothUpper)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                enc.setBytes(&up, length: MemoryLayout<FcdBvh8UpperParams>.stride, index: 2)
                enc.setBuffer(useAAsInput ? bvh.faceScratchA : bvh.faceScratchB, offset: 0, index: 3)
                enc.setBuffer(useAAsInput ? bvh.edgeScratchA : bvh.edgeScratchB, offset: 0, index: 4)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                enc.setBuffer(useAAsInput ? bvh.faceScratchB : bvh.faceScratchA, offset: 0, index: 7)
                enc.setBuffer(useAAsInput ? bvh.edgeScratchB : bvh.edgeScratchA, offset: 0, index: 8)
                enc.dispatchThreadgroups(MTLSize(width: Int(totalUpperTgs), height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                startLvl += 3
                useAAsInput.toggle()
            }

            let sweptRanges = (runCflPass != 0 && bvh8FaceU.predictScale > 0) ? bvh8SweptRanges : bvh.dummySweptRanges
            enc.setComputePipelineState(psoQuery)
            enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
            enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
            enc.setBytes(&vtTgCount, length: 4, index: 2)
            enc.setBuffer(stride > 1 ? bvh.predPos4 : curPos4, offset: 0, index: 3)
            enc.setBuffer(bvh.vertOrder, offset: 0, index: 4)
            enc.setBuffer(bvh.faceVerts, offset: 0, index: 5)
            enc.setBuffer(bvh.edgeVerts, offset: 0, index: 6)
            enc.setBuffer(bvh.faceNodes, offset: 0, index: 7)
            enc.setBuffer(bvh.edgeNodes, offset: 0, index: 8)
            enc.setBuffer(counters, offset: 0, index: 9)
            enc.setBuffer(vtPairV, offset: 0, index: 10)
            enc.setBuffer(vtPairF, offset: 0, index: 11)
            enc.setBuffer(eePair0, offset: 0, index: 12)
            enc.setBuffer(eePair1, offset: 0, index: 13)
            enc.setBuffer(bufVertAdj8, offset: 0, index: 14)
            enc.setBuffer(bvh.edgeChildMaxIDs, offset: 0, index: 15)
            enc.setBuffer(bvh.prevVt, offset: 0, index: 16)
            enc.setBuffer(bvh.prevEe, offset: 0, index: 17)
            var warmStart: UInt32 = 1
            enc.setBytes(&warmStart, length: 4, index: 18)
            enc.setBuffer(sweptRanges, offset: 0, index: 19)
            enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 20)
            enc.dispatchThreadgroups(MTLSize(width: Int(vtTgCount) + eeTgCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))

            if runCflPass != 0 {
                enc.memoryBarrier(scope: .buffers)
                var cflU = Bvh8CflIndirectParams(
                    bottomTg: UInt32(fTg + eTg + vTg),
                    upper0Tg: upperPasses.count > 0 ? UInt32(upperPasses[0].tgCount) : 0,
                    upper1Tg: upperPasses.count > 1 ? UInt32(upperPasses[1].tgCount) : 0,
                    queryTg: vtTgCount + UInt32(eeTgCount)
                )
                enc.setComputePipelineState(pipelines.psoBvh8PrepareCflIndirect)
                enc.setBytes(&cflU, length: MemoryLayout<Bvh8CflIndirectParams>.stride, index: 0)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 1)
                enc.setBuffer(bvh.indirectArgs, offset: 0, index: 2)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                let secondScale = highMode ? Float(FCD_BVH8_SECOND_PASS_CURRENT_POSE) : (-2.0 * bvh8FaceU.predictScale)
                bvh8FaceU.predictScale = secondScale
                bvh8EdgeU.predictScale = secondScale
                var secondRefitFlags: UInt32 = UInt32(FCD_BVH8_REFIT_SKIP_POS4)
                enc.setComputePipelineState(pipelines.psoBvh8RefitBothBottom)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                enc.setBuffer(bufPos, offset: 0, index: 2)
                enc.setBuffer(bvh.faceVerts, offset: 0, index: 3)
                enc.setBuffer(bvh.edgeVerts, offset: 0, index: 4)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                enc.setBuffer(bvh.faceScratchA, offset: 0, index: 7)
                enc.setBuffer(bvh.edgeScratchA, offset: 0, index: 8)
                enc.setBuffer(curPos4, offset: 0, index: 9)
                enc.setBuffer(counters, offset: 0, index: 10)
                enc.setBuffer(prevPos4, offset: 0, index: 11)
                enc.setBuffer(bvh.predPos4, offset: 0, index: 12)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 13)
                enc.setBytes(&secondRefitFlags, length: 4, index: 14)
                enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: 0,
                                         threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)

                for (pIdx, passInfo) in upperPasses.prefix(2).enumerated() {
                    var up = passInfo.params
                    let inA = passInfo.useAAsInput
                    enc.setComputePipelineState(pipelines.psoBvh8RefitBothUpper)
                    enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                    enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                    enc.setBytes(&up, length: MemoryLayout<FcdBvh8UpperParams>.stride, index: 2)
                    enc.setBuffer(inA ? bvh.faceScratchA : bvh.faceScratchB, offset: 0, index: 3)
                    enc.setBuffer(inA ? bvh.edgeScratchA : bvh.edgeScratchB, offset: 0, index: 4)
                    enc.setBuffer(bvh.faceNodes, offset: 0, index: 5)
                    enc.setBuffer(bvh.edgeNodes, offset: 0, index: 6)
                    enc.setBuffer(inA ? bvh.faceScratchB : bvh.faceScratchA, offset: 0, index: 7)
                    enc.setBuffer(inA ? bvh.edgeScratchB : bvh.edgeScratchA, offset: 0, index: 8)
                    enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: (pIdx + 1) * 16,
                                             threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                    enc.memoryBarrier(scope: .buffers)
                }

                enc.setComputePipelineState(psoQuery)
                enc.setBytes(&bvh8FaceU, length: MemoryLayout<FcdBvh8Params>.stride, index: 0)
                enc.setBytes(&bvh8EdgeU, length: MemoryLayout<FcdBvh8Params>.stride, index: 1)
                enc.setBytes(&vtTgCount, length: 4, index: 2)
                enc.setBuffer(highMode ? curPos4 : bvh.predPos4, offset: 0, index: 3)
                enc.setBuffer(bvh.vertOrder, offset: 0, index: 4)
                enc.setBuffer(bvh.faceVerts, offset: 0, index: 5)
                enc.setBuffer(bvh.edgeVerts, offset: 0, index: 6)
                enc.setBuffer(bvh.faceNodes, offset: 0, index: 7)
                enc.setBuffer(bvh.edgeNodes, offset: 0, index: 8)
                enc.setBuffer(counters, offset: 0, index: 9)
                enc.setBuffer(vtPairV, offset: 0, index: 10)
                enc.setBuffer(vtPairF, offset: 0, index: 11)
                enc.setBuffer(eePair0, offset: 0, index: 12)
                enc.setBuffer(eePair1, offset: 0, index: 13)
                enc.setBuffer(bufVertAdj8, offset: 0, index: 14)
                enc.setBuffer(bvh.edgeChildMaxIDs, offset: 0, index: 15)
                // The corrective CFL pass searches at the full radius, as in cuda/src/bvh8.cu.
                enc.setBuffer(bvh.prevVt, offset: 0, index: 16)
                enc.setBuffer(bvh.prevEe, offset: 0, index: 17)
                var noWarmStart: UInt32 = 0
                enc.setBytes(&noWarmStart, length: 4, index: 18)
                enc.setBuffer(sweptRanges, offset: 0, index: 19)
                enc.setBuffer(bufBvh8FastFlag, offset: 0, index: 20)
                enc.dispatchThreadgroups(indirectBuffer: bvh.indirectArgs, indirectBufferOffset: 48,
                                         threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))
            }
            return true
        }

        if config.backend == .gridHash {
            stepCounter &+= 1
            let gh = gridHashBuffers
            let gridHB = Int(gridBuckets)
            let gridBlocks = Int(gridU.numBlocks)
            gridU.maxVtPairs = maxVt
            gridU.maxEePairs = maxEe
            let maxHEF = 0.75 * mesh.avgEdgeLen
            let maxHEE = 0.65 * mesh.avgEdgeLen
            let cF = qR + maxHEF
            let cE = qR + 2.0 * maxHEE
            gridU.invCellF = 1.0 / cF
            gridU.invCellE = 1.0 / cE
            gridU.queryRadiusSq = qR * qR
            gridU.queryRadius = qR
            gridU.faceEntryCap = gh.faceEntryCap
            gridU.edgeEntryCap = gh.edgeEntryCap
            gridU.maxHalfExtentF = maxHEF
            gridU.maxHalfExtentE = maxHEE
            gridU.cellSizeF = cF
            gridU.cellSizeE = cE

            // 1. Clear counts, output counters & overflow counters
            enc.setComputePipelineState(pipelines.psoGridClear)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(gh.faceCount, offset: 0, index: 1)
            enc.setBuffer(gh.edgeCount, offset: 0, index: 2)
            enc.setBuffer(counters, offset: 0, index: 3)
            enc.setBuffer(gh.overflowCnt, offset: 0, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (gridHB + 255) / 256, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 2. Compute AABBs & multi-cell hash counts (giant primitives routed to overflow list)
            enc.setComputePipelineState(pipelines.psoGridCountPrims)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufPos, offset: 0, index: 1)
            enc.setBuffer(bufFaces, offset: 0, index: 2)
            enc.setBuffer(bufEdges, offset: 0, index: 3)
            enc.setBuffer(gh.faceBoxes, offset: 0, index: 4)
            enc.setBuffer(gh.edgeBoxes, offset: 0, index: 5)
            enc.setBuffer(gh.faceCount, offset: 0, index: 6)
            enc.setBuffer(gh.edgeCount, offset: 0, index: 7)
            enc.setBuffer(gh.overflowCnt, offset: 0, index: 8)
            enc.setBuffer(gh.faceOverflow, offset: 0, index: 9)
            enc.setBuffer(gh.edgeOverflow, offset: 0, index: 10)
            enc.dispatchThreadgroups(MTLSize(width: max(1, (f + e + 255) / 256), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 3. Per-block 256-wide SIMD prefix scan (faces + edges)
            enc.setComputePipelineState(pipelines.psoGridScanBlocks)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(gh.faceCount, offset: 0, index: 1)
            enc.setBuffer(gh.edgeCount, offset: 0, index: 2)
            enc.setBuffer(gh.faceOffset, offset: 0, index: 3)
            enc.setBuffer(gh.edgeOffset, offset: 0, index: 4)
            enc.setBuffer(gh.faceBlockSums, offset: 0, index: 5)
            enc.setBuffer(gh.edgeBlockSums, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: gridBlocks * 2, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 4. Scan block sums (1 TG per array)
            enc.setComputePipelineState(pipelines.psoGridScanBlockSums)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(gh.faceBlockSums, offset: 0, index: 1)
            enc.setBuffer(gh.edgeBlockSums, offset: 0, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: 2, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 5. Add block sums to offsets & initialize cursors
            enc.setComputePipelineState(pipelines.psoGridAddInitCursor)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(gh.faceOffset, offset: 0, index: 1)
            enc.setBuffer(gh.edgeOffset, offset: 0, index: 2)
            enc.setBuffer(gh.faceBlockSums, offset: 0, index: 3)
            enc.setBuffer(gh.edgeBlockSums, offset: 0, index: 4)
            enc.setBuffer(gh.faceCursor, offset: 0, index: 5)
            enc.setBuffer(gh.edgeCursor, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: gridBlocks, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 6. Scatter packed FP32 AABB + cellTag records into sorted bucket arrays
            enc.setComputePipelineState(pipelines.psoGridScatterPrims)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(gh.faceBoxes, offset: 0, index: 1)
            enc.setBuffer(gh.edgeBoxes, offset: 0, index: 2)
            enc.setBuffer(gh.faceCursor, offset: 0, index: 3)
            enc.setBuffer(gh.edgeCursor, offset: 0, index: 4)
            enc.setBuffer(gh.faceSorted, offset: 0, index: 5)
            enc.setBuffer(gh.edgeSorted, offset: 0, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: max(1, (f + e + 255) / 256), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            // 7. Fused temporal-warm-started, dynamic-radius Aaltonen-flattened VT + EE query
            let qTgSize = 128
            let vtTgCount = (v + qTgSize - 1) / qTgSize
            let eeTgCount = (e + qTgSize - 1) / qTgSize
            enc.setComputePipelineState(pipelines.psoGridQueryBoth)
            enc.setBytes(&gridU, length: MemoryLayout<GridHashParams>.stride, index: 0)
            enc.setBuffer(bufPos, offset: 0, index: 1)
            enc.setBuffer(bufFaces, offset: 0, index: 2)
            enc.setBuffer(bufEdges, offset: 0, index: 3)
            enc.setBuffer(bufVertAdj8, offset: 0, index: 4)
            enc.setBuffer(gh.faceCount, offset: 0, index: 5)
            enc.setBuffer(gh.faceOffset, offset: 0, index: 6)
            enc.setBuffer(gh.faceSorted, offset: 0, index: 7)
            enc.setBuffer(gh.edgeCount, offset: 0, index: 8)
            enc.setBuffer(gh.edgeOffset, offset: 0, index: 9)
            enc.setBuffer(gh.edgeSorted, offset: 0, index: 10)
            enc.setBuffer(counters, offset: 0, index: 11)
            enc.setBuffer(vtPairV, offset: 0, index: 12)
            enc.setBuffer(vtPairF, offset: 0, index: 13)
            enc.setBuffer(eePair0, offset: 0, index: 14)
            enc.setBuffer(eePair1, offset: 0, index: 15)
            enc.setBuffer(gh.vertOrder, offset: 0, index: 16)
            enc.setBuffer(gh.edgeOrder, offset: 0, index: 17)
            enc.setBuffer(gh.overflowCnt, offset: 0, index: 18)
            enc.setBuffer(gh.faceOverflow, offset: 0, index: 19)
            enc.setBuffer(gh.edgeOverflow, offset: 0, index: 20)
            enc.setBuffer(gh.prevVt, offset: 0, index: 21)
            enc.setBuffer(gh.prevEe, offset: 0, index: 22)
            enc.dispatchThreadgroups(MTLSize(width: vtTgCount + eeTgCount, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: qTgSize, height: 1, depth: 1))
            return true
        }

        // STNC propagation with hash, Signed Transport Fast, or Signed Transport Exact discovery.
        let st = ensureStKnn()
        stepCounter &+= 1
        var pingIdx: UInt32 = 0
        var cflCheckInt: Int32 = 0
        fcd_core_prepare_st_step(
            &stDetectCount, UInt32(max(0, config.hashStride)),
            UInt32(v), UInt32(f), UInt32(e), hashBuckets,
            qR, mesh.avgEdgeLen, maxVt, maxEe,
            &stU, &pingIdx, &cflCheckInt
        )
        fcd_core_track_st_radius(&lastStRadius, &stU, &cflCheckInt)
        let signedFast = config.stDiscovery == .signedTransport
        let signedExactMode = config.stDiscovery == .signedTransportExact
        let signedAny = signedFast || signedExactMode
        let scheduled = (stU.doHash & FCD_ST_DO_HASH_MASK) != 0
        let doHashActive = scheduled && !signedAny
        if signedAny { stU.doHash &= ~FCD_ST_DO_HASH_MASK }
        if config.fastBudget {
            stU.doHash |= FCD_ST_FLAG_FAST_BUDGET
        } else if stFanRecovery {
            stU.doHash |= FCD_ST_FLAG_FAN_RECOVERY
        }
        if preserveCounters {
            stU.doHash |= FCD_ST_FLAG_PRESERVE_COUNTERS
        }
        if signedExactMode {
            stU.doHash |= FCD_ST_FLAG_NO_EMIT
        }
        if signedFast && pipelines.stTopK == 8 {
            stU.doHash |= FCD_ST_FLAG_SIGNED_REV8
        }
        let ping = (pingIdx == 0)
        let vtIn     = ping ? st.vtCandA : st.vtCandB
        let vtOut    = ping ? st.vtCandB : st.vtCandA
        let eeIn     = ping ? st.eeCandA : st.eeCandB
        let eeOut    = ping ? st.eeCandB : st.eeCandA
        let vtRevIn  = ping ? st.vtRevA : st.vtRevB
        let vtRevOut = ping ? st.vtRevB : st.vtRevA
        let eeRevIn  = ping ? st.eeRevA : st.eeRevB
        let eeRevOut = ping ? st.eeRevB : st.eeRevA

        let cflSlot = Int(stU.detectCount & 1)
        let activePos = st.pos ?? bufPos
        let cflPso = st.remap ? pipelines.psoStCflCheckRemap : pipelines.psoStCflCheck
        let cflRan = !doHashActive && !signedExactMode && cflCheckInt != 0
        var forgetBuild: UInt32 = 0

        if doHashActive {
            stHashStateMayBeSet = true
        } else if cflRan {
            enc.setComputePipelineState(cflPso)
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(bufPos, offset: 0, index: 1)
            enc.setBuffer(st.prevPos4, offset: 0, index: 2)
            enc.setBuffer(st.doHashFlag, offset: 0, index: 3)
            enc.setBuffer(counters, offset: 0, index: 4)
            enc.setBuffer(st.indirectArgs, offset: 0, index: 5)
            if let stPos = st.pos, let vertPerm = st.vertPerm {
                enc.setBuffer(stPos, offset: 0, index: 6)
                enc.setBuffer(vertPerm, offset: 0, index: 7)
            }
            enc.dispatchThreadgroups(MTLSize(width: max(1, (v + 255) / 256), height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
            stHashStateMayBeSet = true
        } else {
            forgetBuild = stHashStateMayBeSet ? 1 : 0
            stHashStateMayBeSet = false
        }

        if signedFast && (scheduled || cflRan) {
            if signedDiscovery == nil {
                do { try prepareSignedTransport() }
                catch { preconditionFailure("Signed Transport discovery unavailable: \(error)") }
            }
            let discovery = signedDiscovery!
            // Refresh writes all K fresh hits per owner into vtRevIn / eeRevIn, preserving
            // the K-wide candidate cache. A skipped indirect grid leaves prior reverse hints intact.
            discovery.workspace.encodeDiscovery(
                encoder: enc, positions: bufPos, queryRadius: qR, counters: counters,
                motionFlags: st.doHashFlag, motionSlot: cflRan ? cflSlot : nil,
                vtHints: vtRevIn, eeHints: eeRevIn, reference: st.prevPos4, inverse: discovery.inverse)
            forgetBuild = scheduled ? 2 : 1
            stHashStateMayBeSet = false
        }

        // Rewrite per-step geometry records, clear the inactive hash count buffer while filling the active one,
        // and gather Morton-remapped vertex positions on non-CFL steps (eliminating st_clear_hash dispatch).
        // gatherRemap is true only when st.remap && !cflRan (if cflRan, st_cfl_check already gathered into st.pos),
        // so kRemap gathers from bufPos via vertPerm with no double permutation.
        let geo = stGeoBuffers
        let gatherRemap = st.remap && !cflRan
        precondition(!gatherRemap || (st.pos != nil && st.vertPerm != nil))
        let clearThreads = !signedAny && (doHashActive || cflRan) ? ((Int(hashBuckets) + 3) >> 2) : 0
        let packThreads = max(max(f, e), max(gatherRemap ? v : 0, clearThreads))
        enc.setComputePipelineState(gatherRemap ? pipelines.psoStPackInsertRemap : pipelines.psoStPackInsert)
        enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
        enc.setBuffer(gatherRemap ? bufPos : activePos, offset: 0, index: 1)
        enc.setBuffer(st.faces, offset: 0, index: 2)
        enc.setBuffer(st.faceHashCount, offset: 0, index: 3)
        enc.setBuffer(st.faceHashSlots, offset: 0, index: 4)
        enc.setBuffer(st.edges, offset: 0, index: 5)
        enc.setBuffer(geo.face, offset: 0, index: 6)
        enc.setBuffer(geo.edge, offset: 0, index: 7)
        enc.setBuffer(st.doHashFlag, offset: 0, index: 8)
        enc.setBuffer(st.longEdgeQueue, offset: 0, index: 9)
        enc.setBuffer(st.indirectArgs, offset: 0, index: 10)
        enc.setBuffer(counters, offset: 0, index: 11)
        enc.setBytes(&forgetBuild, length: 4, index: 12)
        if gatherRemap, let stPos = st.pos, let vertPerm = st.vertPerm {
            enc.setBuffer(stPos, offset: 0, index: 13)
            enc.setBuffer(vertPerm, offset: 0, index: 14)
        }
        enc.dispatchThreadgroups(MTLSize(width: max(1, (packThreads + 255) / 256), height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        let alwaysHash = doHashActive
        let fastMode = config.fastBudget
        if v > 0 {
            enc.setComputePipelineState(pipelines.psoStVt(doHash: alwaysHash, remap: st.remap, compact: st.compactTopo, fastMode: fastMode))
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(activePos, offset: 0, index: 1)
            enc.setBuffer(geo.face, offset: 0, index: 2)
            enc.setBuffer(st.vertGraph8, offset: 0, index: 3)
            enc.setBuffer(st.faceAdj4, offset: 0, index: 4)
            enc.setBuffer(st.faceHashCount, offset: 0, index: 5)
            enc.setBuffer(st.faceHashSlots, offset: 0, index: 6)
            enc.setBuffer(vtIn, offset: 0, index: 7)
            enc.setBuffer(vtOut, offset: 0, index: 8)
            enc.setBuffer(counters, offset: 0, index: 9)
            enc.setBuffer(vtPairV, offset: 0, index: 10)
            enc.setBuffer(vtPairF, offset: 0, index: 11)
            enc.setBuffer(st.prevPos4, offset: 0, index: 12)
            enc.setBuffer(st.doHashFlag, offset: 0, index: 13)
            enc.setBuffer(st.vertFace2, offset: 0, index: 14)
            enc.setBuffer(vtRevIn, offset: 0, index: 15)
            enc.setBuffer(vtRevOut, offset: 0, index: 16)
            enc.setBuffer(st.vertAdj8, offset: 0, index: 17)
            if let vertPerm = st.vertPerm, let facePerm = st.facePerm {
                enc.setBuffer(vertPerm, offset: 0, index: 18)
                enc.setBuffer(facePerm, offset: 0, index: 19)
            }
            if let stBodyIds = st.bodyIds {
                enc.setBuffer(stBodyIds, offset: 0, index: 20)
            }
            enc.dispatchThreadgroups(MTLSize(width: (v + 127) / 128, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        }

        if e > 0 {
            enc.setComputePipelineState(pipelines.psoStEeLong(doHash: alwaysHash, remap: st.remap, compact: st.compactTopo))
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(geo.edge, offset: 0, index: 1)
            enc.setBuffer(st.edgeAdj8, offset: 0, index: 3)
            enc.setBuffer(vtOut, offset: 0, index: 4)
            enc.setBuffer(st.faceEdges, offset: 0, index: 5)
            enc.setBuffer(eeIn, offset: 0, index: 6)
            enc.setBuffer(eeOut, offset: 0, index: 7)
            enc.setBuffer(counters, offset: 0, index: 8)
            enc.setBuffer(eePair0, offset: 0, index: 9)
            enc.setBuffer(eePair1, offset: 0, index: 10)
            enc.setBuffer(st.vertAdj8, offset: 0, index: 11)
            enc.setBuffer(st.faceHashCount, offset: 0, index: 12)
            enc.setBuffer(st.faceHashSlots, offset: 0, index: 13)
            enc.setBuffer(st.doHashFlag, offset: 0, index: 14)
            enc.setBuffer(eeRevIn, offset: 0, index: 15)
            enc.setBuffer(eeRevOut, offset: 0, index: 16)
            enc.setBuffer(st.longEdgeQueue, offset: 0, index: 17)
            if let edgePerm = st.edgePerm {
                enc.setBuffer(edgePerm, offset: 0, index: 18)
            }
            if let stBodyIds = st.bodyIds {
                enc.setBuffer(stBodyIds, offset: 0, index: 19)
            }
            enc.dispatchThreadgroups(indirectBuffer: st.indirectArgs, indirectBufferOffset: cflSlot * 16,
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)

            enc.setComputePipelineState(pipelines.psoStEe(doHash: alwaysHash, remap: st.remap, compact: st.compactTopo, fastMode: fastMode))
            enc.setBytes(&stU, length: MemoryLayout<FcdStParams>.stride, index: 0)
            enc.setBuffer(geo.edge, offset: 0, index: 1)
            enc.setBuffer(st.edgeAdj8, offset: 0, index: 3)
            enc.setBuffer(vtOut, offset: 0, index: 4)
            enc.setBuffer(st.faceEdges, offset: 0, index: 5)
            enc.setBuffer(eeIn, offset: 0, index: 6)
            enc.setBuffer(eeOut, offset: 0, index: 7)
            enc.setBuffer(counters, offset: 0, index: 8)
            enc.setBuffer(eePair0, offset: 0, index: 9)
            enc.setBuffer(eePair1, offset: 0, index: 10)
            enc.setBuffer(st.vertAdj8, offset: 0, index: 11)
            enc.setBuffer(st.faceHashCount, offset: 0, index: 12)
            enc.setBuffer(st.faceHashSlots, offset: 0, index: 13)
            enc.setBuffer(st.doHashFlag, offset: 0, index: 14)
            enc.setBuffer(eeRevIn, offset: 0, index: 15)
            enc.setBuffer(eeRevOut, offset: 0, index: 16)
            if let edgePerm = st.edgePerm {
                enc.setBuffer(edgePerm, offset: 0, index: 17)
            }
            enc.setBuffer(st.indirectArgs, offset: 0, index: 18)
            if let stBodyIds = st.bodyIds {
                enc.setBuffer(stBodyIds, offset: 0, index: 19)
            }
            enc.dispatchThreadgroups(MTLSize(width: (e + 127) / 128, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }

        if signedExactMode {
            enc.memoryBarrier(scope: .buffers)
            if signedExact == nil {
                do { try prepareSignedTransport() }
                catch { preconditionFailure("Signed Transport Exact unavailable: \(error)") }
            }
            let exact = signedExact!
            exact.workspace.encodeExact(
                encoder: enc, positions: bufPos, queryRadius: qR,
                vtPairV: vtPairV, vtPairF: vtPairF, eePair0: eePair0, eePair1: eePair1,
                counters: counters, maxVtPairs: Int(maxVt), maxEePairs: Int(maxEe),
                preserveCounters: preserveCounters,
                stVtCand: vtOut, stEeCand: eeOut, inverse: exact.inverse,
                stRemap: st.remap, stFacePerm: st.facePerm, stEdgePerm: st.edgePerm
            )
        }
        return true
    }

    private func detectStandalone(positions: UnsafePointer<Float>, queryRadius: Float)
        -> (vtCount: Int, eeCount: Int, gpuMs: Double) {
        let v = mesh.vertexCount
        bufStandalonePos.contents().copyMemory(from: positions, byteCount: v * 12)

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let encoded = encodeDetect(
            encoder: enc,
            positions: bufStandalonePos,
            queryRadius: queryRadius,
            vtPairV: bufStandaloneVtV,
            vtPairF: bufStandaloneVtF,
            eePair0: bufStandaloneEe0,
            eePair1: bufStandaloneEe1,
            counters: bufStandaloneCounters
        )
        enc.endEncoding()

        // A skipped step encodes no work. Don't commit it: an empty command buffer's
        // gpuStartTime is stale (it repeats the previous buffer's), so gpuEnd - gpuStart
        // would bill this step for the previous step's GPU work plus the idle gap.
        var gpuMs = 0.0
        if encoded {
            cmd.commit()
            cmd.waitUntilCompleted()
            gpuMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
        }
        let counts = bufStandaloneCounters.contents().assumingMemoryBound(to: UInt32.self)
        lastFoundVtCount = Int(counts[0])
        lastFoundEeCount = Int(counts[1])
        let swept = config.backend == .bvh8 && config.bvhStride > 1
        return (min(Int(counts[0]), swept ? resultVtCapacity : maxVtPairs),
                min(Int(counts[1]), swept ? resultEeCapacity : maxEePairs), gpuMs)
    }

    /// Standalone synchronous detect from CPU float pointer (used by C ABI, Python, and benchmarks).
    public func detectRaw(
        positionsPtr: UnsafePointer<Float>,
        queryRadius: Float,
        outVtV: UnsafeMutablePointer<UInt32>?,
        outVtF: UnsafeMutablePointer<UInt32>?,
        outEe0: UnsafeMutablePointer<UInt32>?,
        outEe1: UnsafeMutablePointer<UInt32>?,
        vtOutputCapacity: Int? = nil,
        eeOutputCapacity: Int? = nil
    ) -> (vtCount: Int, eeCount: Int, gpuMs: Double) {
        let result = detectStandalone(positions: positionsPtr, queryRadius: queryRadius)
        let vtCnt = min(result.vtCount, max(0, vtOutputCapacity ?? maxVtPairs))
        let eeCnt = min(result.eeCount, max(0, eeOutputCapacity ?? maxEePairs))
        if let dstV = outVtV, let dstF = outVtF, vtCnt > 0 {
            dstV.update(from: bufStandaloneVtV.contents().bindMemory(to: UInt32.self, capacity: vtCnt), count: vtCnt)
            dstF.update(from: bufStandaloneVtF.contents().bindMemory(to: UInt32.self, capacity: vtCnt), count: vtCnt)
        }
        if let dst0 = outEe0, let dst1 = outEe1, eeCnt > 0 {
            dst0.update(from: bufStandaloneEe0.contents().bindMemory(to: UInt32.self, capacity: eeCnt), count: eeCnt)
            dst1.update(from: bufStandaloneEe1.contents().bindMemory(to: UInt32.self, capacity: eeCnt), count: eeCnt)
        }
        return (vtCnt, eeCnt, result.gpuMs)
    }

    /// Returns the union of both predicted poses on fast swept frames. Explicit
    /// maxVtPairs and maxEePairs still bound their respective result arrays.
    public func detect(positions: [Float], queryRadius: Float? = nil) -> CollisionResult {
        let qR = queryRadius ?? config.queryRadius
        let res = positions.withUnsafeBufferPointer {
            detectStandalone(positions: $0.baseAddress!, queryRadius: qR)
        }
        func copyIDs(_ buffer: MTLBuffer, count: Int) -> [UInt32] {
            let ids = buffer.contents().assumingMemoryBound(to: UInt32.self)
            return Array(UnsafeBufferPointer(start: ids, count: count))
        }
        return CollisionResult(
            vtV: copyIDs(bufStandaloneVtV, count: res.vtCount),
            vtF: copyIDs(bufStandaloneVtF, count: res.vtCount),
            ee0: copyIDs(bufStandaloneEe0, count: res.eeCount),
            ee1: copyIDs(bufStandaloneEe1, count: res.eeCount),
            gpuMs: res.gpuMs
        )
    }
}
