import FastCollision
import Metal
import XCTest

final class SignedDiscoveryTests: XCTestCase {
    private func probe(_ height: Float) -> [Float] {
        [-0.008, -0.008, 0, 0.008, -0.008, 0, 0, 0.008, 0, 0, 0, height]
    }

    func testScheduleAndMotionRefresh() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        let mesh = CollisionMesh(restPositions: probe(0.011), faces: [0, 1, 2])
        for k in [4, 8] {
            let config = CollisionConfig(queryRadius: 0.01, hashStride: 3, stTopK: k,
                                         stDiscovery: .signedTransport)
            let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
            // An isolated query has neither neighbor seeds nor reverse hints.
            func hits(_ z: Float, radius: Float = 0.01) -> [UInt32] {
                engine.detect(positions: probe(z), queryRadius: radius).vtV
            }
            XCTAssertEqual(hits(0.011), [])
            XCTAssertEqual(hits(0.009), []) // quiet step, discovery skipped
            XCTAssertEqual(hits(0.009), [])
            XCTAssertEqual(hits(0.009), [3]) // scheduled
            XCTAssertEqual(hits(0.008), [3]) // propagated
            XCTAssertEqual(hits(0.020), []) // motion refresh
            engine.reset()
            XCTAssertEqual(hits(0.020), [])
            XCTAssertEqual(hits(0.008), [3]) // CFL-triggered, off schedule
            XCTAssertEqual(hits(0.009), [3])
            engine.reset()
            XCTAssertEqual(hits(0.011), [])
            XCTAssertEqual(hits(0.011, radius: 0.012), [3]) // wider, no motion
            engine.config.hashStride = 0
            engine.reset()
            XCTAssertEqual(hits(0.004), [])
            engine.config.hashStride = 3
            XCTAssertEqual(hits(0.004), [3])
        }
    }

    func testDirectEdgesWithoutFaces() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Neither a face hash nor VT-derived edges can discover this crossing.
        for half: Float in [0.003, 0.03] {
            let pos: [Float] = [-half, 0, 0, half, 0, 0, 0, -half, 0.001, 0, half, 0.001]
            let mesh = CollisionMesh(restPositions: pos, faces: [], edges: [0, 1, 2, 3])
            for k in [4, 8] {
                let engine = try FastCollisionEngine(device: device, mesh: mesh,
                    config: CollisionConfig(hashStride: 6, stTopK: k, bodyFilter: .externalOnly),
                    bodyIds: [0, 0, 1, 1])
                XCTAssertTrue(engine.detect(positions: pos).ee0.isEmpty)
                engine.config.stDiscovery = .signedTransport
                try engine.prepareSignedTransport()
                for _ in 0..<2 {
                    let hit = engine.detect(positions: pos)
                    XCTAssertEqual(hit.ee0, [0])
                    XCTAssertEqual(hit.ee1, [1])
                }
                engine.config.stDiscovery = .hash
                engine.reset()
                XCTAssertTrue(engine.detect(positions: pos).ee0.isEmpty)
            }
        }
    }

    func testK8MergesFreshAndCachedFaces() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Eight disconnected layers over one isolated vertex. With full K=8
        // Signed Transport discovery, all eight targets reach the owner on the
        // first refresh and immediately after reset.
        func layers(_ heights: [Int]) -> [Float] {
            var positions: [Float] = [0, 0, 0]
            for height in heights {
                let z = Float(height) * 0.001
                positions += [-0.02, -0.02, z, 0.02, -0.02, z, 0, 0.02, z]
            }
            return positions
        }
        let a = layers([1, 2, 3, 4, 5, 6, 7, 8])
        let b = layers([5, 6, 7, 8, 1, 2, 3, 4])
        let mesh = CollisionMesh(restPositions: a, faces: Array(1...24))
        let config = CollisionConfig(queryRadius: 0.01, hashStride: 1, stTopK: 8, stDiscovery: .signedTransport)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        func targets(_ pos: [Float]) -> [UInt32] {
            let result = engine.detect(positions: pos)
            return zip(result.vtV, result.vtF).compactMap { $0 == 0 ? $1 : nil }.sorted()
        }
        XCTAssertEqual(targets(a), Array(0...7))
        XCTAssertEqual(targets(b), Array(0...7))
        engine.reset()
        XCTAssertEqual(targets(b), Array(0...7))
    }

    func testK8LongEdgeKeepsAllFreshHits() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // One edge longer than twice the radius under eight separate crossing edges.
        var positions: [Float] = [-0.02, 0, 0, 0.02, 0, 0, 0, 0, -0.03]
        for layer in 1...8 {
            let z = Float(layer) * 0.001
            positions += [0, -0.02, z, 0, 0.02, z, 0.08, 0, z]
        }
        let mesh = CollisionMesh(restPositions: positions, faces: Array(0..<27))
        func edge(_ a: UInt32, _ b: UInt32) throws -> UInt32 {
            let index = (0..<mesh.edgeCount).first { (e: Int) -> Bool in
                let v0 = mesh.edges[2 * e]
                let v1 = mesh.edges[2 * e + 1]
                return min(v0, v1) == a && max(v0, v1) == b
            }
            return UInt32(try XCTUnwrap(index))
        }
        let query = try edge(0, 1)
        var crossing: [UInt32] = []
        for layer in 1...8 {
            let v = UInt32(3 * layer)
            crossing.append(try edge(v, v + 1))
        }
        XCTAssertTrue(crossing.allSatisfy { $0 > query })
        let config = CollisionConfig(queryRadius: 0.01, hashStride: 1, stTopK: 8, stDiscovery: .signedTransport)
        let engine = try FastCollisionEngine(device: device, mesh: mesh, config: config)
        let result = engine.detect(positions: positions)
        let found = zip(result.ee0, result.ee1).compactMap { $0 == query ? $1 : nil }
        XCTAssertEqual(found.sorted(), crossing.sorted())
    }

    func testMortonRemappingAndBodyFilter() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        // Large vertex-ID jumps trigger STNC remapping. Reverse face order
        // so that the ID of a hit differs from its spatial index too.
        let n = 350
        var pos = [Float](repeating: 0, count: (3 * n + 1) * 3)
        var faces = [UInt32]()
        for i in (0..<n).reversed() {
            let center = Float(i) * 0.1
            for j in 0..<3 {
                let v = i + n * j
                pos[3*v] = center + [-0.01, 0.01, 0][j]
                pos[3*v + 1] = j == 2 ? 0.01 : -0.01
                faces.append(UInt32(v))
            }
        }
        pos[9*n] = 0.5
        pos[9*n + 2] = 0.001
        let mesh = CollisionMesh(restPositions: pos, faces: faces)
        let ids = [UInt32](repeating: 0, count: 3*n) + [1]
        let spec = SplitSearchConfig(backend: .stKnn, hashStride: 6, stDiscovery: .signedTransport)
        let split = try SplitCollisionEngine(device: device, mesh: mesh, bodyIds: ids,
                                             selfSearch: spec, externalSearch: spec)
        for engine in [try XCTUnwrap(split.selfEngine), try XCTUnwrap(split.externalEngine)] {
            let filter = engine.config.bodyFilter
            XCTAssertEqual(engine.config.stDiscovery, .signedTransport)
            var pose = pos
            for i in [5, 9, 9] {
                pose[9*n] = Float(i) * 0.1
                let result = engine.detect(positions: pose)
                XCTAssertEqual(result.vtV, filter == .externalOnly ? [UInt32(3*n)] : [])
                XCTAssertEqual(result.vtF, filter == .externalOnly ? [UInt32(n-1-i)] : [])
            }
        }
    }
}
