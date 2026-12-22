#if DEBUG
@testable import FastCollision
import Darwin
import Metal
import XCTest

final class StKnnFanRecoveryTests: XCTestCase {
    // Same two queries, eight spokes and linked edge as testStK8FanRecovery in CUDA.
    func testSharedEndpointRecoveryWithoutHashDiscovery() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        for height: Float in [1.8, 3.0] {
            var p: [Float] = [
                -1,0,0, 1,0,0, 0,-1,0, -1,0,0.1, 1,0,0.1, 0,1,0.1, 0,0,3.5
            ]
            var faces: [UInt32] = [0,1,2, 3,4,5]
            for i in 0..<8 {
                let angle = Float(i) * Float.pi / 4
                p += [cosf(angle), sinf(angle), 4.5]
                faces += [6, UInt32(7 + i), UInt32(7 + (i + 1) % 8)]
            }
            p += [0,-3.9,2.4, 0,3.9,2.4, 0,0,9, 0,4,height, 0,2,height, 0,-2,height, 4,1,height]
            faces += [15,16,17, 18,19,21, 19,20,21]
            p = p.map { $0 * 0.001 }
            let mesh = CollisionMesh(restPositions: p, faces: faces)
            let detector = try FastCollisionEngine(
                device: device, mesh: mesh,
                config: CollisionConfig(backend: .stKnn, queryRadius: 0.0075, hashStride: 0, stTopK: 8)
            )
            func edge(_ a: UInt32, _ b: UInt32) throws -> UInt32 {
                let index = (0..<mesh.edgeCount).first { i in
                    let x = mesh.edges[2*i], y = mesh.edges[2*i+1]
                    return (x == a && y == b) || (x == b && y == a)
                }
                return UInt32(try XCTUnwrap(index))
            }

            let query = try edge(0, 1), neighbor = try edge(3, 4)
            let leader = try edge(15, 16), link = try edge(18, 19), hidden = try edge(19, 20)
            let spokes = try (0..<8).map { try edge(6, UInt32(7 + $0)) }
            let rim = try edge(7, 8)
            for slot in 0..<8 {
                for mode in ["linked", "unlinked", "incomplete"] {
                    var previous = [UInt32](repeating: .max, count: mesh.edgeCount * 8)
                    var older = previous
                    for owner in [query, neighbor] {
                        let row = Int(owner) * 8
                        for i in 0..<8 { previous[row+i] = spokes[i] }
                        older[row+4] = leader
                    }
                    // Only the first row has a common endpoint across all eight entries.
                    previous[Int(neighbor)*8+7] = rim
                    if mode != "unlinked" { previous[Int(spokes[slot])*8] = link }
                    if mode == "incomplete" { previous[Int(query)*8+7] = .max }
                    detector.seedStEdgeHistoryForTesting(previous: previous, older: older)
                    let hits = detector.detect(positions: p)
                    for owner in [query, neighbor] {
                        let row = zip(hits.ee0, hits.ee1).filter { $0.0 == owner }.map { $0.1 }
                        let expected = owner == query && mode == "linked" && height < 2.4
                        let label = "\(mode), slot \(slot), owner \(owner), height \(height)"
                        XCTAssertEqual(row.first, leader, label)
                        XCTAssertLessThanOrEqual(row.count, 8, label)
                        XCTAssertEqual(Set(row).count, row.count, label)
                        XCTAssertEqual(row.contains(hidden), expected, label)
                        if expected {
                            XCTAssertEqual(row.count, 8, label)
                            XCTAssertEqual(row.last, hidden, label)
                        }
                    }
                }
            }
        }
    }

    // Same mesh and cases as testStK8VtTailOnRefresh in CUDA.
    func testDisplacedFaceKeepsLastSlotExceptOnSignedRefresh() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Requires Metal") }
        var p: [Float] = [0,0,0, -10,0,-20, 10,0,-20]
        var faces: [UInt32] = [0,1,2]
        for i in 0..<9 {
            let z: Float = i < 8 ? 0.5 + 0.1 * Float(i) : 1.5
            p += [-5,-5,z, 5,-5,z, 0,6,z]
            faces += [UInt32(3 + 3*i), UInt32(4 + 3*i), UInt32(5 + 3*i)]
        }
        p += [0,0,500]
        for i in 0..<8 {
            let angle = Float(i) * Float.pi / 4
            p += [cosf(angle), sinf(angle), 501]
            faces += [30, UInt32(31 + i), UInt32(31 + (i + 1) % 8)]
        }
        p = p.map { $0 * 0.001 }
        let away = p.map { $0 + 0.1 }
        let mesh = CollisionMesh(restPositions: p, faces: faces)
        let cases: [(name: String, stride: Int, signed: Bool, moved: Bool, exact: Bool)] = [
            ("no discovery", 0, false, false, false), ("hash scheduled", 2, false, false, false),
            ("hash motion", 3, false, true, false),
            ("signed quiet", 3, true, false, false), ("signed scheduled", 2, true, false, true),
            ("signed motion", 3, true, true, true)
        ]
        for c in cases {
            let detector = try FastCollisionEngine(
                device: device, mesh: mesh,
                config: CollisionConfig(backend: .stKnn, queryRadius: 0.0075, hashStride: c.stride, stTopK: 8,
                                        stDiscovery: c.signed ? .signedTransport : .hash)
            )
            _ = detector.detect(positions: c.moved ? away : p)
            var previous = [UInt32](repeating: .max, count: mesh.vertexCount * 8)
            var older = previous
            previous[0] = 9
            for j in 1..<8 { previous[j] = UInt32(j) }
            older[4] = 8
            detector.seedStVertexHistoryForTesting(previous: previous, older: older)
            let hits = detector.detect(positions: p)
            let row = zip(hits.vtV, hits.vtF).filter { $0.0 == 0 }.map { $0.1 }.sorted()
            XCTAssertEqual(row, [1, 2, 3, 4, 5, 6, 7, c.exact ? 8 : 9], c.name)
        }
    }
}
#endif
