#include <metal_stdlib>
using namespace metal;

#include "fcd_gpu_common.h"

#ifndef FCD_ST_TOP_K
#define FCD_ST_TOP_K 4
#endif

constant uint INVALID_ID = FCD_INVALID_ID;
constant uint CAND_STRIDE = FCD_ST_TOP_K;
constant uint CAND_K = FCD_ST_TOP_K;
constant uint HASH_SLOTS_VT = FCD_HASH_SLOTS_VT;
constant float LOCAL_CREASE_R2 = FCD_LOCAL_CREASE_R2;
// Wide scan (st_prop_ee only): a short edge's EE list with an open slot whose midpoint bucket holds more
// than this many faces (the 8-slot reservoir sample dropped some) also scans the other 7 of the 8 cells
// nearest the midpoint. Compiled out by kWideScan = false (the Tier-3 fastBudget preset).
constant uint ST_WIDE_SCAN_MIN_FILL = 16u;

// Compile-time specializations bound by CollisionPipelines.swift:
//   0: kAlwaysHash  — hash is guaranteed active this substep (strips off-hash/CFL branches)
//   1: kRemap       — buffers are physically re-indexed in Morton order
//   2: kCompactTopo — vertAdj8/vertGraph8/faceAdj4/edgeAdj8 are stored as Int16 signed deltas from self
//   3: kFastMode    — Tier-3 fast propagation budget (1:1 algorithmic parity with CUDA kFastMode)
//   5: kWideScan      — st_prop_ee runs the crowded-bucket wide scan (false in Tier-3 kFastMode)
//   6: kHasBodyFilter — filter candidates by per-vertex bodyIds (false = unfiltered, zero overhead)
//   7: kExternalBody  — when kHasBodyFilter is true: false = same-body only, true = cross-body only
constant bool kAlwaysHash    [[function_constant(0)]];
constant bool kRemap         [[function_constant(1)]];
constant bool kCompactTopo   [[function_constant(2)]];
constant bool kFastMode      [[function_constant(3)]];
constant bool kWideScan      [[function_constant(5)]];
constant bool kHasBodyFilter [[function_constant(6)]];
constant bool kExternalBody  [[function_constant(7)]];

inline bool stAcceptBody(uint a, uint b, device const uint* bodyIds) {
    if (!kHasBodyFilter) return true;
    bool diff = (bodyIds[a] != bodyIds[b]);
    return kExternalBody ? diff : !diff;
}

typedef FcdStParams StMetalParams;
typedef FcdStFaceGeo StFaceGeo;
typedef FcdStEdgeGeo StEdgeGeo;

#if FCD_ST_TOP_K == 8
struct StTop8 {
    uint id0, id1, id2, id3, id4, id5, id6, id7;
    float d0, d1, d2, d3, d4, d5, d6, d7;

    inline void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        id4 = INVALID_ID; id5 = INVALID_ID; id6 = INVALID_ID; id7 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
        d4 = r2; d5 = r2; d6 = r2; d7 = r2;
    }

    inline bool contains(uint id) const {
        return (id == id0) || (id == id1) || (id == id2) || (id == id3)
            || (id == id4) || (id == id5) || (id == id6) || (id == id7);
    }

    inline bool insert(uint id, float dist2) {
        if (dist2 >= d7) return false;
        if (dist2 < d3) {
            d7 = d6; id7 = id6;
            d6 = d5; id6 = id5;
            d5 = d4; id5 = id4;
            d4 = d3; id4 = id3;
            if (dist2 < d1) {
                d3 = d2; id3 = id2;
                d2 = d1; id2 = id1;
                if (dist2 < d0) { d1 = d0; id1 = id0; d0 = dist2; id0 = id; }
                else            { d1 = dist2; id1 = id; }
            } else {
                if (dist2 < d2) { d3 = d2; id3 = id2; d2 = dist2; id2 = id; }
                else            { d3 = dist2; id3 = id; }
            }
        } else {
            if (dist2 < d5) {
                d7 = d6; id7 = id6;
                d6 = d5; id6 = id5;
                if (dist2 < d4) { d5 = d4; id5 = id4; d4 = dist2; id4 = id; }
                else            { d5 = dist2; id5 = id; }
            } else {
                if (dist2 < d6) { d7 = d6; id7 = id6; d6 = dist2; id6 = id; }
                else            { d7 = dist2; id7 = id; }
            }
        }
        return true;
    }
};

struct StVtTop8 {
    uint id0, id1, id2, id3, id4, id5, id6, id7;
    float d0, d1, d2, d3, d4, d5, d6, d7;
    uint locMask;

    inline void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        id4 = INVALID_ID; id5 = INVALID_ID; id6 = INVALID_ID; id7 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
        d4 = r2; d5 = r2; d6 = r2; d7 = r2;
        locMask = 0u;
    }

    inline bool contains(uint id) const {
        return (id == id0) || (id == id1) || (id == id2) || (id == id3)
            || (id == id4) || (id == id5) || (id == id6) || (id == id7);
    }

    inline void insertLocBit(uint pos, bool isLocal) {
        uint lowMask = (1u << pos) - 1u;
        locMask = (locMask & lowMask) | (((locMask & ~lowMask) << 1u) & 0xFFu) | (uint(isLocal) << pos);
    }

    inline void insert(uint id, float dist2, bool isLocal) {
        if (dist2 >= d7) return;
        if (dist2 < d3) {
            d7 = d6; id7 = id6;
            d6 = d5; id6 = id5;
            d5 = d4; id5 = id4;
            d4 = d3; id4 = id3;
            if (dist2 < d1) {
                d3 = d2; id3 = id2;
                d2 = d1; id2 = id1;
                if (dist2 < d0) { d1 = d0; id1 = id0; d0 = dist2; id0 = id; insertLocBit(0u, isLocal); }
                else            { d1 = dist2; id1 = id; insertLocBit(1u, isLocal); }
            } else {
                if (dist2 < d2) { d3 = d2; id3 = id2; d2 = dist2; id2 = id; insertLocBit(2u, isLocal); }
                else            { d3 = dist2; id3 = id; insertLocBit(3u, isLocal); }
            }
        } else {
            if (dist2 < d5) {
                d7 = d6; id7 = id6;
                d6 = d5; id6 = id5;
                if (dist2 < d4) { d5 = d4; id5 = id4; d4 = dist2; id4 = id; insertLocBit(4u, isLocal); }
                else            { d5 = dist2; id5 = id; insertLocBit(5u, isLocal); }
            } else {
                if (dist2 < d6) { d7 = d6; id7 = id6; d6 = dist2; id6 = id; insertLocBit(6u, isLocal); }
                else            { d7 = dist2; id7 = id; insertLocBit(7u, isLocal); }
            }
        }
    }

    inline void promoteNonLocal() {
        if (id0 == INVALID_ID || (locMask & 1u) == 0u) return;
        if (id1 != INVALID_ID && (locMask & 2u) == 0u) {
            uint ti = id1; float td = d1;
            id1 = id0; d1 = d0; id0 = ti; d0 = td;
            locMask = (locMask & ~3u) | 2u;
        } else if (id2 != INVALID_ID && (locMask & 4u) == 0u) {
            uint ti = id2; float td = d2;
            id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
            locMask = (locMask & ~7u) | ((locMask & 3u) << 1u);
        } else if (id3 != INVALID_ID && (locMask & 8u) == 0u) {
            uint ti = id3; float td = d3;
            id3 = id2; d3 = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
            locMask = (locMask & ~15u) | ((locMask & 7u) << 1u);
        } else if (id4 != INVALID_ID && (locMask & 16u) == 0u) {
            uint ti = id4; float td = d4;
            id4 = id3; d4 = d3; id3 = id2; d3 = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
            locMask = (locMask & ~31u) | ((locMask & 15u) << 1u);
        } else if (id5 != INVALID_ID && (locMask & 32u) == 0u) {
            uint ti = id5; float td = d5;
            id5 = id4; d5 = d4; id4 = id3; d4 = d3; id3 = id2; d3 = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
            locMask = (locMask & ~63u) | ((locMask & 31u) << 1u);
        } else if (id6 != INVALID_ID && (locMask & 64u) == 0u) {
            uint ti = id6; float td = d6;
            id6 = id5; d6 = d5; id5 = id4; d5 = d4; id4 = id3; d4 = d3; id3 = id2; d3 = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
            locMask = (locMask & ~127u) | ((locMask & 63u) << 1u);
        } else if (id7 != INVALID_ID && (locMask & 128u) == 0u) {
            uint ti = id7; float td = d7;
            id7 = id6; d7 = d6; id6 = id5; d6 = d5; id5 = id4; d5 = d4; id4 = id3; d4 = d3; id3 = id2; d3 = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
            locMask = (locMask & 127u) << 1u;
        }
    }
};

typedef StTop8 StTop;
typedef StVtTop8 StVtTop;
inline float topWorst(thread const StTop& t) { return t.d7; }
inline float topWorst(thread const StVtTop& t) { return t.d7; }
#else
typedef FcdStTop4 StTop;
typedef FcdStVtTop4 StVtTop;
inline float topWorst(thread const StTop& t) { return t.d3; }
inline float topWorst(thread const StVtTop& t) { return t.d3; }
#endif

inline float3 readV3(device const float* arr, uint idx) {
    uint o = idx * 3u;
    return float3(arr[o], arr[o + 1u], arr[o + 2u]);
}

// True if any component is NaN or Inf. Apply it to loaded values: fast math may assume
// that computed values are finite.
inline bool stNonFinite3(float3 a) { return any((as_type<uint3>(a) & 0x7f800000u) == 0x7f800000u); }

inline void writeV3(device float* arr, uint idx, float3 p) {
    uint o = idx * 3u;
    arr[o] = p.x;
    arr[o + 1u] = p.y;
    arr[o + 2u] = p.z;
}

inline uint hashCell3(int3 c, uint mask) {
    return fcd_hash_cell3(c.x, c.y, c.z, mask);
}

inline float triangleDistSq(float3 a, float3 b, float3 c, float3 p) {
    return fcd_tri_dist_sq_branchless(a, b, c, p);
}

inline float closestEdgeEdgeDistSqFast(float3 p1, float3 d1, float a, float invA,
                                       float3 p2, float3 d2, float e, float invE) {
    return fcd_edge_dist_sq_st(p1, d1, a, invA, p2, d2, e, invE);
}

// ---------- Kernel 0: Fused Ping-Pong CFL Motion Check (+ Morton Pos Gather) ----------
kernel void st_cfl_check(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const float4* prevPos4 [[buffer(2)]],
    device atomic_uint* doHashFlag [[buffer(3)]],
    device atomic_uint* pairCounts [[buffer(4)]],
    device atomic_uint* indirectArgs [[buffer(5)]],
    device float* stPos [[buffer(6), function_constant(kRemap)]],
    device const uint* vertPerm [[buffer(7), function_constant(kRemap)]],
    uint v [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint slot = u.detectCount & 1u;
    if (v == 0u) {
        uint next = slot ^ 1u;
        if ((u.doHash & FCD_ST_FLAG_PRESERVE_COUNTERS) == 0u) {
            atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
        }
        atomic_store_explicit(&doHashFlag[next], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[slot * 4u], 0u, memory_order_relaxed);
        atomic_store_explicit(&indirectArgs[next * 4u], 0u, memory_order_relaxed);
    }
    bool moved = false;
    if (v < u.vertexCount) {
        uint srcV = kRemap ? vertPerm[v] : v;
        float3 p = readV3(pos, srcV);
        if (kRemap) {
            writeV3(stPos, v, p);
        }
        float3 prev = prevPos4[v].xyz;
        float3 dp = p - prev;
        // A non-finite position, in this frame or stored from an earlier one, also counts as moved.
        // The test reads exponent bits of loaded values, as fast math may treat computed ones as finite.
        moved = (dot(dp, dp) > 0.25f * u.queryRadius * u.queryRadius) ||
                stNonFinite3(p) || stNonFinite3(prev);
    }
    if (simd_any(moved) && lane == 0u) {
        atomic_store_explicit(&doHashFlag[slot], 1u, memory_order_relaxed);
    }
}

// Faces spanning more cells than this on one axis are also filed in the cells their surface
// passes through: one column of cells per cell of the projection onto the plane's dominant axis,
// so a tilted face costs its area, not its bounding volume. Up to WIDE_FACE_MAX_COLUMNS columns
// (beyond that, centroid only). Extra entries only take free slots so they never displace a
// face filed under its own centroid.
constant int WIDE_FACE_SPAN = 2;
constant uint WIDE_FACE_MAX_COLUMNS = 65536u;

inline void fileFaceInBucket(uint f, uint h, uint detectCount,
                             device atomic_uint* faceHashCount, device uint* faceHashSlots, bool extra = false) {
    uint slot = atomic_fetch_add_explicit(&faceHashCount[h], 1u, memory_order_relaxed);
    if (slot < HASH_SLOTS_VT) {
        faceHashSlots[h * 8u + slot] = f;
    } else if (!extra) {
        uint r = fcd_st_reservoir_slot(f, detectCount, slot);
        if (r < HASH_SLOTS_VT) {
            faceHashSlots[h * 8u + r] = f;
        }
    }
}

// ---------- Kernel 1: Double-Buffered Hash Clear + Geometry Pack + Wide-Face Filing + Long-Edge Queue ----------
// Eliminates the separate st_clear_hash dispatch & barrier by ping-ponging faceHashCount across 2 buffers.
// When kRemap is true on non-CFL steps, also gathers stPos[gid] = pos[vertPerm[gid]] in the same pass.
kernel void st_pack_insert_hash(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device atomic_uint* faceHashCount [[buffer(3)]],
    device uint* faceHashSlots [[buffer(4)]],
    device const uint* edges [[buffer(5)]],
    device StFaceGeo* faceGeo [[buffer(6)]],
    device StEdgeGeo* edgeGeo [[buffer(7)]],
    device atomic_uint* hashState [[buffer(8)]], // [0..1] CFL flags, [2] last build or signed refresh step, [3] invCell (0 = no hash), [4] prevBuf, [5] curBuf
    device uint* longEdgeQueue [[buffer(9)]],
    device atomic_uint* indirectArgs [[buffer(10)]],
    device atomic_uint* pairCounts [[buffer(11)]],
    constant uint& forgetBuild [[buffer(12)]], // 1 = drop the stored hash, 2 = also a scheduled signed refresh
    device float* stPos [[buffer(13), function_constant(kRemap)]],
    device const uint* vertPerm [[buffer(14), function_constant(kRemap)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint cflSlot = u.detectCount & 1u;
    uint nextSlot = cflSlot ^ 1u;
    bool refresh = (u.doHash & FCD_ST_DO_HASH_MASK) != 0u;
    if (!refresh && forgetBuild == 0u) {
        refresh = atomic_load_explicit(&hashState[cflSlot], memory_order_relaxed) != 0u;
    }
    uint prevBuf = atomic_load_explicit(&hashState[4], memory_order_relaxed);
    uint curBuf = refresh ? (prevBuf ^ 1u) : prevBuf;
    device atomic_uint* activeHashCount = faceHashCount + curBuf * u.hashBuckets;

    // Safe without intra-dispatch barrier:
    // - pairCounts is only written by downstream VT/EE passes.
    // - indirectArgs[cflSlot*4] is incremented here and reset post-consumption in st_prop_ee;
    //   nextSlot is untouched in this dispatch.
    // - hashState[cflSlot] is read by all threads only when forgetBuild == 0. Otherwise only thread 0 uses it.
    // - hashState[4] (prevBuf) is read-only in this dispatch and committed to hashState[5] downstream.
    if (gid == 0u) {
        if ((u.doHash & FCD_ST_FLAG_PRESERVE_COUNTERS) == 0u) {
            atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
        }
        atomic_store_explicit(&indirectArgs[nextSlot * 4u], 0u, memory_order_relaxed);
        atomic_store_explicit(&hashState[nextSlot], 0u, memory_order_relaxed);
        atomic_store_explicit(&hashState[5], curBuf, memory_order_relaxed);
        if (forgetBuild != 0u) {
            // A set flag here means the motion check triggered a signed refresh in this step.
            const bool signedRefresh = forgetBuild == 2u ||
                atomic_load_explicit(&hashState[cflSlot], memory_order_relaxed) != 0u;
            atomic_store_explicit(&hashState[cflSlot], 0u, memory_order_relaxed);
            if (!refresh) {
                atomic_store_explicit(&hashState[2], signedRefresh ? u.detectCount : 0u, memory_order_relaxed);
                atomic_store_explicit(&hashState[3], 0u, memory_order_relaxed);
            }
        }
        if (refresh) {
            atomic_store_explicit(&hashState[2], u.detectCount, memory_order_relaxed);
            atomic_store_explicit(&hashState[3], as_type<uint>(u.invHashCell), memory_order_relaxed);
        }
    }

    if (refresh) {
        device uint* clearBase = (device uint*)faceHashCount + prevBuf * u.hashBuckets;
        if ((u.hashBuckets & 3u) == 0u) {
            device uint4* clearDst = (device uint4*)clearBase;
            uint clearVecs = u.hashBuckets >> 2u;
            for (uint i = gid; i < clearVecs; i += gridSize) {
                clearDst[i] = uint4(0u);
            }
        } else {
            for (uint i = gid; i < u.hashBuckets; i += gridSize) {
                clearBase[i] = 0u;
            }
        }
    }

    if (kRemap && gid < u.vertexCount) {
        writeV3(stPos, gid, readV3(pos, vertPerm[gid]));
    }

    bool isLong = false;
    if (gid < u.edgeCount) {
        uint eo = gid * 2u;
        uint v0 = edges[eo], v1 = edges[eo + 1u];
        float3 p0 = readV3(pos, kRemap ? vertPerm[v0] : v0);
        float3 p1 = readV3(pos, kRemap ? vertPerm[v1] : v1);
        StEdgeGeo g;
        g.p0 = float4(p0, as_type<float>(v0));
        g.p1 = float4(p1, as_type<float>(v1));
        edgeGeo[gid] = g;
        float3 d1 = p1 - p0;
        isLong = dot(d1, d1) > 4.0f * (u.queryRadius * u.queryRadius);
    }
    if (simd_any(isLong)) {
        uint mask = uint(simd_vote::vote_t(simd_ballot(isLong)));
        uint base = 0u;
        if (lane == 0u) {
            base = atomic_fetch_add_explicit(&indirectArgs[cflSlot * 4u], popcount(mask), memory_order_relaxed);
        }
        base = simd_broadcast_first(base);
        if (isLong) {
            uint qIdx = base + popcount(mask & ((1u << lane) - 1u));
            if (qIdx < u.edgeCount) {
                longEdgeQueue[qIdx] = gid;
            }
        }
    }

    bool wide = false;
    uint f = gid;
    int3 cell(0), lo(0), span(0);
    if (gid < u.faceCount) {
        uint fo = f * 3u;
        uint la = faces[fo], lb = faces[fo + 1u], lc = faces[fo + 2u];
        float3 a = readV3(pos, kRemap ? vertPerm[la] : la);
        float3 b = readV3(pos, kRemap ? vertPerm[lb] : lb);
        float3 c = readV3(pos, kRemap ? vertPerm[lc] : lc);
        StFaceGeo g;
        g.a = float4(a, as_type<float>(la));
        g.b = float4(b, as_type<float>(lb));
        g.c = float4(c, as_type<float>(lc));
        faceGeo[f] = g;

        if (refresh) {
            float3 cent = (a + b + c) * (1.0f / 3.0f);
            cell = int3(floor(cent * u.invHashCell));
            lo = int3(floor(min(a, min(b, c)) * u.invHashCell));
            int3 hi = int3(floor(max(a, max(b, c)) * u.invHashCell));
            span = hi - lo + 1;
            if (max(span.x, max(span.y, span.z)) > WIDE_FACE_SPAN) {
                float3 nrm = abs(cross(b - a, c - a));
                uint ax = (nrm.x >= nrm.y && nrm.x >= nrm.z) ? 0u : ((nrm.y >= nrm.z) ? 1u : 2u);
                uint columns = uint(span[(ax + 1u) % 3u]) * uint(span[(ax + 2u) % 3u]);
                wide = nrm[ax] > 0.0f && columns <= WIDE_FACE_MAX_COLUMNS;
            }
            fileFaceInBucket(f, hashCell3(cell, u.hashMask), u.detectCount, activeHashCount, faceHashSlots, false);
        }
    }

    if (simd_any(wide)) {
        uint wideMask = uint(simd_vote::vote_t(simd_ballot(wide)));
        while (wideMask != 0u) {
            uint src = ctz(wideMask);
            wideMask &= (wideMask - 1u);
            uint wf = simd_shuffle(f, ushort(src));
            int3 wlo = int3(simd_shuffle(lo.x, ushort(src)), simd_shuffle(lo.y, ushort(src)), simd_shuffle(lo.z, ushort(src)));
            int3 wsp = int3(simd_shuffle(span.x, ushort(src)), simd_shuffle(span.y, ushort(src)), simd_shuffle(span.z, ushort(src)));
            int3 wcell = int3(simd_shuffle(cell.x, ushort(src)), simd_shuffle(cell.y, ushort(src)), simd_shuffle(cell.z, ushort(src)));
            // Work in cell units.
            uint wla = faces[wf * 3u];
            uint wlb = faces[wf * 3u + 1u];
            uint wlc = faces[wf * 3u + 2u];
            float3 ta = readV3(pos, kRemap ? vertPerm[wla] : wla) * u.invHashCell;
            float3 tb = readV3(pos, kRemap ? vertPerm[wlb] : wlb) * u.invHashCell;
            float3 tc = readV3(pos, kRemap ? vertPerm[wlc] : wlc) * u.invHashCell;
            float3 n = cross(tb - ta, tc - ta);
            float3 an = abs(n);
            uint k = (an.x >= an.y && an.x >= an.z) ? 0u : ((an.y >= an.z) ? 1u : 2u);
            uint i = (k + 1u) % 3u, j = (k + 2u) % 3u;
            float invNk = 1.0f / n[k];
            float halfK = 0.5f * (an[i] + an[j]) * abs(invNk);
            float2 q0 = float2(ta[i], ta[j]), q1 = float2(tb[i], tb[j]), q2 = float2(tc[i], tc[j]);
            float orient = ((q1.x - q0.x) * (q2.y - q0.y) - (q1.y - q0.y) * (q2.x - q0.x)) >= 0.0f ? 1.0f : -1.0f;
            uint si = uint(wsp[i]);
            uint total = si * uint(wsp[j]);
            for (uint idx = lane; idx < total; idx += 32u) {
                uint cj = idx / si;
                uint ci = idx - cj * si;
                float2 pc = float2(float(wlo[i] + int(ci)) + 0.5f, float(wlo[j] + int(cj)) + 0.5f);
                // Conservative 2D overlap of the column with the projected triangle.
                bool inside = true;
                float2 ea = q0, eb = q1;
                for (uint t = 0u; t < 3u; t++) {
                    float2 d = eb - ea;
                    float ev = orient * (d.x * (pc.y - ea.y) - d.y * (pc.x - ea.x));
                    if (ev < -0.5f * (abs(d.x) + abs(d.y))) inside = false;
                    ea = eb; eb = (t == 0u) ? q2 : q0;
                }
                if (!inside) continue;
                float kc = ta[k] - (n[i] * (pc.x - ta[i]) + n[j] * (pc.y - ta[j])) * invNk;
                int k0 = max(int(floor(kc - halfK)), wlo[k]);
                int k1 = min(int(floor(kc + halfK)), wlo[k] + wsp[k] - 1);
                for (int kk = k0; kk <= k1; kk++) {
                    int3 cc;
                    cc[i] = wlo[i] + int(ci); cc[j] = wlo[j] + int(cj); cc[k] = kk;
                    if (all(cc == wcell)) continue;   // home cell already filed above
                    fileFaceInBucket(wf, hashCell3(cc, u.hashMask), u.detectCount, activeHashCount, faceHashSlots, true);
                }
            }
        }
    }
}

// 1-ring vertex adjacency decoded once per active query from either Int16 deltas or UInt32 IDs.
struct DirectNeighbors {
    uint4 first;
    uint4 second;
};

inline bool isDirectNeighbor(uint target, thread const DirectNeighbors& ring) {
    return any(ring.first == target) || any(ring.second == target);
}

inline uint decodeDelta16(short d, uint base) {
    return (d == -32768) ? INVALID_ID : uint(int(base) + int(d));
}

inline uint4 decodeDelta16x4(short4 d, uint base) {
    return select(uint4(int4(int(base)) + int4(d)), uint4(INVALID_ID), d == short4(-32768));
}

inline DirectNeighbors loadVertAdj8(device const uint* raw, uint baseV) {
    if (kCompactTopo) {
        device const short4* p = (device const short4*)raw;
        return DirectNeighbors{ decodeDelta16x4(p[baseV * 2u], baseV),
                                decodeDelta16x4(p[baseV * 2u + 1u], baseV) };
    }
    return ((device const DirectNeighbors*)raw)[baseV];
}

inline uint loadAdj8Elem(device const uint* raw, uint baseIdx, uint k) {
    if (kCompactTopo) {
        short d = ((device const short*)raw)[baseIdx * 8u + k];
        return decodeDelta16(d, baseIdx);
    }
    return raw[baseIdx * 8u + k];
}

inline uint4 loadAdj8Lo4(device const uint* raw, uint baseIdx) {
    if (kCompactTopo) {
        short4 d = ((device const short4*)raw)[baseIdx * 2u];
        return decodeDelta16x4(d, baseIdx);
    }
    return ((device const uint4*)raw)[baseIdx * 2u];
}

inline uint2 loadAdj8Mid2(device const uint* raw, uint baseIdx) {
    if (kCompactTopo) {
        short2 d = ((device const short2*)raw)[baseIdx * 4u + 2u];
        return select(uint2(int2(int(baseIdx)) + int2(d)), uint2(INVALID_ID), d == short2(-32768));
    }
    return ((device const uint2*)raw)[baseIdx * 4u + 2u];
}

inline uint4 loadFaceAdj4(device const uint* raw, uint f) {
    if (kCompactTopo) {
        short4 d = ((device const short4*)raw)[f];
        return decodeDelta16x4(d, f);
    }
    return ((device const uint4*)raw)[f];
}

inline void evalFaceCand(
    uint v, float3 p, thread const DirectNeighbors& ring, uint f,
    device const StFaceGeo* faceGeo,
    device const uint* bodyIds,
    thread StVtTop& top
) {
    float worst = topWorst(top);
    if (worst == 0.0f || f == INVALID_ID || top.contains(f)) return;
    const StFaceGeo g = faceGeo[f];
    uint la = as_type<uint>(g.a.w), lb = as_type<uint>(g.b.w), lc = as_type<uint>(g.c.w);
    if (!stAcceptBody(v, la, bodyIds)) return;
    if (!kExternalBody && (v == la || v == lb || v == lc)) return;
    float3 triLo = min(g.a.xyz, min(g.b.xyz, g.c.xyz));
    float3 triHi = max(g.a.xyz, max(g.b.xyz, g.c.xyz));
    float3 gap = max(max(p - triHi, triLo - p), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= worst) return;
    float d2 = triangleDistSq(g.a.xyz, g.b.xyz, g.c.xyz, p);
    if (d2 < worst) {
        bool isLocal = !kExternalBody && (isDirectNeighbor(la, ring)
                    || isDirectNeighbor(lb, ring)
                    || isDirectNeighbor(lc, ring));
        if (isLocal && d2 >= LOCAL_CREASE_R2) return;
        top.insert(f, d2, isLocal);
    }
}

// ---------- Kernel 2: Spatio-Temporal Graph-JFA + Rotating Spatial Sampler VT Propagation ----------
kernel void st_prop_vt(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const StFaceGeo* faceGeo [[buffer(2)]],
    device const uint* vertGraph8 [[buffer(3)]],
    device const uint* faceAdj4 [[buffer(4)]],
    device const uint* faceHashCount [[buffer(5)]],
    device const uint* faceHashSlots [[buffer(6)]],
    device const uint* vtCandIn [[buffer(7)]],
    device uint* vtCandOut [[buffer(8)]],
    device atomic_uint* pairCounts [[buffer(9)]],
    device uint* vtPairV [[buffer(10)]],
    device uint* vtPairF [[buffer(11)]],
    device float4* prevPos4 [[buffer(12)]],
    device uint* doHashFlag [[buffer(13)]],
    device const uint* vertFace2 [[buffer(14)]],
    device uint* vtRevIn [[buffer(15)]],
    device atomic_uint* vtRevOut [[buffer(16)]],
    device const uint* vertAdj8Raw [[buffer(17)]],
    device const uint* vertPerm [[buffer(18), function_constant(kRemap)]],
    device const uint* facePerm [[buffer(19), function_constant(kRemap)]],
    device const uint* bodyIds [[buffer(20), function_constant(kHasBodyFilter)]],
    uint v [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (v == 0u) {
        doHashFlag[4] = doHashFlag[5];
    }

    uint4 emitF = uint4(INVALID_ID);
#if FCD_ST_TOP_K == 8
    uint4 emitFHi = uint4(INVALID_ID);
#endif
    uint emitCnt = 0u;

    if (v < u.vertexCount) {
        uint effDoHash = kAlwaysHash ? 1u : doHashFlag[u.detectCount & 1u];
#if FCD_ST_TOP_K == 8
        uint4 own = ((device const uint4*)vtCandIn)[v * 2u];
        uint4 ownHi = ((device const uint4*)vtCandIn)[v * 2u + 1u];
        uint4 rev = ((device uint4*)vtRevIn)[v * 2u];
        bool hasRev = any(rev != uint4(INVALID_ID));
        if (hasRev) {
            ((device uint4*)vtRevIn)[v * 2u] = uint4(INVALID_ID);
        }
        uint4 revHi = ((u.doHash & FCD_ST_FLAG_SIGNED_REV8) != 0u) ? ((device uint4*)vtRevIn)[v * 2u + 1u] : uint4(INVALID_ID);
        bool hasRevHi = any(revHi != uint4(INVALID_ID));
        if (hasRevHi) {
            ((device uint4*)vtRevIn)[v * 2u + 1u] = uint4(INVALID_ID);
        }
        bool hasSeed = (own.x != INVALID_ID) || hasRev || hasRevHi;
#else
        uint4 own = ((device const uint4*)vtCandIn)[v];
        uint4 rev = ((device uint4*)vtRevIn)[v];
        bool hasRev = any(rev != uint4(INVALID_ID));
        if (hasRev) {
            ((device uint4*)vtRevIn)[v] = uint4(INVALID_ID);
        }
        bool hasSeed = (own.x != INVALID_ID) || hasRev;
#endif
        if (!kAlwaysHash && effDoHash == 0u && !hasSeed) {
            for (uint k = 0u; k < 6u; k++) {
                uint nv = loadAdj8Elem(vertGraph8, v, k);
                if (nv != INVALID_ID && vtCandIn[nv * CAND_STRIDE] != INVALID_ID) {
                    hasSeed = true;
                    break;
                }
            }
        }
        if (!kAlwaysHash && effDoHash == 0u && !hasSeed) {
#if FCD_ST_TOP_K == 8
            ((device uint4*)vtCandOut)[v * 2u] = uint4(INVALID_ID);
            ((device uint4*)vtCandOut)[v * 2u + 1u] = uint4(INVALID_ID);
#else
            ((device uint4*)vtCandOut)[v] = uint4(INVALID_ID);
#endif
        } else {
            const DirectNeighbors ring = loadVertAdj8(vertAdj8Raw, v);
            float3 p = readV3(pos, v);
            if ((u.doHash & FCD_ST_DO_HASH_MASK) == 2u || (!kAlwaysHash && effDoHash != 0u)) {
                prevPos4[v] = float4(p, 0.0f);
            }
            float trackR2 = u.queryRadius * u.queryRadius;

            StVtTop top;
            top.init(trackR2);

            evalFaceCand(v, p, ring, own.x, faceGeo, bodyIds, top);
            evalFaceCand(v, p, ring, own.y, faceGeo, bodyIds, top);
            evalFaceCand(v, p, ring, own.z, faceGeo, bodyIds, top);
            evalFaceCand(v, p, ring, own.w, faceGeo, bodyIds, top);
#if FCD_ST_TOP_K == 8
            const bool recover = !kFastMode && (u.doHash & FCD_ST_FLAG_FAN_RECOVERY) != 0u;
            uint keep = INVALID_ID;
            if (recover && own.x != INVALID_ID) {
                const uint earlier = vtCandOut[v * CAND_STRIDE];
                const float limit = min(LOCAL_CREASE_R2, trackR2 * 0.0625f);
                const uint4 ids(top.id0, top.id1, top.id2, top.id3);
                const float4 ds(top.d0, top.d1, top.d2, top.d3);
                for (uint i = 0u; i < 4u; ++i) {
                    if (ids[i] == INVALID_ID || ds[i] >= limit || (top.locMask & (1u << i))) continue;
                    if (ids[i] == earlier) { keep = earlier; break; }
                    if (ids[i] == own.x) keep = own.x;
                }
            }
            if (ownHi.x != INVALID_ID) {
                evalFaceCand(v, p, ring, ownHi.x, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, ownHi.y, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, ownHi.z, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, ownHi.w, faceGeo, bodyIds, top);
            }
#endif

            if (hasRev) {
                evalFaceCand(v, p, ring, rev.x, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, rev.y, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, rev.z, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, rev.w, faceGeo, bodyIds, top);
            }
#if FCD_ST_TOP_K == 8
            if (hasRevHi) {
                evalFaceCand(v, p, ring, revHi.x, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, revHi.y, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, revHi.z, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, revHi.w, faceGeo, bodyIds, top);
            }
#endif

#if FCD_ST_TOP_K == 8
            // The output row still holds this owner's seeds from two searches ago.
            if (recover) {
                for (uint i = 4u; i < CAND_STRIDE; ++i)
                    evalFaceCand(v, p, ring, vtCandOut[v * CAND_STRIDE + i], faceGeo, bodyIds, top);
            }
#endif
            uint jfaCount = kFastMode ? 4u : 6u;
            for (uint k = 0u; k < jfaCount; k++) {
                uint nv = loadAdj8Elem(vertGraph8, v, k);
                if (nv == INVALID_ID) continue;
                if (kFastMode || kAlwaysHash) {
                    uint s0 = vtCandIn[nv * CAND_STRIDE];
                    if (s0 != INVALID_ID) {
                        evalFaceCand(v, p, ring, s0, faceGeo, bodyIds, top);
                    }
                } else {
#if FCD_ST_TOP_K == 8
                    uint4 seeds = ((device const uint4*)vtCandIn)[nv * 2u];
#else
                    uint4 seeds = ((device const uint4*)vtCandIn)[nv];
#endif
                    if (seeds.x != INVALID_ID) {
                        evalFaceCand(v, p, ring, seeds.x, faceGeo, bodyIds, top);
                        if (effDoHash == 0u && seeds.y != INVALID_ID) {
                            evalFaceCand(v, p, ring, seeds.y, faceGeo, bodyIds, top);
                        }
                    }
                }
            }

            if ((kAlwaysHash || effDoHash != 0u) && topWorst(top) > 0.0f) {
                device const uint* activeHashCount = faceHashCount + doHashFlag[5] * u.hashBuckets;
                float invC = u.invHashCell;
                int3 c0 = int3(floor(p * invC - 0.5f));
                uint hx0 = uint(c0.x) * 73856093u;
                uint hy0 = uint(c0.y) * 19349663u;
                uint hz0 = uint(c0.z) * 83492791u;
                for (uint dz = 0u; dz <= 1u; dz++) {
                    uint hz = hz0 + dz * 83492791u;
                    for (uint dy = 0u; dy <= 1u; dy++) {
                        uint hyz = hy0 + dy * 19349663u + hz;
                        for (uint dx = 0u; dx <= 1u; dx++) {
                            if (topWorst(top) == 0.0f) break;
                            uint h = (hx0 + dx * 73856093u + hyz) & u.hashMask;
                            uint cnt = activeHashCount[h];
                            if (cnt == 0u) continue;
                            const uint4 slotsLo = ((device const uint4*)faceHashSlots)[h * 2u];
                            evalFaceCand(v, p, ring, slotsLo.x, faceGeo, bodyIds, top);
                            if (cnt > 1u) evalFaceCand(v, p, ring, slotsLo.y, faceGeo, bodyIds, top);
                            if (cnt > 2u) evalFaceCand(v, p, ring, slotsLo.z, faceGeo, bodyIds, top);
                            if (cnt > 3u) evalFaceCand(v, p, ring, slotsLo.w, faceGeo, bodyIds, top);
                            if (cnt > 4u && topWorst(top) > 0.0f) {
                                const uint4 slotsHi = ((device const uint4*)faceHashSlots)[h * 2u + 1u];
                                evalFaceCand(v, p, ring, slotsHi.x, faceGeo, bodyIds, top);
                                if (cnt > 5u) evalFaceCand(v, p, ring, slotsHi.y, faceGeo, bodyIds, top);
                                if (cnt > 6u) evalFaceCand(v, p, ring, slotsHi.z, faceGeo, bodyIds, top);
                                if (cnt > 7u) evalFaceCand(v, p, ring, slotsHi.w, faceGeo, bodyIds, top);
                            }
                        }
                    }
                }
            }

            // Best-first frontier. The fast budget stops after K-1 = 3 expansions, which suffice on a
            // sheet (Lemma 2, applied to faces), instead of one pass over the two nearest entries, which
            // falls behind sliding contacts (paper Sec. 4.4).
            uint expansions = uint(top.id0 != INVALID_ID) + uint(top.id1 != INVALID_ID)
                            + uint(top.id2 != INVALID_ID) + uint(top.id3 != INVALID_ID);
            if (kFastMode) expansions = min(expansions, 3u);
            uint4 expanded = uint4(INVALID_ID);
            for (uint j = 0u; j < expansions; j++) {
                uint seed = INVALID_ID;
                if (top.id0 != INVALID_ID && !any(expanded == top.id0)) seed = top.id0;
                else if (top.id1 != INVALID_ID && !any(expanded == top.id1)) seed = top.id1;
                else if (top.id2 != INVALID_ID && !any(expanded == top.id2)) seed = top.id2;
                else if (top.id3 != INVALID_ID && !any(expanded == top.id3)) seed = top.id3;
                if (seed == INVALID_ID) break;
                expanded[j] = seed;
                const uint4 adjacent = loadFaceAdj4(faceAdj4, seed);
                evalFaceCand(v, p, ring, adjacent.x, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, adjacent.y, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, adjacent.z, faceGeo, bodyIds, top);
                evalFaceCand(v, p, ring, adjacent.w, faceGeo, bodyIds, top);
            }
            top.promoteNonLocal();

#if FCD_ST_TOP_K == 8
            // After a signed refresh in this step all eight faces are the nearest ones.
            const bool signedRefresh = !kAlwaysHash && doHashFlag[3] == 0u && doHashFlag[2] == u.detectCount;
            if (!signedRefresh && keep != INVALID_ID && top.id7 != INVALID_ID && !top.contains(keep)) {
                top.id7 = keep;
                top.locMask &= ~(1u << 7u);
            }
            ((device uint4*)vtCandOut)[v * 2u] = uint4(top.id0, top.id1, top.id2, top.id3);
            ((device uint4*)vtCandOut)[v * 2u + 1u] = uint4(top.id4, top.id5, top.id6, top.id7);
#else
            ((device uint4*)vtCandOut)[v] = uint4(top.id0, top.id1, top.id2, top.id3);
#endif

            if (top.id0 != INVALID_ID) {
                uint2 vf = ((device const uint2*)vertFace2)[v];
                uint myF0 = vf.x;
                if (myF0 != INVALID_ID) {
                    uint myF1 = (vf.y != INVALID_ID) ? vf.y : myF0;
                    uint baseSlot = ((v * 2654435761u) + u.detectCount) % 3u;
                    uint nlDone = 0u;
                    uint nlSlot = baseSlot;
                    uint corner = (v + u.detectCount) % 3u;
                    uint ids[4] = { top.id0, top.id1, top.id2, top.id3 };
#if FCD_ST_TOP_K == 8
                    bool locs[4] = { (top.locMask & 1u) != 0u, (top.locMask & 2u) != 0u,
                                     (top.locMask & 4u) != 0u, (top.locMask & 8u) != 0u };
#else
                    bool locs[4] = { top.l0, top.l1, top.l2, top.l3 };
#endif
                    for (uint k = 0u; k < 4u; k++) {
                        uint fk = ids[k];
                        if (fk == INVALID_ID) continue;
                        const uint3 fv = uint3(as_type<uint>(faceGeo[fk].a.w), as_type<uint>(faceGeo[fk].b.w), as_type<uint>(faceGeo[fk].c.w));
                        if (!locs[k]) {
                            if (nlDone == 0u) {
                                uint s0 = baseSlot;
                                uint s1 = (s0 == 2u) ? 0u : (s0 + 1u);
                                uint s2 = (s1 == 2u) ? 0u : (s1 + 1u);
                                atomic_store_explicit(&vtRevOut[fv.x * CAND_STRIDE + s0], myF0, memory_order_relaxed);
                                atomic_store_explicit(&vtRevOut[fv.y * CAND_STRIDE + s1], myF1, memory_order_relaxed);
                                atomic_store_explicit(&vtRevOut[fv.z * CAND_STRIDE + s2], myF0, memory_order_relaxed);
                                nlSlot = s1;
                            } else {
                                uint tv = fv[corner];
                                atomic_store_explicit(&vtRevOut[tv * CAND_STRIDE + nlSlot], (nlDone & 1u) != 0u ? myF1 : myF0, memory_order_relaxed);
                                nlSlot = (nlSlot == 2u) ? 0u : (nlSlot + 1u);
                                corner = (corner == 2u) ? 0u : (corner + 1u);
                            }
                            nlDone++;
                        } else {
                            uint fa = fv.x, fb = fv.y, fc = fv.z;
                            uint oppV = !isDirectNeighbor(fa, ring) ? fa
                                      : (!isDirectNeighbor(fb, ring) ? fb
                                      : (!isDirectNeighbor(fc, ring) ? fc : INVALID_ID));
                            if (oppV != INVALID_ID) {
                                atomic_store_explicit(&vtRevOut[oppV * CAND_STRIDE + 3u], ((k + u.detectCount) & 1u) != 0u ? myF1 : myF0, memory_order_relaxed);
                            }
                        }
                    }
                }
                emitF = uint4(top.id0, top.id1, top.id2, top.id3);
#if FCD_ST_TOP_K == 8
                emitFHi = uint4(top.id4, top.id5, top.id6, top.id7);
                emitCnt = 1u + uint(top.id1 != INVALID_ID) + uint(top.id2 != INVALID_ID) + uint(top.id3 != INVALID_ID)
                        + uint(top.id4 != INVALID_ID) + uint(top.id5 != INVALID_ID) + uint(top.id6 != INVALID_ID) + uint(top.id7 != INVALID_ID);
#else
                emitCnt = 1u + uint(top.id1 != INVALID_ID) + uint(top.id2 != INVALID_ID) + uint(top.id3 != INVALID_ID);
#endif
            }
        }
    }

    if ((u.doHash & FCD_ST_FLAG_NO_EMIT) != 0u) return;
    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[0], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxVtPairs) ? min(emitCnt, u.maxVtPairs - dst) : 0u;
        uint extV = (maxW > 0u && kRemap) ? vertPerm[v] : v;
        if (maxW > 0u) { vtPairV[dst]      = extV; vtPairF[dst]      = kRemap ? facePerm[emitF.x] : emitF.x; }
        if (maxW > 1u) { vtPairV[dst + 1u] = extV; vtPairF[dst + 1u] = kRemap ? facePerm[emitF.y] : emitF.y; }
        if (maxW > 2u) { vtPairV[dst + 2u] = extV; vtPairF[dst + 2u] = kRemap ? facePerm[emitF.z] : emitF.z; }
        if (maxW > 3u) { vtPairV[dst + 3u] = extV; vtPairF[dst + 3u] = kRemap ? facePerm[emitF.w] : emitF.w; }
#if FCD_ST_TOP_K == 8
        if (maxW > 4u) {
            vtPairV[dst + 4u] = extV; vtPairF[dst + 4u] = kRemap ? facePerm[emitFHi.x] : emitFHi.x;
            if (maxW > 5u) { vtPairV[dst + 5u] = extV; vtPairF[dst + 5u] = kRemap ? facePerm[emitFHi.y] : emitFHi.y; }
            if (maxW > 6u) { vtPairV[dst + 6u] = extV; vtPairF[dst + 6u] = kRemap ? facePerm[emitFHi.z] : emitFHi.z; }
            if (maxW > 7u) { vtPairV[dst + 7u] = extV; vtPairF[dst + 7u] = kRemap ? facePerm[emitFHi.w] : emitFHi.w; }
        }
#endif
    }
}

inline bool evalEdgeCand(
    uint extE, uint u0, uint u1, float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    thread const DirectNeighbors& adjU0,
    thread const DirectNeighbors& adjU1,
    uint oe, device const StEdgeGeo* edgeGeo, device const uint* edgePerm,
    device const uint* bodyIds,
    thread StTop& top
) {
    float worst = topWorst(top);
    if (worst == 0.0f || oe == INVALID_ID) return false;
    uint extOe = kRemap ? edgePerm[oe] : oe;
    if (extOe <= extE || top.contains(oe)) return false;
    const StEdgeGeo g = edgeGeo[oe];
    uint v0 = as_type<uint>(g.p0.w), v1 = as_type<uint>(g.p1.w);
    if (!stAcceptBody(u0, v0, bodyIds)) return false;
    if (!kExternalBody && (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1)) return false;
    float3 q0 = g.p0.xyz;
    float3 q1 = g.p1.xyz;
    float3 d2 = q1 - q0;
    float3 gap = max(max(loP - max(q0, q1), min(q0, q1) - hiP), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= worst) return false;
    float eLenSq = dot(d2, d2);
    float invE = (eLenSq >= 0x1p-126f) ? (1.0f / eLenSq) : 0.0f;
    float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
    if (dist2 < worst) {
        if (!kExternalBody && dist2 >= LOCAL_CREASE_R2 &&
            (isDirectNeighbor(v0, adjU0) || isDirectNeighbor(v1, adjU0) ||
             isDirectNeighbor(v0, adjU1) || isDirectNeighbor(v1, adjU1))) return false;
        top.insert(oe, dist2);
        return true;
    }
    return false;
}

inline void mergeWarpTop4(thread StTop& top) {
    for (ushort offset = 1u; offset <= 16u; offset <<= 1u) {
        uint oi0 = simd_shuffle_xor(top.id0, offset);
        float od0 = simd_shuffle_xor(top.d0, offset);
        if (oi0 != INVALID_ID && !top.contains(oi0)) top.insert(oi0, od0);
        uint oi1 = simd_shuffle_xor(top.id1, offset);
        float od1 = simd_shuffle_xor(top.d1, offset);
        if (oi1 != INVALID_ID && !top.contains(oi1)) top.insert(oi1, od1);
        uint oi2 = simd_shuffle_xor(top.id2, offset);
        float od2 = simd_shuffle_xor(top.d2, offset);
        if (oi2 != INVALID_ID && !top.contains(oi2)) top.insert(oi2, od2);
        uint oi3 = simd_shuffle_xor(top.id3, offset);
        float od3 = simd_shuffle_xor(top.d3, offset);
        if (oi3 != INVALID_ID && !top.contains(oi3)) top.insert(oi3, od3);
#if FCD_ST_TOP_K == 8
        uint oi4 = simd_shuffle_xor(top.id4, offset);
        float od4 = simd_shuffle_xor(top.d4, offset);
        if (oi4 != INVALID_ID && !top.contains(oi4)) top.insert(oi4, od4);
        uint oi5 = simd_shuffle_xor(top.id5, offset);
        float od5 = simd_shuffle_xor(top.d5, offset);
        if (oi5 != INVALID_ID && !top.contains(oi5)) top.insert(oi5, od5);
        uint oi6 = simd_shuffle_xor(top.id6, offset);
        float od6 = simd_shuffle_xor(top.d6, offset);
        if (oi6 != INVALID_ID && !top.contains(oi6)) top.insert(oi6, od6);
        uint oi7 = simd_shuffle_xor(top.id7, offset);
        float od7 = simd_shuffle_xor(top.d7, offset);
        if (oi7 != INVALID_ID && !top.contains(oi7)) top.insert(oi7, od7);
#endif
    }
}

// Wide scan for one edge `we`, run by the whole SIMD group: lanes 0..27 cover the 7 cells of the
// 2x2x2 midpoint block other than this step's rotation cell (4 lanes per cell, slots s and s+4),
// seeded with the edge's current list `t`. The merge runs only if some lane inserted a candidate.
// On return every lane holds the merged list.
inline void wideCellScan(
    uint we, uint extWe, constant StMetalParams& u, device const StEdgeGeo* edgeGeo,
    device const uint* vertAdj8Raw, device const uint* faceHashCount, device const uint* faceHashSlots,
    device const uint* faceEdges, device const uint* edgePerm, device const uint* bodyIds, uint lane, thread StTop& t
) {
    uint i0 = t.id0, i1 = t.id1, i2 = t.id2, i3 = t.id3;
#if FCD_ST_TOP_K == 8
    uint i4 = t.id4, i5 = t.id5, i6 = t.id6, i7 = t.id7;
#endif
    if (lane < 28u) {
        const StEdgeGeo g = edgeGeo[we];
        float3 p0 = g.p0.xyz;
        float3 p1 = g.p1.xyz;
        float3 d1 = p1 - p0;
        float aLenSq = dot(d1, d1);
        float invA = (aLenSq >= 0x1p-126f) ? (1.0f / aLenSq) : 0.0f;
        float3 loP = min(p0, p1);
        float3 hiP = max(p0, p1);
        uint u0 = as_type<uint>(g.p0.w);
        uint u1 = as_type<uint>(g.p1.w);
        const DirectNeighbors adjU0 = loadVertAdj8(vertAdj8Raw, u0);
        const DirectNeighbors adjU1 = loadVertAdj8(vertAdj8Raw, u1);
        uint rot = ((u.detectCount * 2654435761u) >> 29) ^ (extWe & 7u);
        uint cc = rot ^ (1u + (lane >> 2u));
        float3 cellPos = (p0 + p1) * (0.5f * u.invHashCell)
                       + float3(float(cc & 1u), float((cc >> 1) & 1u), float(cc >> 2)) - 0.5f;
        uint h = hashCell3(int3(floor(cellPos)), u.hashMask);
        uint cnt = min(faceHashCount[h], HASH_SLOTS_VT);
        for (uint s = lane & 3u; s < cnt; s += 4u) {
            uint f = faceHashSlots[h * 8u + s];
            uint3 es = uint3(((device const packed_uint3*)faceEdges)[f]);
            for (uint k = 0u; k < 3u; k++) {
                uint fe = es[k];
                if (fe == INVALID_ID) continue;
                evalEdgeCand(extWe, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, bodyIds, t);
            }
        }
    }
#if FCD_ST_TOP_K == 8
    bool changed = (t.id0 != i0 || t.id1 != i1 || t.id2 != i2 || t.id3 != i3 ||
                    t.id4 != i4 || t.id5 != i5 || t.id6 != i6 || t.id7 != i7);
#else
    bool changed = (t.id0 != i0 || t.id1 != i1 || t.id2 != i2 || t.id3 != i3);
#endif
    if (simd_any(changed)) mergeWarpTop4(t);
}

#if FCD_ST_TOP_K == 8
inline void pushEeEmit(uint id, uint extE, device const uint* edgePerm, thread uint4& emitLo, thread uint4& emitHi, thread uint& emitCnt) {
    if (id != INVALID_ID) {
        uint ex = kRemap ? edgePerm[id] : id;
        if (ex > extE) {
            if (emitCnt < 4u) emitLo[emitCnt] = ex;
            else              emitHi[emitCnt - 4u] = ex;
            emitCnt++;
        }
    }
}

inline void storeEeList(
    device uint* eeCandOut, device const uint* edgePerm, uint e, uint extE, thread const StTop& top,
    thread uint4& emitLo, thread uint4& emitHi, thread uint& emitCnt
) {
    ((device uint4*)eeCandOut)[e * 2u] = uint4(top.id0, top.id1, top.id2, top.id3);
    ((device uint4*)eeCandOut)[e * 2u + 1u] = uint4(top.id4, top.id5, top.id6, top.id7);
    pushEeEmit(top.id0, extE, edgePerm, emitLo, emitHi, emitCnt);
    pushEeEmit(top.id1, extE, edgePerm, emitLo, emitHi, emitCnt);
    pushEeEmit(top.id2, extE, edgePerm, emitLo, emitHi, emitCnt);
    pushEeEmit(top.id3, extE, edgePerm, emitLo, emitHi, emitCnt);
    if (top.id4 != INVALID_ID) {
        pushEeEmit(top.id4, extE, edgePerm, emitLo, emitHi, emitCnt);
        pushEeEmit(top.id5, extE, edgePerm, emitLo, emitHi, emitCnt);
        pushEeEmit(top.id6, extE, edgePerm, emitLo, emitHi, emitCnt);
        pushEeEmit(top.id7, extE, edgePerm, emitLo, emitHi, emitCnt);
    }
}
#else
inline void storeEeList(
    device uint* eeCandOut, device const uint* edgePerm, uint e, uint extE, thread const StTop& top,
    thread uint4& emitE, thread uint& emitCnt
) {
    ((device uint4*)eeCandOut)[e] = uint4(top.id0, top.id1, top.id2, top.id3);
    if (top.id0 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id0] : top.id0; if (ex > extE) emitE[emitCnt++] = ex; }
    if (top.id1 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id1] : top.id1; if (ex > extE) emitE[emitCnt++] = ex; }
    if (top.id2 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id2] : top.id2; if (ex > extE) emitE[emitCnt++] = ex; }
    if (top.id3 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id3] : top.id3; if (ex > extE) emitE[emitCnt++] = ex; }
}
#endif

// Endpoint lists are individually unique. Keep the first occurrence
// in the existing xy/xy/zw/zw visitation order.
inline uint stEeFaceMask(uint4 a, uint4 b) {
    bool4 keepA = a != INVALID_ID;
    bool4 keepB = (b != INVALID_ID) & (b != a.x) & (b != a.y);
    keepA.zw = keepA.zw & (a.zw != b.x) & (a.zw != b.y);
    keepB.zw = keepB.zw & (b.zw != a.z) & (b.zw != a.w);
    uint4 bits = select(uint4(0u), uint4(1u, 2u, 16u, 32u), keepA)
               | select(uint4(0u), uint4(4u, 8u, 64u, 128u), keepB);
    return bits.x | bits.y | bits.z | bits.w;
}

#if FCD_ST_TOP_K == 8
// Called after the wide scan. Never change the seven leading entries.
// Cross-owner reads use only the immutable input from the preceding search.
inline void recoverEdgeTail(
    uint e, uint extE, uint keep, device const StEdgeGeo* edgeGeo,
    device const uint* edgeAdj8, device const uint* prev, device const uint* vertAdj8Raw,
    device const uint* edgePerm, device const uint* bodyIds, thread StTop& top
) {
    if (top.id7 == INVALID_ID) return;
    const bool displaced = keep != INVALID_ID && !top.contains(keep);
    const bool tied = !kExternalBody && top.d0 < top.d1 && top.d7 <= top.d1 * 1.00001f;
    if (!displaced && !tied) return;

    const StEdgeGeo g = edgeGeo[e];
    const float3 p0 = g.p0.xyz, p1 = g.p1.xyz, d1 = p1 - p0;
    const float a = dot(d1, d1);
    if (displaced) {
        // Both unconstrained closest points must lie away from the endpoints.
        const StEdgeGeo q = edgeGeo[keep];
        const float3 d2 = q.p1.xyz - q.p0.xyz, r = p0 - q.p0.xyz;
        const float3 n = cross(d1, d2);
        const float den = dot(n, n), pad = den * 0.125f;
        const float s = dot(cross(d2, r), n), t = dot(cross(d1, r), n);
        if (den > 1.0e-12f * a * dot(d2, d2) && min(s, t) > pad && max(s, t) < den - pad)
            top.id7 = keep;
    }
    if (!tied) return;
    const uint row = e * CAND_STRIDE;
    const uint lead = prev[row];
    if (lead == INVALID_ID) return;
    const uint v = as_type<uint>(edgeGeo[lead].p0.w);
    const uint w = as_type<uint>(edgeGeo[lead].p1.w);
    bool atV = true, atW = true;
    for (uint i = 1u; i < CAND_STRIDE; ++i) {
        const uint id = prev[row + i];
        if (id == INVALID_ID) return;
        const uint x = as_type<uint>(edgeGeo[id].p0.w), y = as_type<uint>(edgeGeo[id].p1.w);
        atV = atV && (x == v || y == v);
        atW = atW && (x == w || y == w);
        if (!atV && !atW) return;
    }
    const uint u0 = as_type<uint>(g.p0.w), u1 = as_type<uint>(g.p1.w);
    const float invA = a > 1.0e-12f ? 1.0f / a : 0.0f;
    uint seed = INVALID_ID;
    float best = INFINITY;
    for (uint i = 0u; i < CAND_STRIDE; ++i) {
        const uint link = prev[prev[row + i] * CAND_STRIDE];
        if (link == INVALID_ID) continue;
        const StEdgeGeo h = edgeGeo[link];
        for (uint j = 0u; j < 2u; ++j) {
            const float4 end = j ? h.p1 : h.p0;
            const uint id = as_type<uint>(end.w);
            if (id == u0 || id == u1) continue;
            const float3 r = end.xyz - p0;
            const float3 delta = r - d1 * saturate(dot(r, d1) * invA);
            const float ds = dot(delta, delta);
            if (ds < best || (ds == best && link < seed)) { best = ds; seed = link; }
        }
    }
    if (seed == INVALID_ID) return;
    const DirectNeighbors adj0 = loadVertAdj8(vertAdj8Raw, u0);
    const DirectNeighbors adj1 = loadVertAdj8(vertAdj8Raw, u1);
    StTop probe;
    probe.init(top.d0 * 0.99999f);
    for (uint i = 0u; i < 7u; ++i) {
        const uint id = i == 6u ? seed : loadAdj8Elem(edgeAdj8, seed, i);
        evalEdgeCand(extE, u0, u1, p0, d1, a, (a >= 0x1p-126f ? 1.0f / a : 0.0f), min(p0, p1), max(p0, p1),
                     adj0, adj1, id, edgeGeo, edgePerm, bodyIds, probe);
    }
    if (probe.id0 != INVALID_ID) top.id7 = probe.id0;
}
#endif

// ---------- Kernel 3a: Short-Edge VT-Face-Derived + Graph-JFA EE Propagation ----------
kernel void st_prop_ee(
    constant StMetalParams& u [[buffer(0)]],
    device const StEdgeGeo* edgeGeo [[buffer(1)]],
    device const uint* edgeAdj8 [[buffer(3)]],
    device const uint* vtCandOut [[buffer(4)]],
    device const uint* faceEdges [[buffer(5)]],
    device const uint* eeCandIn [[buffer(6)]],
    device uint* eeCandOut [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* eePair0 [[buffer(9)]],
    device uint* eePair1 [[buffer(10)]],
    device const uint* vertAdj8Raw [[buffer(11)]],
    device const uint* faceHashCount [[buffer(12)]],
    device const uint* faceHashSlots [[buffer(13)]],
    device uint* doHashFlag [[buffer(14)]],
    device uint* eeRevIn [[buffer(15)]],
    device atomic_uint* eeRevOut [[buffer(16)]],
    device const uint* edgePerm [[buffer(17), function_constant(kRemap)]],
    device atomic_uint* indirectArgs [[buffer(18)]],
    device const uint* bodyIds [[buffer(19), function_constant(kHasBodyFilter)]],
    uint e [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // Idempotent prevBuf commit (also done in st_prop_vt) + post-consumption reset of
    // current cflSlot indirect count (runs after st_prop_ee_long's buffer barrier).
    if (e == 0u) {
        doHashFlag[4] = doHashFlag[5];
        atomic_store_explicit(&indirectArgs[(u.detectCount & 1u) * 4u], 0u, memory_order_relaxed);
    }
    uint4 emitE = uint4(INVALID_ID);
#if FCD_ST_TOP_K == 8
    uint4 emitEHi = uint4(INVALID_ID);
    const bool recover = !kFastMode && (u.doHash & FCD_ST_FLAG_FAN_RECOVERY) != 0u;
    uint keep = INVALID_ID;
#endif
    uint emitCnt = 0u;
    uint extE = e;
    StTop top;
    bool listOut = false;
    bool wideLane = false;
    if (kWideScan) top.init(u.queryRadius * u.queryRadius);

    if (e < u.edgeCount) {
        const StEdgeGeo self = edgeGeo[e];
        float3 p0 = self.p0.xyz;
        float3 p1 = self.p1.xyz;
        float3 d1 = p1 - p0;
        float aLenSq = dot(d1, d1);
        float trackR2 = u.queryRadius * u.queryRadius;
        if (aLenSq <= 4.0f * trackR2) {
            uint effDoHash = kAlwaysHash ? 1u : doHashFlag[u.detectCount & 1u];
            uint u0 = as_type<uint>(self.p0.w);
            uint u1 = as_type<uint>(self.p1.w);
#if FCD_ST_TOP_K == 8
            uint4 vt0 = ((device const uint4*)vtCandOut)[u0 * 2u];
            uint4 vt1 = ((device const uint4*)vtCandOut)[u1 * 2u];
            uint4 own = ((device const uint4*)eeCandIn)[e * 2u];
            uint4 ownHi = ((device const uint4*)eeCandIn)[e * 2u + 1u];
            uint4 revE = ((device uint4*)eeRevIn)[e * 2u];
            bool hasRevE = any(revE != uint4(INVALID_ID));
            if (hasRevE) {
                ((device uint4*)eeRevIn)[e * 2u] = uint4(INVALID_ID);
            }
            uint4 revEHi = ((u.doHash & FCD_ST_FLAG_SIGNED_REV8) != 0u) ? ((device uint4*)eeRevIn)[e * 2u + 1u] : uint4(INVALID_ID);
            bool hasRevEHi = any(revEHi != uint4(INVALID_ID));
            if (hasRevEHi) {
                ((device uint4*)eeRevIn)[e * 2u + 1u] = uint4(INVALID_ID);
            }
            bool hasSeed = own.x != INVALID_ID || vt0.x != INVALID_ID || vt1.x != INVALID_ID || hasRevE || hasRevEHi;
#else
            uint4 vt0 = ((device const uint4*)vtCandOut)[u0];
            uint4 vt1 = ((device const uint4*)vtCandOut)[u1];
            uint4 own = ((device const uint4*)eeCandIn)[e];
            uint4 revE = ((device uint4*)eeRevIn)[e];
            bool hasRevE = any(revE != uint4(INVALID_ID));
            if (hasRevE) {
                ((device uint4*)eeRevIn)[e] = uint4(INVALID_ID);
            }
            bool hasSeed = own.x != INVALID_ID || vt0.x != INVALID_ID || vt1.x != INVALID_ID || hasRevE;
#endif
            if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {
                for (uint k = 0u; k < 6u; k++) {
                    uint ne = loadAdj8Elem(edgeAdj8, e, k);
                    if (ne == INVALID_ID) break;
                    if (eeCandIn[ne * CAND_STRIDE] != INVALID_ID) {
                        hasSeed = true;
                        break;
                    }
                }
            }
            if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {
#if FCD_ST_TOP_K == 8
                ((device uint4*)eeCandOut)[e * 2u] = uint4(INVALID_ID);
                ((device uint4*)eeCandOut)[e * 2u + 1u] = uint4(INVALID_ID);
#else
                ((device uint4*)eeCandOut)[e] = uint4(INVALID_ID);
#endif
            } else {
                extE = kRemap ? edgePerm[e] : e;
                float invA = (aLenSq >= 0x1p-126f) ? (1.0f / aLenSq) : 0.0f;
                float3 loP = min(p0, p1);
                float3 hiP = max(p0, p1);

                const DirectNeighbors adjU0 = loadVertAdj8(vertAdj8Raw, u0);
                const DirectNeighbors adjU1 = loadVertAdj8(vertAdj8Raw, u1);

                top.init(trackR2);

                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.x, edgeGeo, edgePerm, bodyIds, top);
#if FCD_ST_TOP_K == 8
                if (recover && top.d0 < min(LOCAL_CREASE_R2, trackR2 * 0.0625f))
                    keep = top.id0;
#endif
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.y, edgeGeo, edgePerm, bodyIds, top);
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.z, edgeGeo, edgePerm, bodyIds, top);
                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.w, edgeGeo, edgePerm, bodyIds, top);
#if FCD_ST_TOP_K == 8
                if (ownHi.x != INVALID_ID) {
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ownHi.x, edgeGeo, edgePerm, bodyIds, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ownHi.y, edgeGeo, edgePerm, bodyIds, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ownHi.z, edgeGeo, edgePerm, bodyIds, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ownHi.w, edgeGeo, edgePerm, bodyIds, top);
                }
#endif

                // On off-hash steps no spatial probe follows, so fold reverse feedback early to tighten top.d3.
                if (!kAlwaysHash && effDoHash == 0u && hasRevE) {
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.x, edgeGeo, edgePerm, bodyIds, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.y, edgeGeo, edgePerm, bodyIds, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.z, edgeGeo, edgePerm, bodyIds, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.w, edgeGeo, edgePerm, bodyIds, top);
                }
#if FCD_ST_TOP_K == 8
                if (!kAlwaysHash && effDoHash == 0u && hasRevEHi) {
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revEHi.x, edgeGeo, edgePerm, bodyIds, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revEHi.y, edgeGeo, edgePerm, bodyIds, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revEHi.z, edgeGeo, edgePerm, bodyIds, top);
                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revEHi.w, edgeGeo, edgePerm, bodyIds, top);
                }
#endif

#if FCD_ST_TOP_K == 8
                if (recover) {
                    for (uint i = 4u; i < CAND_STRIDE; ++i)
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1,
                                     eeCandOut[e * CAND_STRIDE + i], edgeGeo, edgePerm, bodyIds, top);
                }
#endif
                uint secondarySlot = fcd_st_ee_secondary_slot(u.edgeProbePhase, 4u, kFastMode);
                if (kFastMode) {
                    uint r = u.edgeProbePhase % 3u;
                    for (uint nbrOff = 0u; nbrOff < 2u; nbrOff++) {
                        uint ne = loadAdj8Elem(edgeAdj8, e, r * 2u + nbrOff);
                        if (ne == INVALID_ID && r != 0u) ne = loadAdj8Elem(edgeAdj8, e, nbrOff);
                        if (ne == INVALID_ID) continue;
#if FCD_ST_TOP_K == 8
                        uint4 seeds = ((device const uint4*)eeCandIn)[ne * 2u];
#else
                        uint4 seeds = ((device const uint4*)eeCandIn)[ne];
#endif
                        if (seeds.x == INVALID_ID) continue;
                        uint secondary = seeds[secondarySlot];
                        if (secondary == INVALID_ID) secondary = seeds.y;
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, seeds.x, edgeGeo, edgePerm, bodyIds, top);
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, secondary, edgeGeo, edgePerm, bodyIds, top);
                    }
                } else {
                    const uint4 jfaLo = loadAdj8Lo4(edgeAdj8, e);
                    const uint2 jfaHi = (jfaLo.w != INVALID_ID) ? loadAdj8Mid2(edgeAdj8, e) : uint2(INVALID_ID);
                    for (uint k = 0u; k < 6u; k++) {
                        uint ne = (k < 4u) ? jfaLo[k] : jfaHi[k - 4u];
                        if (ne == INVALID_ID) break;
#if FCD_ST_TOP_K == 8
                        uint4 seeds = ((device const uint4*)eeCandIn)[ne * 2u];
#else
                        uint4 seeds = ((device const uint4*)eeCandIn)[ne];
#endif
                        if (seeds.x == INVALID_ID) continue;
                        uint secondary = seeds[secondarySlot];
                        if (secondary == INVALID_ID) secondary = seeds.y;
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, seeds.x, edgeGeo, edgePerm, bodyIds, top);
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, secondary, edgeGeo, edgePerm, bodyIds, top);
                    }
                }

                uint eeRevSlot = ((e * 2654435761u) + u.detectCount) & 3u;
                bool sentReverse = false;
                // VT-derived EE: every face in both endpoints' VT lists, in both budgets (paper Sec. 4.4).
                if (vt0.x != INVALID_ID || vt1.x != INVALID_ID) {
                    uint4 lo = uint4(vt0.xy, vt1.xy);
                    uint4 hi = uint4(vt0.zw, vt1.zw);
                    uint pending = stEeFaceMask(vt0, vt1);
                    while (pending != 0u) {
                        uint i = ctz(pending);
                        pending &= pending - 1u;
                        uint f = i < 4u ? lo[i & 3u] : hi[i & 3u];
                        uint3 es = uint3(((device const packed_uint3*)faceEdges)[f]);
                        for (uint k = 0u; k < 3u; k++) {
                            uint fe = es[k];
                            if (fe == INVALID_ID) continue;
                            uint extFe = kRemap ? edgePerm[fe] : fe;
                            if (extFe < extE) {
                                sentReverse = true;
                                atomic_store_explicit(&eeRevOut[fe * CAND_STRIDE + ((eeRevSlot + k) & 3u)], e, memory_order_relaxed);
                            } else {
                                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, bodyIds, top);
                            }
                        }
                    }
                }

                if (kAlwaysHash || effDoHash != 0u) {
                    bool openSlot = topWorst(top) == trackR2;
                    if (openSlot || sentReverse) {
                        device const uint* activeHashCount = faceHashCount + doHashFlag[5] * u.hashBuckets;
                        float3 cellPos = (p0 + p1) * (0.5f * u.invHashCell);
                        if (kWideScan) {
                            wideLane = openSlot &&
                                       activeHashCount[hashCell3(int3(floor(cellPos)), u.hashMask)] > ST_WIDE_SCAN_MIN_FILL;
                        }
                        if (openSlot) {
                            uint rot = ((u.detectCount * 2654435761u) >> 29) ^ (extE & 7u);
                            cellPos += float3(float(rot & 1u), float((rot >> 1) & 1u), float(rot >> 2)) - 0.5f;
                        }
                        uint h = hashCell3(int3(floor(cellPos)), u.hashMask);
                        uint cnt = min(activeHashCount[h], HASH_SLOTS_VT);
                        for (uint s = 0u; s < cnt; s++) {
                            uint f = faceHashSlots[h * 8u + s];
                            uint3 es = uint3(((device const packed_uint3*)faceEdges)[f]);
                            for (uint k = 0u; k < 3u; k++) {
                                uint fe = es[k];
                                if (fe == INVALID_ID) continue;
                                uint extFe = kRemap ? edgePerm[fe] : fe;
                                if (extFe < extE) {
                                    if (openSlot) {
                                        atomic_store_explicit(&eeRevOut[fe * CAND_STRIDE + ((eeRevSlot + s + k) & 3u)], e, memory_order_relaxed);
                                    }
                                } else {
                                    evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, bodyIds, top);
                                }
                            }
                        }
                    }

                    if (hasRevE) {
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.x, edgeGeo, edgePerm, bodyIds, top);
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.y, edgeGeo, edgePerm, bodyIds, top);
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.z, edgeGeo, edgePerm, bodyIds, top);
                        evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, revE.w, edgeGeo, edgePerm, bodyIds, top);
                    }
                }

                // Expand four wings per seed. Standard runs up to three best-first
                // expansions. Fast selects a single seed using the previous cache.
                if (kFastMode) {
                    uint seed = fcd_st_fast_wing_seed(own.x, top.id0, top.id1);
                    if (seed != INVALID_ID) {
                        const uint4 wings = loadAdj8Lo4(edgeAdj8, seed);
                        for (uint k = 0u; k < 4u; k++) {
                            uint ne = wings[k];
                            if (ne == INVALID_ID) continue;
                            uint extNe = kRemap ? edgePerm[ne] : ne;
                            if (extNe < extE) {
                                atomic_store_explicit(&eeRevOut[ne * CAND_STRIDE + ((eeRevSlot + k) & 3u)], e, memory_order_relaxed);
                            } else {
                                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, bodyIds, top);
                            }
                        }
                    }
                } else {
                    uint expansions = (top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u)
                                    + (top.id2 != INVALID_ID ? 1u : 0u);
                    uint exp0 = INVALID_ID, exp1 = INVALID_ID;
                    for (uint j = 0u; j < expansions; j++) {
                        uint seed = INVALID_ID;
                        if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1) seed = top.id0;
                        else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1) seed = top.id1;
                        else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1) seed = top.id2;
                        else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1) seed = top.id3;
                        if (seed == INVALID_ID) break;
                        if (j == 0u) exp0 = seed;
                        else if (j == 1u) exp1 = seed;
                        const uint4 wings = loadAdj8Lo4(edgeAdj8, seed);
                        for (uint k = 0u; k < 4u; k++) {
                            uint ne = wings[k];
                            if (ne == INVALID_ID) continue;
                            uint extNe = kRemap ? edgePerm[ne] : ne;
                            if (extNe < extE) {
                                atomic_store_explicit(&eeRevOut[ne * CAND_STRIDE + ((eeRevSlot + j + k) & 3u)], e, memory_order_relaxed);
                            } else {
                                evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, bodyIds, top);
                            }
                        }
                    }
                }

                if (kWideScan) {
                    listOut = true;
                } else {
#if FCD_ST_TOP_K == 8
                    if (recover) recoverEdgeTail(e, extE, keep, edgeGeo, edgeAdj8, eeCandIn, vertAdj8Raw, edgePerm, bodyIds, top);
                    storeEeList(eeCandOut, edgePerm, e, extE, top, emitE, emitEHi, emitCnt);
#else
                    storeEeList(eeCandOut, edgePerm, e, extE, top, emitE, emitCnt);
#endif
                }
            }
        }
    }

    if (kWideScan) {
        // Deferred wide scans: one cooperative SIMD-group pass per flagged lane, so the hot path above
        // keeps its register footprint and lanes without a wide scan pay only the ballot.
        uint wideMask = uint(simd_vote::vote_t(simd_ballot(wideLane)));
        while (wideMask != 0u) {
            ushort src = ushort(ctz(wideMask));
            wideMask &= wideMask - 1u;
            StTop t;
            t.id0 = simd_shuffle(top.id0, src); t.d0 = simd_shuffle(top.d0, src);
            t.id1 = simd_shuffle(top.id1, src); t.d1 = simd_shuffle(top.d1, src);
            t.id2 = simd_shuffle(top.id2, src); t.d2 = simd_shuffle(top.d2, src);
            t.id3 = simd_shuffle(top.id3, src); t.d3 = simd_shuffle(top.d3, src);
#if FCD_ST_TOP_K == 8
            t.id4 = simd_shuffle(top.id4, src); t.d4 = simd_shuffle(top.d4, src);
            t.id5 = simd_shuffle(top.id5, src); t.d5 = simd_shuffle(top.d5, src);
            t.id6 = simd_shuffle(top.id6, src); t.d6 = simd_shuffle(top.d6, src);
            t.id7 = simd_shuffle(top.id7, src); t.d7 = simd_shuffle(top.d7, src);
#endif
            wideCellScan(simd_shuffle(e, src), simd_shuffle(extE, src), u, edgeGeo, vertAdj8Raw,
                         faceHashCount + doHashFlag[5] * u.hashBuckets, faceHashSlots, faceEdges, edgePerm, bodyIds, lane, t);
            if (lane == src) top = t;
        }
#if FCD_ST_TOP_K == 8
        if (listOut) {
            if (recover) recoverEdgeTail(e, extE, keep, edgeGeo, edgeAdj8, eeCandIn, vertAdj8Raw, edgePerm, bodyIds, top);
            storeEeList(eeCandOut, edgePerm, e, extE, top, emitE, emitEHi, emitCnt);
        }
#else
        if (listOut) storeEeList(eeCandOut, edgePerm, e, extE, top, emitE, emitCnt);
#endif
    }

    if ((u.doHash & FCD_ST_FLAG_NO_EMIT) != 0u) return;
    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[1], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxEePairs) ? min(emitCnt, u.maxEePairs - dst) : 0u;
        if (maxW > 0u) { eePair0[dst]      = extE; eePair1[dst]      = emitE.x; }
        if (maxW > 1u) { eePair0[dst + 1u] = extE; eePair1[dst + 1u] = emitE.y; }
        if (maxW > 2u) { eePair0[dst + 2u] = extE; eePair1[dst + 2u] = emitE.z; }
        if (maxW > 3u) { eePair0[dst + 3u] = extE; eePair1[dst + 3u] = emitE.w; }
#if FCD_ST_TOP_K == 8
        if (maxW > 4u) {
            eePair0[dst + 4u] = extE; eePair1[dst + 4u] = emitEHi.x;
            if (maxW > 5u) { eePair0[dst + 5u] = extE; eePair1[dst + 5u] = emitEHi.y; }
            if (maxW > 6u) { eePair0[dst + 6u] = extE; eePair1[dst + 6u] = emitEHi.z; }
            if (maxW > 7u) { eePair0[dst + 7u] = extE; eePair1[dst + 7u] = emitEHi.w; }
        }
#endif
    }
}

inline void eraseTop4Id(thread StTop& top, uint target, float r2) {
#if FCD_ST_TOP_K == 8
    if (top.id0 == target) {
        top.id0 = top.id1; top.d0 = top.d1; top.id1 = top.id2; top.d1 = top.d2;
        top.id2 = top.id3; top.d2 = top.d3; top.id3 = top.id4; top.d3 = top.d4;
        top.id4 = top.id5; top.d4 = top.d5; top.id5 = top.id6; top.d5 = top.d6;
        top.id6 = top.id7; top.d6 = top.d7; top.id7 = INVALID_ID; top.d7 = r2;
    } else if (top.id1 == target) {
        top.id1 = top.id2; top.d1 = top.d2; top.id2 = top.id3; top.d2 = top.d3;
        top.id3 = top.id4; top.d3 = top.d4; top.id4 = top.id5; top.d4 = top.d5;
        top.id5 = top.id6; top.d5 = top.d6; top.id6 = top.id7; top.d6 = top.d7;
        top.id7 = INVALID_ID; top.d7 = r2;
    } else if (top.id2 == target) {
        top.id2 = top.id3; top.d2 = top.d3; top.id3 = top.id4; top.d3 = top.d4;
        top.id4 = top.id5; top.d4 = top.d5; top.id5 = top.id6; top.d5 = top.d6;
        top.id6 = top.id7; top.d6 = top.d7; top.id7 = INVALID_ID; top.d7 = r2;
    } else if (top.id3 == target) {
        top.id3 = top.id4; top.d3 = top.d4; top.id4 = top.id5; top.d4 = top.d5;
        top.id5 = top.id6; top.d5 = top.d6; top.id6 = top.id7; top.d6 = top.d7;
        top.id7 = INVALID_ID; top.d7 = r2;
    } else if (top.id4 == target) {
        top.id4 = top.id5; top.d4 = top.d5; top.id5 = top.id6; top.d5 = top.d6;
        top.id6 = top.id7; top.d6 = top.d7; top.id7 = INVALID_ID; top.d7 = r2;
    } else if (top.id5 == target) {
        top.id5 = top.id6; top.d5 = top.d6; top.id6 = top.id7; top.d6 = top.d7;
        top.id7 = INVALID_ID; top.d7 = r2;
    } else if (top.id6 == target) {
        top.id6 = top.id7; top.d6 = top.d7; top.id7 = INVALID_ID; top.d7 = r2;
    } else if (top.id7 == target) {
        top.id7 = INVALID_ID; top.d7 = r2;
    }
#else
    if (top.id0 == target) {
        top.id0 = top.id1; top.d0 = top.d1; top.id1 = top.id2; top.d1 = top.d2; top.id2 = top.id3; top.d2 = top.d3; top.id3 = INVALID_ID; top.d3 = r2;
    } else if (top.id1 == target) {
        top.id1 = top.id2; top.d1 = top.d2; top.id2 = top.id3; top.d2 = top.d3; top.id3 = INVALID_ID; top.d3 = r2;
    } else if (top.id2 == target) {
        top.id2 = top.id3; top.d2 = top.d3; top.id3 = INVALID_ID; top.d3 = r2;
    } else if (top.id3 == target) {
        top.id3 = INVALID_ID; top.d3 = r2;
    }
#endif
}

inline void mergeWarpEeTop4(thread StTop& top, float r2) {
    StTop cur = top;
    uint o0 = INVALID_ID, o1 = INVALID_ID, o2 = INVALID_ID, o3 = INVALID_ID;
    float d0 = r2, d1 = r2, d2 = r2, d3 = r2;
#if FCD_ST_TOP_K == 8
    uint o4 = INVALID_ID, o5 = INVALID_ID, o6 = INVALID_ID, o7 = INVALID_ID;
    float d4 = r2, d5 = r2, d6 = r2, d7 = r2;
#endif
    for (uint rank = 0u; rank < CAND_K; rank++) {
        uint wid = cur.id0;
        float wd = cur.d0;
        for (ushort off = 1u; off <= 16u; off <<= 1u) {
            uint pid = simd_shuffle_xor(wid, off);
            float pd = simd_shuffle_xor(wd, off);
            if ((pd < wd) || (pd == wd && pid < wid)) { wid = pid; wd = pd; }
        }
        if (rank == 0u)      { o0 = wid; d0 = wd; }
        else if (rank == 1u) { o1 = wid; d1 = wd; }
        else if (rank == 2u) { o2 = wid; d2 = wd; }
        else if (rank == 3u) { o3 = wid; d3 = wd; }
#if FCD_ST_TOP_K == 8
        else if (rank == 4u) { o4 = wid; d4 = wd; }
        else if (rank == 5u) { o5 = wid; d5 = wd; }
        else if (rank == 6u) { o6 = wid; d6 = wd; }
        else                 { o7 = wid; d7 = wd; }
#endif
        if (rank < CAND_K - 1u) {
            if (!simd_any(wid != INVALID_ID)) break;
            if (wid != INVALID_ID) eraseTop4Id(cur, wid, r2);
        }
    }
    top.id0 = o0; top.id1 = o1; top.id2 = o2; top.id3 = o3;
    top.d0  = d0; top.d1  = d1; top.d2  = d2; top.d3  = d3;
#if FCD_ST_TOP_K == 8
    top.id4 = o4; top.id5 = o5; top.id6 = o6; top.id7 = o7;
    top.d4  = d4; top.d5  = d5; top.d6  = d6; top.d7  = d7;
#endif
}

// ---------- Kernel 3b: Cooperative 1-SIMDgroup-per-Edge Long-Edge EE Propagation ----------
kernel void st_prop_ee_long(
    constant StMetalParams& u [[buffer(0)]],
    device const StEdgeGeo* edgeGeo [[buffer(1)]],
    device const uint* edgeAdj8 [[buffer(3)]],
    device const uint* vtCandOut [[buffer(4)]],
    device const uint* faceEdges [[buffer(5)]],
    device const uint* eeCandIn [[buffer(6)]],
    device uint* eeCandOut [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* eePair0 [[buffer(9)]],
    device uint* eePair1 [[buffer(10)]],
    device const uint* vertAdj8Raw [[buffer(11)]],
    device const uint* faceHashCount [[buffer(12)]],
    device const uint* faceHashSlots [[buffer(13)]],
    device const uint* doHashFlag [[buffer(14)]],
    device uint* eeRevIn [[buffer(15)]],
    device atomic_uint* eeRevOut [[buffer(16)]],
    device const uint* longEdgeQueue [[buffer(17)]],
    device const uint* edgePerm [[buffer(18), function_constant(kRemap)]],
    device const uint* bodyIds [[buffer(19), function_constant(kHasBodyFilter)]],
    uint tgId [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgId >= u.edgeCount) return;
    uint e = longEdgeQueue[tgId];
    uint extE = kRemap ? edgePerm[e] : e;
    uint effDoHash = kAlwaysHash ? 1u : doHashFlag[u.detectCount & 1u];
    const StEdgeGeo self = edgeGeo[e];
    uint u0 = as_type<uint>(self.p0.w);
    uint u1 = as_type<uint>(self.p1.w);
#if FCD_ST_TOP_K == 8
    uint4 vt0 = ((device const uint4*)vtCandOut)[u0 * 2u];
    uint4 vt1 = ((device const uint4*)vtCandOut)[u1 * 2u];
    uint4 own = ((device const uint4*)eeCandIn)[e * 2u];
    uint4 ownHi = ((device const uint4*)eeCandIn)[e * 2u + 1u];
#else
    uint4 vt0 = ((device const uint4*)vtCandOut)[u0];
    uint4 vt1 = ((device const uint4*)vtCandOut)[u1];
    uint4 own = ((device const uint4*)eeCandIn)[e];
#endif

    uint myRev = INVALID_ID;
    if (lane < CAND_STRIDE) {
        if (lane < 4u || (u.doHash & FCD_ST_FLAG_SIGNED_REV8) != 0u) {
            myRev = eeRevIn[e * CAND_STRIDE + lane];
            if (myRev != INVALID_ID) {
                eeRevIn[e * CAND_STRIDE + lane] = INVALID_ID;
            }
        }
    }
    bool hasRevE = simd_any(myRev != INVALID_ID);

    bool hasSeed = (own.x != INVALID_ID) || (vt0.x != INVALID_ID) || (vt1.x != INVALID_ID) || hasRevE;
    if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {
        bool nbSeed = false;
        if (lane < 6u) {
            uint ne = loadAdj8Elem(edgeAdj8, e, lane);
            if (ne != INVALID_ID && eeCandIn[ne * CAND_STRIDE] != INVALID_ID) {
                nbSeed = true;
            }
        }
        hasSeed = simd_any(nbSeed);
    }
    if (!kAlwaysHash && !hasSeed && effDoHash == 0u) {
        if (lane < CAND_STRIDE) eeCandOut[e * CAND_STRIDE + lane] = INVALID_ID;
        return;
    }

    float3 p0 = self.p0.xyz;
    float3 p1 = self.p1.xyz;
    float3 d1 = p1 - p0;
    float aLenSq = dot(d1, d1);
    float invA = (aLenSq >= 0x1p-126f) ? (1.0f / aLenSq) : 0.0f;
    float3 loP = min(p0, p1);
    float3 hiP = max(p0, p1);
    float trackR2 = u.queryRadius * u.queryRadius;

    const DirectNeighbors adjU0 = loadVertAdj8(vertAdj8Raw, u0);
    const DirectNeighbors adjU1 = loadVertAdj8(vertAdj8Raw, u1);

    StTop top;
    top.init(trackR2);

    bool dirty = false;
    if (lane < CAND_STRIDE) {
#if FCD_ST_TOP_K == 8
        uint ownCand = (lane < 4u) ? own[lane] : ownHi[lane - 4u];
#else
        uint ownCand = own[lane];
#endif
        dirty |= evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ownCand, edgeGeo, edgePerm, bodyIds, top);
    }

    uint secondarySlot = 1u + u.edgeProbePhase % 3u;
    if (lane < 12u) {
        uint k = lane >> 1u;
        uint ne = loadAdj8Elem(edgeAdj8, e, k);
        if (ne != INVALID_ID) {
#if FCD_ST_TOP_K == 8
            uint4 seeds = ((device const uint4*)eeCandIn)[ne * 2u];
#else
            uint4 seeds = ((device const uint4*)eeCandIn)[ne];
#endif
            if (seeds.x != INVALID_ID) {
                uint cand = ((lane & 1u) == 0u)
                    ? seeds.x
                    : ((seeds[secondarySlot] != INVALID_ID) ? seeds[secondarySlot] : seeds.y);
                dirty |= evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, cand, edgeGeo, edgePerm, bodyIds, top);
            }
        }
    }

    uint eeRevSlot = ((e * 2654435761u) + u.detectCount) & 3u;
    if ((vt0.x != INVALID_ID || vt1.x != INVALID_ID) && lane < 24u) {
        uint candFaces[8] = { vt0.x, vt0.y, vt0.z, vt0.w, vt1.x, vt1.y, vt1.z, vt1.w };
        uint fi = lane / 3u;
        uint ek = lane - fi * 3u;
        uint f = candFaces[fi];
        if (f != INVALID_ID) {
            bool dup = false;
            for (uint j = 0u; j < fi; j++) {
                if (candFaces[j] == f) { dup = true; break; }
            }
            if (!dup) {
                uint fe = faceEdges[f * 3u + ek];
                uint extFe = kRemap ? edgePerm[fe] : fe;
                if (extFe < extE) {
                    atomic_store_explicit(&eeRevOut[fe * CAND_STRIDE + ((eeRevSlot + ek) & 3u)], e, memory_order_relaxed);
                } else {
                    dirty |= evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, bodyIds, top);
                }
            }
        }
    }

    if (simd_any(dirty)) {
        mergeWarpEeTop4(top, trackR2);
    }

    bool openSlot = topWorst(top) == trackR2;
    bool freshProbe = (kAlwaysHash || effDoHash != 0u);
    bool reuseProbe = !kAlwaysHash && effDoHash == 0u &&
                      u.detectCount - doHashFlag[2] == 1u && doHashFlag[3] != 0u;
    if (freshProbe || reuseProbe) {
        device const uint* activeHashCount = faceHashCount + doHashFlag[5] * u.hashBuckets;
        float invC = reuseProbe ? as_type<float>(doHashFlag[3]) : u.invHashCell;
        uint probes = reuseProbe ? 2u : 1u;
        bool rotProbe = freshProbe && openSlot;
        uint rot = ((u.detectCount * 2654435761u) >> 29) ^ (extE & 7u);
        float3 rotOff = float3(float(rot & 1u), float((rot >> 1) & 1u), float(rot >> 2)) - 0.5f;
        uint lastBucket = INVALID_ID;
        dirty = false;
        for (uint j = 0u; j < probes; j++) {
            float3 cellPos = reuseProbe ? (p0 + (0.25f + 0.5f * float(j)) * d1) * invC
                                        : (p0 + p1) * (0.5f * invC);
            if (rotProbe) cellPos += rotOff;
            uint h = hashCell3(int3(floor(cellPos)), u.hashMask);
            if (h == lastBucket) continue;
            lastBucket = h;
            uint cnt = min(activeHashCount[h], HASH_SLOTS_VT);
            if (lane < cnt * 3u) {
                uint s = lane / 3u;
                uint ek = lane - s * 3u;
                uint fe = faceEdges[faceHashSlots[h * 8u + s] * 3u + ek];
                uint extFe = kRemap ? edgePerm[fe] : fe;
                if (extFe < extE) {
                    if (freshProbe && openSlot) {
                        atomic_store_explicit(&eeRevOut[fe * CAND_STRIDE + ((eeRevSlot + s + ek) & 3u)], e, memory_order_relaxed);
                    }
                } else {
                    dirty |= evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, bodyIds, top);
                }
            }
        }
        if (simd_any(dirty)) {
            mergeWarpEeTop4(top, trackR2);
        }
    }

    if (freshProbe && top.id0 == INVALID_ID) {
        device const uint* activeHashCount = faceHashCount + doHashFlag[5] * u.hashBuckets;
        int3 home = int3(floor((p0 + p1) * (0.5f * u.invHashCell)));
        dirty = false;
        if (lane < 27u) {
            uint j = lane;
            int3 digit = int3(j % 3u, (j / 3u) % 3u, j / 9u);
            int3 cell = home + select(digit, int3(-1), digit == 2);
            uint h = hashCell3(cell, u.hashMask);
            uint count = min(activeHashCount[h], HASH_SLOTS_VT);
            for (uint s = 0u; s < count; ++s) {
                uint base = faceHashSlots[h * 8u + s] * 3u;
                for (uint k = 0u; k < 3u; ++k) {
                    uint fe = faceEdges[base + k];
                    dirty |= evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, fe, edgeGeo, edgePerm, bodyIds, top);
                }
            }
        }
        if (simd_any(dirty)) {
            mergeWarpEeTop4(top, trackR2);
        }
    }

    if (hasRevE) {
        dirty = false;
        if (lane < 4u) {
            dirty |= evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, myRev, edgeGeo, edgePerm, bodyIds, top);
        }
        if (simd_any(dirty)) {
            mergeWarpEeTop4(top, trackR2);
        }
    }

    // Wing frontier (see st_prop_ee), one wing per lane 0..3. The list is the same in every lane,
    // so the SIMD group runs the expansions in step.
    uint expansions = (top.id0 != INVALID_ID ? 1u : 0u) + (top.id1 != INVALID_ID ? 1u : 0u)
                    + (top.id2 != INVALID_ID ? 1u : 0u);
    uint exp0 = INVALID_ID, exp1 = INVALID_ID;
    for (uint j = 0u; j < expansions; j++) {
        uint seed = INVALID_ID;
        if (top.id0 != INVALID_ID && top.id0 != exp0 && top.id0 != exp1) seed = top.id0;
        else if (top.id1 != INVALID_ID && top.id1 != exp0 && top.id1 != exp1) seed = top.id1;
        else if (top.id2 != INVALID_ID && top.id2 != exp0 && top.id2 != exp1) seed = top.id2;
        else if (top.id3 != INVALID_ID && top.id3 != exp0 && top.id3 != exp1) seed = top.id3;
        if (seed == INVALID_ID) break;
        if (j == 0u) exp0 = seed;
        else if (j == 1u) exp1 = seed;
        dirty = false;
        if (lane < 4u) {
            uint ne = loadAdj8Elem(edgeAdj8, seed, lane);
            if (ne != INVALID_ID) {
                uint extNe = kRemap ? edgePerm[ne] : ne;
                if (extNe < extE) {
                    atomic_store_explicit(&eeRevOut[ne * CAND_STRIDE + ((eeRevSlot + j + lane) & 3u)], e, memory_order_relaxed);
                } else {
                    dirty |= evalEdgeCand(extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, edgeGeo, edgePerm, bodyIds, top);
                }
            }
        }
        if (simd_any(dirty)) {
            mergeWarpEeTop4(top, trackR2);
        }
    }

    if (lane == 0u) {
#if FCD_ST_TOP_K == 8
        uint4 emitE = uint4(INVALID_ID);
        uint4 emitEHi = uint4(INVALID_ID);
        uint emitCnt = 0u;
        storeEeList(eeCandOut, edgePerm, e, extE, top, emitE, emitEHi, emitCnt);
        if ((u.doHash & FCD_ST_FLAG_NO_EMIT) == 0u && emitCnt > 0u) {
            uint dst = atomic_fetch_add_explicit(&pairCounts[1], emitCnt, memory_order_relaxed);
            uint maxW = (dst < u.maxEePairs) ? min(emitCnt, u.maxEePairs - dst) : 0u;
            if (maxW > 0u) { eePair0[dst]      = extE; eePair1[dst]      = emitE.x; }
            if (maxW > 1u) { eePair0[dst + 1u] = extE; eePair1[dst + 1u] = emitE.y; }
            if (maxW > 2u) { eePair0[dst + 2u] = extE; eePair1[dst + 2u] = emitE.z; }
            if (maxW > 3u) { eePair0[dst + 3u] = extE; eePair1[dst + 3u] = emitE.w; }
            if (maxW > 4u) {
                eePair0[dst + 4u] = extE; eePair1[dst + 4u] = emitEHi.x;
                if (maxW > 5u) { eePair0[dst + 5u] = extE; eePair1[dst + 5u] = emitEHi.y; }
                if (maxW > 6u) { eePair0[dst + 6u] = extE; eePair1[dst + 6u] = emitEHi.z; }
                if (maxW > 7u) { eePair0[dst + 7u] = extE; eePair1[dst + 7u] = emitEHi.w; }
            }
        }
#else
        ((device uint4*)eeCandOut)[e] = uint4(top.id0, top.id1, top.id2, top.id3);
        uint4 emitE = uint4(INVALID_ID);
        uint emitCnt = 0u;
        if (top.id0 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id0] : top.id0; if (ex > extE) emitE[emitCnt++] = ex; }
        if (top.id1 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id1] : top.id1; if (ex > extE) emitE[emitCnt++] = ex; }
        if (top.id2 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id2] : top.id2; if (ex > extE) emitE[emitCnt++] = ex; }
        if (top.id3 != INVALID_ID) { uint ex = kRemap ? edgePerm[top.id3] : top.id3; if (ex > extE) emitE[emitCnt++] = ex; }
        if ((u.doHash & FCD_ST_FLAG_NO_EMIT) == 0u && emitCnt > 0u) {
            uint dst = atomic_fetch_add_explicit(&pairCounts[1], emitCnt, memory_order_relaxed);
            uint maxW = (dst < u.maxEePairs) ? min(emitCnt, u.maxEePairs - dst) : 0u;
            if (maxW > 0u) { eePair0[dst]      = extE; eePair1[dst]      = emitE.x; }
            if (maxW > 1u) { eePair0[dst + 1u] = extE; eePair1[dst + 1u] = emitE.y; }
            if (maxW > 2u) { eePair0[dst + 2u] = extE; eePair1[dst + 2u] = emitE.z; }
            if (maxW > 3u) { eePair0[dst + 3u] = extE; eePair1[dst + 3u] = emitE.w; }
        }
#endif
    }
}
