#include "fcd_internal.cuh"

#include "body_filter.cuh"
#include <type_traits>

namespace fcd {

// The standalone worlds benchmark calls these same bodies from a 2D grid.
// Preserve the regular kernels and launch bounds in every library build.
#ifdef FCD_ST_WORLD_BENCH
namespace world_body {
#define FCD_ST_ENTRY(...) __device__ __forceinline__ void
#else
#define FCD_ST_ENTRY(...) __global__ void __VA_ARGS__
#endif

static constexpr uint32_t LOCAL_BIT = 0x80000000u;
static constexpr uint32_t ID_MASK = 0x7fffffffu;

// Morton re-index (kRemap, as in StKnn.metal): on an ID-shuffled mesh the engine hands ST-kNN tables
// renumbered in rest-pose Morton order (CollisionMesh::buildStRemap) plus perms back to the caller's IDs.
// Hash filing, candidate lists and reverse slots use the new IDs; the EE side test (the other edge has
// the higher ID), the probe-cell rotation and every emitted pair use the caller's IDs.
template <bool kRemap>
__device__ __forceinline__ uint32_t callerId(const uint32_t* __restrict__ perm, uint32_t id) {
    if constexpr (kRemap) {
        return (id == INVALID_ID) ? INVALID_ID : __ldg(perm + id);
    } else {
        return id;
    }
}

__device__ __forceinline__ void writeV3(float* __restrict__ arr, uint32_t idx, float3 p) {
    arr[idx * 3u] = p.x;
    arr[idx * 3u + 1u] = p.y;
    arr[idx * 3u + 2u] = p.z;
}

// ---------- Operator ablations (paper Sec. 6, RFC #114) ----------
// An opt-in build (scripts/build_cuda.sh FCD_ST_ABLATE=..., FCD_ST_WING=...) turns one STNC
// operator off at a time; the default build compiles the same code as without these switches.
#ifndef FCD_ST_ABLATE
#define FCD_ST_ABLATE 0
#endif
#ifndef FCD_ST_WING
#define FCD_ST_WING -1
#endif
static_assert((FCD_ST_ABLATE == 0 && FCD_ST_WING < 0) || (FCD_ST_KNN_SLOTS == 4 && !EE_BOTH_SIDES),
              "st-knn ablations build only with the default 4 slots and canonical EE");
static_assert(FCD_ST_WING >= -1 && FCD_ST_WING <= 4, "FCD_ST_WING is -1 (budget default) or 0..4");
static constexpr bool kStTemporal  = (FCD_ST_ABLATE & 1) == 0;    // own C_{t-1}(q), Step 1
static constexpr bool kStReverse   = (FCD_ST_ABLATE & 2) == 0;    // R_{t-1}(q): read in Step 1/3c, scattered after
static constexpr bool kStJfa       = (FCD_ST_ABLATE & 4) == 0;    // N_Q, Graph-JFA: Step 2 and neighbor-seeded activation
static constexpr bool kStVtEe      = (FCD_ST_ABLATE & 8) == 0;    // VT-derived EE: EE Step 3 and VT-seeded activation
static constexpr bool kStCflGate   = (FCD_ST_ABLATE & 16) == 0;   // GPU CFL motion check on off-hash steps
static constexpr bool kStReservoir = (FCD_ST_ABLATE & 32) == 0;   // reservoir replacement in full hash buckets
static constexpr bool kStWideFace  = (FCD_ST_ABLATE & 64) == 0;   // surface-column wide-face filing
static constexpr bool kStWideScan  = (FCD_ST_ABLATE & 128) == 0;  // crowded-bucket wide scan, EE Step 4b
// FCD_ST_ABLATE & 256 (Morton re-index of ID-shuffled meshes) is read where the engine builds the
// ST-kNN tables (initStTopology in fast_collision_engine.cu).
// Wing frontier F_t (Step 4): -1 keeps each budget's depth, 0..4 expands that many entries in VT and EE.
static constexpr int kStWing = FCD_ST_WING;

// Reverse hint for the canonical owner of a pair; dropped when R_{t-1} is ablated.
__device__ __forceinline__ void sendRev(uint32_t* slot, uint32_t q) {
    if constexpr (kStReverse) atomicExch(slot, q);
}

__device__ __forceinline__ uint32_t hashCell3(int32_t cx, int32_t cy, int32_t cz, uint32_t mask) {
    return fcd_hash_cell3(cx, cy, cz, mask);
}

__device__ __forceinline__ bool isLongEdgeSq(float aLenSq, float queryRadius) {
    const float r2 = queryRadius * queryRadius;
    return aLenSq > 4.0f * r2;
}

__device__ __forceinline__ uint32_t quadBallot(bool pred, uint32_t quadShift) {
    return (__ballot_sync(0xFFFFFFFFu, pred) >> quadShift) & 0xfu;
}

#if FCD_ST_KNN_SLOTS == 8
// Each lane in a short-edge or vertex emission contributes zero or one pair.
// A ballot gives both the warp total and the exclusive lane prefix.
__device__ __forceinline__ uint32_t reserveStPair(bool emit, uint32_t* counter) {
    const uint32_t mask = __ballot_sync(0xffffffffu, emit);
    if (!mask) return 0u;
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t base = 0u;
    if (lane == 0u) base = atomicAdd(counter, __popc(mask));
    return __shfl_sync(0xffffffffu, base, 0) + __popc(mask & ((1u << lane) - 1u));
}
#endif

__device__ __forceinline__ uint32_t warpMaxU32(uint32_t val) {
#if FCD_ST_KNN_SLOTS == 8 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xFFFFFFFFu, val);
#else
    val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, 16));
    val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, 8));
    val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, 4));
    val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
    val = max(val, __shfl_xor_sync(0xFFFFFFFFu, val, 1));
    return val;
#endif
}

__device__ __forceinline__ float triangleDistSq(float3 a, float3 b, float3 c, float3 p) {
    return fcd_tri_dist_sq_branchless(a, b, c, p);
}

__device__ __forceinline__ float closestEdgeEdgeDistSqFast(
    float3 p1, float3 d1, float a, float invA,
    float3 p2, float3 d2, float e, float invE
) {
    return fcd_edge_dist_sq_st(p1, d1, a, invA, p2, d2, e, invE);
}

// ---------- Kernel 0: Fused Ping-Pong CFL Motion Check ----------
// kRemap: also gathers this step's positions into Morton order (stPos[v] = pos[vertPerm[v]]).
template <bool kRemap>
FCD_ST_ENTRY() st_cfl_check_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const float4* __restrict__ prevPos4,
    uint32_t* __restrict__ doHashFlag,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ longState,
    const uint32_t* __restrict__ vertPerm,
    float* __restrict__ stPos
) {
    const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = u.detectCount & 1u;
    if (v == 0u) {
        const uint32_t next = 1u - slot;
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
        longState[slot * 2u + 0u] = 0u;
        longState[slot * 2u + 1u] = 0u;
        longState[next * 2u + 0u] = 0u;
        longState[next * 2u + 1u] = 0u;
        doHashFlag[next] = 0u;
    }
    bool moved = false;
    if (v < u.vertexCount) {
        const float3 p = readV3(pos, callerId<kRemap>(vertPerm, v));
        if constexpr (kRemap) writeV3(stPos, v, p);
        const float4 prev4 = __ldg(prevPos4 + v);
        const float3 prev = make_float3(prev4.x, prev4.y, prev4.z);
        const float3 dp = f3_sub(p, prev);
        // A non-finite position, in this frame or stored from an earlier one, also counts as moved.
        // The test reads exponent bits of loaded values, as fast math may treat computed ones as finite.
        moved = (f3_dot(dp, dp) > 0.25f * u.queryRadius * u.queryRadius) ||
                f3_non_finite(p) || f3_non_finite(prev);
    }
    if (__any_sync(0xFFFFFFFFu, moved) && lane == 0u) {
        atomicExch(doHashFlag + slot, 1u);
    }
}

// Faces spanning more cells than this on one axis are also filed in the cells their surface
// passes through: one column of cells per cell of the projection onto the plane's dominant axis,
// so a tilted face costs its area, not its bounding volume. Up to WIDE_FACE_MAX_COLUMNS columns
// (beyond that, centroid only). Extra entries only take free slots so they never displace a
// face filed under its own centroid.
constexpr int32_t WIDE_FACE_SPAN = 2;
constexpr uint32_t WIDE_FACE_MAX_COLUMNS = 65536u;

__device__ __forceinline__ void fileFaceInBucket(
    uint32_t f, uint32_t h, uint32_t detectCount,
    uint32_t* __restrict__ faceHashCount, uint32_t* __restrict__ faceHashSlots, bool extra
) {
    const uint32_t slot = atomicAdd(faceHashCount + h, 1u);
    if (slot < HASH_SLOTS_VT) {
        faceHashSlots[h * 8u + slot] = f;
    } else if (kStReservoir && !extra) {
        const uint32_t r = fcd_st_reservoir_slot(f, detectCount, slot);
        if (r < HASH_SLOTS_VT) {
            faceHashSlots[h * 8u + r] = f;
        }
    }
}

// ---------- Kernel 1: Double-Buffered Hash Clear + Geometry Pack + Wide-Face Filing + Long-Edge Queue ----------
// Eliminates the separate st_clear_hash_kernel launch by ping-ponging faceHashCount across 2 buffers:
// while inserting faces into curBuf, threads clear prevBuf so it is ready for the next refresh.
// kGather (Morton re-index on a step without the CFL check): pos is the caller's array, read through
// vertPerm, and the kernel also gathers it into stPos for the propagation kernels.
template <bool kGather>
FCD_ST_ENTRY() st_pack_insert_hash_kernel(
    StCudaParams u,
    uint32_t forgetBuild,               // 1 = drop the stored hash, 2 = also a scheduled signed refresh
    const float* __restrict__ pos,
    const uint32_t* __restrict__ faces,
    uint32_t* __restrict__ faceHashCount,
    uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ edges,
    StFaceGeo* __restrict__ faceGeo,
    StEdgeGeo* __restrict__ edgeGeo,
    uint32_t* __restrict__ hashState,   // [0..1] CFL flags, [2] last build or signed refresh step, [3] invCell (0 = no hash), [4] prevBuf, [5] curBuf
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ longState,   // [0..1] slot 0 (count, cursor), [2..3] slot 1 (count, cursor)
    uint32_t* __restrict__ longEdgeQueue,
    const uint32_t* __restrict__ vertPerm,
    float* __restrict__ stPos
) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (kGather) {
        if (gid < u.vertexCount) writeV3(stPos, gid, readV3(pos, __ldg(vertPerm + gid)));
    }
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t cflSlot = u.detectCount & 1u;
    const uint32_t nextSlot = cflSlot ^ 1u;
    const uint32_t doHashMode = u.doHash & FCD_ST_DO_HASH_MASK;
    bool refresh = (doHashMode != 0u);
    if (!refresh && forgetBuild == 0u) {
        refresh = (hashState[cflSlot] != 0u);
    }
    const uint32_t prevBuf = hashState[4];
    const uint32_t curBuf = refresh ? (prevBuf ^ 1u) : prevBuf;
    uint32_t* activeHashCount = faceHashCount + static_cast<size_t>(curBuf) * u.hashBuckets;
    // Safe without intra-kernel barrier:
    // - pairCounts is only written by downstream VT/EE kernels.
    // - longState[cflSlot*2] is incremented here and reset post-consumption in st_prop_ee_kernel;
    //   nextSlot is untouched in this kernel.
    // - hashState[cflSlot] is read by all threads only when forgetBuild == 0. Otherwise only thread 0 uses it.
    // - hashState[4] (prevBuf) is read-only here and committed to hashState[5] downstream.
    if (gid == 0u) {
        pairCounts[0] = 0u;
        pairCounts[1] = 0u;
        longState[nextSlot * 2u + 0u] = 0u;
        longState[nextSlot * 2u + 1u] = 0u;
        hashState[nextSlot] = 0u;
        hashState[5] = curBuf;
        if (forgetBuild != 0u) {
            // A set flag here means the motion check triggered a signed refresh in this step.
            const bool signedRefresh = forgetBuild == 2u || hashState[cflSlot] != 0u;
            hashState[cflSlot] = 0u;
            if (!refresh) {
                hashState[2] = signedRefresh ? u.detectCount : 0u;
                hashState[3] = 0u;
            }
        }
        if (refresh) {
            hashState[2] = u.detectCount;
            hashState[3] = __float_as_uint(u.invHashCell);
        }
    }
    if (refresh) {
        uint32_t* clearBase = faceHashCount + static_cast<size_t>(prevBuf) * u.hashBuckets;
        if ((u.hashBuckets & 3u) == 0u) {
            uint4* clearDst = reinterpret_cast<uint4*>(clearBase);
            const uint32_t clearVecs = u.hashBuckets >> 2u;
            for (uint32_t i = gid; i < clearVecs; i += stride) {
                clearDst[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            for (uint32_t i = gid; i < u.hashBuckets; i += stride) {
                clearBase[i] = 0u;
            }
        }
    }

    bool isLong = false;
    if (gid < u.edgeCount) {
        const uint32_t eo = gid * 2u;
        const uint32_t v0 = __ldg(edges + eo);
        const uint32_t v1 = __ldg(edges + eo + 1u);
        const float3 q0 = readV3(pos, callerId<kGather>(vertPerm, v0));
        const float3 q1 = readV3(pos, callerId<kGather>(vertPerm, v1));
        edgeGeo[gid].p0 = make_float4(q0.x, q0.y, q0.z, __uint_as_float(v0));
        edgeGeo[gid].p1 = make_float4(q1.x, q1.y, q1.z, __uint_as_float(v1));
        const float3 d1 = f3_sub(q1, q0);
        isLong = isLongEdgeSq(f3_dot(d1, d1), u.queryRadius);
    }

    const uint32_t longMask = __ballot_sync(0xFFFFFFFFu, isLong);
    if (longMask != 0u) {
        const uint32_t nLong = __popc(longMask);
        const uint32_t firstLane = __ffs(longMask) - 1u;
        uint32_t base = 0u;
        if (lane == firstLane) {
            base = atomicAdd(longState + cflSlot * 2u, nLong);
        }
        base = __shfl_sync(0xFFFFFFFFu, base, firstLane);
        if (isLong) {
            const uint32_t qIdx = base + __popc(longMask & ((1u << lane) - 1u));
            if (qIdx < u.edgeCount) {
                longEdgeQueue[qIdx] = gid;
            }
        }
    }

    bool wide = false;
    const uint32_t f = gid;
    int32_t ix = 0, iy = 0, iz = 0;
    int32_t lx = 0, ly = 0, lz = 0;
    int32_t sx = 0, sy = 0, sz = 0;
    if (gid < u.faceCount) {
        const uint32_t fo = f * 3u;
        const uint32_t la = __ldg(faces + fo);
        const uint32_t lb = __ldg(faces + fo + 1u);
        const uint32_t lc = __ldg(faces + fo + 2u);
        const float3 a = readV3(pos, callerId<kGather>(vertPerm, la));
        const float3 b = readV3(pos, callerId<kGather>(vertPerm, lb));
        const float3 c = readV3(pos, callerId<kGather>(vertPerm, lc));
        faceGeo[f].a = make_float4(a.x, a.y, a.z, __uint_as_float(la));
        faceGeo[f].b = make_float4(b.x, b.y, b.z, __uint_as_float(lb));
        faceGeo[f].c = make_float4(c.x, c.y, c.z, __uint_as_float(lc));

        if (refresh) {
            const float inv3 = 1.0f / 3.0f;
            const float cx = (a.x + b.x + c.x) * inv3;
            const float cy = (a.y + b.y + c.y) * inv3;
            const float cz = (a.z + b.z + c.z) * inv3;
            ix = static_cast<int32_t>(floorf(cx * u.invHashCell));
            iy = static_cast<int32_t>(floorf(cy * u.invHashCell));
            iz = static_cast<int32_t>(floorf(cz * u.invHashCell));
            lx = static_cast<int32_t>(floorf(fminf(a.x, fminf(b.x, c.x)) * u.invHashCell));
            ly = static_cast<int32_t>(floorf(fminf(a.y, fminf(b.y, c.y)) * u.invHashCell));
            lz = static_cast<int32_t>(floorf(fminf(a.z, fminf(b.z, c.z)) * u.invHashCell));
            const int32_t hx = static_cast<int32_t>(floorf(fmaxf(a.x, fmaxf(b.x, c.x)) * u.invHashCell));
            const int32_t hy = static_cast<int32_t>(floorf(fmaxf(a.y, fmaxf(b.y, c.y)) * u.invHashCell));
            const int32_t hz = static_cast<int32_t>(floorf(fmaxf(a.z, fmaxf(b.z, c.z)) * u.invHashCell));
            sx = hx - lx + 1;
            sy = hy - ly + 1;
            sz = hz - lz + 1;
            if (max(sx, max(sy, sz)) > WIDE_FACE_SPAN) {
                const float3 nrm = f3_cross(f3_sub(b, a), f3_sub(c, a));
                const float an[3] = { fabsf(nrm.x), fabsf(nrm.y), fabsf(nrm.z) };
                const uint32_t ax = (an[0] >= an[1] && an[0] >= an[2]) ? 0u : ((an[1] >= an[2]) ? 1u : 2u);
                const int32_t sp[3] = { sx, sy, sz };
                const uint32_t columns = static_cast<uint32_t>(sp[(ax + 1u) % 3u]) * static_cast<uint32_t>(sp[(ax + 2u) % 3u]);
                wide = kStWideFace && an[ax] > 0.0f && columns <= WIDE_FACE_MAX_COLUMNS;
            }
            fileFaceInBucket(f, hashCell3(ix, iy, iz, u.hashMask), u.detectCount,
                             activeHashCount, faceHashSlots, false);
        }
    }

    // Cooperative warp-level filing for wide faces so a coarse triangle does not stall 31 lanes.
    uint32_t wideMask = __ballot_sync(0xFFFFFFFFu, wide);
    while (wideMask != 0u) {
        const uint32_t src = __ffs(wideMask) - 1u;
        wideMask &= (wideMask - 1u);
        const uint32_t wf = __shfl_sync(0xFFFFFFFFu, f, src);
        const int32_t wlo[3] = { __shfl_sync(0xFFFFFFFFu, lx, src), __shfl_sync(0xFFFFFFFFu, ly, src),
                                 __shfl_sync(0xFFFFFFFFu, lz, src) };
        const int32_t wsp[3] = { __shfl_sync(0xFFFFFFFFu, sx, src), __shfl_sync(0xFFFFFFFFu, sy, src),
                                 __shfl_sync(0xFFFFFFFFu, sz, src) };
        const int32_t wcell[3] = { __shfl_sync(0xFFFFFFFFu, ix, src), __shfl_sync(0xFFFFFFFFu, iy, src),
                                   __shfl_sync(0xFFFFFFFFu, iz, src) };
        // Work in cell units.
        const float3 pa = f3_mul(readV3(pos, callerId<kGather>(vertPerm, __ldg(faces + wf * 3u))), u.invHashCell);
        const float3 pb = f3_mul(readV3(pos, callerId<kGather>(vertPerm, __ldg(faces + wf * 3u + 1u))), u.invHashCell);
        const float3 pc3 = f3_mul(readV3(pos, callerId<kGather>(vertPerm, __ldg(faces + wf * 3u + 2u))), u.invHashCell);
        const float3 nv = f3_cross(f3_sub(pb, pa), f3_sub(pc3, pa));
        const float ta[3] = { pa.x, pa.y, pa.z }, tb[3] = { pb.x, pb.y, pb.z }, tc[3] = { pc3.x, pc3.y, pc3.z };
        const float n[3] = { nv.x, nv.y, nv.z };
        const float an[3] = { fabsf(nv.x), fabsf(nv.y), fabsf(nv.z) };
        const uint32_t k = (an[0] >= an[1] && an[0] >= an[2]) ? 0u : ((an[1] >= an[2]) ? 1u : 2u);
        const uint32_t i = (k + 1u) % 3u, j = (k + 2u) % 3u;
        const float invNk = 1.0f / n[k];
        const float halfK = 0.5f * (an[i] + an[j]) * fabsf(invNk);
        const float qx[3] = { ta[i], tb[i], tc[i] }, qy[3] = { ta[j], tb[j], tc[j] };
        const float orient = ((qx[1] - qx[0]) * (qy[2] - qy[0]) - (qy[1] - qy[0]) * (qx[2] - qx[0])) >= 0.0f ? 1.0f : -1.0f;
        const uint32_t si = static_cast<uint32_t>(wsp[i]);
        const uint32_t total = si * static_cast<uint32_t>(wsp[j]);
        for (uint32_t idx = lane; idx < total; idx += 32u) {
            const uint32_t cj = idx / si;
            const uint32_t ci = idx - cj * si;
            const float px = static_cast<float>(wlo[i] + static_cast<int32_t>(ci)) + 0.5f;
            const float py = static_cast<float>(wlo[j] + static_cast<int32_t>(cj)) + 0.5f;
            // Conservative 2D overlap of the column with the projected triangle.
            bool inside = true;
            for (uint32_t t = 0u; t < 3u; ++t) {
                const uint32_t t1 = (t + 1u) % 3u;
                const float dx = qx[t1] - qx[t], dy = qy[t1] - qy[t];
                const float ev = orient * (dx * (py - qy[t]) - dy * (px - qx[t]));
                if (ev < -0.5f * (fabsf(dx) + fabsf(dy))) inside = false;
            }
            if (!inside) continue;
            const float kc = ta[k] - (n[i] * (px - ta[i]) + n[j] * (py - ta[j])) * invNk;
            const int32_t k0 = max(static_cast<int32_t>(floorf(kc - halfK)), wlo[k]);
            const int32_t k1 = min(static_cast<int32_t>(floorf(kc + halfK)), wlo[k] + wsp[k] - 1);
            for (int32_t kk = k0; kk <= k1; ++kk) {
                int32_t cc[3];
                cc[i] = wlo[i] + static_cast<int32_t>(ci); cc[j] = wlo[j] + static_cast<int32_t>(cj); cc[k] = kk;
                if (cc[0] == wcell[0] && cc[1] == wcell[1] && cc[2] == wcell[2]) continue;   // home cell already filed above
                fileFaceInBucket(wf, hashCell3(cc[0], cc[1], cc[2], u.hashMask), u.detectCount,
                                 activeHashCount, faceHashSlots, true);
            }
        }
    }
}

// ---------- Compact / Full 1-Ring Adjacency ----------
// Both paths load on demand via __ldg inside the rare Top-4 insertion check so VT/EE kernels
// keep zero live 1-ring registers across candidate loops; compact mode fetches 16B and tests via __vcmpeq2.
// Neighbor table: 32-bit rows, 16-bit deltas, or 32-bit rows with overflow (never compacted).
enum : int { kAdjRow = 0, kAdjCompact = 1, kAdjRowMore = 2 };

template <int kAdj>
struct RingCache;

template <>
struct RingCache<kAdjCompact> {
    __device__ __forceinline__ void initInvalid() {}
    __device__ __forceinline__ void load(const void* __restrict__, uint32_t) {}

    __device__ __forceinline__ bool contains(uint32_t target, uint32_t baseV, const void* __restrict__ raw) const {
        const int32_t diff = static_cast<int32_t>(target) - static_cast<int32_t>(baseV);
        if (diff < -32767 || diff > 32767) return false;
        const uint4 packed = __ldg(static_cast<const uint4*>(raw) + baseV);
        const uint32_t d16 = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(diff)));
        const uint32_t dPair = d16 | (d16 << 16u);
        return (__vcmpeq2(packed.x, dPair) | __vcmpeq2(packed.y, dPair) |
                __vcmpeq2(packed.z, dPair) | __vcmpeq2(packed.w, dPair)) != 0u;
    }
};

template <>
struct RingCache<kAdjRow> {
    __device__ __forceinline__ void initInvalid() {}
    __device__ __forceinline__ void load(const void* __restrict__, uint32_t) {}

    __device__ __forceinline__ bool contains(uint32_t target, uint32_t baseV, const void* __restrict__ raw) const {
        const uint4* p = static_cast<const uint4*>(raw);
        const uint4 first = __ldg(p + baseV * 2u);
        if (target == first.x || target == first.y || target == first.z || target == first.w) return true;
        const uint4 second = __ldg(p + baseV * 2u + 1u);
        return target == second.x || target == second.y || target == second.z || target == second.w;
    }
};

template <>
struct RingCache<kAdjRowMore> {
    __device__ __forceinline__ void initInvalid() {}
    __device__ __forceinline__ void load(const void* __restrict__, uint32_t) {}

    __device__ __forceinline__ bool contains(uint32_t target, uint32_t baseV, const void* __restrict__ raw) const {
        const uint4* p = static_cast<const uint4*>(raw);
        return fcdRingHas<true>(target, __ldg(p + baseV * 2u), __ldg(p + baseV * 2u + 1u), p);
    }
};

template <bool kMasked>
__device__ __forceinline__ bool betterCand(float dA, uint32_t idA, float dB, uint32_t idB) {
    const uint32_t rawA = kMasked ? (idA & ID_MASK) : idA;
    const uint32_t rawB = kMasked ? (idB & ID_MASK) : idB;
    return (dA < dB) || (dA == dB && rawA < rawB);
}

#if FCD_ST_KNN_SLOTS == 4
// ---------- Scalar-Register Sorted Top-4 Caches ----------
struct StEeTop {
    uint32_t id0, id1, id2, id3;
    float d0, d1, d2, d3;

    __device__ __forceinline__ void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
    }

    __device__ __forceinline__ bool contains(uint32_t id) const {
        return (id == id0) || (id == id1) || (id == id2) || (id == id3);
    }

    __device__ __forceinline__ bool insert(uint32_t id, float dist2) {
        if (dist2 >= d3) return false;
        if (dist2 < d2) {
            d3 = d2; id3 = id2;
            if (dist2 < d1) {
                d2 = d1; id2 = id1;
                if (dist2 < d0) {
                    d1 = d0; id1 = id0;
                    d0 = dist2; id0 = id;
                } else {
                    d1 = dist2; id1 = id;
                }
            } else {
                d2 = dist2; id2 = id;
            }
        } else {
            d3 = dist2; id3 = id;
        }
        return true;
    }

    __device__ __forceinline__ void eraseId(uint32_t target, float r2) {
        if (id0 == target) {
            id0 = id1; d0 = d1; id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if (id1 == target) {
            id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if (id2 == target) {
            id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if (id3 == target) {
            id3 = INVALID_ID; d3 = r2;
        }
    }

    __device__ __forceinline__ float worstDist() const { return d3; }

    __device__ __forceinline__ uint32_t slotId(uint32_t k) const {
        return (k == 0u) ? id0 : ((k == 1u) ? id1 : ((k == 2u) ? id2 : id3));
    }
};

// Packed VT Top-4: bit 31 of each valid id encodes whether the face touches the vertex's 1-ring.
struct StVtTop {
    uint32_t id0, id1, id2, id3;
    float d0, d1, d2, d3;

    __device__ __forceinline__ void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
    }

    __device__ __forceinline__ bool containsRaw(uint32_t rawId) const {
        return (rawId == (id0 & ID_MASK)) || (rawId == (id1 & ID_MASK))
            || (rawId == (id2 & ID_MASK)) || (rawId == (id3 & ID_MASK));
    }

    __device__ __forceinline__ bool insert(uint32_t rawId, float dist2, bool isLocal) {
        if (dist2 >= d3) return false;
        const uint32_t packed = rawId | (isLocal ? LOCAL_BIT : 0u);
        if (dist2 < d2) {
            d3 = d2; id3 = id2;
            if (dist2 < d1) {
                d2 = d1; id2 = id1;
                if (dist2 < d0) {
                    d1 = d0; id1 = id0;
                    d0 = dist2; id0 = packed;
                } else {
                    d1 = dist2; id1 = packed;
                }
            } else {
                d2 = dist2; id2 = packed;
            }
        } else {
            d3 = dist2; id3 = packed;
        }
        return true;
    }

    __device__ __forceinline__ void eraseRaw(uint32_t rawId, float r2) {
        if ((id0 & ID_MASK) == rawId) {
            id0 = id1; d0 = d1; id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if ((id1 & ID_MASK) == rawId) {
            id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if ((id2 & ID_MASK) == rawId) {
            id2 = id3; d2 = d3; id3 = INVALID_ID; d3 = r2;
        } else if ((id3 & ID_MASK) == rawId) {
            id3 = INVALID_ID; d3 = r2;
        }
    }

    __device__ __forceinline__ float worstDist() const { return d3; }

    __device__ __forceinline__ uint32_t slotPacked(uint32_t k) const {
        return (k == 0u) ? id0 : ((k == 1u) ? id1 : ((k == 2u) ? id2 : id3));
    }

    __device__ __forceinline__ void promoteNonLocal() {
        if (id0 == INVALID_ID || (id0 & LOCAL_BIT) == 0u) return;
        if (id1 != INVALID_ID && (id1 & LOCAL_BIT) == 0u) {
            uint32_t ti = id1; float td = d1;
            id1 = id0; d1 = d0;
            id0 = ti;  d0 = td;
        } else if (id2 != INVALID_ID && (id2 & LOCAL_BIT) == 0u) {
            uint32_t ti = id2; float td = d2;
            id2 = id1; d2 = d1;
            id1 = id0; d1 = d0;
            id0 = ti;  d0 = td;
        } else if (id3 != INVALID_ID && (id3 & LOCAL_BIT) == 0u) {
            uint32_t ti = id3; float td = d3;
            id3 = id2; d3 = d2;
            id2 = id1; d2 = d1;
            id1 = id0; d1 = d0;
            id0 = ti;  d0 = td;
        }
    }
};

// Exact convergent 4-lane XOR-shuffle Top-4 merge (zero shared memory, zero CTA barriers).
__device__ __forceinline__ void mergeQuadVtTop(StVtTop& top, float r2) {
    StVtTop cur = top;
    uint32_t o0 = INVALID_ID, o1 = INVALID_ID, o2 = INVALID_ID, o3 = INVALID_ID;
    float d0 = r2, d1 = r2, d2 = r2, d3 = r2;
    #pragma unroll
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        uint32_t wid = cur.id0;
        float wd = cur.d0;
        uint32_t pid = __shfl_xor_sync(0xFFFFFFFFu, wid, 1);
        float pd = __shfl_xor_sync(0xFFFFFFFFu, wd, 1);
        if (betterCand<true>(pd, pid, wd, wid)) { wid = pid; wd = pd; }
        pid = __shfl_xor_sync(0xFFFFFFFFu, wid, 2);
        pd  = __shfl_xor_sync(0xFFFFFFFFu, wd, 2);
        if (betterCand<true>(pd, pid, wd, wid)) { wid = pid; wd = pd; }

        if (rank == 0u)      { o0 = wid; d0 = wd; }
        else if (rank == 1u) { o1 = wid; d1 = wd; }
        else if (rank == 2u) { o2 = wid; d2 = wd; }
        else                 { o3 = wid; d3 = wd; }

        // rank is the warp-uniform loop index (0..3), so __any_sync(0xFFFFFFFFu, ...) and break are uniform.
        if (rank < 3u) {
            if (!__any_sync(0xFFFFFFFFu, wid != INVALID_ID)) break;
            if (wid != INVALID_ID) cur.eraseRaw(wid & ID_MASK, r2);
        }
    }
    top.id0 = o0; top.id1 = o1; top.id2 = o2; top.id3 = o3;
    top.d0  = d0; top.d1  = d1; top.d2  = d2; top.d3  = d3;
}

__device__ __forceinline__ void mergeQuadEeTop(StEeTop& top, float r2) {
    StEeTop cur = top;
    uint32_t o0 = INVALID_ID, o1 = INVALID_ID, o2 = INVALID_ID, o3 = INVALID_ID;
    float d0 = r2, d1 = r2, d2 = r2, d3 = r2;
    #pragma unroll
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        uint32_t wid = cur.id0;
        float wd = cur.d0;
        uint32_t pid = __shfl_xor_sync(0xFFFFFFFFu, wid, 1);
        float pd = __shfl_xor_sync(0xFFFFFFFFu, wd, 1);
        if (betterCand<false>(pd, pid, wd, wid)) { wid = pid; wd = pd; }
        pid = __shfl_xor_sync(0xFFFFFFFFu, wid, 2);
        pd  = __shfl_xor_sync(0xFFFFFFFFu, wd, 2);
        if (betterCand<false>(pd, pid, wd, wid)) { wid = pid; wd = pd; }

        if (rank == 0u)      { o0 = wid; d0 = wd; }
        else if (rank == 1u) { o1 = wid; d1 = wd; }
        else if (rank == 2u) { o2 = wid; d2 = wd; }
        else                 { o3 = wid; d3 = wd; }

        // rank is the warp-uniform loop index (0..3), so __any_sync(0xFFFFFFFFu, ...) and break are uniform.
        if (rank < 3u) {
            if (!__any_sync(0xFFFFFFFFu, wid != INVALID_ID)) break;
            if (wid != INVALID_ID) cur.eraseId(wid, r2);
        }
    }
    top.id0 = o0; top.id1 = o1; top.id2 = o2; top.id3 = o3;
    top.d0  = d0; top.d1  = d1; top.d2  = d2; top.d3  = d3;
}

__device__ __forceinline__ void mergeWarpEeTop(StEeTop& top, float r2) {
    StEeTop cur = top;
    uint32_t o0 = INVALID_ID, o1 = INVALID_ID, o2 = INVALID_ID, o3 = INVALID_ID;
    float d0 = r2, d1 = r2, d2 = r2, d3 = r2;
    #pragma unroll
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        uint32_t wid = cur.id0;
        float wd = cur.d0;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            const uint32_t pid = __shfl_xor_sync(0xFFFFFFFFu, wid, off);
            const float pd = __shfl_xor_sync(0xFFFFFFFFu, wd, off);
            if (betterCand<false>(pd, pid, wd, wid)) { wid = pid; wd = pd; }
        }
        if (rank == 0u)      { o0 = wid; d0 = wd; }
        else if (rank == 1u) { o1 = wid; d1 = wd; }
        else if (rank == 2u) { o2 = wid; d2 = wd; }
        else                 { o3 = wid; d3 = wd; }

        // rank is the warp-uniform loop index (0..3), so __any_sync(0xFFFFFFFFu, ...) and break are uniform.
        if (rank < 3u) {
            if (!__any_sync(0xFFFFFFFFu, wid != INVALID_ID)) break;
            if (wid != INVALID_ID) cur.eraseId(wid, r2);
        }
    }
    top.id0 = o0; top.id1 = o1; top.id2 = o2; top.id3 = o3;
    top.d0  = d0; top.d1  = d1; top.d2  = d2; top.d3  = d3;
}

#else

template <bool kMasked>
struct StNearest {
    uint32_t id0, id1, id2, id3, id4, id5, id6, id7;
    float d0, d1, d2, d3, d4, d5, d6, d7;

    __device__ __forceinline__ void init(float r2) {
        id0 = INVALID_ID; id1 = INVALID_ID; id2 = INVALID_ID; id3 = INVALID_ID;
        id4 = INVALID_ID; id5 = INVALID_ID; id6 = INVALID_ID; id7 = INVALID_ID;
        d0 = r2; d1 = r2; d2 = r2; d3 = r2;
        d4 = r2; d5 = r2; d6 = r2; d7 = r2;
    }

    __device__ __forceinline__ float worstDist() const { return d7; }

    __device__ __forceinline__ uint32_t slotPacked(uint32_t k) const {
        return (k < 4u)
            ? ((k == 0u) ? id0 : ((k == 1u) ? id1 : ((k == 2u) ? id2 : id3)))
            : ((k == 4u) ? id4 : ((k == 5u) ? id5 : ((k == 6u) ? id6 : id7)));
    }

    __device__ __forceinline__ uint32_t slotId(uint32_t k) const {
        return slotPacked(k);
    }

    __device__ __forceinline__ uint32_t rawId(uint32_t k) const {
        const uint32_t v = slotPacked(k);
        return kMasked ? (v & ID_MASK) : v;
    }

    __device__ __forceinline__ bool contains(uint32_t id) const {
        if constexpr (kMasked) {
            return ((id0 & ID_MASK) == id) || ((id1 & ID_MASK) == id) || ((id2 & ID_MASK) == id) || ((id3 & ID_MASK) == id)
                || ((id4 & ID_MASK) == id) || ((id5 & ID_MASK) == id) || ((id6 & ID_MASK) == id) || ((id7 & ID_MASK) == id);
        } else {
            return (id0 == id) || (id1 == id) || (id2 == id) || (id3 == id)
                || (id4 == id) || (id5 == id) || (id6 == id) || (id7 == id);
        }
    }

    __device__ __forceinline__ bool containsRaw(uint32_t id) const { return contains(id); }

    __device__ __forceinline__ bool insert(uint32_t id, float dist2, bool isLocal = false) {
        if (dist2 >= d7) return false;
        const uint32_t packed = kMasked ? (id | (isLocal ? LOCAL_BIT : 0u)) : id;
        if (dist2 < d3) {
            d7 = d6; id7 = id6;
            d6 = d5; id6 = id5;
            d5 = d4; id5 = id4;
            d4 = d3; id4 = id3;
            if (dist2 < d1) {
                d3 = d2; id3 = id2;
                d2 = d1; id2 = id1;
                if (dist2 < d0) { d1 = d0; id1 = id0; d0 = dist2; id0 = packed; }
                else            { d1 = dist2; id1 = packed; }
            } else {
                if (dist2 < d2) { d3 = d2; id3 = id2; d2 = dist2; id2 = packed; }
                else            { d3 = dist2; id3 = packed; }
            }
        } else {
            if (dist2 < d5) {
                d7 = d6; id7 = id6;
                d6 = d5; id6 = id5;
                if (dist2 < d4) { d5 = d4; id5 = id4; d4 = dist2; id4 = packed; }
                else            { d5 = dist2; id5 = packed; }
            } else {
                if (dist2 < d6) { d7 = d6; id7 = id6; d6 = dist2; id6 = packed; }
                else            { d7 = dist2; id7 = packed; }
            }
        }
        return true;
    }

    __device__ __forceinline__ void erase(uint32_t target, float r2) {
        const uint32_t r0 = kMasked ? (id0 & ID_MASK) : id0;
        const uint32_t r1 = kMasked ? (id1 & ID_MASK) : id1;
        const uint32_t r2v = kMasked ? (id2 & ID_MASK) : id2;
        const uint32_t r3 = kMasked ? (id3 & ID_MASK) : id3;
        const uint32_t r4 = kMasked ? (id4 & ID_MASK) : id4;
        const uint32_t r5 = kMasked ? (id5 & ID_MASK) : id5;
        const uint32_t r6 = kMasked ? (id6 & ID_MASK) : id6;
        const uint32_t r7 = kMasked ? (id7 & ID_MASK) : id7;
        if (r0 == target) {
            id0 = id1; d0 = d1; id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = id4; d3 = d4;
            id4 = id5; d4 = d5; id5 = id6; d5 = d6; id6 = id7; d6 = d7; id7 = INVALID_ID; d7 = r2;
        } else if (r1 == target) {
            id1 = id2; d1 = d2; id2 = id3; d2 = d3; id3 = id4; d3 = d4;
            id4 = id5; d4 = d5; id5 = id6; d5 = d6; id6 = id7; d6 = d7; id7 = INVALID_ID; d7 = r2;
        } else if (r2v == target) {
            id2 = id3; d2 = d3; id3 = id4; d3 = d4;
            id4 = id5; d4 = d5; id5 = id6; d5 = d6; id6 = id7; d6 = d7; id7 = INVALID_ID; d7 = r2;
        } else if (r3 == target) {
            id3 = id4; d3 = d4; id4 = id5; d4 = d5; id5 = id6; d5 = d6; id6 = id7; d6 = d7; id7 = INVALID_ID; d7 = r2;
        } else if (r4 == target) {
            id4 = id5; d4 = d5; id5 = id6; d5 = d6; id6 = id7; d6 = d7; id7 = INVALID_ID; d7 = r2;
        } else if (r5 == target) {
            id5 = id6; d5 = d6; id6 = id7; d6 = d7; id7 = INVALID_ID; d7 = r2;
        } else if (r6 == target) {
            id6 = id7; d6 = d7; id7 = INVALID_ID; d7 = r2;
        } else if (r7 == target) {
            id7 = INVALID_ID; d7 = r2;
        }
    }

    __device__ __forceinline__ void promoteNonLocal() {
        if (id0 == INVALID_ID || (id0 & LOCAL_BIT) == 0u) return;
        if (id1 != INVALID_ID && (id1 & LOCAL_BIT) == 0u) {
            uint32_t ti = id1; float td = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
        } else if (id2 != INVALID_ID && (id2 & LOCAL_BIT) == 0u) {
            uint32_t ti = id2; float td = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
        } else if (id3 != INVALID_ID && (id3 & LOCAL_BIT) == 0u) {
            uint32_t ti = id3; float td = d3; id3 = id2; d3 = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
        } else if (id4 != INVALID_ID && (id4 & LOCAL_BIT) == 0u) {
            uint32_t ti = id4; float td = d4; id4 = id3; d4 = d3; id3 = id2; d3 = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
        } else if (id5 != INVALID_ID && (id5 & LOCAL_BIT) == 0u) {
            uint32_t ti = id5; float td = d5; id5 = id4; d5 = d4; id4 = id3; d4 = d3; id3 = id2; d3 = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
        } else if (id6 != INVALID_ID && (id6 & LOCAL_BIT) == 0u) {
            uint32_t ti = id6; float td = d6; id6 = id5; d6 = d5; id5 = id4; d5 = d4; id4 = id3; d4 = d3; id3 = id2; d3 = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
        } else if (id7 != INVALID_ID && (id7 & LOCAL_BIT) == 0u) {
            uint32_t ti = id7; float td = d7; id7 = id6; d7 = d6; id6 = id5; d6 = d5; id5 = id4; d5 = d4; id4 = id3; d4 = d3; id3 = id2; d3 = d2; id2 = id1; d2 = d1; id1 = id0; d1 = d0; id0 = ti; d0 = td;
        }
    }
};

template <bool kMasked, int kWidth, int kDepth = 8>
__device__ __forceinline__ void mergeStNearest(StNearest<kMasked>& top, float r2) {
    StNearest<kMasked> cur = top;
    uint32_t o0 = INVALID_ID, o1 = INVALID_ID, o2 = INVALID_ID, o3 = INVALID_ID;
    uint32_t o4 = INVALID_ID, o5 = INVALID_ID, o6 = INVALID_ID, o7 = INVALID_ID;
    float d0 = r2, d1 = r2, d2 = r2, d3 = r2;
    float d4 = r2, d5 = r2, d6 = r2, d7 = r2;
    #pragma unroll
    for (uint32_t rank = 0u; rank < 8u; ++rank) {
        uint32_t wid = cur.id0;
        float wd = cur.d0;
        #pragma unroll
        for (int off = 1; off < kWidth; off <<= 1) {
            const uint32_t pid = __shfl_xor_sync(0xFFFFFFFFu, wid, off);
            const float pd = __shfl_xor_sync(0xFFFFFFFFu, wd, off);
            if (betterCand<kMasked>(pd, pid, wd, wid)) { wid = pid; wd = pd; }
        }
        if      (rank == 0u) { o0 = wid; d0 = wd; }
        else if (rank == 1u) { o1 = wid; d1 = wd; }
        else if (rank == 2u) { o2 = wid; d2 = wd; }
        else if (rank == 3u) { o3 = wid; d3 = wd; }
        else if (rank == 4u) { o4 = wid; d4 = wd; }
        else if (rank == 5u) { o5 = wid; d5 = wd; }
        else if (rank == 6u) { o6 = wid; d6 = wd; }
        else                 { o7 = wid; d7 = wd; }
        if (rank < 7u) {
            if (!__any_sync(0xFFFFFFFFu, wid != INVALID_ID)) break;
            // After choosing rank r, at most 7-r further heads can win.
            // Compact only that prefix. Remove the winner wherever it appears,
            // including behind another equal-distance ID in a different lane.
            const uint32_t mask = kMasked ? ID_MASK : 0xffffffffu;
            const uint32_t key = wid & mask;
            bool shift = false;
            if (rank < 7u) {
                shift |= (cur.id0 & mask) == key;
                cur.id0 = shift ? cur.id1 : cur.id0;
                cur.d0 = shift ? cur.d1 : cur.d0;
            }
            if (rank < 6u) {
                shift |= (cur.id1 & mask) == key;
                cur.id1 = shift ? cur.id2 : cur.id1;
                cur.d1 = shift ? cur.d2 : cur.d1;
            }
            if (kDepth > 2 && rank < 5u) {
                shift |= (cur.id2 & mask) == key;
                cur.id2 = shift ? cur.id3 : cur.id2;
                cur.d2 = shift ? cur.d3 : cur.d2;
            }
            if (kDepth > 3 && rank < 4u) {
                shift |= (cur.id3 & mask) == key;
                cur.id3 = shift ? cur.id4 : cur.id3;
                cur.d3 = shift ? cur.d4 : cur.d3;
            }
            if (kDepth > 4 && rank < 3u) {
                shift |= (cur.id4 & mask) == key;
                cur.id4 = shift ? cur.id5 : cur.id4;
                cur.d4 = shift ? cur.d5 : cur.d4;
            }
            if (kDepth > 5 && rank < 2u) {
                shift |= (cur.id5 & mask) == key;
                cur.id5 = shift ? cur.id6 : cur.id5;
                cur.d5 = shift ? cur.d6 : cur.d5;
            }
            if (kDepth > 6 && rank < 1u) {
                shift |= (cur.id6 & mask) == key;
                cur.id6 = shift ? cur.id7 : cur.id6;
                cur.d6 = shift ? cur.d7 : cur.d6;
            }
        }
    }
    top.id0 = o0; top.id1 = o1; top.id2 = o2; top.id3 = o3;
    top.id4 = o4; top.id5 = o5; top.id6 = o6; top.id7 = o7;
    top.d0  = d0; top.d1  = d1; top.d2  = d2; top.d3  = d3;
    top.d4  = d4; top.d5  = d5; top.d6  = d6; top.d7  = d7;
}

using StVtTop = StNearest<true>;
using StEeTop = StNearest<false>;

__device__ __forceinline__ void mergeQuadVtTop(StVtTop& top, float r2) { mergeStNearest<true, 4>(top, r2); }
__device__ __forceinline__ void mergeQuadEeTop(StEeTop& top, float r2) { mergeStNearest<false, 4>(top, r2); }
__device__ __forceinline__ void mergeWarpEeTop(StEeTop& top, float r2) { mergeStNearest<false, 32>(top, r2); }
#endif

template <int kAdj>
__device__ __forceinline__ bool evalFaceCand(
    const StCudaParams& u,
    uint32_t v, float3 p, const RingCache<kAdj>& ring, const void* __restrict__ vertAdj8Raw,
    uint32_t f, const StFaceGeo* __restrict__ faceGeo,
    StVtTop& top
) {
    if (top.worstDist() == 0.0f || f == INVALID_ID || top.containsRaw(f)) return false;
    const float4 ga = __ldg(&faceGeo[f].a);
    const float4 gb = __ldg(&faceGeo[f].b);
    const float4 gc = __ldg(&faceGeo[f].c);
    const uint32_t la = __float_as_uint(ga.w);
    const uint32_t lb = __float_as_uint(gb.w);
    const uint32_t lc = __float_as_uint(gc.w);
    if (!bodyFilter(u).accepts(v, la) || (!bodyFilter(u).external && (v == la || v == lb || v == lc))) return false;
    const float3 a = make_float3(ga.x, ga.y, ga.z);
    const float3 b = make_float3(gb.x, gb.y, gb.z);
    const float3 c = make_float3(gc.x, gc.y, gc.z);
    const float3 triLo = f3_min(a, f3_min(b, c));
    const float3 triHi = f3_max(a, f3_max(b, c));
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const float3 gap = f3_max(f3_max(f3_sub(p, triHi), f3_sub(triLo, p)), zero);
    const float gap2 = f3_dot(gap, gap);
    if (gap2 >= top.worstDist()) return false;
    const float d2 = triangleDistSq(a, b, c, p);
    if (d2 < top.worstDist()) {
        const bool isLocal = !bodyFilter(u).external && (ring.contains(la, v, vertAdj8Raw)
                          || ring.contains(lb, v, vertAdj8Raw)
                          || ring.contains(lc, v, vertAdj8Raw));
        if (isLocal && d2 >= LOCAL_CREASE_R2) return false;
        return top.insert(f, d2, isLocal);
    }
    return false;
}

// ---------- Kernel 2: Adjacent 4-Lane Sub-Warp Cooperative VT Propagation ----------
template <int kAdj, bool kAlwaysHash, bool kFastMode, bool kRemap, bool kRecover = false>
FCD_ST_ENTRY(__launch_bounds__(128)) st_prop_vt_kernel(
    StCudaParams u,
    const float* __restrict__ pos,
    const StFaceGeo* __restrict__ faceGeo,
    const uint32_t* __restrict__ vertGraph8,
    const void* __restrict__ vertAdj8Raw,
    const uint32_t* __restrict__ faceAdj4,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ vtCandIn,
    uint32_t* __restrict__ vtCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ vtPairV,
    uint32_t* __restrict__ vtPairF,
    float4* __restrict__ prevPos4,
    uint32_t* __restrict__ doHashFlag,
    const uint32_t* __restrict__ vertFace2,
    uint32_t* __restrict__ vtRevIn,
    uint32_t* __restrict__ vtRevOut,
    const uint32_t* __restrict__ vertPerm,
    const uint32_t* __restrict__ facePerm
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub = lane & 3u;
    const uint32_t quadShift = lane & ~3u;
    const uint32_t v = tid >> 2u;
    const bool inBounds = (v < u.vertexCount);
    const uint32_t doHashMode = u.doHash & FCD_ST_DO_HASH_MASK;
    const uint32_t effDoHash = kAlwaysHash ? 1u : (doHashFlag ? doHashFlag[u.detectCount & 1u] : 0u);
    if (tid == 0u && doHashFlag) doHashFlag[4] = doHashFlag[5];

    uint32_t myOwn[CAND_STRIDE / 4u], myRev[CAND_STRIDE / 4u];
    bool laneHasOwn = false, laneHasRev = false;
    [[maybe_unused]] uint32_t earlier = INVALID_ID;
    [[maybe_unused]] uint32_t retry = INVALID_ID;
    if constexpr (kRecover) {
        if (inBounds) retry = vtCandOut[v * CAND_STRIDE + sub + 4u];
        // Read the previous leader from the same 32-byte sector, before
        // any lane reuses the output row for this search.
        if (inBounds && sub == 0u) earlier = vtCandOut[v * CAND_STRIDE];
        earlier = __shfl_sync(0xFFFFFFFFu, earlier, quadShift);
    }
    #pragma unroll
    for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
        const uint32_t i = v * CAND_STRIDE + sub + 4u * k;
        myOwn[k] = (kStTemporal && inBounds) ? __ldg(vtCandIn + i) : INVALID_ID;
        myRev[k] = (kStReverse && inBounds) ? vtRevIn[i] : INVALID_ID;
        laneHasOwn |= myOwn[k] != INVALID_ID;
        laneHasRev |= myRev[k] != INVALID_ID;
    }
    const bool hasRev = quadBallot(laneHasRev, quadShift) != 0u;
    if (inBounds && hasRev) {
        #pragma unroll
        for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
            const uint32_t slot = sub + 4u * k;
            vtRevIn[v * CAND_STRIDE + slot] = INVALID_ID;
        }
    }

    bool hasSeed = quadBallot(laneHasOwn || laneHasRev, quadShift) != 0u;
    if constexpr (!kAlwaysHash && kStJfa) {
        if (effDoHash == 0u) {
            bool nbrHit = false;
            if (inBounds && !hasSeed) {
                const uint32_t gBase = v * 8u;
                const uint32_t nv0 = __ldg(vertGraph8 + gBase + sub);
                if (nv0 != INVALID_ID && __ldg(vtCandIn + nv0 * CAND_STRIDE) != INVALID_ID) nbrHit = true;
                if (!nbrHit && sub < 2u) {
                    const uint32_t nv1 = __ldg(vertGraph8 + gBase + 4u + sub);
                    if (nv1 != INVALID_ID && __ldg(vtCandIn + nv1 * CAND_STRIDE) != INVALID_ID) nbrHit = true;
                }
            }
            if (quadBallot(nbrHit, quadShift) != 0u) hasSeed = true;
        }
    }

    const bool active = inBounds && (effDoHash != 0u || hasSeed);
    if (inBounds && !active) {
        #pragma unroll
        for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
            const uint32_t slot = sub + 4u * k;
            vtCandOut[v * CAND_STRIDE + slot] = INVALID_ID;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, active)) return;

    const float trackR2 = u.queryRadius * u.queryRadius;
    StVtTop top;
    top.init(trackR2);

    RingCache<kAdj> ring;
    ring.initInvalid();
    float3 p = make_float3(0.0f, 0.0f, 0.0f);
    if (active) {
        ring.load(vertAdj8Raw, v);
        p = readV3(pos, v);
        if (sub == 0u && (doHashMode == 2u || (doHashMode == 0u && effDoHash != 0u))) {
            prevPos4[v] = make_float4(p.x, p.y, p.z, 0.0f);
        }
    }

    // 1) Own temporal + reverse-neighbor candidates
    bool dirty = false;
#if FCD_ST_KNN_SLOTS == 8
    [[maybe_unused]] uint32_t recent = INVALID_ID;
#endif
    if (active) {
        #pragma unroll
        for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
            dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, myOwn[k], faceGeo, top);
#if FCD_ST_KNN_SLOTS == 8
            // Reuse the first temporal proposal's current filtered distance.
            // Only a non-local leader inside a quarter radius can survive a dropout.
            if (kRecover && k == 0u && (top.id0 & LOCAL_BIT) == 0u &&
                top.d0 < fminf(LOCAL_CREASE_R2, trackR2 * 0.0625f))
                recent = top.id0;
#endif
            if (hasRev) {
                dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, myRev[k], faceGeo, top);
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) {
#if FCD_ST_KNN_SLOTS == 8
        // At most two temporal and two reverse candidates per lane here.
        mergeStNearest<true, 4, 4>(top, trackR2);
#else
        mergeQuadVtTop(top, trackR2);
#endif
    }

    // 2) Graph-JFA neighbor propagation across 4 lanes
    dirty = false;
    if (kStJfa && active) {
        // This lane still owns the tail slot it wrote two searches ago.
        // Retry after the first merge so the normal duplicate and distance
        // checks see all current seeds. Fold it into the graph merge.
        if constexpr (kRecover) {
            const uint32_t prior = retry;
            if (prior != INVALID_ID) {
                dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, prior, faceGeo, top);
            }
        }
        const uint32_t gBase = v * 8u;
#if FCD_ST_KNN_SLOTS == 8
        // Each lane reads one primary neighbor. The last two neighbors
        // each supply one seed on a hash step and two on other steps.
        const bool two = !kFastMode && !kAlwaysHash && effDoHash == 0u;
        const uint32_t nv0 = __ldg(vertGraph8 + gBase + sub);
        const uint32_t nv1 = (!kFastMode && (two || sub < 2u))
            ? __ldg(vertGraph8 + gBase + 4u + (sub & 1u)) : INVALID_ID;
        const uint32_t seed = nv1 != INVALID_ID
            ? __ldg(vtCandIn + nv1 * CAND_STRIDE + (sub >> 1u)) : INVALID_ID;
        if (nv0 != INVALID_ID) {
            const uint2 heads = __ldg(reinterpret_cast<const uint2*>(vtCandIn + nv0 * CAND_STRIDE));
            if (heads.x != INVALID_ID) {
                dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, heads.x, faceGeo, top);
                if (two && heads.y != INVALID_ID)
                    dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, heads.y, faceGeo, top);
            }
        }
        if (seed != INVALID_ID)
            dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, seed, faceGeo, top);
#else
        const uint32_t nv0 = __ldg(vertGraph8 + gBase + sub);
        if (nv0 != INVALID_ID) {
            if constexpr (kFastMode || kAlwaysHash) {
                const uint32_t s0 = __ldg(vtCandIn + nv0 * CAND_STRIDE);
                if (s0 != INVALID_ID) {
                    dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, s0, faceGeo, top);
                }
            } else {
                const uint4 seeds = __ldg(reinterpret_cast<const uint4*>(vtCandIn + nv0 * CAND_STRIDE));
                if (seeds.x != INVALID_ID) {
                    dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, seeds.x, faceGeo, top);
                    if (effDoHash == 0u && seeds.y != INVALID_ID) {
                        dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, seeds.y, faceGeo, top);
                    }
                }
            }
        }
        if constexpr (!kFastMode) {
            if constexpr (kAlwaysHash) {
                if (sub < 2u) {
                    const uint32_t nv1 = __ldg(vertGraph8 + gBase + 4u + sub);
                    if (nv1 != INVALID_ID) {
                        const uint32_t seed = __ldg(vtCandIn + nv1 * CAND_STRIDE);
                        if (seed != INVALID_ID) {
                            dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, seed, faceGeo, top);
                        }
                    }
                }
            } else {
                if (effDoHash == 0u) {
                    const uint32_t nv1 = __ldg(vertGraph8 + gBase + 4u + (sub & 1u));
                    if (nv1 != INVALID_ID) {
                        const uint32_t seed = __ldg(vtCandIn + nv1 * CAND_STRIDE + (sub >> 1u));
                        if (seed != INVALID_ID) {
                            dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, seed, faceGeo, top);
                        }
                    }
                } else if (sub < 2u) {
                    const uint32_t nv1 = __ldg(vertGraph8 + gBase + 4u + sub);
                    if (nv1 != INVALID_ID) {
                        const uint32_t seed = __ldg(vtCandIn + nv1 * CAND_STRIDE);
                        if (seed != INVALID_ID) {
                            dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, seed, faceGeo, top);
                        }
                    }
                }
            }
        }
#endif
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) {
        mergeQuadVtTop(top, trackR2);
    }

    // 3) Flattened 2x2x2 spatial hash across 4 lanes
    if ((kAlwaysHash || effDoHash != 0u) && __any_sync(0xFFFFFFFFu, active && top.worstDist() > 0.0f)) {
        const uint32_t hashBase = (doHashFlag ? doHashFlag[5] : 0u) * u.hashBuckets;
        const int32_t c0x = static_cast<int32_t>(floorf(p.x * u.invHashCell - 0.5f));
        const int32_t c0y = static_cast<int32_t>(floorf(p.y * u.invHashCell - 0.5f));
        const int32_t c0z = static_cast<int32_t>(floorf(p.z * u.invHashCell - 0.5f));
        const int32_t dx = static_cast<int32_t>(sub & 1u);
        const int32_t dy = static_cast<int32_t>(sub >> 1u);
        if constexpr (kFastMode || kRecover) dirty = false;
        #pragma unroll
        for (int32_t dz = 0; dz <= 1; ++dz) {
            const bool qNeed = active && (top.worstDist() > 0.0f);
            const uint32_t myHash = qNeed ? hashCell3(c0x + dx, c0y + dy, c0z + dz, u.hashMask) : 0u;
            uint32_t myCnt = qNeed ? __ldg(faceHashCount + hashBase + myHash) : 0u;
            if (myCnt > HASH_SLOTS_VT) myCnt = HASH_SLOTS_VT;

            const uint32_t c0Cnt = __shfl_sync(0xFFFFFFFFu, myCnt, quadShift + 0u);
            const uint32_t c1Cnt = __shfl_sync(0xFFFFFFFFu, myCnt, quadShift + 1u);
            const uint32_t c2Cnt = __shfl_sync(0xFFFFFFFFu, myCnt, quadShift + 2u);
            const uint32_t c3Cnt = __shfl_sync(0xFFFFFFFFu, myCnt, quadShift + 3u);
            const uint32_t p0 = c0Cnt;
            const uint32_t p1 = p0 + c1Cnt;
            const uint32_t p2 = p1 + c2Cnt;
            const uint32_t total = p2 + c3Cnt;

            const uint32_t h0 = __shfl_sync(0xFFFFFFFFu, myHash, quadShift + 0u);
            const uint32_t h1 = __shfl_sync(0xFFFFFFFFu, myHash, quadShift + 1u);
            const uint32_t h2 = __shfl_sync(0xFFFFFFFFu, myHash, quadShift + 2u);
            const uint32_t h3 = __shfl_sync(0xFFFFFFFFu, myHash, quadShift + 3u);

            if constexpr (!kFastMode && !kRecover) dirty = false;
            if (qNeed && total > 0u) {
                for (uint32_t idx = sub; idx < total; idx += 4u) {
                    if (top.worstDist() == 0.0f) break;
                    uint32_t bHash, slot;
                    if (idx < p0)      { bHash = h0; slot = idx; }
                    else if (idx < p1) { bHash = h1; slot = idx - p0; }
                    else if (idx < p2) { bHash = h2; slot = idx - p1; }
                    else               { bHash = h3; slot = idx - p2; }
                    const uint32_t candF = __ldg(faceHashSlots + bHash * 8u + slot);
                    dirty |= evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, candF, faceGeo, top);
                }
            }
            if constexpr (!kFastMode && !kRecover) {
                if (__any_sync(0xFFFFFFFFu, dirty)) {
                    mergeQuadVtTop(top, trackR2);
                }
            }
        }
        if constexpr (kFastMode || kRecover) {
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeQuadVtTop(top, trackR2);
            }
        }
    }

    // 4) Best-first frontier expansion across 4 lanes. The fast budget stops after K-1 = 3 expansions,
    //    which suffice on a sheet (Lemma 2, applied to faces), instead of one pass over the two nearest
    //    entries, which falls behind sliding contacts (paper Sec. 4.4).
    const uint32_t expansions = active
        ? ((top.slotPacked(0u) != INVALID_ID ? 1u : 0u) + (top.slotPacked(1u) != INVALID_ID ? 1u : 0u) +
           (top.slotPacked(2u) != INVALID_ID ? 1u : 0u) + (top.slotPacked(3u) != INVALID_ID ? 1u : 0u))
        : 0u;
    const uint32_t maxExp = (kStWing >= 0) ? min(warpMaxU32(expansions), static_cast<uint32_t>(kStWing))
                          : (kFastMode ? min(warpMaxU32(expansions), 3u) : warpMaxU32(expansions));
    uint32_t exp0 = INVALID_ID, exp1 = INVALID_ID, exp2 = INVALID_ID;
    for (uint32_t j = 0u; j < maxExp; ++j) {
#if FCD_ST_KNN_SLOTS == 8
        uint32_t candPacked = INVALID_ID;
        float candDist = trackR2;
        if (active && j < expansions) {
            const uint32_t r0 = (top.slotPacked(0u) != INVALID_ID) ? (top.slotPacked(0u) & ID_MASK) : INVALID_ID;
            const uint32_t r1 = (top.slotPacked(1u) != INVALID_ID) ? (top.slotPacked(1u) & ID_MASK) : INVALID_ID;
            const uint32_t r2 = (top.slotPacked(2u) != INVALID_ID) ? (top.slotPacked(2u) & ID_MASK) : INVALID_ID;
            const uint32_t r3 = (top.slotPacked(3u) != INVALID_ID) ? (top.slotPacked(3u) & ID_MASK) : INVALID_ID;
            uint32_t seed = INVALID_ID;
            if (r0 != INVALID_ID && r0 != exp0 && r0 != exp1 && r0 != exp2) seed = r0;
            else if (r1 != INVALID_ID && r1 != exp0 && r1 != exp1 && r1 != exp2) seed = r1;
            else if (r2 != INVALID_ID && r2 != exp0 && r2 != exp1 && r2 != exp2) seed = r2;
            else if (r3 != INVALID_ID && r3 != exp0 && r3 != exp1 && r3 != exp2) seed = r3;
            if (seed != INVALID_ID) {
                if (j == 0u) exp0 = seed;
                else if (j == 1u) exp1 = seed;
                else if (j == 2u) exp2 = seed;
                const uint32_t adjF = __ldg(faceAdj4 + seed * 4u + sub);
                if (top.worstDist() > 0.0f && adjF != INVALID_ID && !top.containsRaw(adjF)) {
                    const float4 ga = __ldg(&faceGeo[adjF].a);
                    const float4 gb = __ldg(&faceGeo[adjF].b);
                    const float4 gc = __ldg(&faceGeo[adjF].c);
                    const uint32_t la = __float_as_uint(ga.w);
                    const uint32_t lb = __float_as_uint(gb.w);
                    const uint32_t lc = __float_as_uint(gc.w);
                    if (bodyFilter(u).accepts(v, la) && (bodyFilter(u).external || (v != la && v != lb && v != lc))) {
                        const float3 a = make_float3(ga.x, ga.y, ga.z);
                        const float3 b = make_float3(gb.x, gb.y, gb.z);
                        const float3 c = make_float3(gc.x, gc.y, gc.z);
                        const float3 triLo = f3_min(a, f3_min(b, c));
                        const float3 triHi = f3_max(a, f3_max(b, c));
                        const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
                        const float3 gap = f3_max(f3_max(f3_sub(p, triHi), f3_sub(triLo, p)), zero);
                        if (f3_dot(gap, gap) < top.worstDist()) {
                            const float d2 = triangleDistSq(a, b, c, p);
                            if (d2 < top.worstDist()) {
                                const bool isLocal = !bodyFilter(u).external && (ring.contains(la, v, vertAdj8Raw)
                                                  || ring.contains(lb, v, vertAdj8Raw)
                                                  || ring.contains(lc, v, vertAdj8Raw));
                                if (!isLocal || d2 < LOCAL_CREASE_R2) {
                                    candPacked = adjF | (isLocal ? LOCAL_BIT : 0u);
                                    candDist = d2;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, candPacked != INVALID_ID)) {
            // The quad already checked the common list before computing distances.
            // Only an earlier lane in this batch can introduce the same ID.
            uint32_t seen[3];
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t key = __shfl_sync(0xFFFFFFFFu, candPacked, quadShift + s);
                const float sd = __shfl_sync(0xFFFFFFFFu, candDist, quadShift + s);
                const uint32_t raw = key & ID_MASK;
                bool repeated = false;
                #pragma unroll
                for (uint32_t h = 0u; h < s; ++h) repeated |= seen[h] == raw;
                if (s < 3u) seen[s] = raw;
                if (active && key != INVALID_ID && !repeated) {
                    top.insert(raw, sd, (key & LOCAL_BIT) != 0u);
                }
            }
        }
#else
        dirty = false;
        if (active && j < expansions) {
            const uint32_t r0 = (top.slotPacked(0u) != INVALID_ID) ? (top.slotPacked(0u) & ID_MASK) : INVALID_ID;
            const uint32_t r1 = (top.slotPacked(1u) != INVALID_ID) ? (top.slotPacked(1u) & ID_MASK) : INVALID_ID;
            const uint32_t r2 = (top.slotPacked(2u) != INVALID_ID) ? (top.slotPacked(2u) & ID_MASK) : INVALID_ID;
            const uint32_t r3 = (top.slotPacked(3u) != INVALID_ID) ? (top.slotPacked(3u) & ID_MASK) : INVALID_ID;
            uint32_t seed = INVALID_ID;
            if (r0 != INVALID_ID && r0 != exp0 && r0 != exp1 && r0 != exp2) seed = r0;
            else if (r1 != INVALID_ID && r1 != exp0 && r1 != exp1 && r1 != exp2) seed = r1;
            else if (r2 != INVALID_ID && r2 != exp0 && r2 != exp1 && r2 != exp2) seed = r2;
            else if (r3 != INVALID_ID && r3 != exp0 && r3 != exp1 && r3 != exp2) seed = r3;
            if (seed != INVALID_ID) {
                if (j == 0u) exp0 = seed;
                else if (j == 1u) exp1 = seed;
                else if (j == 2u) exp2 = seed;
                const uint32_t adjF = __ldg(faceAdj4 + seed * 4u + sub);
                dirty = evalFaceCand<kAdj>(u, v, p, ring, vertAdj8Raw, adjF, faceGeo, top);
            }
        }
        if (__any_sync(0xFFFFFFFFu, dirty)) {
            mergeQuadVtTop(top, trackR2);
        }
#endif
    }

    // 5) Diversity-preserving promotion, output write, parallel reverse scatter, and coalesced emit
    if (active) top.promoteNonLocal();
#if FCD_ST_KNN_SLOTS == 8
    if constexpr (kRecover) {
        // Fix the first seven slots. Keep at most one displaced leader
        // for this search, after all merges and diversity promotion.
        // A leader from two steps back is still at risk if it remained
        // in the first half last step. Otherwise try the immediate leader.
        const uint32_t mask = quadBallot(recent != INVALID_ID && recent == earlier, quadShift);
        const uint32_t from = mask ? (__ffs(mask) - 1) : 0u;
        const uint32_t keep = __shfl_sync(0xFFFFFFFFu, recent, quadShift + from);
        // After a signed refresh in this step all eight faces are the nearest ones.
        const bool signedRefresh = !kAlwaysHash && doHashFlag && doHashFlag[3] == 0u && doHashFlag[2] == u.detectCount;
        if (!signedRefresh && keep != INVALID_ID && top.id7 != INVALID_ID && !top.containsRaw(keep))
            top.id7 = keep;
    }
#endif
    uint32_t priorNonLocal = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
        const uint32_t slot = sub + 4u * k;
        uint32_t outRaw = INVALID_ID;
        bool outLoc = false;
        if (active) {
            const uint32_t outPacked = top.slotPacked(slot);
            if (outPacked != INVALID_ID) {
                outRaw = outPacked & ID_MASK;
                outLoc = (outPacked & LOCAL_BIT) != 0u;
            }
            vtCandOut[v * CAND_STRIDE + slot] = outRaw;
        }

        const uint32_t nlMask = quadBallot(active && outRaw != INVALID_ID && !outLoc, quadShift);
        if (kStReverse && active && outRaw != INVALID_ID) {
            const uint2 vf = __ldg(reinterpret_cast<const uint2*>(vertFace2) + v);
            const uint32_t myF0 = vf.x;
            if (myF0 != INVALID_ID) {
                const uint32_t myF1 = (vf.y != INVALID_ID) ? vf.y : myF0;
                const uint32_t fa = __float_as_uint(__ldg(&faceGeo[outRaw].a.w));
                const uint32_t fb = __float_as_uint(__ldg(&faceGeo[outRaw].b.w));
                const uint32_t fc = __float_as_uint(__ldg(&faceGeo[outRaw].c.w));
                if (!outLoc) {
                    const uint32_t baseSlot = ((v * 2654435761u) + u.detectCount) % (CAND_STRIDE - 1u);
                    const uint32_t nlDone = priorNonLocal + __popc(nlMask & ((1u << sub) - 1u));
                    if (nlDone == 0u) {
                        const uint32_t s0 = baseSlot;
                        const uint32_t s1 = (s0 == CAND_STRIDE - 2u) ? 0u : (s0 + 1u);
                        const uint32_t s2 = (s1 == CAND_STRIDE - 2u) ? 0u : (s1 + 1u);
                        atomicExch(&vtRevOut[fa * CAND_STRIDE + s0], myF0);
                        atomicExch(&vtRevOut[fb * CAND_STRIDE + s1], myF1);
                        atomicExch(&vtRevOut[fc * CAND_STRIDE + s2], myF0);
                    } else {
                        const uint32_t nlSlot = (baseSlot + nlDone) % (CAND_STRIDE - 1u);
                        const uint32_t corner = (v + u.detectCount + nlDone - 1u) % 3u;
                        const uint32_t tv = (corner == 0u) ? fa : ((corner == 1u) ? fb : fc);
                        atomicExch(&vtRevOut[tv * CAND_STRIDE + nlSlot], ((nlDone & 1u) != 0u) ? myF1 : myF0);
                    }
                } else {
                    const uint32_t oppV = !ring.contains(fa, v, vertAdj8Raw) ? fa
                                        : (!ring.contains(fb, v, vertAdj8Raw) ? fb
                                        : (!ring.contains(fc, v, vertAdj8Raw) ? fc : INVALID_ID));
                    if (oppV != INVALID_ID) {
                        atomicExch(&vtRevOut[oppV * CAND_STRIDE + CAND_STRIDE - 1u], (((slot + u.detectCount) & 1u) != 0u) ? myF1 : myF0);
                    }
                }
            }
        }

        priorNonLocal += __popc(nlMask);
        const uint32_t emitCnt = (active && outRaw != INVALID_ID && (u.doHash & FCD_ST_FLAG_NO_EMIT) == 0u) ? 1u : 0u;
#if FCD_ST_KNN_SLOTS == 8
        const uint32_t dst = reserveStPair(emitCnt != 0u, pairCounts + 0);
#else
        uint32_t dst = 0u;
        warpReserveSlots(emitCnt, pairCounts + 0, dst);
#endif
        if (emitCnt != 0u && dst < u.maxVtPairs) {
            vtPairV[dst] = callerId<kRemap>(vertPerm, v);
            vtPairF[dst] = callerId<kRemap>(facePerm, outRaw);
        }
    }

}

template <int kAdj, bool kRemap>
__device__ __forceinline__ bool evalEdgeCand(
    const StCudaParams& u,
    uint32_t e, uint32_t extE, uint32_t u0, uint32_t u1,
    float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    const RingCache<kAdj>& adjU0, const RingCache<kAdj>& adjU1,
    const void* __restrict__ vertAdj8Raw,
    uint32_t oe, const StEdgeGeo* __restrict__ edgeGeo, const uint32_t* __restrict__ edgePerm,
    StEeTop& top, uint32_t* interiorLeader = nullptr
) {
#ifdef FCD_EE_OBSERVE
    FCD_EE_OBSERVE(e, oe);
#endif
    if (top.worstDist() == 0.0f || oe == INVALID_ID || oe == e ||
        (!EE_BOTH_SIDES && (kRemap ? callerId<true>(edgePerm, oe) < extE : oe < e)) || top.contains(oe)) return false;
    const float4 g0 = __ldg(&edgeGeo[oe].p0);
    const float4 g1 = __ldg(&edgeGeo[oe].p1);
    const uint32_t v0 = __float_as_uint(g0.w);
    const uint32_t v1 = __float_as_uint(g1.w);
    if (!bodyFilter(u).accepts(u0, v0) || (!bodyFilter(u).external && (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1))) return false;
    const float3 q0 = make_float3(g0.x, g0.y, g0.z);
    const float3 q1 = make_float3(g1.x, g1.y, g1.z);
    const float3 d2 = f3_sub(q1, q0);
    const float3 loQ = f3_min(q0, q1);
    const float3 hiQ = f3_max(q0, q1);
    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    const float3 gap = f3_max(f3_max(f3_sub(loP, hiQ), f3_sub(loQ, hiP)), zero);
    const float gap2 = f3_dot(gap, gap);
    if (gap2 >= top.worstDist()) return false;
    const float eLenSq = f3_dot(d2, d2);
    const float invE = (eLenSq >= 0x1p-126f) ? (1.0f / eLenSq) : 0.0f;
    const float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
    if (dist2 < top.worstDist()) {
        if (!bodyFilter(u).external && dist2 >= LOCAL_CREASE_R2 &&
            (adjU0.contains(v0, u0, vertAdj8Raw) || adjU0.contains(v1, u0, vertAdj8Raw) ||
             adjU1.contains(v0, u1, vertAdj8Raw) || adjU1.contains(v1, u1, vertAdj8Raw))) {
            return false;
        }
#ifdef FCD_EE_REDIRECT
        if (FCD_EE_REDIRECT(e, oe, dist2)) return false;
#endif
        // Only the first temporal candidate needs this test. Use the
        // unconstrained closest points so endpoint contacts cannot qualify.
        if (interiorLeader && dist2 < fminf(LOCAL_CREASE_R2, u.queryRadius * u.queryRadius * 0.0625f)) {
            const float3 r = f3_sub(p0, q0);
            const float3 n = fcd_cross(d1, d2);
            const float denom = fcd_dot(n, n);
            const float sNum = fcd_dot(fcd_cross(d2, r), n);
            const float tNum = fcd_dot(fcd_cross(d1, r), n);
            const float pad = 0.125f * denom;
            if (denom > 1.0e-12f * aLenSq * eLenSq &&
                fminf(sNum, tNum) > pad && fmaxf(sNum, tNum) < denom - pad)
                *interiorLeader = oe;
        }
        return top.insert(oe, dist2);
    }
    return false;
}

// Wide scan (st_prop_ee only): a short edge's EE list with an open slot whose midpoint bucket holds more
// than this many faces (the 8-slot reservoir sample dropped some) also scans the other 7 of the 8 cells
// nearest the midpoint. Compiled out of the Tier-3 fastBudget preset (kFastMode = true).
static constexpr uint32_t ST_WIDE_SCAN_MIN_FILL = 16u;

// Wide scan for one edge `we`, run by the whole warp: lanes 0..27 cover the 7 cells of the 2x2x2
// midpoint block other than this step's rotation cell (4 lanes per cell, slots s and s+4), seeded
// with the edge's current list `t`. The merge runs only if some lane inserted a candidate.
// On return every lane holds the merged list.
template <int kAdj, bool kRemap>
__device__ __forceinline__ void wideCellScan(
    uint32_t we, uint32_t extWe, const StCudaParams& u, const StEdgeGeo* __restrict__ edgeGeo,
    const void* __restrict__ vertAdj8Raw, const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots, const uint32_t* __restrict__ faceEdges,
    const uint32_t* __restrict__ edgePerm, uint32_t lane, StEeTop& t
) {
    bool dirty = false;
    if (lane < 28u) {
        const float4 g0 = __ldg(&edgeGeo[we].p0);
        const float4 g1 = __ldg(&edgeGeo[we].p1);
        const uint32_t u0 = __float_as_uint(g0.w);
        const uint32_t u1 = __float_as_uint(g1.w);
        const float3 p0 = make_float3(g0.x, g0.y, g0.z);
        const float3 p1 = make_float3(g1.x, g1.y, g1.z);
        const float3 d1 = f3_sub(p1, p0);
        const float aLenSq = f3_dot(d1, d1);
        const float invA = (aLenSq >= 0x1p-126f) ? (1.0f / aLenSq) : 0.0f;
        const float3 loP = f3_min(p0, p1);
        const float3 hiP = f3_max(p0, p1);
        RingCache<kAdj> adjU0, adjU1;
        adjU0.load(vertAdj8Raw, u0);
        adjU1.load(vertAdj8Raw, u1);
        const uint32_t rot = ((u.detectCount * 2654435761u) >> 29) ^ (extWe & 7u);
        const uint32_t cc = rot ^ (1u + (lane >> 2u));
        float3 cellPos = f3_mul(f3_fma(d1, 0.5f, p0), u.invHashCell);
        cellPos.x += static_cast<float>(cc & 1u) - 0.5f;
        cellPos.y += static_cast<float>((cc >> 1) & 1u) - 0.5f;
        cellPos.z += static_cast<float>(cc >> 2) - 0.5f;
        const uint32_t h = hashCell3(
            static_cast<int32_t>(floorf(cellPos.x)),
            static_cast<int32_t>(floorf(cellPos.y)),
            static_cast<int32_t>(floorf(cellPos.z)), u.hashMask);
        uint32_t cnt = __ldg(faceHashCount + h);
        if (cnt > HASH_SLOTS_VT) cnt = HASH_SLOTS_VT;
        for (uint32_t s = lane & 3u; s < cnt; s += 4u) {
            const uint32_t feBase = __ldg(faceHashSlots + h * 8u + s) * 3u;
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                dirty |= evalEdgeCand<kAdj, kRemap>(u, we, extWe, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw,
                                                   __ldg(faceEdges + feBase + k), edgeGeo, edgePerm, t);
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) {
        mergeWarpEeTop(t, u.queryRadius * u.queryRadius);
    }
}

__device__ __forceinline__ bool matchesVtRow(const uint32_t* row, uint32_t f) {
    bool found = false;
    #pragma unroll
    for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
        const uint4 ids = __ldg(reinterpret_cast<const uint4*>(row) + k);
        found |= f == ids.x || f == ids.y || f == ids.z || f == ids.w;
    }
    return found;
}

// ---------- Kernel 3: Adjacent 4-Lane Sub-Warp Cooperative EE Propagation (Short Edges Only) ----------
// Non-fast mode (!kFastMode) runs the crowded-bucket wide scan (4b) and asks for 7 resident blocks
// (28 warps/SM, the same as without the scan); kFastMode = true compiles it out with 0 min blocks.
template <int kAdj, bool kAlwaysHash, bool kFastMode, bool kRemap, bool kRecover = false>
FCD_ST_ENTRY(__launch_bounds__(128, (!kFastMode && FCD_ST_KNN_SLOTS == 4) ? 7 : ((!kFastMode && kAdj == kAdjCompact) ? 5 : 0))) st_prop_ee_kernel(
    StCudaParams u,
    const StEdgeGeo* __restrict__ edgeGeo,
    const uint32_t* __restrict__ edgeAdj8,
    const uint32_t* __restrict__ vtCandOut,
    const uint32_t* __restrict__ faceEdges,
    const uint32_t* __restrict__ eeCandIn,
    uint32_t* __restrict__ eeCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const void* __restrict__ vertAdj8Raw,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    uint32_t* __restrict__ doHashFlag,
    uint32_t* __restrict__ eeRevIn,
    uint32_t* __restrict__ eeRevOut,
    uint32_t* __restrict__ longState,
    const uint32_t* __restrict__ edgePerm
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // Idempotent prevBuf commit (also done in st_prop_vt_kernel) + post-consumption reset of
    // current cflSlot long-edge state (stream-ordered after st_prop_ee_long_kernel).
    if (tid == 0u) {
        if (doHashFlag) doHashFlag[4] = doHashFlag[5];
        if (longState) {
            const uint32_t cflSlot = u.detectCount & 1u;
            longState[cflSlot * 2u + 0u] = 0u;
            longState[cflSlot * 2u + 1u] = 0u;
        }
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t sub = lane & 3u;
    const uint32_t quadShift = lane & ~3u;
    const uint32_t e = tid >> 2u;
    const bool inBounds = (e < u.edgeCount);
    const uint32_t extE = inBounds ? callerId<kRemap>(edgePerm, e) : e;
    const uint32_t effDoHash = kAlwaysHash ? 1u : (doHashFlag ? doHashFlag[u.detectCount & 1u] : 0u);
    const float trackR2 = u.queryRadius * u.queryRadius;

    uint32_t u0 = 0u, u1 = 0u;
    float3 p0 = make_float3(0.0f, 0.0f, 0.0f);
    float3 d1 = make_float3(0.0f, 0.0f, 0.0f);
    float aLenSq = 0.0f;
    bool shortEdge = false;
    if (inBounds) {
        const float4 selfP0 = __ldg(&edgeGeo[e].p0);
        const float4 selfP1 = __ldg(&edgeGeo[e].p1);
        u0 = __float_as_uint(selfP0.w);
        u1 = __float_as_uint(selfP1.w);
        p0 = make_float3(selfP0.x, selfP0.y, selfP0.z);
        const float3 p1 = make_float3(selfP1.x, selfP1.y, selfP1.z);
        d1 = f3_sub(p1, p0);
        aLenSq = f3_dot(d1, d1);
        shortEdge = !isLongEdgeSq(aLenSq, u.queryRadius);
    }

    uint32_t myOwn[CAND_STRIDE / 4u], myRev[CAND_STRIDE / 4u];
    bool laneHasOwn = false, laneHasRev = false;
    [[maybe_unused]] uint32_t retry = INVALID_ID;
    if constexpr (kRecover) {
        if (shortEdge) retry = eeCandOut[e * CAND_STRIDE + sub + 4u];
    }
    #pragma unroll
    for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
        const uint32_t i = e * CAND_STRIDE + sub + 4u * k;
        myOwn[k] = (kStTemporal && shortEdge) ? __ldg(eeCandIn + i) : INVALID_ID;
        myRev[k] = (kStReverse && shortEdge) ? eeRevIn[i] : INVALID_ID;
        laneHasOwn |= myOwn[k] != INVALID_ID;
        laneHasRev |= myRev[k] != INVALID_ID;
    }
    uint32_t myVt0 = INVALID_ID;
    uint32_t myVt1 = INVALID_ID;
    if (kStVtEe && shortEdge) {
        myVt0 = __ldg(vtCandOut + u0 * CAND_STRIDE + sub);
        myVt1 = __ldg(vtCandOut + u1 * CAND_STRIDE + sub);
    }
    const bool hasRevE = quadBallot(laneHasRev, quadShift) != 0u;
    if (shortEdge && hasRevE) {
        #pragma unroll
        for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
            const uint32_t slot = sub + 4u * k;
            eeRevIn[e * CAND_STRIDE + slot] = INVALID_ID;
        }
    }

    bool hasSeed = quadBallot(laneHasOwn || laneHasRev || myVt0 != INVALID_ID || myVt1 != INVALID_ID, quadShift) != 0u;
    if constexpr (!kAlwaysHash && kStJfa) {
        if (effDoHash == 0u) {
            bool nbrHit = false;
            if (shortEdge && !hasSeed) {
                const uint32_t gBase = e * 8u;
                const uint32_t ne0 = __ldg(edgeAdj8 + gBase + sub);
                if (ne0 != INVALID_ID && __ldg(eeCandIn + ne0 * CAND_STRIDE) != INVALID_ID) nbrHit = true;
                if (!nbrHit && sub < 2u) {
                    const uint32_t ne1 = __ldg(edgeAdj8 + gBase + 4u + sub);
                    if (ne1 != INVALID_ID && __ldg(eeCandIn + ne1 * CAND_STRIDE) != INVALID_ID) nbrHit = true;
                }
            }
            if (quadBallot(nbrHit, quadShift) != 0u) hasSeed = true;
        }
    }

    const bool active = shortEdge && (effDoHash != 0u || hasSeed);
    if (shortEdge && !active) {
        #pragma unroll
        for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
            const uint32_t slot = sub + 4u * k;
            eeCandOut[e * CAND_STRIDE + slot] = INVALID_ID;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, active)) return;

    const float invA = (aLenSq >= 0x1p-126f) ? (1.0f / aLenSq) : 0.0f;
    const float3 p1 = f3_add(p0, d1);
    const float3 loP = f3_min(p0, p1);
    const float3 hiP = f3_max(p0, p1);

    RingCache<kAdj> adjU0, adjU1;
    adjU0.initInvalid();
    adjU1.initInvalid();
    if (active) {
        adjU0.load(vertAdj8Raw, u0);
        adjU1.load(vertAdj8Raw, u1);
    }

    StEeTop top;
    top.init(trackR2);

    // 1) Own temporal candidates (+ early reverse feedback on off-hash steps when Step 3b is inactive)
    bool dirty = false;
#if FCD_ST_KNN_SLOTS == 8
    [[maybe_unused]] uint32_t recent = INVALID_ID;
#endif
    if (active) {
        #pragma unroll
        for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
            uint32_t* leader = nullptr;
#if FCD_ST_KNN_SLOTS == 8
            if (kRecover && k == 0u) leader = &recent;
#endif
            dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, myOwn[k], edgeGeo, edgePerm, top, leader);
            if constexpr (!kAlwaysHash) {
                if (effDoHash == 0u && hasRevE) {
                    dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, myRev[k], edgeGeo, edgePerm, top);
                }
            }
        }
    }
    if (__any_sync(0xFFFFFFFFu, dirty)) {
#if FCD_ST_KNN_SLOTS == 8
        // At most two temporal and two reverse candidates per lane here.
        // On a hash step reverse proposals are deferred to Step 3b.
        if (kAlwaysHash || effDoHash != 0u)
            mergeStNearest<false, 4, 2>(top, trackR2);
        else
            mergeStNearest<false, 4, 4>(top, trackR2);
#else
        mergeQuadEeTop(top, trackR2);
#endif
    }

    // 2) Graph-JFA (default: 6 neighbors x 2 seeds in 3 rounds; fast: rotating 2 neighbors x 2 seeds in 1 round)
    dirty = false;
    if (kStJfa && active) {
        // This lane still owns the tail slot it wrote two searches ago.
        // Retry after the first merge so the normal duplicate and distance
        // checks see all current seeds. Fold it into the graph merge.
        if constexpr (kRecover) {
            const uint32_t prior = retry;
            if (prior != INVALID_ID) {
                dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, prior, edgeGeo, edgePerm, top);
            }
        }
        const uint32_t secondarySlot = fcd_st_ee_secondary_slot(u.edgeProbePhase, CAND_STRIDE, kFastMode);
        const uint32_t gBase = e * 8u;
        const uint32_t nbrOffset = sub >> 1u;
        const bool isSec = (sub & 1u) != 0u;
        if constexpr (kFastMode) {
            const uint32_t r = u.edgeProbePhase % 3u;
            uint32_t ne = __ldg(edgeAdj8 + gBase + r * 2u + nbrOffset);
            if (ne == INVALID_ID && r != 0u) ne = __ldg(edgeAdj8 + gBase + nbrOffset);
            if (ne != INVALID_ID) {
                const uint32_t neBase = ne * CAND_STRIDE;
                const uint32_t s0 = __ldg(eeCandIn + neBase);
                if (s0 != INVALID_ID) {
                    uint32_t cand = s0;
                    if (isSec) {
                        cand = __ldg(eeCandIn + neBase + secondarySlot);
                        if (cand == INVALID_ID) cand = __ldg(eeCandIn + neBase + 1u);
                    }
                    dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, cand, edgeGeo, edgePerm, top);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t r = 0u; r < 3u; ++r) {
                const uint32_t ne = __ldg(edgeAdj8 + gBase + r * 2u + nbrOffset);
                if (ne == INVALID_ID) break;
                const uint32_t neBase = ne * CAND_STRIDE;
#if FCD_ST_KNN_SLOTS == 8
                // The two lanes for a neighbor share an aligned row. Load the
                // head and its fallback together while fetching the rotating slot.
                const uint2 heads = __ldg(reinterpret_cast<const uint2*>(eeCandIn + neBase));
                const uint32_t alternate = __ldg(eeCandIn + neBase + secondarySlot);
                if (heads.x == INVALID_ID) continue;
                const uint32_t cand = isSec ? (alternate == INVALID_ID ? heads.y : alternate) : heads.x;
#else
                const uint32_t s0 = __ldg(eeCandIn + neBase);
                if (s0 == INVALID_ID) continue;
                uint32_t cand = s0;
                if (isSec) {
                    cand = __ldg(eeCandIn + neBase + secondarySlot);
                    if (cand == INVALID_ID) cand = __ldg(eeCandIn + neBase + 1u);
                }
#endif
                dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, cand, edgeGeo, edgePerm, top);
            }
        }
    }
    if constexpr (!kFastMode) {
        if (__any_sync(0xFFFFFFFFu, dirty)) {
            mergeQuadEeTop(top, trackR2);
        }
        dirty = false;
    }

    // 3) VT-Face-Derived EE: every face in both endpoints' VT lists, in both budgets (fast mode: fused
    //    with the Step 2 merge). Rotating 2 of the 4 slots per endpoint gave 0.35 points less Avg EE
    //    Crit and saved no GPU time (paper Sec. 4.4).
    const uint32_t eeRevSlot = ((e * 2654435761u) + u.detectCount) & (CAND_STRIDE - 1u);
    bool laneSentRev = false;
    if constexpr (kStVtEe) {
        const uint32_t v0_0 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 0u);
        const uint32_t v0_1 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 1u);
        const uint32_t v0_2 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 2u);
        const uint32_t v0_3 = __shfl_sync(0xFFFFFFFFu, myVt0, quadShift + 3u);
        const bool dupVt1 = (myVt1 == v0_0) || (myVt1 == v0_1) || (myVt1 == v0_2) || (myVt1 == v0_3);
        if (active) {
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t f = (pass == 0u) ? myVt0 : (dupVt1 ? INVALID_ID : myVt1);
                if (f == INVALID_ID) continue;
                const uint32_t feBase = f * 3u;
#if FCD_ST_KNN_SLOTS == 8
                // Packed 12-byte rows have no padding. Read all three IDs before
                // the first test without issuing an unaligned 16-byte load.
                const uint3 edges = make_uint3(__ldg(faceEdges + feBase),
                                               __ldg(faceEdges + feBase + 1u),
                                               __ldg(faceEdges + feBase + 2u));
#endif
                #pragma unroll
                for (uint32_t k = 0u; k < 3u; ++k) {
#if FCD_ST_KNN_SLOTS == 8
                    const uint32_t fe = k == 0u ? edges.x : (k == 1u ? edges.y : edges.z);
                    if (fe == INVALID_ID) continue;
#else
                    const uint32_t fe = __ldg(faceEdges + feBase + k);
#endif
                    const uint32_t extFe = callerId<kRemap>(edgePerm, fe);
                    if (extFe < extE) {
                        laneSentRev = true;
                        sendRev(&eeRevOut[fe * CAND_STRIDE + ((eeRevSlot + sub + k) & (CAND_STRIDE - 1u))], e);
                    }
                    if (EE_BOTH_SIDES || extFe >= extE) {
                        dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, edgePerm, top);
                    }
                }
            }
        }
    }
    const bool sentReverse = quadBallot(laneSentRev, quadShift) != 0u;
    if (__any_sync(0xFFFFFFFFu, dirty)) {
        mergeQuadEeTop(top, trackR2);
    }

    // 3b + 3c) Hash-step spatial probe + deferred reverse feedback (off-hash already fused myRev into Step 1)
    bool wideEdge = false;
    const uint32_t hashBase = (doHashFlag ? doHashFlag[5] : 0u) * u.hashBuckets;
    if (kAlwaysHash || effDoHash != 0u) {
        dirty = false;
        if (active) {
            const bool openSlot = (top.worstDist() == trackR2);
            if (openSlot || sentReverse) {
                float3 cellPos = f3_mul(f3_fma(d1, 0.5f, p0), u.invHashCell);
                if constexpr (!kFastMode && kStWideScan) {
                    wideEdge = openSlot && __ldg(faceHashCount + hashBase + hashCell3(
                        static_cast<int32_t>(floorf(cellPos.x)),
                        static_cast<int32_t>(floorf(cellPos.y)),
                        static_cast<int32_t>(floorf(cellPos.z)), u.hashMask)) > ST_WIDE_SCAN_MIN_FILL;
                }
                if (openSlot) {
                    const uint32_t rot = ((u.detectCount * 2654435761u) >> 29) ^ (extE & 7u);
                    cellPos.x += static_cast<float>(rot & 1u) - 0.5f;
                    cellPos.y += static_cast<float>((rot >> 1) & 1u) - 0.5f;
                    cellPos.z += static_cast<float>(rot >> 2) - 0.5f;
                }
                const uint32_t h = hashCell3(
                    static_cast<int32_t>(floorf(cellPos.x)),
                    static_cast<int32_t>(floorf(cellPos.y)),
                    static_cast<int32_t>(floorf(cellPos.z)), u.hashMask);
                uint32_t cnt = __ldg(faceHashCount + hashBase + h);
                if (cnt > HASH_SLOTS_VT) cnt = HASH_SLOTS_VT;
                const uint32_t totalEdges = cnt * 3u;
                for (uint32_t idx = sub; idx < totalEdges; idx += 4u) {
                    const uint32_t s = idx / 3u;
                    const uint32_t k = idx - s * 3u;
                    const uint32_t fe = __ldg(faceEdges + __ldg(faceHashSlots + h * 8u + s) * 3u + k);
                    const uint32_t extFe = callerId<kRemap>(edgePerm, fe);
                    if (extFe < extE) {
                        if (openSlot) {
                            sendRev(&eeRevOut[fe * CAND_STRIDE + ((eeRevSlot + s + k) & (CAND_STRIDE - 1u))], e);
                        }
                    }
                    if (EE_BOTH_SIDES || extFe >= extE) {
                        dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, edgePerm, top);
                    }
                }
            }
        }
        if constexpr (!kFastMode && !kRecover) {
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeQuadEeTop(top, trackR2);
            }
            dirty = false;
        }
        if (active && hasRevE) {
            #pragma unroll
            for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
                dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, myRev[k], edgeGeo, edgePerm, top);
            }
        }
        if (__any_sync(0xFFFFFFFFu, dirty)) {
            mergeQuadEeTop(top, trackR2);
        }
    }

    // 4) Wing frontier, one wing per lane. Standard runs up to three best-first
    //    expansions. Fast selects a single seed using the previous cache.
    //    An ablation depth (kStWing >= 0) runs the best-first loop below in both budgets.
    if constexpr (kFastMode && kStWing < 0) {
        dirty = false;
        const uint32_t previous = __shfl_sync(0xFFFFFFFFu, myOwn[0], quadShift);
        const uint32_t seed = fcd_st_fast_wing_seed(previous, top.slotId(0u), top.slotId(1u));
        if (active && seed != INVALID_ID) {
            const uint32_t ne = __ldg(edgeAdj8 + seed * 8u + sub);
            if (ne != INVALID_ID) {
                const uint32_t extNe = callerId<kRemap>(edgePerm, ne);
                if (extNe < extE) {
                    sendRev(&eeRevOut[ne * CAND_STRIDE + ((eeRevSlot + sub) & (CAND_STRIDE - 1u))], e);
                }
                if (EE_BOTH_SIDES || extNe >= extE) {
                    dirty = evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, ne, edgeGeo, edgePerm, top);
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, dirty)) {
            mergeQuadEeTop(top, trackR2);
        }
    } else {
        uint32_t expansions = active
            ? ((top.slotId(0u) != INVALID_ID ? 1u : 0u) + (top.slotId(1u) != INVALID_ID ? 1u : 0u) + (top.slotId(2u) != INVALID_ID ? 1u : 0u))
            : 0u;
        if constexpr (kStWing >= 0) {
            expansions = min(expansions + ((active && top.slotId(3u) != INVALID_ID) ? 1u : 0u), static_cast<uint32_t>(kStWing));
        }
        const uint32_t maxExp = warpMaxU32(expansions);
        // The second and third entries are the next seeds unless an expansion inserts a closer entry:
        // read their wings now, so that the later expansions do not wait for the load.
        const uint32_t seed1 = (expansions > 1u) ? top.slotId(1u) : INVALID_ID;
        const uint32_t seed2 = (expansions > 2u) ? top.slotId(2u) : INVALID_ID;
        const uint32_t wing1 = (seed1 != INVALID_ID) ? __ldg(edgeAdj8 + seed1 * 8u + sub) : INVALID_ID;
        const uint32_t wing2 = (seed2 != INVALID_ID) ? __ldg(edgeAdj8 + seed2 * 8u + sub) : INVALID_ID;
        uint32_t exp0 = INVALID_ID, exp1 = INVALID_ID;
#if FCD_ST_WING == 4
        uint32_t exp2 = INVALID_ID;   // the depth-4 ablation also skips the third seed
#endif
        for (uint32_t j = 0u; j < maxExp; ++j) {
#if FCD_ST_KNN_SLOTS == 8
            uint32_t candOe = INVALID_ID;
            float candDist = trackR2;
            if (j < expansions) {
                uint32_t seed = INVALID_ID;
                if (top.slotId(0u) != INVALID_ID && top.slotId(0u) != exp0 && top.slotId(0u) != exp1) seed = top.slotId(0u);
                else if (top.slotId(1u) != INVALID_ID && top.slotId(1u) != exp0 && top.slotId(1u) != exp1) seed = top.slotId(1u);
                else if (top.slotId(2u) != INVALID_ID && top.slotId(2u) != exp0 && top.slotId(2u) != exp1) seed = top.slotId(2u);
                else if (top.slotId(3u) != INVALID_ID && top.slotId(3u) != exp0 && top.slotId(3u) != exp1) seed = top.slotId(3u);
                if (seed != INVALID_ID) {
                    if (j == 0u) exp0 = seed;
                    else if (j == 1u) exp1 = seed;
                    const uint32_t ne = (seed == seed1) ? wing1
                                      : ((seed == seed2) ? wing2 : __ldg(edgeAdj8 + seed * 8u + sub));
                    if (ne != INVALID_ID) {
                        const uint32_t extNe = callerId<kRemap>(edgePerm, ne);
                        if (extNe < extE) {
                            sendRev(&eeRevOut[ne * CAND_STRIDE + ((eeRevSlot + j + sub) & (CAND_STRIDE - 1u))], e);
                        }
                        if ((EE_BOTH_SIDES || extNe >= extE) && top.worstDist() > 0.0f && (EE_BOTH_SIDES ? (ne != e) : (extNe > extE)) && !top.contains(ne)) {
                            const float4 gp0 = __ldg(&edgeGeo[ne].p0);
                            const float4 gp1 = __ldg(&edgeGeo[ne].p1);
                            const uint32_t v0 = __float_as_uint(gp0.w);
                            const uint32_t v1 = __float_as_uint(gp1.w);
                            if (bodyFilter(u).accepts(u0, v0) && (bodyFilter(u).external || (u0 != v0 && u0 != v1 && u1 != v0 && u1 != v1))) {
                                const float3 q0 = make_float3(gp0.x, gp0.y, gp0.z);
                                const float3 q1 = make_float3(gp1.x, gp1.y, gp1.z);
                                const float3 d2 = f3_sub(q1, q0);
                                const float3 qLo = f3_min(q0, q1);
                                const float3 qHi = f3_max(q0, q1);
                                const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
                                const float3 gap = f3_max(f3_max(f3_sub(loP, qHi), f3_sub(qLo, hiP)), zero);
                                if (f3_dot(gap, gap) < top.worstDist()) {
                                    const float eLenSq = f3_dot(d2, d2);
                                    const float invE = (eLenSq >= 0x1p-126f) ? (1.0f / eLenSq) : 0.0f;
                                    const float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
                                    if (dist2 < top.worstDist()) {
                                        if (bodyFilter(u).external || dist2 < LOCAL_CREASE_R2 ||
                                            !(adjU0.contains(v0, u0, vertAdj8Raw) || adjU0.contains(v1, u0, vertAdj8Raw) ||
                                              adjU1.contains(v0, u1, vertAdj8Raw) || adjU1.contains(v1, u1, vertAdj8Raw))) {
                                            candOe = ne;
                                            candDist = dist2;
#ifdef FCD_EE_REDIRECT
                                            if (FCD_EE_REDIRECT(e, ne, dist2)) candOe = INVALID_ID;
#endif
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (__any_sync(0xFFFFFFFFu, candOe != INVALID_ID)) {
                // The quad already checked the common list before computing distances.
                // Only an earlier lane in this batch can introduce the same ID.
                uint32_t seen[3];
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t key = __shfl_sync(0xFFFFFFFFu, candOe, quadShift + s);
                    const float sd = __shfl_sync(0xFFFFFFFFu, candDist, quadShift + s);
                    const uint32_t raw = key;
                    bool repeated = false;
                    #pragma unroll
                    for (uint32_t h = 0u; h < s; ++h) repeated |= seen[h] == raw;
                    if (s < 3u) seen[s] = raw;
                    if (active && key != INVALID_ID && !repeated) {
                        top.insert(raw, sd);
                    }
                }
            }
#else
            dirty = false;
            if (j < expansions) {
                // The list is sorted by distance: take its first entry not expanded yet.
                uint32_t seed = INVALID_ID;
#if FCD_ST_WING == 4
                if (top.slotId(0u) != INVALID_ID && top.slotId(0u) != exp0 && top.slotId(0u) != exp1 && top.slotId(0u) != exp2) seed = top.slotId(0u);
                else if (top.slotId(1u) != INVALID_ID && top.slotId(1u) != exp0 && top.slotId(1u) != exp1 && top.slotId(1u) != exp2) seed = top.slotId(1u);
                else if (top.slotId(2u) != INVALID_ID && top.slotId(2u) != exp0 && top.slotId(2u) != exp1 && top.slotId(2u) != exp2) seed = top.slotId(2u);
                else if (top.slotId(3u) != INVALID_ID && top.slotId(3u) != exp0 && top.slotId(3u) != exp1 && top.slotId(3u) != exp2) seed = top.slotId(3u);
#else
                if (top.slotId(0u) != INVALID_ID && top.slotId(0u) != exp0 && top.slotId(0u) != exp1) seed = top.slotId(0u);
                else if (top.slotId(1u) != INVALID_ID && top.slotId(1u) != exp0 && top.slotId(1u) != exp1) seed = top.slotId(1u);
                else if (top.slotId(2u) != INVALID_ID && top.slotId(2u) != exp0 && top.slotId(2u) != exp1) seed = top.slotId(2u);
                else if (top.slotId(3u) != INVALID_ID && top.slotId(3u) != exp0 && top.slotId(3u) != exp1) seed = top.slotId(3u);
#endif
                if (seed != INVALID_ID) {
                    if (j == 0u) exp0 = seed;
                    else if (j == 1u) exp1 = seed;
#if FCD_ST_WING == 4
                    else if (j == 2u) exp2 = seed;
#endif
                    const uint32_t ne = (seed == seed1) ? wing1
                                      : ((seed == seed2) ? wing2 : __ldg(edgeAdj8 + seed * 8u + sub));
                    if (ne != INVALID_ID) {
                        const uint32_t extNe = callerId<kRemap>(edgePerm, ne);
                        if (extNe < extE) {
                            sendRev(&eeRevOut[ne * CAND_STRIDE + ((eeRevSlot + j + sub) & (CAND_STRIDE - 1u))], e);
                        }
                        if (EE_BOTH_SIDES || extNe >= extE) {
                            dirty = evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, ne, edgeGeo, edgePerm, top);
                        }
                    }
                }
            }
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeQuadEeTop(top, trackR2);
            }
#endif
        }
    }

    // 4b) Deferred wide scans: one cooperative warp pass per flagged quad, so the hot path above
    // keeps its register footprint and quads without a wide scan pay only the ballot.
    if constexpr (!kFastMode && kStWideScan) {
        uint32_t wideMask = __ballot_sync(0xFFFFFFFFu, wideEdge && sub == 0u);
        while (wideMask != 0u) {
            const int src = __ffs(wideMask) - 1;
            wideMask &= wideMask - 1u;
            StEeTop t;
#if FCD_ST_KNN_SLOTS == 4
            t.id0 = __shfl_sync(0xFFFFFFFFu, top.id0, src); t.d0 = __shfl_sync(0xFFFFFFFFu, top.d0, src);
            t.id1 = __shfl_sync(0xFFFFFFFFu, top.id1, src); t.d1 = __shfl_sync(0xFFFFFFFFu, top.d1, src);
            t.id2 = __shfl_sync(0xFFFFFFFFu, top.id2, src); t.d2 = __shfl_sync(0xFFFFFFFFu, top.d2, src);
            t.id3 = __shfl_sync(0xFFFFFFFFu, top.id3, src); t.d3 = __shfl_sync(0xFFFFFFFFu, top.d3, src);
#else
            t.id0 = __shfl_sync(0xFFFFFFFFu, top.id0, src); t.d0 = __shfl_sync(0xFFFFFFFFu, top.d0, src);
            t.id1 = __shfl_sync(0xFFFFFFFFu, top.id1, src); t.d1 = __shfl_sync(0xFFFFFFFFu, top.d1, src);
            t.id2 = __shfl_sync(0xFFFFFFFFu, top.id2, src); t.d2 = __shfl_sync(0xFFFFFFFFu, top.d2, src);
            t.id3 = __shfl_sync(0xFFFFFFFFu, top.id3, src); t.d3 = __shfl_sync(0xFFFFFFFFu, top.d3, src);
            t.id4 = __shfl_sync(0xFFFFFFFFu, top.id4, src); t.d4 = __shfl_sync(0xFFFFFFFFu, top.d4, src);
            t.id5 = __shfl_sync(0xFFFFFFFFu, top.id5, src); t.d5 = __shfl_sync(0xFFFFFFFFu, top.d5, src);
            t.id6 = __shfl_sync(0xFFFFFFFFu, top.id6, src); t.d6 = __shfl_sync(0xFFFFFFFFu, top.d6, src);
            t.id7 = __shfl_sync(0xFFFFFFFFu, top.id7, src); t.d7 = __shfl_sync(0xFFFFFFFFu, top.d7, src);
#endif
            const uint32_t we = __shfl_sync(0xFFFFFFFFu, e, src);
            uint32_t extWe = we;
            if constexpr (kRemap) extWe = __shfl_sync(0xFFFFFFFFu, extE, src);
            wideCellScan<kAdj, kRemap>(we, extWe, u, edgeGeo, vertAdj8Raw, faceHashCount + hashBase,
                                       faceHashSlots, faceEdges, edgePerm, lane, t);
            if (quadShift == static_cast<uint32_t>(src)) top = t;
        }
    }

#if FCD_ST_KNN_SLOTS == 8
    if constexpr (kRecover) {
        // A displaced interior crossing can occupy only the final slot.
        const uint32_t keep = __shfl_sync(0xFFFFFFFFu, recent, quadShift);
        if (keep != INVALID_ID && top.id7 != INVALID_ID && !top.containsRaw(keep))
            top.id7 = keep;
    }
    // Reserve both halves in a single atomic. Each warp emits the lower
    // four slots of all its queries first, then the upper four.
    const uint32_t first = active ? top.slotId(sub) : INVALID_ID;
    uint32_t last = active ? top.slotId(sub + 4u) : INVALID_ID;
    if constexpr (kRecover) {
        // A single new leader in front of seven tied contacts can leave the
        // search stuck at one vertex. Confirm the previous fan before walking
        // beyond it. Only read the immutable previous buffer across owners.
        if (active && !bodyFilter(u).external && top.id7 != INVALID_ID &&
            top.d0 < top.d1 && top.d7 <= top.d1 * 1.00001f) {
            const unsigned mask = 15u << quadShift;
            const uint32_t base = e * CAND_STRIDE + sub;
            const uint32_t a = __ldg(eeCandIn + base);
            const uint32_t b = __ldg(eeCandIn + base + 4u);
            const bool full = ((__ballot_sync(mask, a != INVALID_ID && b != INVALID_ID) & mask) == mask);
            if (full) {
                const uint32_t a0 = __float_as_uint(__ldg(&edgeGeo[a].p0.w));
                const uint32_t a1 = __float_as_uint(__ldg(&edgeGeo[a].p1.w));
                const uint32_t b0 = __float_as_uint(__ldg(&edgeGeo[b].p0.w));
                const uint32_t b1 = __float_as_uint(__ldg(&edgeGeo[b].p1.w));
                const uint32_t v = __shfl_sync(mask, a0, 0, 4);
                const uint32_t w = __shfl_sync(mask, a1, 0, 4);
                const bool atV = ((__ballot_sync(mask, (a0 == v || a1 == v) && (b0 == v || b1 == v)) & mask) == mask);
                const bool atW = ((__ballot_sync(mask, (a0 == w || a1 == w) && (b0 == w || b1 == w)) & mask) == mask);
                if (atV || atW) {
                    // Find the closest endpoint of a contact reached via the fan.
                    float best = __int_as_float(0x7f800000);
                    uint32_t seed = INVALID_ID;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint32_t linked = __ldg(eeCandIn + (i ? b : a) * CAND_STRIDE);
                        if (linked == INVALID_ID) continue;
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const float4 g = j ? __ldg(&edgeGeo[linked].p1) : __ldg(&edgeGeo[linked].p0);
                            const uint32_t end = __float_as_uint(g.w);
                            if (end == u0 || end == u1) continue;
                            const float3 r = f3_sub(make_float3(g.x, g.y, g.z), p0);
                            const float3 z = f3_fma(d1, -__saturatef(f3_dot(r, d1) * invA), r);
                            const float ds = f3_dot(z, z);
                            if (ds < best) { best = ds; seed = linked; }
                        }
                    }
                    #pragma unroll
                    for (int delta = 2; delta; delta >>= 1) {
                        const float ds = __shfl_xor_sync(mask, best, delta, 4);
                        const uint32_t id = __shfl_xor_sync(mask, seed, delta, 4);
                        if (ds < best || (ds == best && id < seed)) { best = ds; seed = id; }
                    }
                    if (seed != INVALID_ID) {
                        // Reuse the six one-hop neighbors already in edgeAdj8.
                        // The emitted tail can change only for a new closest pair.
                        StEeTop probe;
                        probe.init(top.d0 * 0.99999f);
                        #pragma unroll 1
                        for (unsigned k = sub; k < 7u; k += 4u) {
                            const uint32_t id = k == 6u ? seed : __ldg(edgeAdj8 + seed * 8u + k);
                            evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP,
                                adjU0, adjU1, vertAdj8Raw, id, edgeGeo, edgePerm, probe);
                        }
                        float score = probe.d0;
                        uint32_t pick = probe.id0;
                        #pragma unroll
                        for (int delta = 2; delta; delta >>= 1) {
                            const float ds = __shfl_xor_sync(mask, score, delta, 4);
                            const uint32_t id = __shfl_xor_sync(mask, pick, delta, 4);
                            if (ds < score || (ds == score && id < pick)) { score = ds; pick = id; }
                        }
                        if (sub == 3u && pick != INVALID_ID) last = pick;
                    }
                }
            }
        }
    }
    if (active) {
        eeCandOut[e * CAND_STRIDE + sub] = first;
        eeCandOut[e * CAND_STRIDE + sub + 4u] = last;
    }
    const uint32_t a = callerId<kRemap>(edgePerm, first);
    const uint32_t b = callerId<kRemap>(edgePerm, last);
    const bool allowEmit = (u.doHash & FCD_ST_FLAG_NO_EMIT) == 0u;
    const bool takeA = allowEmit && first != INVALID_ID && (EE_BOTH_SIDES || a > extE);
    const bool takeB = allowEmit && last != INVALID_ID && (EE_BOTH_SIDES || b > extE);
    const unsigned low = __ballot_sync(0xffffffffu, takeA);
    const unsigned high = __ballot_sync(0xffffffffu, takeB);
    if (low | high) {
        uint32_t dst = 0u;
        const uint32_t n = __popc(low);
        if (!lane) dst = atomicAdd(pairCounts + 1, n + __popc(high));
        dst = __shfl_sync(0xffffffffu, dst, 0);
        const uint32_t prior = (1u << lane) - 1u;
        const uint32_t i = dst + __popc(low & prior);
        const uint32_t j = dst + n + __popc(high & prior);
        if (takeA && i < u.maxEePairs) { eePair0[i] = extE; eePair1[i] = a; }
        if (takeB && j < u.maxEePairs) { eePair0[j] = extE; eePair1[j] = b; }
    }
#else
    // 5) Write eeCandOut and coalesced 1-pair-per-lane emit
    #pragma unroll
    for (uint32_t k = 0u; k < CAND_STRIDE / 4u; ++k) {
        const uint32_t slot = sub + 4u * k;
        uint32_t outE = INVALID_ID;
        if (active) {
            outE = top.slotId(slot);
            eeCandOut[e * CAND_STRIDE + slot] = outE;
        }

        const uint32_t extOut = callerId<kRemap>(edgePerm, outE);
        const uint32_t emitCnt = (active && outE != INVALID_ID && (u.doHash & FCD_ST_FLAG_NO_EMIT) == 0u && (EE_BOTH_SIDES || extOut > extE)) ? 1u : 0u;
        uint32_t dst = 0u;
        warpReserveSlots(emitCnt, pairCounts + 1, dst);
        if (emitCnt != 0u && dst < u.maxEePairs) {
            eePair0[dst] = extE;
            eePair1[dst] = extOut;
        }
    }
#endif

}

// ---------- Kernel 5: Fixed-Grid Warp-Stealing Cooperative Long-Edge EE Tail (CUDA-Graph-Safe) ----------
template <int kAdj, bool kRemap>
FCD_ST_ENTRY(__launch_bounds__(128)) st_prop_ee_long_kernel(
    StCudaParams u,
    const StEdgeGeo* __restrict__ edgeGeo,
    const uint32_t* __restrict__ edgeAdj8,
    const uint32_t* __restrict__ vtCandOut,
    const uint32_t* __restrict__ faceEdges,
    const uint32_t* __restrict__ eeCandIn,
    uint32_t* __restrict__ eeCandOut,
    uint32_t* __restrict__ pairCounts,
    uint32_t* __restrict__ eePair0,
    uint32_t* __restrict__ eePair1,
    const void* __restrict__ vertAdj8Raw,
    const uint32_t* __restrict__ faceHashCount,
    const uint32_t* __restrict__ faceHashSlots,
    const uint32_t* __restrict__ doHashFlag,
    uint32_t* __restrict__ eeRevIn,
    uint32_t* __restrict__ eeRevOut,
    uint32_t* __restrict__ longState,
    const uint32_t* __restrict__ longEdgeQueue,
    const uint32_t* __restrict__ edgePerm
) {
    const uint32_t cflSlot = u.detectCount & 1u;
    const uint32_t totalLong = min(longState[cflSlot * 2u + 0u], u.edgeCount);
    if (totalLong == 0u) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t doHashMode = u.doHash & FCD_ST_DO_HASH_MASK;
    const uint32_t effDoHash = (doHashMode != 0u) ? 1u : (doHashFlag ? doHashFlag[cflSlot] : 0u);
    const float trackR2 = u.queryRadius * u.queryRadius;
    const bool freshProbe = (effDoHash != 0u);
    const bool reuseProbe = (effDoHash == 0u) && doHashFlag &&
                            (u.detectCount - doHashFlag[2] == 1u) && (doHashFlag[3] != 0u);

    while (true) {
        uint32_t qIdx = 0u;
        if (lane == 0u) {
            qIdx = atomicAdd(longState + cflSlot * 2u + 1u, 1u);
        }
        qIdx = __shfl_sync(0xFFFFFFFFu, qIdx, 0);
        if (qIdx >= totalLong) break;

        const uint32_t e = __ldg(longEdgeQueue + qIdx);
        const uint32_t extE = callerId<kRemap>(edgePerm, e);
        const float4 selfP0 = __ldg(&edgeGeo[e].p0);
        const float4 selfP1 = __ldg(&edgeGeo[e].p1);
        const uint32_t u0 = __float_as_uint(selfP0.w);
        const uint32_t u1 = __float_as_uint(selfP1.w);
        const float3 p0 = make_float3(selfP0.x, selfP0.y, selfP0.z);
        const float3 p1 = make_float3(selfP1.x, selfP1.y, selfP1.z);
        const float3 d1 = f3_sub(p1, p0);
        const float aLenSq = f3_dot(d1, d1);
        const float invA = (aLenSq >= 0x1p-126f) ? (1.0f / aLenSq) : 0.0f;
        const float3 loP = f3_min(p0, p1);
        const float3 hiP = f3_max(p0, p1);

        const uint32_t myOwn = (kStTemporal && lane < CAND_STRIDE) ? __ldg(eeCandIn + e * CAND_STRIDE + lane) : INVALID_ID;
        const uint32_t myRev = (kStReverse && lane < CAND_STRIDE) ? eeRevIn[e * CAND_STRIDE + lane] : INVALID_ID;
        const bool hasRevE = __any_sync(0xFFFFFFFFu, myRev != INVALID_ID);
        if (hasRevE && lane < CAND_STRIDE) {
            eeRevIn[e * CAND_STRIDE + lane] = INVALID_ID;
        }

        const bool hasOwn = __any_sync(0xFFFFFFFFu, myOwn != INVALID_ID);
        const bool hasVt = kStVtEe && ((__ldg(vtCandOut + u0 * CAND_STRIDE) != INVALID_ID)
                                    || (__ldg(vtCandOut + u1 * CAND_STRIDE) != INVALID_ID));
        bool hasSeed = hasOwn || hasVt || hasRevE;
        if (kStJfa && !hasSeed && !freshProbe) {
            bool nbrHit = false;
            if (lane < 6u) {
                const uint32_t ne = __ldg(edgeAdj8 + e * 8u + lane);
                if (ne != INVALID_ID && __ldg(eeCandIn + ne * CAND_STRIDE) != INVALID_ID) nbrHit = true;
            }
            hasSeed = __any_sync(0xFFFFFFFFu, nbrHit);
        }
        if (!hasSeed && !freshProbe) {
            if (lane < CAND_STRIDE) {
                eeCandOut[e * CAND_STRIDE + lane] = INVALID_ID;
            }
            continue;
        }

        RingCache<kAdj> adjU0, adjU1;
        adjU0.load(vertAdj8Raw, u0);
        adjU1.load(vertAdj8Raw, u1);

        StEeTop top;
        top.init(trackR2);
        const uint32_t eeRevSlot = ((e * 2654435761u) + u.detectCount) & (CAND_STRIDE - 1u);

        // 1) Own history + Graph-JFA 6 neighbors x 2 seeds (8..19) in parallel
        bool dirty = false;
        if (lane < CAND_STRIDE) {
            dirty = evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, myOwn, edgeGeo, edgePerm, top);
        } else if (kStJfa && lane >= 8u && lane < 20u) {
            const uint32_t idx = lane - 8u;
            const uint32_t k = idx >> 1u;
            const bool isSec = (idx & 1u) != 0u;
            const uint32_t ne = __ldg(edgeAdj8 + e * 8u + k);
            if (ne != INVALID_ID) {
                const uint32_t neBase = ne * CAND_STRIDE;
                const uint32_t s0 = __ldg(eeCandIn + neBase);
                if (s0 != INVALID_ID) {
                    uint32_t cand = s0;
                    if (isSec) {
                        const uint32_t secSlot = 1u + (u.edgeProbePhase % (CAND_STRIDE - 1u));
                        cand = __ldg(eeCandIn + neBase + secSlot);
                        if (cand == INVALID_ID) cand = __ldg(eeCandIn + neBase + 1u);
                    }
                    dirty = evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, cand, edgeGeo, edgePerm, top);
                }
            }
        }

        // 2) VT-Face-Derived EE, three edges per retained face at both endpoints.
        if (hasVt) {
            #pragma unroll
            for (uint32_t base = 0u; base < 6u * CAND_STRIDE; base += 32u) {
                const uint32_t i = lane + base;
                if (i >= 6u * CAND_STRIDE) continue;
                const uint32_t fi = i / 3u;
                const uint32_t ek = i - fi * 3u;
                const bool second = fi >= CAND_STRIDE;
                const uint32_t* vt0 = vtCandOut + u0 * CAND_STRIDE;
                const uint32_t* row = second ? vtCandOut + u1 * CAND_STRIDE : vt0;
                const uint32_t f = __ldg(row + (fi & (CAND_STRIDE - 1u)));
                if (f != INVALID_ID && !(second && matchesVtRow(vt0, f))) {
                    const uint32_t fe = __ldg(faceEdges + f * 3u + ek);
                    const uint32_t extFe = callerId<kRemap>(edgePerm, fe);
                    if (extFe < extE) {
                        sendRev(&eeRevOut[fe * CAND_STRIDE + ((eeRevSlot + fi + ek) & (CAND_STRIDE - 1u))], e);
                    }
                    if (EE_BOTH_SIDES || extFe >= extE) {
                        dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, edgePerm, top);
                    }
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, dirty)) {
            mergeWarpEeTop(top, trackR2);
        }

        // 3) Parallel midpoint / quarter-point spatial probe + 27-cell recovery across all 32 lanes
        if (freshProbe) {
            const bool openSlot = (top.worstDist() == trackR2);
            const float3 midpoint = f3_mul(f3_fma(d1, 0.5f, p0), u.invHashCell);
            const int32_t mx = static_cast<int32_t>(floorf(midpoint.x));
            const int32_t my = static_cast<int32_t>(floorf(midpoint.y));
            const int32_t mz = static_cast<int32_t>(floorf(midpoint.z));
            float3 probePos = midpoint;
            if (openSlot) {
                const uint32_t rot = ((u.detectCount * 2654435761u) >> 29) ^ (extE & 7u);
                probePos.x += static_cast<float>(rot & 1u) - 0.5f;
                probePos.y += static_cast<float>((rot >> 1) & 1u) - 0.5f;
                probePos.z += static_cast<float>(rot >> 2) - 0.5f;
            }
            const uint32_t h = hashCell3(
                static_cast<int32_t>(floorf(probePos.x)),
                static_cast<int32_t>(floorf(probePos.y)),
                static_cast<int32_t>(floorf(probePos.z)), u.hashMask);
            const uint32_t hashBase = (doHashFlag ? doHashFlag[5] : 0u) * u.hashBuckets;
            uint32_t cnt = __ldg(faceHashCount + hashBase + h);
            if (cnt > HASH_SLOTS_VT) cnt = HASH_SLOTS_VT;
            dirty = false;
            if (lane < cnt * 3u) {
                const uint32_t s = lane / 3u;
                const uint32_t k = lane - s * 3u;
                const uint32_t fe = __ldg(faceEdges + __ldg(faceHashSlots + h * 8u + s) * 3u + k);
                const uint32_t extFe = callerId<kRemap>(edgePerm, fe);
                if (extFe < extE) {
                    if (openSlot) {
                        sendRev(&eeRevOut[fe * CAND_STRIDE + ((eeRevSlot + s + k) & (CAND_STRIDE - 1u))], e);
                    }
                }
                if (EE_BOTH_SIDES || extFe >= extE) {
                    dirty = evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, edgePerm, top);
                }
            }
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeWarpEeTop(top, trackR2);
            }

            // Center-to-tip first-frame crossing recovery: lanes 0..26 probe all 27 cells in 1 step.
            if (top.slotId(0u) == INVALID_ID) {
                dirty = false;
                if (lane < 27u) {
                    const int32_t dx = static_cast<int32_t>(lane % 3u);
                    const int32_t dy = static_cast<int32_t>((lane / 3u) % 3u);
                    const int32_t dz = static_cast<int32_t>(lane / 9u);
                    const uint32_t nh = hashCell3(
                        mx + (dx == 2 ? -1 : dx),
                        my + (dy == 2 ? -1 : dy),
                        mz + (dz == 2 ? -1 : dz), u.hashMask);
                    uint32_t count = __ldg(faceHashCount + hashBase + nh);
                    if (count > HASH_SLOTS_VT) count = HASH_SLOTS_VT;
                    for (uint32_t s = 0u; s < count; ++s) {
                        const uint32_t base = __ldg(faceHashSlots + nh * 8u + s) * 3u;
                        #pragma unroll
                        for (uint32_t k = 0u; k < 3u; ++k) {
                            const uint32_t fe = __ldg(faceEdges + base + k);
                            dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, edgePerm, top);
                        }
                    }
                }
                if (__any_sync(0xFFFFFFFFu, dirty)) {
                    mergeWarpEeTop(top, trackR2);
                }
            }
        } else if (reuseProbe) {
            const float invC = __uint_as_float(doHashFlag[3]);
            const float3 cp0 = f3_mul(f3_fma(d1, 0.25f, p0), invC);
            const float3 cp1 = f3_mul(f3_fma(d1, 0.75f, p0), invC);
            const uint32_t h0 = hashCell3(
                static_cast<int32_t>(floorf(cp0.x)),
                static_cast<int32_t>(floorf(cp0.y)),
                static_cast<int32_t>(floorf(cp0.z)), u.hashMask);
            const uint32_t h1 = hashCell3(
                static_cast<int32_t>(floorf(cp1.x)),
                static_cast<int32_t>(floorf(cp1.y)),
                static_cast<int32_t>(floorf(cp1.z)), u.hashMask);
            dirty = false;
            const uint32_t hashBase = (doHashFlag ? doHashFlag[5] : 0u) * u.hashBuckets;
            uint32_t cnt0 = __ldg(faceHashCount + hashBase + h0);
            if (cnt0 > HASH_SLOTS_VT) cnt0 = HASH_SLOTS_VT;
            if (lane < cnt0 * 3u) {
                const uint32_t s = lane / 3u;
                const uint32_t k = lane - s * 3u;
                const uint32_t fe = __ldg(faceEdges + __ldg(faceHashSlots + h0 * 8u + s) * 3u + k);
                if (EE_BOTH_SIDES || callerId<kRemap>(edgePerm, fe) > extE) {
                    dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, edgePerm, top);
                }
            }
            if (h1 != h0) {
                uint32_t cnt1 = __ldg(faceHashCount + hashBase + h1);
                if (cnt1 > HASH_SLOTS_VT) cnt1 = HASH_SLOTS_VT;
                if (lane < cnt1 * 3u) {
                    const uint32_t s = lane / 3u;
                    const uint32_t k = lane - s * 3u;
                    const uint32_t fe = __ldg(faceEdges + __ldg(faceHashSlots + h1 * 8u + s) * 3u + k);
                    if (EE_BOTH_SIDES || callerId<kRemap>(edgePerm, fe) > extE) {
                        dirty |= evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, fe, edgeGeo, edgePerm, top);
                    }
                }
            }
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeWarpEeTop(top, trackR2);
            }
        }

        // 3c) Reverse-neighbor feedback (after spatial probe / 27-cell recovery so top.slotId(0u)==INVALID_ID is preserved)
        if (hasRevE) {
            dirty = false;
            if (lane < CAND_STRIDE) {
                dirty = evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, myRev, edgeGeo, edgePerm, top);
            }
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeWarpEeTop(top, trackR2);
            }
        }

        // 4) Wing frontier (see st_prop_ee_kernel), one wing per lane 0..3. The list is the same in
        //    every lane, so the warp runs the expansions in step.
        uint32_t expansions = (top.slotId(0u) != INVALID_ID ? 1u : 0u) + (top.slotId(1u) != INVALID_ID ? 1u : 0u)
                            + (top.slotId(2u) != INVALID_ID ? 1u : 0u);
        if constexpr (kStWing >= 0) {
            expansions = min(expansions + (top.slotId(3u) != INVALID_ID ? 1u : 0u), static_cast<uint32_t>(kStWing));
        }
        uint32_t exp0 = INVALID_ID, exp1 = INVALID_ID;
#if FCD_ST_WING == 4
        uint32_t exp2 = INVALID_ID;   // the depth-4 ablation also skips the third seed
#endif
        for (uint32_t j = 0u; j < expansions; ++j) {
            uint32_t seed = INVALID_ID;
#if FCD_ST_WING == 4
            if (top.slotId(0u) != INVALID_ID && top.slotId(0u) != exp0 && top.slotId(0u) != exp1 && top.slotId(0u) != exp2) seed = top.slotId(0u);
            else if (top.slotId(1u) != INVALID_ID && top.slotId(1u) != exp0 && top.slotId(1u) != exp1 && top.slotId(1u) != exp2) seed = top.slotId(1u);
            else if (top.slotId(2u) != INVALID_ID && top.slotId(2u) != exp0 && top.slotId(2u) != exp1 && top.slotId(2u) != exp2) seed = top.slotId(2u);
            else if (top.slotId(3u) != INVALID_ID && top.slotId(3u) != exp0 && top.slotId(3u) != exp1 && top.slotId(3u) != exp2) seed = top.slotId(3u);
#else
            if (top.slotId(0u) != INVALID_ID && top.slotId(0u) != exp0 && top.slotId(0u) != exp1) seed = top.slotId(0u);
            else if (top.slotId(1u) != INVALID_ID && top.slotId(1u) != exp0 && top.slotId(1u) != exp1) seed = top.slotId(1u);
            else if (top.slotId(2u) != INVALID_ID && top.slotId(2u) != exp0 && top.slotId(2u) != exp1) seed = top.slotId(2u);
            else if (top.slotId(3u) != INVALID_ID && top.slotId(3u) != exp0 && top.slotId(3u) != exp1) seed = top.slotId(3u);
#endif
            if (seed == INVALID_ID) break;
            if (j == 0u) exp0 = seed;
            else if (j == 1u) exp1 = seed;
#if FCD_ST_WING == 4
            else if (j == 2u) exp2 = seed;
#endif
            dirty = false;
            if (lane < 4u) {
                const uint32_t ne = __ldg(edgeAdj8 + seed * 8u + lane);
                if (ne != INVALID_ID) {
                    const uint32_t extNe = callerId<kRemap>(edgePerm, ne);
                    if (extNe < extE) {
                        sendRev(&eeRevOut[ne * CAND_STRIDE + ((eeRevSlot + j + lane) & (CAND_STRIDE - 1u))], e);
                    }
                    if (EE_BOTH_SIDES || extNe >= extE) {
                        dirty = evalEdgeCand<kAdj, kRemap>(u, e, extE, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, vertAdj8Raw, ne, edgeGeo, edgePerm, top);
                    }
                }
            }
            if (__any_sync(0xFFFFFFFFu, dirty)) {
                mergeWarpEeTop(top, trackR2);
            }
        }

        // 5) Write the retained EE slots and emit
        const uint32_t outE = (lane < CAND_STRIDE) ? top.slotId(lane) : INVALID_ID;
        if (lane < CAND_STRIDE) {
            eeCandOut[e * CAND_STRIDE + lane] = outE;
        }
        const uint32_t extOut = callerId<kRemap>(edgePerm, outE);
        const uint32_t emitCnt = (lane < CAND_STRIDE && outE != INVALID_ID && (u.doHash & FCD_ST_FLAG_NO_EMIT) == 0u && (EE_BOTH_SIDES || extOut > extE)) ? 1u : 0u;
        uint32_t dst = 0u;
        warpReserveSlots(emitCnt, pairCounts + 1, dst);
        if (emitCnt != 0u && dst < u.maxEePairs) {
            eePair0[dst] = extE;
            eePair1[dst] = extOut;
        }
    }
}

#undef FCD_ST_ENTRY

#ifdef FCD_ST_WORLD_BENCH
} // namespace world_body
#else
template <int kAdj, bool kFastMode, bool kRemap>
static void dispatchStProp(
    const StCudaParams& params, bool canHaveFullFan,
    const float* d_pos,
    float4* d_stPrevPos4,
    uint32_t* d_stDoHashFlag,
    uint32_t* d_stLongState,
    const uint32_t* d_stLongEdgeQueue,
    const uint32_t* d_vertGraph8,
    const void* d_vertAdj8,
    const uint32_t* d_faceAdj4,
    const uint32_t* d_faceEdges,
    const uint32_t* d_edgeAdj8,
    const uint32_t* d_vertFace2,
    const uint32_t* d_faceHashCount,
    const uint32_t* d_faceHashSlots,
    const StFaceGeo* d_stFaceGeo,
    const StEdgeGeo* d_stEdgeGeo,
    const uint32_t* d_vtCandIn,
    uint32_t* d_vtCandOut,
    const uint32_t* d_eeCandIn,
    uint32_t* d_eeCandOut,
    uint32_t* d_vtRevIn,
    uint32_t* d_vtRevOut,
    uint32_t* d_eeRevIn,
    uint32_t* d_eeRevOut,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    const uint32_t* d_vertPerm,
    const uint32_t* d_facePerm,
    const uint32_t* d_edgePerm,
    cudaStream_t stream
) {
    const bool alwaysHash = ((params.doHash & FCD_ST_DO_HASH_MASK) != 0u);
    // A full set of eight contacts at a common endpoint can crowd both
    // the edge list and the vertex seeds feeding it. Restrict the extra
    // history and alternate merge schedule to topologies at risk. On
    // other meshes, preserve the usual proposal set and merge order.
    auto dispatch = [&](auto launch, auto hash) {
        if constexpr (!kFastMode && CAND_STRIDE == 8u && kStTemporal && kStJfa) {
            if (canHaveFullFan) {
                launch(hash, std::true_type{});
                return;
            }
        }
        launch(hash, std::false_type{});
    };
    const uint32_t vtBlocks = (params.vertexCount * 4u + 127u) / 128u;
    if (vtBlocks > 0u) {
        auto launch = [&](auto hash, auto recover) {
            st_prop_vt_kernel<kAdj, decltype(hash)::value, kFastMode, kRemap, decltype(recover)::value>
                <<<vtBlocks, 128, 0, stream>>>(
                params, d_pos, d_stFaceGeo, d_vertGraph8, d_vertAdj8, d_faceAdj4,
                d_faceHashCount, d_faceHashSlots,
                d_vtCandIn, d_vtCandOut,
                d_pairCounts, d_vtPairV, d_vtPairF,
                d_stPrevPos4, d_stDoHashFlag,
                d_vertFace2, d_vtRevIn, d_vtRevOut, d_vertPerm, d_facePerm
            );
        };
        if (alwaysHash) dispatch(launch, std::true_type{});
        else dispatch(launch, std::false_type{});
    }

    const uint32_t eeBlocks = (params.edgeCount * 4u + 127u) / 128u;
    if (eeBlocks > 0u) {
        // Run cooperative long-edge tail before short edges so higher-ID short edges keep
        // canonical reverse-hint priority when colliding on the same destination slot.
        const uint32_t longRaw = (params.edgeCount + 3u) / 4u;
        const uint32_t longBlocks = (longRaw < 256u) ? longRaw : 256u;
        st_prop_ee_long_kernel<kAdj, kRemap><<<longBlocks, 128, 0, stream>>>(
            params, d_stEdgeGeo, d_edgeAdj8,
            d_vtCandOut, d_faceEdges,
            d_eeCandIn, d_eeCandOut,
            d_pairCounts, d_eePair0, d_eePair1,
            d_vertAdj8, d_faceHashCount, d_faceHashSlots,
            d_stDoHashFlag,
            d_eeRevIn, d_eeRevOut,
            d_stLongState, d_stLongEdgeQueue, d_edgePerm
        );

        auto launch = [&](auto hash, auto recover) {
            st_prop_ee_kernel<kAdj, decltype(hash)::value, kFastMode, kRemap, decltype(recover)::value>
                <<<eeBlocks, 128, 0, stream>>>(
                params, d_stEdgeGeo, d_edgeAdj8,
                d_vtCandOut, d_faceEdges,
                d_eeCandIn, d_eeCandOut,
                d_pairCounts, d_eePair0, d_eePair1,
                d_vertAdj8, d_faceHashCount, d_faceHashSlots,
                d_stDoHashFlag,
                d_eeRevIn, d_eeRevOut, d_stLongState, d_edgePerm
            );
        };
        if (alwaysHash) dispatch(launch, std::true_type{});
        else dispatch(launch, std::false_type{});
    }
}

cudaError_t launchStCflCheck(
    const StCudaParams& params,
    const float* d_pos,
    float4* d_stPrevPos4,
    uint32_t* d_stDoHashFlag,
    uint32_t* d_pairCounts,
    uint32_t* d_stLongState,
    const StRemapBuffers& remap,
    cudaStream_t stream
) {
    if (params.vertexCount == 0u) return cudaSuccess;
    const uint32_t cflBlocks = (params.vertexCount + 255u) / 256u;
    if (remap.vertPerm != nullptr) {
        st_cfl_check_kernel<true><<<cflBlocks, 256, 0, stream>>>(
            params, d_pos, d_stPrevPos4, d_stDoHashFlag, d_pairCounts, d_stLongState, remap.vertPerm, remap.pos);
    } else {
        st_cfl_check_kernel<false><<<cflBlocks, 256, 0, stream>>>(
            params, d_pos, d_stPrevPos4, d_stDoHashFlag, d_pairCounts, d_stLongState, nullptr, nullptr);
    }
    return cudaGetLastError();
}

cudaError_t launchStKnn(
    const StCudaParams& params,
    bool cflCheck,
    uint32_t forgetBuild,
    bool compactAdj,
    bool ringMore,
    bool fastMode,
    bool canHaveFullFan,
    const float* d_pos,
    float4* d_stPrevPos4,
    uint32_t* d_stDoHashFlag,
    uint32_t* d_stLongState,
    uint32_t* d_stLongEdgeQueue,
    const uint32_t* d_faces,
    const uint32_t* d_edges,
    const uint32_t* d_vertGraph8,
    const void* d_vertAdj8,
    const uint32_t* d_faceAdj4,
    const uint32_t* d_faceEdges,
    const uint32_t* d_edgeAdj8,
    const uint32_t* d_vertFace2,
    uint32_t* d_faceHashCount,
    uint32_t* d_faceHashSlots,
    StFaceGeo* d_stFaceGeo,
    StEdgeGeo* d_stEdgeGeo,
    const uint32_t* d_vtCandIn,
    uint32_t* d_vtCandOut,
    const uint32_t* d_eeCandIn,
    uint32_t* d_eeCandOut,
    uint32_t* d_vtRevIn,
    uint32_t* d_vtRevOut,
    uint32_t* d_eeRevIn,
    uint32_t* d_eeRevOut,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    const StRemapBuffers& remap,
    cudaStream_t stream
) {
    if constexpr (!kStCflGate) cflCheck = false;   // ablation: off-hash steps never trigger a refresh
    const bool doHashActive = ((params.doHash & FCD_ST_DO_HASH_MASK) != 0u);
    const bool cflRuns = !doHashActive && cflCheck && params.vertexCount > 0u;
    // Morton re-index: the CFL check gathers this step's positions into remap.pos when it runs,
    // otherwise the pack kernel does (one thread per vertex as well).
    const bool remapOn = remap.vertPerm != nullptr;
    const bool gather = remapOn && !cflRuns;
    const float* stPos = remapOn ? remap.pos : d_pos;
    const uint32_t clearWork = (doHashActive || cflCheck) ? ((params.hashBuckets + 3u) >> 2u) : 0u;
    const uint32_t packWork = max(max(max(params.faceCount, params.edgeCount), clearWork),
                                  gather ? params.vertexCount : 0u);
    const uint32_t packBlocks = max(1u, (packWork + 255u) / 256u);

    if (cflRuns) {
        const uint32_t cflBlocks = (params.vertexCount + 255u) / 256u;
        if (remapOn) {
            st_cfl_check_kernel<true><<<cflBlocks, 256, 0, stream>>>(
                params, d_pos, d_stPrevPos4, d_stDoHashFlag, d_pairCounts, d_stLongState, remap.vertPerm, remap.pos);
        } else {
            st_cfl_check_kernel<false><<<cflBlocks, 256, 0, stream>>>(
                params, d_pos, d_stPrevPos4, d_stDoHashFlag, d_pairCounts, d_stLongState, nullptr, nullptr);
        }
    }

    if (gather) {
        st_pack_insert_hash_kernel<true><<<packBlocks, 256, 0, stream>>>(
            params, forgetBuild,
            d_pos, d_faces, d_faceHashCount, d_faceHashSlots,
            d_edges, d_stFaceGeo, d_stEdgeGeo, d_stDoHashFlag, d_pairCounts, d_stLongState, d_stLongEdgeQueue,
            remap.vertPerm, remap.pos);
    } else {
        st_pack_insert_hash_kernel<false><<<packBlocks, 256, 0, stream>>>(
            params, forgetBuild,
            stPos, d_faces, d_faceHashCount, d_faceHashSlots,
            d_edges, d_stFaceGeo, d_stEdgeGeo, d_stDoHashFlag, d_pairCounts, d_stLongState, d_stLongEdgeQueue,
            nullptr, nullptr);
    }

    #define DISPATCH_ST(COMP, FAST, REMAP) dispatchStProp<COMP, FAST, REMAP>( \
        params, canHaveFullFan, stPos, d_stPrevPos4, d_stDoHashFlag, d_stLongState, d_stLongEdgeQueue, \
        d_vertGraph8, d_vertAdj8, d_faceAdj4, d_faceEdges, d_edgeAdj8, d_vertFace2, \
        d_faceHashCount, d_faceHashSlots, d_stFaceGeo, d_stEdgeGeo, \
        d_vtCandIn, d_vtCandOut, d_eeCandIn, d_eeCandOut, \
        d_vtRevIn, d_vtRevOut, d_eeRevIn, d_eeRevOut, \
        d_pairCounts, d_vtPairV, d_vtPairF, d_eePair0, d_eePair1, \
        remap.vertPerm, remap.facePerm, remap.edgePerm, stream)
    #define DISPATCH_ST_ADJ(FAST, REMAP) \
        if (compactAdj) { DISPATCH_ST(kAdjCompact, FAST, REMAP); } \
        else if (ringMore) { DISPATCH_ST(kAdjRowMore, FAST, REMAP); } \
        else { DISPATCH_ST(kAdjRow, FAST, REMAP); }
    if (remapOn) {
        if (fastMode) { DISPATCH_ST_ADJ(true, true) } else { DISPATCH_ST_ADJ(false, true) }
    } else {
        if (fastMode) { DISPATCH_ST_ADJ(true, false) } else { DISPATCH_ST_ADJ(false, false) }
    }
    #undef DISPATCH_ST_ADJ
    #undef DISPATCH_ST
    return cudaGetLastError();
}

#endif // FCD_ST_WORLD_BENCH

} // namespace fcd
