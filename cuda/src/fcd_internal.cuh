#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include "fcd_params.h"
#include "fcd_gpu_common.h"

namespace fcd {

static constexpr uint32_t INVALID_ID = FCD_INVALID_ID;
#ifndef FCD_ST_KNN_SLOTS
#define FCD_ST_KNN_SLOTS FCD_CAND_K
#endif
static_assert(FCD_ST_KNN_SLOTS == 4 || FCD_ST_KNN_SLOTS == 8,
              "CUDA ST-KNN supports four or eight slots");
static constexpr uint32_t CAND_STRIDE = FCD_ST_KNN_SLOTS;
static constexpr uint32_t HASH_SLOTS_VT = FCD_HASH_SLOTS_VT;
static constexpr float LOCAL_CREASE_R2 = FCD_LOCAL_CREASE_R2;

#ifdef FCD_EE_BOTH_SIDES
static constexpr bool EE_BOTH_SIDES = true;
#else
static constexpr bool EE_BOTH_SIDES = false;
#endif

#ifdef FCD_SPLIT
struct StCudaParams : FcdStParams {
    const uint32_t* bodyIds;
    bool external;
};
#else
using StCudaParams = FcdStParams;
#endif
using StFaceGeo = FcdStFaceGeo;
using StEdgeGeo = FcdStEdgeGeo;
using Bvh8CudaParams = FcdBvh8Params;
using Bvh8UpperParams = FcdBvh8UpperParams;

// Keep 16-byte alignment for vectorized 128-bit GPU scratch loads/stores (`LDG.E.128`).
struct alignas(16) BvhBounds : FcdBvhBounds {};
static_assert(sizeof(BvhBounds) == 32 && alignof(BvhBounds) == 16, "BvhBounds must be 32 bytes, 16-byte aligned");

struct alignas(16) Bvh8Node {
    __half2 minX[4];
    __half2 minY[4];
    __half2 minZ[4];
    __half2 maxX[4];
    __half2 maxY[4];
    __half2 maxZ[4];
};
static_assert(sizeof(Bvh8Node) == 96, "Bvh8Node must be 96 bytes");

// ---------- Device vector helpers (delegate to shared fcd_gpu_common.h) ----------
__device__ __forceinline__ float3 f3_add(float3 a, float3 b) { return FcdF3(a) + FcdF3(b); }
__device__ __forceinline__ float3 f3_sub(float3 a, float3 b) { return FcdF3(a) - FcdF3(b); }
__device__ __forceinline__ float3 f3_mul(float3 a, float s)  { return FcdF3(a) * s; }
__device__ __forceinline__ float3 f3_fma(float3 a, float s, float3 b) { return fcd_fma3(a, s, b); }
__device__ __forceinline__ float3 f3_min(float3 a, float3 b) { return fcd_min3(a, b); }
__device__ __forceinline__ float3 f3_max(float3 a, float3 b) { return fcd_max3(a, b); }
__device__ __forceinline__ float  f3_dot(float3 a, float3 b) { return fcd_dot(a, b); }
__device__ __forceinline__ float3 f3_cross(float3 a, float3 b) { return fcd_cross(a, b); }
__device__ __forceinline__ float  clamp01(float x) { return fcd_clamp01(x); }
__device__ __forceinline__ float3 readV3(const float* __restrict__ arr, uint32_t idx) {
    const uint32_t o = idx * 3u;
    return make_float3(__ldg(arr + o), __ldg(arr + o + 1u), __ldg(arr + o + 2u));
}

// True if any component is NaN or Inf. Apply it to loaded values: fast math may assume
// that computed values are finite.
__device__ __forceinline__ bool f3_non_finite(float3 a) {
    const uint32_t e = 0x7f800000u;
    return ((__float_as_uint(a.x) & e) == e) | ((__float_as_uint(a.y) & e) == e) |
           ((__float_as_uint(a.z) & e) == e);
}

// Warp-level prefix-sum compaction (requires full 32-lane warp arrival; blockDim.x must be a multiple of 32).
__device__ __forceinline__ void warpReserveSlots(
    uint32_t count,
    uint32_t* __restrict__ globalCounter,
    uint32_t& outBaseSlot
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t incl = count;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const uint32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, offset);
        if (lane >= static_cast<uint32_t>(offset)) incl += n;
    }
    const uint32_t warpTotal = __shfl_sync(0xFFFFFFFFu, incl, 31);
    const uint32_t excl = incl - count;
    uint32_t warpBase = 0u;
    if (warpTotal > 0u) {
        if (lane == 0u) {
            warpBase = atomicAdd(globalCounter, warpTotal);
        }
        warpBase = __shfl_sync(0xFFFFFFFFu, warpBase, 0);
    }
    outBaseSlot = warpBase + excl;
}

// ---------- Kernel launchers ----------
// Is vertex in the vertAdjFull row (r0, r1)? With RingMore, an overflow marker in slot 7 is followed.
template <bool RingMore>
__device__ __forceinline__ bool fcdRingHas(uint32_t vertex, uint4 r0, uint4 r1, const uint4* __restrict__ table) {
    if (vertex == r0.x || vertex == r0.y || vertex == r0.z || vertex == r0.w
        || vertex == r1.x || vertex == r1.y || vertex == r1.z || vertex == r1.w) return true;
    if (!RingMore || r1.w == INVALID_ID || (r1.w & 0x80000000u) == 0u) return false;
    const uint32_t* t = reinterpret_cast<const uint32_t*>(table) + (r1.w & 0x7fffffffu);
    const uint32_t n = __ldg(t);
    for (uint32_t k = 1; k <= n; ++k) {
        if (__ldg(t + k) == vertex) return true;
    }
    return false;
}

// Morton re-index for ST-kNN (CollisionMesh::buildStRemap): all null when off. When on, the topology
// passed to launchStKnn is the renumbered copy, d_pos stays the caller's array, and pos receives it
// in the new order each step.
struct StRemapBuffers {
    const uint32_t* vertPerm = nullptr;   // new vertex ID -> caller's
    const uint32_t* facePerm = nullptr;
    const uint32_t* edgePerm = nullptr;
    float* pos = nullptr;                 // [V * 3]
};

cudaError_t launchStCflCheck(
    const StCudaParams& params,
    const float* d_pos,
    float4* d_stPrevPos4,
    uint32_t* d_stDoHashFlag,
    uint32_t* d_pairCounts,
    uint32_t* d_stLongState,
    const StRemapBuffers& remap,
    cudaStream_t stream
);

cudaError_t launchStKnn(
    const StCudaParams& params,
    bool cflCheck,
    uint32_t forgetBuild,  // 0 = keep, 1 = drop the stored hash, 2 = also a scheduled signed refresh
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
);

cudaError_t launchBvh8(
    const Bvh8CudaParams& faceU,
    const Bvh8CudaParams& edgeU,
    int bvhTopK,
    const float* d_pos,
    const float4* d_prevPos4,
    float4* d_pos4,
    float4* d_predPos4,
    uint32_t* d_fastFlag,
    const uint32_t* d_vertOrder,
    const uint4* d_faceVertsOrdered,
    const uint4* d_edgeVertsOrdered,
    const uint4* d_edgeChildMaxIDs,
    const uint4* d_vertAdj8,
    bool ringMore,
    Bvh8Node* d_faceNodes,
    Bvh8Node* d_edgeNodes,
    BvhBounds* d_faceScratchA,
    BvhBounds* d_faceScratchB,
    BvhBounds* d_edgeScratchA,
    BvhBounds* d_edgeScratchB,
    uint32_t* d_pairCounts,
    uint32_t* d_vtPairV,
    uint32_t* d_vtPairF,
    uint32_t* d_eePair0,
    uint32_t* d_eePair1,
    uint32_t* d_prevVt,
    uint32_t* d_prevEe,
    uint2* d_sweptRanges,
    cudaStream_t stream,
    bool runCflPass = true,
    bool savePredOnExact = false,
    bool oddPredCflStep = false
);

struct alignas(16) GridFaceRec {
    float4 p0Id;  // xyz = p0, w = __uint_as_float(fid)
    float4 p1Tag; // xyz = p1, w = __uint_as_float(cellTag / mode)
    float4 p2Pad; // xyz = p2, w = unused
};

struct alignas(16) GridEdgeRec {
    float4 p0Id;  // xyz = p0, w = __uint_as_float(eid)
    float4 p1Tag; // xyz = p1, w = __uint_as_float(cellTag / mode)
};

struct GridHashCudaParams {
    uint32_t vertexCount;
    uint32_t faceCount;
    uint32_t edgeCount;
    uint32_t maxVtPairs;
    uint32_t maxEePairs;
    uint32_t hashBuckets;
    uint32_t hashMask;
    uint32_t numBlocks;
    float    invCellF;
    float    invCellE;
    float    queryRadiusSq;
    float    queryRadius;
    uint32_t faceEntryCap;
    uint32_t edgeEntryCap;
    float    maxHalfExtentF;
    float    maxHalfExtentE;
    float    cellSizeF;
    float    cellSizeE;
    uint32_t pad0;
    uint32_t pad1;
};

cudaError_t launchGridHash(
    const GridHashCudaParams& u,
    const float* d_pos,
    const uint32_t* d_faces,
    const uint32_t* d_edges,
    const uint4* d_vertAdj8,
    bool ringMore,
    GridFaceRec* d_faceBoxes,
    GridEdgeRec* d_edgeBoxes,
    uint32_t* d_faceCounts,
    uint32_t* d_edgeCounts,
    uint32_t* d_faceOffsets,
    uint32_t* d_edgeOffsets,
    uint32_t* d_faceCursor,
    uint32_t* d_edgeCursor,
    uint32_t* d_faceBlockSums,
    uint32_t* d_edgeBlockSums,
    GridFaceRec* d_faceSorted,
    GridEdgeRec* d_edgeSorted,
    uint32_t* d_overflowCnt,
    GridFaceRec* d_faceOverflow,
    GridEdgeRec* d_edgeOverflow,
    const uint32_t* d_vertOrder,
    const uint32_t* d_edgeOrder,
    uint4* d_prevVt,
    uint4* d_prevEe,
    uint32_t* d_counters,
    uint32_t* d_vtV,
    uint32_t* d_vtF,
    uint32_t* d_ee0,
    uint32_t* d_ee1,
    cudaStream_t stream
);

} // namespace fcd
