#include "fast_collision.h"
#include "fast_collision_cuda.h"
#include "fcd_core.h"
#include "collision_mesh.hpp"
#include "fcd_internal.cuh"
#ifndef FCD_SPLIT
#include "directed_vt.cuh"
#endif
#include "meshlet_knn.cuh"
#include "signed_transport.cuh"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#if defined(_WIN32)
#define FCD_API
#else
#define FCD_API __attribute__((visibility("default")))
#endif

namespace fcd {

static inline bool cudaOk(cudaError_t err) {
    return err == cudaSuccess;
}

#ifdef FCD_TEST_HOOKS
// Set by fcd-test-cuda through fcd_test_fail_grid_hash_alloc.
static bool g_failGridAlloc = false;
#endif

struct ScopedCudaDevice {
    int prevDevice = -1;
    bool switched = false;
    bool ok = false;

    explicit ScopedCudaDevice(int targetDevice) {
        if (targetDevice < 0) return;
        if (cudaGetDevice(&prevDevice) != cudaSuccess) return;
        if (prevDevice == targetDevice) {
            ok = true;
            return;
        }
        if (cudaSetDevice(targetDevice) == cudaSuccess) {
            switched = true;
            ok = true;
        }
    }

    ~ScopedCudaDevice() {
        if (switched && prevDevice >= 0) {
            if (cudaSetDevice(prevDevice) != cudaSuccess) {
                (void)cudaGetLastError();
            }
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

template <typename T>
static T* allocDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

template <typename T>
static T* uploadDevice(const std::vector<T>& data) {
    T* ptr = allocDevice<T>(data.size());
    if (!ptr) return nullptr;
    if (!data.empty()) {
        if (cudaMemcpy(ptr, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(ptr);
            return nullptr;
        }
    }
    return ptr;
}

template <typename T>
static T* allocZeroDevice(size_t count) {
    const size_t bytes = std::max<size_t>(16, count * sizeof(T));
    T* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    if (cudaMemset(ptr, 0, bytes) != cudaSuccess) {
        cudaFree(ptr);
        return nullptr;
    }
    return ptr;
}

// Only the synchronous host API needs staging buffers and timing events.
// An encode-only detector never allocates these, including during reset or capture.
struct StandaloneBuffers {
    float*    d_pos = nullptr;
    float*    h_pos = nullptr;
    uint32_t* d_vtV = nullptr;
    uint32_t* d_vtF = nullptr;
    uint32_t* d_ee0 = nullptr;
    uint32_t* d_ee1 = nullptr;
    uint32_t* d_counts = nullptr;
    uint32_t* h_counts = nullptr;
    cudaEvent_t evStart = nullptr;
    cudaEvent_t evStop = nullptr;

    StandaloneBuffers() = default;
    StandaloneBuffers(const StandaloneBuffers&) = delete;
    StandaloneBuffers& operator=(const StandaloneBuffers&) = delete;

    bool init(size_t vertices, uint32_t maxVt, uint32_t maxEe) {
        d_pos = allocDevice<float>(vertices * 3u);
        d_vtV = allocDevice<uint32_t>(maxVt);
        d_vtF = allocDevice<uint32_t>(maxVt);
        d_ee0 = allocDevice<uint32_t>(maxEe);
        d_ee1 = allocDevice<uint32_t>(maxEe);
        d_counts = allocZeroDevice<uint32_t>(16);
        if (!d_pos || !d_vtV || !d_vtF || !d_ee0 || !d_ee1 || !d_counts) return false;
        if (!cudaOk(cudaHostAlloc(&h_pos, vertices * 3u * sizeof(float), cudaHostAllocDefault)) ||
            !cudaOk(cudaHostAlloc(&h_counts, 16 * sizeof(uint32_t), cudaHostAllocDefault)) ||
            !cudaOk(cudaEventCreate(&evStart)) || !cudaOk(cudaEventCreate(&evStop))) return false;
        h_counts[0] = h_counts[1] = 0u;
        return true;
    }

    ~StandaloneBuffers() {
        cudaFree(d_pos);
        cudaFree(d_vtV);
        cudaFree(d_vtF);
        cudaFree(d_ee0);
        cudaFree(d_ee1);
        cudaFree(d_counts);
        if (h_pos) cudaFreeHost(h_pos);
        if (h_counts) cudaFreeHost(h_counts);
        if (evStart) cudaEventDestroy(evStart);
        if (evStop) cudaEventDestroy(evStop);
    }
};

// Immutable, device-local buffers. The last reference may go away after the
// allocating detector or on a thread with a different current CUDA device.
struct DeviceMesh {
    const int device;
    uint32_t* d_faces = nullptr;
    uint32_t* d_edges = nullptr;
    uint4* d_vertAdj8 = nullptr;
    bool ringMore = false;

    explicit DeviceMesh(int id) : device(id) {}
    DeviceMesh(const DeviceMesh&) = delete;
    DeviceMesh& operator=(const DeviceMesh&) = delete;

    bool upload(const CollisionMesh& mesh) {
        d_faces = uploadDevice(mesh.faces);
        d_edges = uploadDevice(mesh.edges);
        std::vector<uint4> adj(mesh.vertAdjFull.size() / 4);
        std::memcpy(adj.data(), mesh.vertAdjFull.data(), adj.size() * sizeof(uint4));
        d_vertAdj8 = uploadDevice(adj);
        ringMore = mesh.vertAdjFull.size() > static_cast<size_t>(mesh.vertexCount) * 8u;
        return d_faces && d_edges && d_vertAdj8;
    }

    ~DeviceMesh() {
        ScopedCudaDevice guard(device);
        cudaFree(d_faces);
        cudaFree(d_edges);
        cudaFree(d_vertAdj8);
    }
};

struct StTopology {
    const int device;
    const bool stRemap;
    uint32_t* d_vertGraph8 = nullptr;
    uint4*    d_vertAdj8Compact = nullptr;
    bool      canCompactVertAdj8 = false;
    bool      canHaveFullFan = false;
    uint32_t* d_faceAdj4 = nullptr;
    uint32_t* d_faceEdges = nullptr;
    uint32_t* d_edgeAdj8 = nullptr;
    uint32_t* d_vertFace2 = nullptr;

    // ST-kNN on an ID-shuffled mesh (CollisionMesh::wantsStRemap) runs on a copy of its tables
    // renumbered in Morton order, as the Metal engine does. Then the ST-kNN-only tables above
    // (vertGraph8, faceAdj4, faceEdges, edgeAdj8, vertFace2) hold the copy, and these hold the
    // rest of it; they are null otherwise.
    uint32_t* d_remapFaces = nullptr;
    uint32_t* d_remapEdges = nullptr;
    uint4*    d_remapVertAdj = nullptr;   // renumbered vertAdjFull rows
    uint32_t* d_remapVertPerm = nullptr;
    uint32_t* d_remapFacePerm = nullptr;
    uint32_t* d_remapEdgePerm = nullptr;

    StTopology(int id, bool remap) : device(id), stRemap(remap) {}
    StTopology(const StTopology&) = delete;
    StTopology& operator=(const StTopology&) = delete;

    ~StTopology() {
        ScopedCudaDevice guard(device);
        cudaFree(d_vertGraph8);
        cudaFree(d_vertAdj8Compact);
        cudaFree(d_faceAdj4);
        cudaFree(d_faceEdges);
        cudaFree(d_edgeAdj8);
        cudaFree(d_vertFace2);
        cudaFree(d_remapFaces);
        cudaFree(d_remapEdges);
        cudaFree(d_remapVertAdj);
        cudaFree(d_remapVertPerm);
        cudaFree(d_remapFacePerm);
        cudaFree(d_remapEdgePerm);
    }

    bool upload(const CollisionMesh& mesh, const StRemap& remap, bool ringMore) {
        const uint32_t v = mesh.vertexCount;
        // A full fan requires at least eight distinct edges at one vertex.
        // Count incident edges once per topology, including repeated edges.
        if constexpr (CAND_STRIDE == 8u) {
            std::vector<uint8_t> degree(v, 0);
            for (const uint32_t endpoint : mesh.edges) {
                if (++degree[endpoint] == CAND_STRIDE) {
                    canHaveFullFan = true;
                    break;
                }
            }
        }
        d_vertGraph8 = uploadDevice(stRemap ? remap.vertGraph8 : mesh.vertGraph8);
        d_faceAdj4   = uploadDevice(stRemap ? remap.faceAdj4 : mesh.faceAdj4);
        d_faceEdges  = uploadDevice(stRemap ? remap.faceEdges : mesh.faceEdges);
        d_edgeAdj8   = uploadDevice(stRemap ? remap.edgeAdj8 : mesh.edgeAdj8);
        d_vertFace2  = uploadDevice(stRemap ? remap.vertFace2 : mesh.vertFace2);

        if (stRemap) {
            d_remapFaces    = uploadDevice(remap.faces);
            d_remapEdges    = uploadDevice(remap.edges);
            d_remapVertPerm = uploadDevice(remap.vertPerm);
            d_remapFacePerm = uploadDevice(remap.facePerm);
            d_remapEdgePerm = uploadDevice(remap.edgePerm);
            std::vector<uint4> remapAdj4(remap.vertAdjFull.size() / 4);
            std::memcpy(remapAdj4.data(), remap.vertAdjFull.data(), remapAdj4.size() * sizeof(uint4));
            d_remapVertAdj  = uploadDevice(remapAdj4);
        }
        // 16-bit deltas cannot hold the overflow offset. The Morton copy keeps the 32-bit rows: with
        // the deltas, st_prop_ee ran up to 28% slower on a V100 (10K Unstructured Fold).
        canCompactVertAdj8 = !ringMore && !stRemap;
        std::vector<uint4> vertAdjCompact(std::max<size_t>(1, v), make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u));
        auto packI16Pair = [](int16_t a, int16_t b) -> uint32_t {
            return static_cast<uint32_t>(static_cast<uint16_t>(a))
                 | (static_cast<uint32_t>(static_cast<uint16_t>(b)) << 16u);
        };
        for (uint32_t i = 0; i < v && canCompactVertAdj8; ++i) {
            int16_t d[8];
            const size_t base = static_cast<size_t>(i) * 8;
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint32_t nb = mesh.vertAdj8[base + k];
                if (nb == INVALID_ID) {
                    d[k] = static_cast<int16_t>(-32768);
                } else {
                    const int64_t diff = static_cast<int64_t>(nb) - static_cast<int64_t>(i);
                    if (diff < -32767 || diff > 32767) {
                        canCompactVertAdj8 = false;
                        break;
                    }
                    d[k] = static_cast<int16_t>(diff);
                }
            }
            if (canCompactVertAdj8) {
                vertAdjCompact[i] = make_uint4(
                    packI16Pair(d[0], d[1]), packI16Pair(d[2], d[3]),
                    packI16Pair(d[4], d[5]), packI16Pair(d[6], d[7]));
            }
        }
        if (canCompactVertAdj8) {
            d_vertAdj8Compact = uploadDevice(vertAdjCompact);
        }

        return d_vertGraph8 && d_faceAdj4 && d_faceEdges && d_edgeAdj8 && d_vertFace2 &&
               (!canCompactVertAdj8 || d_vertAdj8Compact) &&
               (!stRemap || (d_remapFaces && d_remapEdges && d_remapVertAdj &&
                             d_remapVertPerm && d_remapFacePerm && d_remapEdgePerm));
    }
};

class FastCollisionCudaEngine {
public:
#ifdef FCD_SPLIT
    const CollisionMesh& mesh;
    const std::vector<uint32_t>& bodyIds;
    bool external;
    uint32_t* d_bodyIds = nullptr;
#else
    std::shared_ptr<const CollisionMesh> meshOwner;
    const CollisionMesh& mesh;
#endif
    FcdConfig config{};
    bool stFastBudget = false;
    bool bvhHighRecall = false;
    int bvhTopK = 4;
    uint32_t maxVtPairs = 0;
    uint32_t maxEePairs = 0;
    uint32_t hashBuckets = 16384;
    uint32_t stepCounter = 0;
    uint32_t stDetectCount = 0;
    uint32_t bvhDetectCount = 0;
    uint32_t lastBvhDetectStep = 0;
    uint32_t lastBvhEvalStep = 0;
    float    lastBvhRadius = 0.0f;
    bool     lastBvhHighMode = false;
    const void* lastBvhOutPtrs[5] = { nullptr, nullptr, nullptr, nullptr, nullptr };
    uint32_t lastBvhMaxVt = 0u;
    uint32_t lastBvhMaxEe = 0u;

    // Shared at clone creation only. No mutation, lookup or refcounting during encode.
    std::shared_ptr<const DeviceMesh> deviceMesh;
    std::shared_ptr<const StTopology> st;
    // The Morton gather writes a new set of positions for each world and step.
    float*    d_remapPos = nullptr;

    // ST-kNN state buffers
    uint32_t* d_faceHashCount = nullptr;
    uint32_t* d_faceHashSlots = nullptr;
    StFaceGeo* d_stFaceGeo = nullptr;
    StEdgeGeo* d_stEdgeGeo = nullptr;
    uint32_t* d_vtCandA = nullptr;
    uint32_t* d_vtCandB = nullptr;
    uint32_t* d_eeCandA = nullptr;
    uint32_t* d_eeCandB = nullptr;
    uint32_t* d_vtRevA = nullptr;
    uint32_t* d_vtRevB = nullptr;
    uint32_t* d_eeRevA = nullptr;
    uint32_t* d_eeRevB = nullptr;
    float4*   d_stPrevPos4 = nullptr;
    uint32_t* d_stDoHashFlag = nullptr;
    uint32_t* d_stLongState = nullptr;
    uint32_t* d_stLongEdgeQueue = nullptr;
    bool      stHashStateMayBeSet = false;
    float     lastStRadius = 0.0f;

    // BVH8 state buffers
    Bvh8CudaParams bvh8FaceU{};
    Bvh8CudaParams bvh8EdgeU{};
    uint4*    d_bvh8FaceVerts = nullptr;
    uint4*    d_bvh8EdgeVerts = nullptr;
    uint4*    d_bvh8EdgeChildMaxIDs = nullptr;
    uint32_t* d_bvh8VertOrder = nullptr;
    Bvh8Node* d_bvh8FaceNodes = nullptr;
    Bvh8Node* d_bvh8EdgeNodes = nullptr;
    float4*   d_bvh8Pos4A = nullptr;
    float4*   d_bvh8Pos4B = nullptr;
    float4*   d_bvh8PredPos4 = nullptr;
    uint32_t* d_bvh8FastFlag = nullptr;
    uint32_t* d_bvh8PrevVt = nullptr;
    uint32_t* d_bvh8PrevEe = nullptr;
    uint2*    d_bvh8SweptRanges = nullptr;
    BvhBounds* d_bvh8FaceScratchA = nullptr;
    BvhBounds* d_bvh8FaceScratchB = nullptr;
    BvhBounds* d_bvh8EdgeScratchA = nullptr;
    BvhBounds* d_bvh8EdgeScratchB = nullptr;

    // GridHash state buffers (lazily allocated on first GRID_HASH use / setBackend)
    uint32_t     gridBuckets = 16384;
    uint32_t     gridFaceEntryCap = 0;
    uint32_t     gridEdgeEntryCap = 0;
    bool         gridReady = false;
    GridFaceRec* d_gridFaceBoxes = nullptr;
    GridEdgeRec* d_gridEdgeBoxes = nullptr;
    uint32_t*    d_gridFaceCount = nullptr;
    uint32_t*    d_gridEdgeCount = nullptr;
    uint32_t*    d_gridFaceOffset = nullptr;
    uint32_t*    d_gridEdgeOffset = nullptr;
    uint32_t*    d_gridFaceCursor = nullptr;
    uint32_t*    d_gridEdgeCursor = nullptr;
    uint32_t*    d_gridFaceBlockSums = nullptr;
    uint32_t*    d_gridEdgeBlockSums = nullptr;
    GridFaceRec* d_gridFaceSorted = nullptr;
    GridEdgeRec* d_gridEdgeSorted = nullptr;
    uint32_t*    d_gridOverflowCnt = nullptr;
    GridFaceRec* d_gridFaceOverflow = nullptr;
    GridEdgeRec* d_gridEdgeOverflow = nullptr;
    uint32_t*    d_gridVertOrder = nullptr;
    uint32_t*    d_gridEdgeOrder = nullptr;
    uint4*       d_gridPrevVt = nullptr;
    uint4*       d_gridPrevEe = nullptr;

    // Meshlet-kNN state and radius-dependent tables are per detector.
    std::unique_ptr<MeshletKnnCuda> meshletKnn;
    // Signed Transport workspace (standalone and STNC discovery).
    std::unique_ptr<SignedTransportCuda> signedTransport;
    uint32_t* d_signedStInverse = nullptr;
    uint32_t signedTopK = CAND_STRIDE;
    int32_t stDiscovery = 0; // 0 = hash, 1 = signed-transport Fast, 2 = signed-transport-exact Exact

    std::unique_ptr<StandaloneBuffers> standalone;
    // Pairs the last detectRaw found before clamping to the output capacity.
    uint32_t foundVt = 0u;
    uint32_t foundEe = 0u;

    int deviceId = -1;
    cudaStream_t stream = nullptr;
    bool valid = false;
    bool backendReady = false;

    std::unique_ptr<MeshletKnnCuda> makeMeshlet(float radius, bool high, bool spatial, cudaStream_t target) {
#ifdef FCD_SPLIT
        return std::make_unique<MeshletKnnCuda>(mesh, radius, high, spatial, target, bodyIds.data(), external, config.hash_stride);
#else
        return std::make_unique<MeshletKnnCuda>(mesh, radius, high, spatial, target);
#endif
    }

#ifdef FCD_SPLIT
    FastCollisionCudaEngine(const CollisionMesh& input, const std::vector<uint32_t>& ids,
                            bool cross, const FcdConfig& cfg)
        : mesh(input), bodyIds(ids), external(cross), config(cfg) {
#else
    FastCollisionCudaEngine(std::shared_ptr<const CollisionMesh> input, const FcdConfig& cfg,
                            const FastCollisionCudaEngine* source = nullptr)
        : meshOwner(std::move(input)), mesh(*meshOwner), config(cfg) {
        if (source) {
            deviceMesh = source->deviceMesh;
            st = source->st;
            stFastBudget = source->stFastBudget;
            bvhHighRecall = source->bvhHighRecall;
        }
#endif
        try {
            initialize();
        } catch (const std::bad_alloc&) {
            // Finish construction so the destructor can unwind partial CUDA resources.
            valid = false;
        }
    }

    void initialize() {
        config.query_radius = fcd_core_resolve_query_radius(config.query_radius);
        if (config.bvh_stride == 0u) config.bvh_stride = 1u;

#ifdef FCD_BVH_TOP_K
        bvhTopK = static_cast<int>(fcd_core_resolve_bvh_top_k(config.bvh_stride, FCD_BVH_TOP_K));
#else
        bvhTopK = static_cast<int>(fcd_core_resolve_bvh_top_k(config.bvh_stride, 0u));
#endif
        const uint32_t v = mesh.vertexCount;
        const uint32_t f = mesh.faceCount;
        const uint32_t e = mesh.edgeCount;
        // Size for the largest backend so fcd_set_backend can reuse the output buffers.
        const uint32_t pairSlots = std::max(CAND_STRIDE, static_cast<uint32_t>(bvhTopK));
        maxVtPairs = fcd_core_resolve_max_pairs(v, config.max_vt_pairs, pairSlots);
        maxEePairs = fcd_core_resolve_max_pairs(e, config.max_ee_pairs, pairSlots);

        int devCount = 0;
        if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) return;
        if (cudaGetDevice(&deviceId) != cudaSuccess || deviceId < 0) return;
        if (cudaStreamCreate(&stream) != cudaSuccess) return;
        if (!deviceMesh) {
            auto base = std::make_shared<DeviceMesh>(deviceId);
            if (!base->upload(mesh)) return;
            deviceMesh = std::move(base);
        }

        // GridHash bucket count (buffers allocated lazily via ensureGridHash)
        gridBuckets = (std::max(f, e) <= 8192u) ? 16384u : 65536u;

        if (!cudaOk(cudaStreamSynchronize(stream))) return;
        if (!prepareBackend(config.backend)) return;
        backendReady = true;
        if (config.backend == FCD_BACKEND_GRID_HASH) {
            if (!ensureGridHash()) return;
        }
        if (config.backend == FCD_BACKEND_MESHLET_KNN) {
            const bool wantSpatial = config.meshlet_high_recall == FCD_MESHLET_HIGH_RECALL_SPATIAL;
            const bool wantHigh = config.meshlet_high_recall != 0u;
            meshletKnn = makeMeshlet(config.query_radius, wantHigh, wantSpatial, stream);
            if (!meshletKnn->valid || !cudaOk(cudaStreamSynchronize(stream))) {
                meshletKnn.reset();
                return;
            }
        }
        valid = true;
    }

    ~FastCollisionCudaEngine() {
        if (deviceId < 0) return;
        ScopedCudaDevice guard(deviceId);
        if (stream) (void)cudaStreamSynchronize(stream);
        meshletKnn.reset();
        standalone.reset();
        deviceMesh.reset();
        releaseSt();
        releaseBvh();
        releaseGrid();
        release(d_signedStInverse);
        signedTransport.reset();
        if (stream) cudaStreamDestroy(stream);
    }

    // Only create and setBackend may allocate these workspaces. Retain them across
    // switches so recorded graphs keep stable pointers and temporal state survives.
    bool stReady = false;
    bool bvhReady = false;

    template <typename T>
    static void release(T*& ptr) {
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
    }

    void releaseSt() {
#ifdef FCD_SPLIT
        release(d_bodyIds);
#endif
        st.reset();
        release(d_remapPos);
        release(d_faceHashCount);
        release(d_faceHashSlots);
        release(d_stFaceGeo);
        release(d_stEdgeGeo);
        release(d_vtCandA);
        release(d_vtCandB);
        release(d_eeCandA);
        release(d_eeCandB);
        release(d_vtRevA);
        release(d_vtRevB);
        release(d_eeRevA);
        release(d_eeRevB);
        release(d_stPrevPos4);
        release(d_stDoHashFlag);
        release(d_stLongState);
        release(d_stLongEdgeQueue);
        stReady = false;
    }

    void releaseBvh() {
        release(d_bvh8FaceVerts);
        release(d_bvh8EdgeVerts);
        release(d_bvh8EdgeChildMaxIDs);
        release(d_bvh8VertOrder);
        release(d_bvh8FaceNodes);
        release(d_bvh8EdgeNodes);
        release(d_bvh8Pos4A);
        release(d_bvh8Pos4B);
        release(d_bvh8PredPos4);
        release(d_bvh8FastFlag);
        release(d_bvh8PrevVt);
        release(d_bvh8PrevEe);
        release(d_bvh8SweptRanges);
        release(d_bvh8FaceScratchA);
        release(d_bvh8FaceScratchB);
        release(d_bvh8EdgeScratchA);
        release(d_bvh8EdgeScratchB);
        bvhReady = false;
    }

    void releaseGrid() {
        release(d_gridFaceBoxes);
        release(d_gridEdgeBoxes);
        release(d_gridFaceCount);
        release(d_gridEdgeCount);
        release(d_gridFaceOffset);
        release(d_gridEdgeOffset);
        release(d_gridFaceCursor);
        release(d_gridEdgeCursor);
        release(d_gridFaceBlockSums);
        release(d_gridEdgeBlockSums);
        release(d_gridFaceSorted);
        release(d_gridEdgeSorted);
        release(d_gridOverflowCnt);
        release(d_gridFaceOverflow);
        release(d_gridEdgeOverflow);
        release(d_gridVertOrder);
        release(d_gridEdgeOrder);
        release(d_gridPrevVt);
        release(d_gridPrevEe);
        gridReady = false;
    }

#ifdef FCD_TEST_HOOKS
    uint32_t gridBufferCount() const {
        const void* buffers[] = {
            d_gridFaceBoxes, d_gridEdgeBoxes, d_gridFaceCount, d_gridEdgeCount,
            d_gridFaceOffset, d_gridEdgeOffset, d_gridFaceCursor, d_gridEdgeCursor,
            d_gridFaceBlockSums, d_gridEdgeBlockSums, d_gridFaceSorted, d_gridEdgeSorted,
            d_gridOverflowCnt, d_gridFaceOverflow, d_gridEdgeOverflow,
            d_gridVertOrder, d_gridEdgeOrder, d_gridPrevVt, d_gridPrevEe,
        };
        uint32_t count = 0;
        for (const void* p : buffers) count += (p != nullptr) ? 1u : 0u;
        return count;
    }
#endif

    bool resetSt() {
        const size_t vtBytes = std::max<size_t>(1, static_cast<size_t>(mesh.vertexCount) * CAND_STRIDE) * sizeof(uint32_t);
        const size_t eeBytes = std::max<size_t>(1, static_cast<size_t>(mesh.edgeCount) * CAND_STRIDE) * sizeof(uint32_t);
        bool ok = true;
        ok = cudaOk(cudaMemsetAsync(d_vtCandA, 0xFF, vtBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_vtCandB, 0xFF, vtBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_eeCandA, 0xFF, eeBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_eeCandB, 0xFF, eeBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_vtRevA, 0xFF, vtBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_vtRevB, 0xFF, vtBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_eeRevA, 0xFF, eeBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_eeRevB, 0xFF, eeBytes, stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_stDoHashFlag, 0, 6 * sizeof(uint32_t), stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_stLongState, 0, 4 * sizeof(uint32_t), stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_faceHashCount, 0, static_cast<size_t>(hashBuckets) * 2u * sizeof(uint32_t), stream)) && ok;
        return ok;
    }

    bool resetBvh() {
        bool ok = true;
        ok = cudaOk(cudaMemsetAsync(d_bvh8FastFlag, 0, sizeof(uint32_t), stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_bvh8PrevVt, 0xFF, static_cast<size_t>(mesh.vertexCount) * bvhTopK * sizeof(uint32_t), stream)) && ok;
        ok = cudaOk(cudaMemsetAsync(d_bvh8PrevEe, 0xFF, static_cast<size_t>(mesh.edgeCount) * bvhTopK * sizeof(uint32_t), stream)) && ok;
        return ok;
    }

    bool initStTopology() {
#if defined(FCD_ST_ABLATE) && (FCD_ST_ABLATE & 256)
        const bool stRemap = false;   // ablation (scripts/build_cuda.sh FCD_ST_ABLATE=remap): keep the caller's IDs
#else
        const bool stRemap = mesh.wantsStRemap();
#endif
        StRemap remap;
        if (stRemap) remap = mesh.buildStRemap();
#ifdef FCD_SPLIT
        if (stRemap) {
            std::vector<uint32_t> remapBody(mesh.vertexCount);
            for (uint32_t i = 0; i < mesh.vertexCount; ++i) remapBody[i] = bodyIds[remap.vertPerm[i]];
            d_bodyIds = uploadDevice(remapBody);
        } else {
            d_bodyIds = uploadDevice(bodyIds);
        }
        if (!d_bodyIds) return false;
#endif

        auto tables = std::make_shared<StTopology>(deviceId, stRemap);
        if (!tables->upload(mesh, remap, deviceMesh->ringMore)) return false;
        st = std::move(tables);
        return true;
    }

    bool initSt() {
        const uint32_t v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount;
        if (!st && !initStTopology()) return false;
        if (st->stRemap) {
            d_remapPos = allocDevice<float>(static_cast<size_t>(v) * 3u);
            if (!d_remapPos) return false;
        }
        // ST-kNN buffers (fcd_core_choose_hash_buckets returns a power of 2 >= 16384)
        const uint32_t hb = fcd_core_choose_hash_buckets(f, e);
        hashBuckets = hb;

        d_faceHashCount = allocZeroDevice<uint32_t>(static_cast<size_t>(hb) * 2u);
        d_faceHashSlots = allocZeroDevice<uint32_t>(static_cast<size_t>(hb) * 8u);
        // Per-step packed geometry: 48 bytes per face, 32 per edge (StFaceGeo / StEdgeGeo). Every
        // ST-kNN step rewrites all of it before reading, so it is left uninitialised.
        d_stFaceGeo     = allocDevice<StFaceGeo>(std::max<uint32_t>(1u, f));
        d_stEdgeGeo     = allocDevice<StEdgeGeo>(std::max<uint32_t>(1u, e));
        const size_t vtSlots = std::max<size_t>(1, static_cast<size_t>(v) * CAND_STRIDE);
        const size_t eeSlots = std::max<size_t>(1, static_cast<size_t>(e) * CAND_STRIDE);
        d_vtCandA       = allocDevice<uint32_t>(vtSlots);
        d_vtCandB       = allocDevice<uint32_t>(vtSlots);
        d_eeCandA       = allocDevice<uint32_t>(eeSlots);
        d_eeCandB       = allocDevice<uint32_t>(eeSlots);
        d_vtRevA        = allocDevice<uint32_t>(vtSlots);
        d_vtRevB        = allocDevice<uint32_t>(vtSlots);
        d_eeRevA        = allocDevice<uint32_t>(eeSlots);
        d_eeRevB        = allocDevice<uint32_t>(eeSlots);
        d_stPrevPos4    = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        // [0..1] ping-pong CFL flags, [2] last build step, [3] its 1/cell (bits), [4] prev hash buf, [5] cur hash buf.
        d_stDoHashFlag    = allocZeroDevice<uint32_t>(6);
        // [0..1] slot 0 (long-edge queue count, warp cursor), [2..3] slot 1 (count, cursor).
        d_stLongState     = allocZeroDevice<uint32_t>(4);
        d_stLongEdgeQueue = allocDevice<uint32_t>(std::max<uint32_t>(1u, e));

        if (!d_faceHashCount || !d_faceHashSlots ||
            !d_stFaceGeo || !d_stEdgeGeo ||
            !d_vtCandA || !d_vtCandB || !d_eeCandA || !d_eeCandB ||
            !d_vtRevA || !d_vtRevB || !d_eeRevA || !d_eeRevB ||
            !d_stPrevPos4 || !d_stDoHashFlag ||
            !d_stLongState || !d_stLongEdgeQueue) return false;
        return resetSt() && cudaOk(cudaStreamSynchronize(stream));
    }

    bool initBvh() {
        const uint32_t v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount;
        // BVH8 layout + component-aware spatial-median ordering (shared C++17 core)
        uint32_t fTotalNodes = 1u, eTotalNodes = 1u;
        fcd_core_build_bvh8_layout(f, v, maxVtPairs, config.query_radius, &bvh8FaceU, &fTotalNodes);
        fcd_core_build_bvh8_layout(e, v, maxEePairs, config.query_radius, &bvh8EdgeU, &eTotalNodes);

        const uint32_t idVectors = 2u * bvh8EdgeU.levelCount[0];
        const uint32_t childMaxCount = fcd_core_bvh8_edge_child_max_count(&bvh8EdgeU);
        std::vector<uint32_t> faceVertsRaw(static_cast<size_t>(f) * 4u);
        std::vector<uint32_t> edgeVertsRaw(static_cast<size_t>(e) * 4u);
        std::vector<uint32_t> vertOrder(v);
        std::vector<uint32_t> edgeLeafIdsRaw(static_cast<size_t>(idVectors) * 4u, 0u);
        std::vector<uint32_t> edgeChildMaxRaw(std::max<size_t>(4u, childMaxCount), 0u);
        fcd_core_build_bvh8_geometry_raw(
            mesh.restPositions.data(), v,
            mesh.faces.data(), f,
            mesh.edges.data(), e,
            mesh.compIds.data(),
            bvh8FaceU.numLevels, bvh8EdgeU.numLevels,
            faceVertsRaw.data(), edgeVertsRaw.data(), vertOrder.data(),
            edgeLeafIdsRaw.data(), edgeChildMaxRaw.data()
        );
        std::vector<uint4> faceVerts(f);
        for (uint32_t k = 0u; k < f; ++k) {
            const size_t base = static_cast<size_t>(k) * 4u;
            faceVerts[k] = make_uint4(faceVertsRaw[base + 0u], faceVertsRaw[base + 1u], faceVertsRaw[base + 2u], faceVertsRaw[base + 3u]);
        }
        std::vector<uint4> edgeVerts(static_cast<size_t>(e) + idVectors, make_uint4(0u, 0u, 0u, 0u));
        for (uint32_t k = 0u; k < e; ++k) {
            const size_t base = static_cast<size_t>(k) * 4u;
            edgeVerts[k] = make_uint4(edgeVertsRaw[base + 0u], edgeVertsRaw[base + 1u], edgeVertsRaw[base + 2u], edgeVertsRaw[base + 3u]);
        }
        for (uint32_t k = 0u; k < idVectors; ++k) {
            const size_t base = static_cast<size_t>(k) * 4u;
            edgeVerts[static_cast<size_t>(e) + k] = make_uint4(
                edgeLeafIdsRaw[base + 0u], edgeLeafIdsRaw[base + 1u],
                edgeLeafIdsRaw[base + 2u], edgeLeafIdsRaw[base + 3u]
            );
        }
        const size_t childMaxVecs = std::max<size_t>(1u, (childMaxCount + 3u) / 4u);
        std::vector<uint4> edgeChildMaxIDs(childMaxVecs, make_uint4(0u, 0u, 0u, 0u));
        for (size_t k = 0u; k < childMaxVecs; ++k) {
            const size_t base = k * 4u;
            edgeChildMaxIDs[k] = make_uint4(
                (base + 0u < edgeChildMaxRaw.size()) ? edgeChildMaxRaw[base + 0u] : 0u,
                (base + 1u < edgeChildMaxRaw.size()) ? edgeChildMaxRaw[base + 1u] : 0u,
                (base + 2u < edgeChildMaxRaw.size()) ? edgeChildMaxRaw[base + 2u] : 0u,
                (base + 3u < edgeChildMaxRaw.size()) ? edgeChildMaxRaw[base + 3u] : 0u
            );
        }

        d_bvh8FaceVerts = uploadDevice(faceVerts);
        d_bvh8EdgeVerts = uploadDevice(edgeVerts);
        d_bvh8EdgeChildMaxIDs = uploadDevice(edgeChildMaxIDs);
        d_bvh8VertOrder = uploadDevice(vertOrder);
        d_bvh8FaceNodes = allocZeroDevice<Bvh8Node>(std::max<uint32_t>(1u, fTotalNodes));
        // Edge nodes: compact tree, edge frame origin (16 bytes), relative compact tree (bvh8.cu).
        d_bvh8EdgeNodes = allocZeroDevice<Bvh8Node>(2u * std::max<uint32_t>(1u, eTotalNodes) + 1u);
        d_bvh8Pos4A     = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        d_bvh8Pos4B     = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        d_bvh8PredPos4  = allocZeroDevice<float4>(std::max<uint32_t>(1u, v));
        d_bvh8FastFlag  = allocZeroDevice<uint32_t>(1);
        d_bvh8PrevVt    = allocZeroDevice<uint32_t>(std::max<size_t>(1u, static_cast<size_t>(v) * bvhTopK));
        d_bvh8PrevEe    = allocZeroDevice<uint32_t>(std::max<size_t>(1u, static_cast<size_t>(e) * bvhTopK));
        d_bvh8SweptRanges = allocZeroDevice<uint2>(std::max<size_t>(1u, static_cast<size_t>(v) + e));

        uint32_t fScratchA = 1u, fScratchB = 1u, eScratchA = 1u, eScratchB = 1u;
        fcd_core_bvh8_scratch_counts(f, &fScratchA, &fScratchB);
        fcd_core_bvh8_scratch_counts(e, &eScratchA, &eScratchB);
        d_bvh8FaceScratchA = allocZeroDevice<BvhBounds>(fScratchA);
        d_bvh8FaceScratchB = allocZeroDevice<BvhBounds>(fScratchB);
        d_bvh8EdgeScratchA = allocZeroDevice<BvhBounds>(eScratchA);
        d_bvh8EdgeScratchB = allocZeroDevice<BvhBounds>(eScratchB);

        if (!d_bvh8FaceVerts || !d_bvh8EdgeVerts || !d_bvh8EdgeChildMaxIDs || !d_bvh8VertOrder ||
            !d_bvh8FaceNodes || !d_bvh8EdgeNodes ||
            !d_bvh8Pos4A || !d_bvh8Pos4B || !d_bvh8PredPos4 || !d_bvh8FastFlag ||
            !d_bvh8PrevVt || !d_bvh8PrevEe || !d_bvh8SweptRanges ||
            !d_bvh8FaceScratchA || !d_bvh8FaceScratchB ||
            !d_bvh8EdgeScratchA || !d_bvh8EdgeScratchB) return false;
        return resetBvh() && cudaOk(cudaStreamSynchronize(stream));
    }

    bool ensureSignedTransport() {
        if (signedTransport) return true;
        std::unique_ptr<SignedTransportCuda> built(new (std::nothrow) SignedTransportCuda);
        if (!built) return false;
#ifdef FCD_SPLIT
        const int bf = external ? 2 : 1;
        if (!built->init(mesh, d_bodyIds, bf)) return false;
#else
        if (!built->init(mesh, nullptr, 0)) return false;
#endif
        signedTransport = std::move(built);
        return true;
    }

    bool ensureSignedStInverse() {
        if (d_signedStInverse) return true;
        if (!stReady) return false;
        const uint32_t v = mesh.vertexCount, f = mesh.faceCount, e = mesh.edgeCount;
        std::vector<uint32_t> inv(static_cast<size_t>(v) + f + e);
        auto fillInv = [&](const uint32_t* d_perm, uint32_t n, size_t offset) -> bool {
            if (!st->stRemap || !d_perm) {
                for (uint32_t i = 0; i < n; ++i) inv[offset + i] = i;
                return true;
            }
            std::vector<uint32_t> perm(n);
            if (n > 0 && !cudaOk(cudaMemcpy(perm.data(), d_perm, n * sizeof(uint32_t), cudaMemcpyDeviceToHost)))
                return false;
            for (uint32_t i = 0; i < n; ++i) inv[offset + perm[i]] = i;
            return true;
        };
        if (!fillInv(st->d_remapVertPerm, v, 0) ||
            !fillInv(st->d_remapFacePerm, f, v) ||
            !fillInv(st->d_remapEdgePerm, e, static_cast<size_t>(v) + f))
            return false;
        d_signedStInverse = uploadDevice(inv);
        return d_signedStInverse != nullptr;
    }

    bool prepareBackend(FcdBackend backend) {
        if (backend == FCD_BACKEND_GRID_HASH || backend == FCD_BACKEND_MESHLET_KNN) return true;
        if (backend == FCD_BACKEND_SIGNED_TRANSPORT) {
            return ensureSignedTransport();
        }
        // The public enum also contains providers without a CUDA workspace.
        // Reject them even when ST-kNN has already been initialized.
        if (backend != FCD_BACKEND_ST_KNN && backend != FCD_BACKEND_BVH8) return false;
        const bool bvh = backend == FCD_BACKEND_BVH8;
        bool& ready = bvh ? bvhReady : stReady;
        if (ready) return true;
        try {
            ready = bvh ? initBvh() : initSt();
        } catch (const std::bad_alloc&) {
            ready = false;
        }
        if (!ready) {
            if (bvh) releaseBvh();
            else releaseSt();
        }
        return ready;
    }

    bool ensureGridHash() {
        if (gridReady) return true;
        try {
            gridReady = initGrid();
        } catch (const std::bad_alloc&) {
            gridReady = false;
        }
        if (!gridReady) {
            // Free a partial workspace so a retry starts clean, and clear the
            // allocation error so the next launch check does not report it.
            releaseGrid();
            if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void)cudaGetLastError();
        }
        return gridReady;
    }

    bool initGrid() {
        const uint32_t v = mesh.vertexCount;
        const uint32_t f = mesh.faceCount;
        const uint32_t e = mesh.edgeCount;
        const uint32_t gridBlocks = gridBuckets / 256u;
        gridFaceEntryCap = std::max<uint32_t>(f * 6u, 4096u);
        gridEdgeEntryCap = std::max<uint32_t>(e * 6u, 4096u);
        size_t edgeSortedCount = gridEdgeEntryCap;
#ifdef FCD_TEST_HOOKS
        // An impossible request after the earlier buffers succeed.
        if (g_failGridAlloc) edgeSortedCount = size_t(1) << 46;
#endif

        d_gridFaceBoxes     = allocZeroDevice<GridFaceRec>(std::max<size_t>(1, f));
        d_gridEdgeBoxes     = allocZeroDevice<GridEdgeRec>(std::max<size_t>(1, e));
        d_gridFaceCount     = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridEdgeCount     = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridFaceOffset    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridEdgeOffset    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridFaceCursor    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridEdgeCursor    = allocZeroDevice<uint32_t>(gridBuckets);
        d_gridFaceBlockSums = allocZeroDevice<uint32_t>(std::max<size_t>(1, gridBlocks));
        d_gridEdgeBlockSums = allocZeroDevice<uint32_t>(std::max<size_t>(1, gridBlocks));
        d_gridFaceSorted    = allocZeroDevice<GridFaceRec>(gridFaceEntryCap);
        d_gridEdgeSorted    = allocZeroDevice<GridEdgeRec>(edgeSortedCount);
        d_gridOverflowCnt   = allocZeroDevice<uint32_t>(4);
        d_gridFaceOverflow  = allocZeroDevice<GridFaceRec>(std::max<size_t>(1, f));
        d_gridEdgeOverflow  = allocZeroDevice<GridEdgeRec>(std::max<size_t>(1, e));
        d_gridPrevVt        = allocZeroDevice<uint4>(std::max<size_t>(1, v));
        d_gridPrevEe        = allocZeroDevice<uint4>(std::max<size_t>(1, e));

        // Rest-pose Morton query order for warp-coherent cell lookups.
        float minX = 1e30f, minY = 1e30f, minZ = 1e30f;
        float maxX = -1e30f, maxY = -1e30f, maxZ = -1e30f;
        for (uint32_t i = 0; i < v; ++i) {
            const float x = mesh.restPositions[i * 3 + 0];
            const float y = mesh.restPositions[i * 3 + 1];
            const float z = mesh.restPositions[i * 3 + 2];
            if (x < minX) minX = x; if (x > maxX) maxX = x;
            if (y < minY) minY = y; if (y > maxY) maxY = y;
            if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
        }
        const float invX = 1.0f / fmaxf(maxX - minX, 1e-6f);
        const float invY = 1.0f / fmaxf(maxY - minY, 1e-6f);
        const float invZ = 1.0f / fmaxf(maxZ - minZ, 1e-6f);
        auto expand10 = [](uint32_t x) -> uint32_t {
            x &= 0x3FFu;
            x = (x | (x << 16)) & 0x030000FFu;
            x = (x | (x << 8))  & 0x0300F00Fu;
            x = (x | (x << 4))  & 0x030C30C3u;
            x = (x | (x << 2))  & 0x09249249u;
            return x;
        };
        auto morton = [&](float x, float y, float z) -> uint32_t {
            const uint32_t ix = static_cast<uint32_t>(fminf(fmaxf((x - minX) * invX, 0.0f), 1.0f) * 1023.0f);
            const uint32_t iy = static_cast<uint32_t>(fminf(fmaxf((y - minY) * invY, 0.0f), 1.0f) * 1023.0f);
            const uint32_t iz = static_cast<uint32_t>(fminf(fmaxf((z - minZ) * invZ, 0.0f), 1.0f) * 1023.0f);
            return expand10(ix) | (expand10(iy) << 1) | (expand10(iz) << 2);
        };
        std::vector<std::pair<uint32_t, uint32_t>> vKeys(v);
        for (uint32_t i = 0; i < v; ++i) {
            vKeys[i] = { morton(mesh.restPositions[i * 3], mesh.restPositions[i * 3 + 1], mesh.restPositions[i * 3 + 2]), i };
        }
        std::sort(vKeys.begin(), vKeys.end());
        std::vector<uint32_t> hVertOrder(v);
        for (uint32_t i = 0; i < v; ++i) hVertOrder[i] = vKeys[i].second;
        d_gridVertOrder = uploadDevice(hVertOrder);

        std::vector<std::pair<uint32_t, uint32_t>> eKeys(e);
        for (uint32_t i = 0; i < e; ++i) {
            const uint32_t a = mesh.edges[i * 2 + 0], b = mesh.edges[i * 2 + 1];
            const float mx = 0.5f * (mesh.restPositions[a * 3 + 0] + mesh.restPositions[b * 3 + 0]);
            const float my = 0.5f * (mesh.restPositions[a * 3 + 1] + mesh.restPositions[b * 3 + 1]);
            const float mz = 0.5f * (mesh.restPositions[a * 3 + 2] + mesh.restPositions[b * 3 + 2]);
            eKeys[i] = { morton(mx, my, mz), i };
        }
        std::sort(eKeys.begin(), eKeys.end());
        std::vector<uint32_t> hEdgeOrder(e);
        for (uint32_t i = 0; i < e; ++i) hEdgeOrder[i] = eKeys[i].second;
        d_gridEdgeOrder = uploadDevice(hEdgeOrder);

        if (!d_gridFaceBoxes || !d_gridEdgeBoxes || !d_gridFaceCount || !d_gridEdgeCount ||
            !d_gridFaceOffset || !d_gridEdgeOffset || !d_gridFaceCursor || !d_gridEdgeCursor ||
            !d_gridFaceBlockSums || !d_gridEdgeBlockSums || !d_gridFaceSorted || !d_gridEdgeSorted ||
            !d_gridOverflowCnt || !d_gridFaceOverflow || !d_gridEdgeOverflow ||
            !d_gridVertOrder || !d_gridEdgeOrder || !d_gridPrevVt || !d_gridPrevEe) {
            return false;
        }
        if (!cudaOk(cudaMemsetAsync(d_gridPrevVt, 0xFF, std::max<size_t>(1, v) * sizeof(uint4), stream))) return false;
        if (!cudaOk(cudaMemsetAsync(d_gridPrevEe, 0xFF, std::max<size_t>(1, e) * sizeof(uint4), stream))) return false;
        return cudaOk(cudaStreamSynchronize(stream));
    }

    void setBackend(FcdBackend backend) {
        const bool changed = (config.backend != backend);
        config.backend = backend;
        ScopedCudaDevice guard(deviceId);
        // The C setter returns void. Surface initialization failure at detect and
        // allow a later setBackend to retry without disturbing other backends.
        backendReady = guard.ok && prepareBackend(backend);
        if (!backendReady) return;
        if (backend == FCD_BACKEND_GRID_HASH) {
            if (!gridReady) {
                (void)ensureGridHash();
            } else if (changed && d_gridPrevVt && d_gridPrevEe) {
                (void)cudaMemsetAsync(d_gridPrevVt, 0xFF, std::max<size_t>(1, static_cast<size_t>(mesh.vertexCount)) * sizeof(uint4), stream);
                (void)cudaMemsetAsync(d_gridPrevEe, 0xFF, std::max<size_t>(1, static_cast<size_t>(mesh.edgeCount)) * sizeof(uint4), stream);
                (void)cudaStreamSynchronize(stream);
            }
        }
        if (backend == FCD_BACKEND_MESHLET_KNN) {
            const bool wantSpatial = config.meshlet_high_recall == FCD_MESHLET_HIGH_RECALL_SPATIAL;
            const bool wantHigh = config.meshlet_high_recall != 0u;
            if (!meshletKnn || meshletKnn->builtHighRecall != wantHigh || meshletKnn->builtSpatial != wantSpatial) {
                if (meshletKnn) {
                    (void)cudaStreamSynchronize(stream);
                }
                meshletKnn = makeMeshlet(config.query_radius, wantHigh, wantSpatial, stream);
                if (meshletKnn && !meshletKnn->valid) {
                    meshletKnn.reset();
                } else if (meshletKnn) {
                    (void)cudaStreamSynchronize(stream);
                }
            } else if (changed) {
                if (cudaOk(meshletKnn->reset(stream))) {
                    (void)cudaStreamSynchronize(stream);
                }
            }
        }
    }

    bool reset() {
        ScopedCudaDevice guard(deviceId);
        if (!guard.ok) return false;
        bool ok = true;
        if (standalone) {
            ok = cudaOk(cudaMemsetAsync(standalone->d_counts, 0, 2 * sizeof(uint32_t), stream));
            standalone->h_counts[0] = standalone->h_counts[1] = 0u;
        }
        if (stReady) ok = resetSt() && ok;
        if (bvhReady) ok = resetBvh() && ok;
        if (d_gridPrevVt && d_gridPrevEe) {
            ok = cudaOk(cudaMemsetAsync(d_gridPrevVt, 0xFF, std::max<size_t>(1, static_cast<size_t>(mesh.vertexCount)) * sizeof(uint4), stream)) && ok;
            ok = cudaOk(cudaMemsetAsync(d_gridPrevEe, 0xFF, std::max<size_t>(1, static_cast<size_t>(mesh.edgeCount)) * sizeof(uint4), stream)) && ok;
        }
        if (meshletKnn) {
            ok = cudaOk(meshletKnn->reset(stream)) && ok;
        }
        if (signedTransport) {
            ok = cudaOk(signedTransport->reset(stream)) && ok;
        }
        ok = cudaOk(cudaStreamSynchronize(stream)) && ok;
        stHashStateMayBeSet = false;
        lastStRadius = 0.0f;
        foundVt = 0u;
        foundEe = 0u;
        stepCounter = 0u;
        stDetectCount = 0u;
        bvhDetectCount = 0u;
        lastBvhDetectStep = 0u;
        lastBvhEvalStep = 0u;
        lastBvhRadius = 0.0f;
        lastBvhHighMode = false;
        for (int i = 0; i < 5; ++i) lastBvhOutPtrs[i] = nullptr;
        lastBvhMaxVt = 0u;
        lastBvhMaxEe = 0u;
        return ok;
    }

    int32_t encodeDetect(
        const float* d_pos,
        float queryRadius,
        uint32_t* d_vtV,
        uint32_t* d_vtF,
        uint32_t* d_ee0,
        uint32_t* d_ee1,
        uint32_t* d_counters,
        uint32_t overrideMaxVt,
        uint32_t overrideMaxEe,
        cudaStream_t targetStream
    ) {
        ScopedCudaDevice guard(deviceId);
        if (!guard.ok || !backendReady) return -1;
        const float qR = (queryRadius > 0.0f) ? queryRadius : config.query_radius;
        const uint32_t maxVt = (overrideMaxVt > 0u) ? overrideMaxVt : maxVtPairs;
        const uint32_t maxEe = (overrideMaxEe > 0u) ? overrideMaxEe : maxEePairs;

        if (config.backend == FCD_BACKEND_SIGNED_TRANSPORT) {
            if (!ensureSignedTransport()) return -1;
            ++stepCounter;
            const cudaError_t err = signedTransport->encodeStandalone(
                targetStream, d_pos, qR, d_vtV, d_vtF, d_ee0, d_ee1,
                d_counters, maxVt, maxEe, false, signedTopK);
            return cudaOk(err) ? 1 : -1;
        }

        if (config.backend == FCD_BACKEND_BVH8) {
            const uint32_t stride = std::max<uint32_t>(1u, config.bvh_stride);
            const bool highMode = bvhHighRecall && (stride > 1u);
            if (highMode != lastBvhHighMode) {
                bvhDetectCount = 0u;
                lastBvhHighMode = highMode;
            }
            const void* curOutPtrs[5] = { d_vtV, d_vtF, d_ee0, d_ee1, d_counters };
            bool outChanged = (maxVt > lastBvhMaxVt) || (maxEe > lastBvhMaxEe);
            for (int i = 0; i < 5; ++i) {
                if (lastBvhOutPtrs[i] != curOutPtrs[i]) outChanged = true;
                lastBvhOutPtrs[i] = curOutPtrs[i];
            }
            if (highMode && outChanged) {
                bvhDetectCount = 0u;
            }
            lastBvhMaxVt = maxVt;
            lastBvhMaxEe = maxEe;

            const uint32_t step = stepCounter;
            uint32_t bvhPingIdx = 0u;
            int32_t runCflPass = 0;
            int32_t isOddCflStep = 0;
            if (highMode) {
                fcd_core_prepare_bvh8_high_step(
                    &stepCounter, &bvhDetectCount, &lastBvhDetectStep, &lastBvhEvalStep, &lastBvhRadius,
                    stride, qR, maxVt, maxEe,
                    &bvh8FaceU, &bvh8EdgeU, &bvhPingIdx, &runCflPass, &isOddCflStep
                );
            } else {
                if ((step % stride) == 0u && bvhDetectCount > 0u && step - lastBvhDetectStep != stride) {
                    bvhDetectCount = 0u;
                }
                if (!fcd_core_prepare_bvh8_step(
                        &stepCounter, &bvhDetectCount, config.bvh_stride, qR, maxVt, maxEe,
                        &bvh8FaceU, &bvh8EdgeU, &bvhPingIdx, &runCflPass)) {
                    return 0;
                }
                lastBvhDetectStep = step;
                lastBvhEvalStep = step;
                lastBvhRadius = qR;
            }
            const bool bvhPing = (bvhPingIdx == 0u);
            float4* curPos4 = bvhPing ? d_bvh8Pos4A : d_bvh8Pos4B;
            const float4* prevPos4 = bvhPing ? d_bvh8Pos4B : d_bvh8Pos4A;

            const cudaError_t err = launchBvh8(
                bvh8FaceU, bvh8EdgeU, bvhTopK,
                d_pos, prevPos4, curPos4, d_bvh8PredPos4, d_bvh8FastFlag, d_bvh8VertOrder,
                d_bvh8FaceVerts, d_bvh8EdgeVerts, d_bvh8EdgeChildMaxIDs, deviceMesh->d_vertAdj8, deviceMesh->ringMore,
                d_bvh8FaceNodes, d_bvh8EdgeNodes,
                d_bvh8FaceScratchA, d_bvh8FaceScratchB,
                d_bvh8EdgeScratchA, d_bvh8EdgeScratchB,
                d_counters, d_vtV, d_vtF, d_ee0, d_ee1,
                d_bvh8PrevVt, d_bvh8PrevEe, d_bvh8SweptRanges,
                targetStream,
                runCflPass != 0,
                highMode,
                isOddCflStep != 0
            );
            return cudaOk(err) ? 1 : -1;
        }

        if (config.backend == FCD_BACKEND_MESHLET_KNN) {
            const bool wantSpatial = config.meshlet_high_recall == FCD_MESHLET_HIGH_RECALL_SPATIAL;
            const bool wantHigh = config.meshlet_high_recall != 0u;
            const bool needsRebuild = !meshletKnn
                || meshletKnn->builtHighRecall != wantHigh
                || meshletKnn->builtSpatial != wantSpatial
                || qR > meshletKnn->builtRadius * 1.5f
                || qR < meshletKnn->builtRadius * 0.67f;
            if (needsRebuild) {
                // Rebuilding allocates/uploads on the host and is illegal during CUDA Graph capture.
                cudaStreamCaptureStatus capStatus = cudaStreamCaptureStatusNone;
                if (!cudaOk(cudaStreamIsCapturing(targetStream, &capStatus))
                    || capStatus != cudaStreamCaptureStatusNone) {
                    return -1;
                }
                if (meshletKnn) {
                    if (!cudaOk(cudaStreamSynchronize(targetStream))) return -1;
                }
                meshletKnn = makeMeshlet(qR, wantHigh, wantSpatial, targetStream);
                if (!meshletKnn || !meshletKnn->valid) {
                    meshletKnn.reset();
                    return -1;
                }
            } else if (std::fabs(qR - meshletKnn->lastRadius) > 1e-6f * std::max(meshletKnn->builtRadius, 1e-6f)
                       && meshletKnn->stepIndex() > 0u) {
                // Query radius changed within [0.67x, 1.5x] of builtRadius: restart temporal reuse
                // asynchronously on targetStream (CUDA Graph capturable) so newly in-range pairs
                // are not missed until the next periodic discovery stride.
                if (!cudaOk(meshletKnn->reset(targetStream))) return -1;
            }
            ++stepCounter;
            const cudaError_t err = meshletKnn->encodeDetect(
                d_pos, qR, d_vtV, d_vtF, d_ee0, d_ee1, d_counters, maxVt, maxEe, targetStream
            );
            return cudaOk(err) ? 1 : -1;
        }

        if (config.backend == FCD_BACKEND_GRID_HASH) {
            if (!gridReady && !ensureGridHash()) return -1;
            ++stepCounter;
            GridHashCudaParams gridU{};
            gridU.vertexCount    = mesh.vertexCount;
            gridU.faceCount      = mesh.faceCount;
            gridU.edgeCount      = mesh.edgeCount;
            gridU.maxVtPairs     = maxVt;
            gridU.maxEePairs     = maxEe;
            gridU.hashBuckets    = gridBuckets;
            gridU.hashMask       = gridBuckets - 1u;
            gridU.numBlocks      = gridBuckets / 256u;
            const float maxHEF   = 0.75f * mesh.avgEdgeLen;
            const float maxHEE   = 0.65f * mesh.avgEdgeLen;
            const float cellF    = qR + maxHEF;
            const float cellE    = qR + 2.0f * maxHEE;
            gridU.invCellF       = 1.0f / cellF;
            gridU.invCellE       = 1.0f / cellE;
            gridU.queryRadiusSq  = qR * qR;
            gridU.queryRadius    = qR;
            gridU.faceEntryCap   = gridFaceEntryCap;
            gridU.edgeEntryCap   = gridEdgeEntryCap;
            gridU.maxHalfExtentF = maxHEF;
            gridU.maxHalfExtentE = maxHEE;
            gridU.cellSizeF      = cellF;
            gridU.cellSizeE      = cellE;
            gridU.pad0           = 0u;
            gridU.pad1           = 0u;

            const cudaError_t err = launchGridHash(
                gridU,
                d_pos, deviceMesh->d_faces, deviceMesh->d_edges, deviceMesh->d_vertAdj8, deviceMesh->ringMore,
                d_gridFaceBoxes, d_gridEdgeBoxes,
                d_gridFaceCount, d_gridEdgeCount,
                d_gridFaceOffset, d_gridEdgeOffset,
                d_gridFaceCursor, d_gridEdgeCursor,
                d_gridFaceBlockSums, d_gridEdgeBlockSums,
                d_gridFaceSorted, d_gridEdgeSorted,
                d_gridOverflowCnt, d_gridFaceOverflow, d_gridEdgeOverflow,
                d_gridVertOrder, d_gridEdgeOrder, d_gridPrevVt, d_gridPrevEe,
                d_counters, d_vtV, d_vtF, d_ee0, d_ee1,
                targetStream
            );
            return cudaOk(err) ? 1 : -1;
        }

        // ST-kNN backend
        ++stepCounter;
        StCudaParams stU{};
#ifdef FCD_SPLIT
        stU.bodyIds = d_bodyIds;
        stU.external = external;
#endif
        uint32_t pingIdx = 0u;
        int32_t cflCheckInt = 0;
        fcd_core_prepare_st_step(
            &stDetectCount, config.hash_stride,
            mesh.vertexCount, mesh.faceCount, mesh.edgeCount, hashBuckets,
            qR, mesh.avgEdgeLen, maxVt, maxEe,
            &stU, &pingIdx, &cflCheckInt
        );
        fcd_core_track_st_radius(&lastStRadius, &stU, &cflCheckInt);
        const bool signedFast = (stDiscovery == 1);
        const bool signedExact = (stDiscovery == 2);
        const bool signedAny = signedFast || signedExact;
        const bool scheduled = (stU.doHash & FCD_ST_DO_HASH_MASK) != 0u;
        const bool doHashActive = scheduled && !signedAny;
        if (signedAny) stU.doHash &= ~FCD_ST_DO_HASH_MASK;
        const bool cflCheck = (cflCheckInt != 0) && !signedExact;
        uint32_t forgetBuild = 0u;
        if (doHashActive || (cflCheck && !signedAny)) {
            stHashStateMayBeSet = true;
        } else if (stHashStateMayBeSet) {
            forgetBuild = 1u;
            stHashStateMayBeSet = false;
        }
        if (stFastBudget) {
            stU.doHash |= FCD_ST_FLAG_FAST_BUDGET;
        }
        if (signedExact) {
            stU.doHash |= FCD_ST_FLAG_NO_EMIT;
        }
        assert(stU.hashBuckets == hashBuckets && (hashBuckets & 3u) == 0u);
        assert(((stU.doHash & FCD_ST_FLAG_FAST_BUDGET) != 0u) == stFastBudget);
        const bool ping = (pingIdx == 0u);
        const uint32_t* vtIn     = ping ? d_vtCandA : d_vtCandB;
        uint32_t*       vtOut    = ping ? d_vtCandB : d_vtCandA;
        const uint32_t* eeIn     = ping ? d_eeCandA : d_eeCandB;
        uint32_t*       eeOut    = ping ? d_eeCandB : d_eeCandA;
        uint32_t*       vtRevIn  = ping ? d_vtRevA : d_vtRevB;
        uint32_t*       vtRevOut = ping ? d_vtRevB : d_vtRevA;
        uint32_t*       eeRevIn  = ping ? d_eeRevA : d_eeRevB;
        uint32_t*       eeRevOut = ping ? d_eeRevB : d_eeRevA;

        const uint4* stAdjPtr = st->canCompactVertAdj8 ? st->d_vertAdj8Compact
                                : st->stRemap ? st->d_remapVertAdj : deviceMesh->d_vertAdj8;
        StRemapBuffers remap;
        if (st->stRemap) {
            remap.vertPerm = st->d_remapVertPerm;
            remap.facePerm = st->d_remapFacePerm;
            remap.edgePerm = st->d_remapEdgePerm;
            remap.pos = d_remapPos;
        }

        bool runCflInStKnn = cflCheck;
        if (signedFast && (scheduled || cflCheck)) {
            if (!ensureSignedTransport() || !ensureSignedStInverse()) return -1;
            int motionSlot = -1;
            if (!scheduled && cflCheck) {
                const cudaError_t cflErr = launchStCflCheck(
                    stU, d_pos, d_stPrevPos4, d_stDoHashFlag, d_counters, d_stLongState, remap, targetStream);
                if (!cudaOk(cflErr)) return -1;
                motionSlot = static_cast<int>(stU.detectCount & 1u);
                runCflInStKnn = false;
            }
            const cudaError_t sErr = signedTransport->encodeFastDiscovery(
                targetStream, d_pos, qR, d_counters, d_stDoHashFlag, motionSlot,
                vtRevIn, eeRevIn, d_stPrevPos4, d_signedStInverse, CAND_STRIDE);
            if (!cudaOk(sErr)) return -1;
            forgetBuild = scheduled ? 2u : 1u;
            stHashStateMayBeSet = false;
        }

        const cudaError_t err = launchStKnn(
            stU, runCflInStKnn, forgetBuild, st->canCompactVertAdj8, deviceMesh->ringMore, stFastBudget, st->canHaveFullFan,
            d_pos, d_stPrevPos4, d_stDoHashFlag,
            d_stLongState, d_stLongEdgeQueue,
            st->stRemap ? st->d_remapFaces : deviceMesh->d_faces,
            st->stRemap ? st->d_remapEdges : deviceMesh->d_edges,
            st->d_vertGraph8, stAdjPtr, st->d_faceAdj4, st->d_faceEdges, st->d_edgeAdj8, st->d_vertFace2,
            d_faceHashCount, d_faceHashSlots,
            d_stFaceGeo, d_stEdgeGeo,
            vtIn, vtOut, eeIn, eeOut,
            vtRevIn, vtRevOut, eeRevIn, eeRevOut,
            d_counters, d_vtV, d_vtF, d_ee0, d_ee1,
            remap, targetStream
        );
        if (!cudaOk(err)) return -1;
        if (signedExact) {
            if (!ensureSignedTransport() || !ensureSignedStInverse()) return -1;
            const cudaError_t eErr = signedTransport->encodeExactDiscovery(
                targetStream, d_pos, qR, d_vtV, d_vtF, d_ee0, d_ee1,
                d_counters, maxVt, maxEe, false,
                vtOut, eeOut, d_signedStInverse, st->stRemap,
                st->d_remapFacePerm, st->d_remapEdgePerm, CAND_STRIDE);
            return cudaOk(eErr) ? 1 : -1;
        }
        return 1;
    }

    int32_t detectRaw(
        const float* positionsPtr,
        float queryRadius,
        uint32_t* outVtV,
        uint32_t* outVtF,
        uint32_t* outEe0,
        uint32_t* outEe1,
        FcdDetectStats* outStats
    ) {
        foundVt = 0u;
        foundEe = 0u;
        ScopedCudaDevice guard(deviceId);
        if (!guard.ok || !backendReady) return -1;
        if (!standalone) {
            // Publish only a complete allocation. An OOM leaves encode and retry usable.
            std::unique_ptr<StandaloneBuffers> fresh(new (std::nothrow) StandaloneBuffers);
            if (!fresh) return -1;
            if (!fresh->init(mesh.vertexCount, maxVtPairs, maxEePairs)) {
                // The launch wrappers use cudaGetLastError. Do not report a handled
                // allocation failure as a launch failure on the next encode.
                if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void)cudaGetLastError();
                return -1;
            }
            standalone = std::move(fresh);
        }
        auto& io = *standalone;
        const size_t posBytes = static_cast<size_t>(mesh.vertexCount) * 3u * sizeof(float);
        const bool willSkip = (config.backend == FCD_BACKEND_BVH8)
                           && !(bvhHighRecall && config.bvh_stride > 1u)
                           && (fcd_core_will_skip_bvh8_step(stepCounter, config.bvh_stride) != 0);

        double gpuMs = 0.0;
        if (!willSkip) {
            std::memcpy(io.h_pos, positionsPtr, posBytes);
            if (!cudaOk(cudaMemcpyAsync(io.d_pos, io.h_pos, posBytes, cudaMemcpyHostToDevice, stream))) {
                return -1;
            }
            cudaEventRecord(io.evStart, stream);
            const int32_t encoded = encodeDetect(
                io.d_pos, queryRadius,
                io.d_vtV, io.d_vtF,
                io.d_ee0, io.d_ee1,
                io.d_counts,
                0u, 0u, stream
            );
            if (encoded < 0) return -1;
            cudaEventRecord(io.evStop, stream);
            cudaMemcpyAsync(io.h_counts, io.d_counts, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            if (!cudaOk(cudaStreamSynchronize(stream))) return -1;

            float elapsedMs = 0.0f;
            cudaEventElapsedTime(&elapsedMs, io.evStart, io.evStop);
            gpuMs = static_cast<double>(elapsedMs);
        } else {
            // Skipped amortized BVH8 step: advance stepCounter, bill 0.0 ms, reuse cached pairs.
            ++stepCounter;
            gpuMs = 0.0;
        }

        foundVt = io.h_counts[0];
        foundEe = io.h_counts[1];
        const uint32_t vtCnt = std::min(io.h_counts[0], maxVtPairs);
        const uint32_t eeCnt = std::min(io.h_counts[1], maxEePairs);

        if (outVtV && outVtF && vtCnt > 0u) {
            cudaMemcpyAsync(outVtV, io.d_vtV, vtCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(outVtF, io.d_vtF, vtCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        }
        if (outEe0 && outEe1 && eeCnt > 0u) {
            cudaMemcpyAsync(outEe0, io.d_ee0, eeCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(outEe1, io.d_ee1, eeCnt * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        }
        if ((outVtV && outVtF && vtCnt > 0u) || (outEe0 && outEe1 && eeCnt > 0u)) {
            if (!cudaOk(cudaStreamSynchronize(stream))) return -1;
        }

        if (outStats) {
            outStats->vt_count = vtCnt;
            outStats->ee_count = eeCnt;
            outStats->gpu_ms = gpuMs;
        }
        return 0;
    }
};

} // namespace fcd

#ifdef FCD_SPLIT
#include "split_factory.cuh"
#else
struct FcdDetector {
    std::unique_ptr<fcd::FastCollisionCudaEngine> engine;
    std::unique_ptr<fcd::DirectedVtCudaEngine> directed;
};

extern "C" {

FCD_API void fcd_default_config(FcdBackend backend, float query_radius, FcdConfig* out_config) {
    if (!out_config) return;
    out_config->backend = backend;
    out_config->query_radius = fcd_core_resolve_query_radius(query_radius);
    out_config->max_vt_pairs = 0u;
    out_config->max_ee_pairs = 0u;
    out_config->hash_stride = 2u;
    out_config->bvh_stride = 1u;
    out_config->meshlet_high_recall = 0u;
}

FCD_API FcdDetector* fcd_create(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const FcdConfig* config
) {
    if (!rest_positions || !faces || vertex_count == 0u || face_count == 0u) return nullptr;
    // The engine builds its CollisionMesh first; a face index past the vertex arrays would
    // write past vertFace2 and read past restPositions there.
    if (!fcd::CollisionMesh::facesAreInRange(faces, face_count, vertex_count)) return nullptr;
    // A NaN or infinite rest position has no place in the rest-pose orderings built next.
    if (!fcd::CollisionMesh::positionsAreFinite(rest_positions, vertex_count)) return nullptr;
    FcdConfig cfg{};
    if (config) {
        cfg = *config;
    } else {
        fcd_default_config(FCD_BACKEND_ST_KNN, 0.0075f, &cfg);
    }
    try {
        auto mesh = std::make_shared<fcd::CollisionMesh>(rest_positions, vertex_count, faces, face_count);
        auto eng = std::make_unique<fcd::FastCollisionCudaEngine>(std::move(mesh), cfg);
        if (!eng->valid) return nullptr;
        return new FcdDetector{std::move(eng), nullptr};
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

FCD_API FcdDetector* fcd_create_directed_vt(
    const float* rest_target_xyz,
    uint32_t target_vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const float* rest_query_xyz,
    uint32_t query_count,
    uint32_t world_count,
    const FcdConfig* config
) {
    if (!rest_target_xyz || !faces || !rest_query_xyz ||
        target_vertex_count == 0u || face_count == 0u || query_count == 0u || world_count == 0u) {
        return nullptr;
    }
    if (!fcd::CollisionMesh::facesAreInRange(faces, face_count, target_vertex_count)) return nullptr;
    if (!fcd::CollisionMesh::positionsAreFinite(rest_target_xyz, target_vertex_count)) return nullptr;
    if (!fcd::CollisionMesh::positionsAreFinite(rest_query_xyz, query_count)) return nullptr;
    FcdConfig cfg{};
    if (config) {
        cfg = *config;
    } else {
        fcd_default_config(FCD_BACKEND_BVH8, 0.0075f, &cfg);
    }
    try {
        auto dir = std::make_unique<fcd::DirectedVtCudaEngine>(
            rest_target_xyz, target_vertex_count, faces, face_count,
            rest_query_xyz, query_count, world_count, cfg
        );
        if (!dir->valid) return nullptr;
        return new FcdDetector{nullptr, std::move(dir)};
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

FCD_API FcdDetector* fcd_cuda_clone(const FcdDetector* source) {
    if (!source || !source->engine) return nullptr;
    const auto& src = *source->engine;
    int current = -1;
    if (!src.backendReady || src.config.backend != FCD_BACKEND_ST_KNN || !src.stReady ||
        cudaGetDevice(&current) != cudaSuccess || current != src.deviceId) return nullptr;
    try {
        auto eng = std::make_unique<fcd::FastCollisionCudaEngine>(src.meshOwner, src.config, &src);
        if (!eng->valid) return nullptr;
        return new FcdDetector{std::move(eng), nullptr};
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

FCD_API void fcd_destroy(FcdDetector* det) {
    delete det;
}

FCD_API void fcd_set_backend(FcdDetector* det, FcdBackend backend) {
    if (!det) return;
    if (det->engine) {
        det->engine->setBackend(backend);
    } else if (det->directed) {
        det->directed->setBackend(backend);
    }
}

FCD_API void fcd_set_fast_budget(FcdDetector* det, int enabled) {
    if (!det || !det->engine) return;
    det->engine->stFastBudget = (enabled != 0);
}

FCD_API void fcd_set_bvh_high_recall(FcdDetector* det, int enabled) {
    if (!det || !det->engine) return;
    det->engine->bvhHighRecall = (enabled != 0);
}

FCD_API int32_t fcd_set_signed_transport_reuse(FcdDetector* det, int32_t enabled) {
    if (!det || !det->engine) return -1;
    auto& e = *det->engine;
    if (e.config.backend != FCD_BACKEND_SIGNED_TRANSPORT) return -1;
    fcd::ScopedCudaDevice guard(e.deviceId);
    if (!guard.ok || !e.ensureSignedTransport()) return -1;
    return e.signedTransport->setReuse(enabled != 0, e.stream) ? 0 : -1;
}

FCD_API int32_t fcd_set_st_signed_discovery(FcdDetector* det, int32_t mode) {
    if (!det || !det->engine || mode < 0 || mode > 2) return -1;
    auto& e = *det->engine;
    if (e.config.backend != FCD_BACKEND_ST_KNN) return -1;
    fcd::ScopedCudaDevice guard(e.deviceId);
    if (!guard.ok) return -1;
    if (mode != 0 && (!e.ensureSignedTransport() || !e.ensureSignedStInverse())) return -1;
    if (e.stDiscovery != mode) {
        e.lastStRadius = 0.0f;
        e.stDiscovery = mode;
    }
    return 0;
}

FCD_API int32_t fcd_set_top_k(FcdDetector* det, int32_t topK) {
    if (!det || !det->engine || (topK != 4 && topK != 8)) return -1;
    auto& e = *det->engine;
    const uint32_t k = static_cast<uint32_t>(topK);
    if (e.config.backend == FCD_BACKEND_ST_KNN) {
        return (k == fcd::CAND_STRIDE) ? 0 : -1;
    }
    if (e.config.backend != FCD_BACKEND_SIGNED_TRANSPORT) {
        return (k == 4u) ? 0 : -1;
    }
    e.signedTopK = k;
    const uint32_t resolvedK = std::max(k, fcd_core_resolve_bvh_top_k(e.config.bvh_stride, 0u));
    e.maxVtPairs = fcd_core_resolve_max_pairs(e.mesh.vertexCount, e.config.max_vt_pairs, resolvedK);
    e.maxEePairs = fcd_core_resolve_max_pairs(e.mesh.edgeCount, e.config.max_ee_pairs, resolvedK);
    e.standalone.reset();
    if (e.signedTransport) (void)e.signedTransport->reset(e.stream);
    return 0;
}

FCD_API void fcd_reset(FcdDetector* det) {
    if (!det) return;
    if (det->engine) {
        det->engine->reset();
    } else if (det->directed) {
        det->directed->reset();
    }
}

FCD_API void fcd_get_pair_capacity(const FcdDetector* det, uint32_t* out_max_vt, uint32_t* out_max_ee) {
    if (det && det->engine) {
        if (out_max_vt) *out_max_vt = det->engine->maxVtPairs;
        if (out_max_ee) *out_max_ee = det->engine->maxEePairs;
    } else if (det && det->directed) {
        if (out_max_vt) *out_max_vt = det->directed->maxVtPairs;
        if (out_max_ee) *out_max_ee = 0u;
    } else {
        if (out_max_vt) *out_max_vt = 0u;
        if (out_max_ee) *out_max_ee = 0u;
    }
}

FCD_API void fcd_get_found_counts(const FcdDetector* det, uint32_t* out_found_vt, uint32_t* out_found_ee) {
    if (det && det->engine) {
        if (out_found_vt) *out_found_vt = det->engine->foundVt;
        if (out_found_ee) *out_found_ee = det->engine->foundEe;
    } else if (det && det->directed) {
        if (out_found_vt) *out_found_vt = det->directed->foundVt;
        if (out_found_ee) *out_found_ee = 0u;
    } else {
        if (out_found_vt) *out_found_vt = 0u;
        if (out_found_ee) *out_found_ee = 0u;
    }
}

FCD_API uint32_t fcd_edge_count(const FcdDetector* det) {
    if (!det || !det->engine) return 0u;
    return det->engine->mesh.edgeCount;
}

FCD_API void fcd_get_edges(const FcdDetector* det, uint32_t* out_edges) {
    if (!det || !det->engine || !out_edges) return;
    const auto& edges = det->engine->mesh.edges;
    if (!edges.empty()) {
        std::memcpy(out_edges, edges.data(), edges.size() * sizeof(uint32_t));
    }
}

FCD_API int32_t fcd_detect(
    FcdDetector* det,
    const float* positions,
    float query_radius,
    uint32_t* out_vt_v,
    uint32_t* out_vt_f,
    uint32_t* out_ee_0,
    uint32_t* out_ee_1,
    FcdDetectStats* out_stats
) {
    if (!det || !det->engine || !positions) return -1;
    return det->engine->detectRaw(positions, query_radius, out_vt_v, out_vt_f, out_ee_0, out_ee_1, out_stats);
}

FCD_API int32_t fcd_detect_directed_vt(
    FcdDetector* det,
    const float* target_xyz,
    const float* query_xyz,
    float query_radius,
    uint32_t* out_vt_q,
    uint32_t* out_vt_f,
    FcdDetectStats* out_stats
) {
    if (!det || !det->directed || !target_xyz || !query_xyz) return -1;
    return det->directed->detectRaw(target_xyz, query_xyz, query_radius, out_vt_q, out_vt_f, out_stats);
}

FCD_API int32_t fcd_set_directed_groups(
    FcdDetector* det,
    const uint32_t* query_group_ids,
    const uint32_t* face_group_ids
) {
    if (!det || !det->directed) return -1;
    return det->directed->setGroups(query_group_ids, face_group_ids);
}

FCD_API int32_t fcd_cuda_encode_detect(
    FcdDetector* det,
    const float* d_positions,
    float query_radius,
    uint32_t* d_vt_v,
    uint32_t* d_vt_f,
    uint32_t* d_ee_0,
    uint32_t* d_ee_1,
    uint32_t* d_counters,
    uint32_t override_max_vt,
    uint32_t override_max_ee,
    cudaStream_t stream
) {
    if (!det || !det->engine || !d_positions || !d_vt_v || !d_vt_f || !d_ee_0 || !d_ee_1 || !d_counters) {
        return -1;
    }
    return det->engine->encodeDetect(
        d_positions, query_radius, d_vt_v, d_vt_f, d_ee_0, d_ee_1,
        d_counters, override_max_vt, override_max_ee, stream
    );
}

FCD_API int32_t fcd_cuda_encode_directed_vt(
    FcdDetector* det,
    const float* d_target_xyz,
    const float* d_query_xyz,
    const uint8_t* d_active_queries,
    float query_radius,
    uint32_t* d_vt_q,
    uint32_t* d_vt_f,
    uint32_t* d_counters,
    uint32_t override_max_vt,
    cudaStream_t stream
) {
    if (!det || !det->directed || !d_target_xyz || !d_query_xyz || !d_vt_q || !d_vt_f || !d_counters) {
        return -1;
    }
    return det->directed->encodeDetect(
        d_target_xyz, d_query_xyz, d_active_queries, query_radius,
        d_vt_q, d_vt_f, d_counters, override_max_vt, stream
    );
}

FCD_API int32_t fcd_cuda_encode_directed_vt_nearest(
    FcdDetector* det,
    const float* d_target_xyz,
    const float* d_query_xyz,
    const uint8_t* d_active_queries,
    float query_radius,
    int32_t* d_nearest_face,
    float* d_nearest_dist2,
    cudaStream_t stream
) {
    if (!det || !det->directed || !d_target_xyz || !d_query_xyz || !d_nearest_face) {
        return -1;
    }
    return det->directed->encodeDetectNearest(
        d_target_xyz, d_query_xyz, d_active_queries, query_radius,
        d_nearest_face, d_nearest_dist2, stream
    );
}

FCD_API int32_t fcd_cuda_device_name(char* out_name, size_t max_len) {
    if (!out_name || max_len == 0) return -1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return -1;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return -1;
    std::snprintf(out_name, max_len, "%s", prop.name);
    return 0;
}

FCD_API int32_t fcd_cuda_set_device(int32_t device_id) {
    return (cudaSetDevice(device_id) == cudaSuccess) ? 0 : -1;
}

#ifdef FCD_TEST_HOOKS
// Test builds only; the .def file lists the public API alone.
#if defined(_WIN32)
#define FCD_TEST_API __declspec(dllexport)
#else
#define FCD_TEST_API FCD_API
#endif

// Seed the two EE histories for a single isolated K=8 propagation search.
// This hook is available only to the native test executable.
FCD_TEST_API int32_t fcd_test_seed_ee_history(
    FcdDetector* det, const uint32_t* prev, const uint32_t* older, uint32_t count
) {
    if (!det || !det->engine || !prev || !older) return -1;
    auto& e = *det->engine;
    if (!e.st || e.st->stRemap || !e.d_eeCandA || !e.d_eeCandB ||
        count != e.mesh.edgeCount || e.config.hash_stride != 0u) return -1;
#if FCD_ST_KNN_SLOTS == 8
    const size_t bytes = static_cast<size_t>(count) * 8u * sizeof(uint32_t);
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(e.d_eeCandA, prev, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(e.d_eeCandB, older, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    e.stDetectCount = 2u;
    return 0;
#else
    return -1;
#endif
}

// Seed the two VT histories so that the next detection is step 2. Other state stays as the last detection left it.
FCD_TEST_API int32_t fcd_test_seed_vt_history(
    FcdDetector* det, const uint32_t* prev, const uint32_t* older, uint32_t count
) {
    if (!det || !det->engine || !prev || !older) return -1;
    auto& e = *det->engine;
    if (!e.st || e.st->stRemap || !e.d_vtCandA || !e.d_vtCandB || count != e.mesh.vertexCount) return -1;
#if FCD_ST_KNN_SLOTS == 8
    const size_t bytes = static_cast<size_t>(count) * 8u * sizeof(uint32_t);
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(e.d_vtCandA, prev, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(e.d_vtCandB, older, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    e.stDetectCount = 2u;
    return 0;
#else
    return -1;
#endif
}

// While enabled, grid-hash workspace allocation fails partway through.
FCD_TEST_API void fcd_test_fail_grid_hash_alloc(int32_t enabled) {
    fcd::g_failGridAlloc = (enabled != 0);
}

// Grid-hash workspace buffers the detector holds, without reading device-wide free memory.
FCD_TEST_API uint32_t fcd_test_grid_hash_buffer_count(const FcdDetector* det) {
    return (det && det->engine) ? det->engine->gridBufferCount() : 0u;
}
#endif

} // extern "C"

#endif // FCD_SPLIT

#if defined(FCD_ENABLE_ST_WORLDS) && !defined(FCD_SPLIT)
#include "st_worlds.cuh"
#endif
