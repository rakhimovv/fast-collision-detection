#ifndef FAST_COLLISION_H
#define FAST_COLLISION_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FcdDetector FcdDetector;

typedef enum FcdBackend {
    FCD_BACKEND_ST_KNN    = 0, // Spatio-Temporal k-NN (Graph-JFA + lossy rotating hash sampler)
    FCD_BACKEND_BVH8      = 1, // 8-wide conservative FP16 Newton-style GPU BVH8
    FCD_BACKEND_GRID_HASH = 2, // Counting-sort uniform-grid spatial hash (exact baseline)
    FCD_BACKEND_MESHLET_KNN = 3 // Meshlet Top-K discovery + temporal re-verification (Metal only)
} FcdBackend;

typedef struct FcdConfig {
    FcdBackend backend;
    float query_radius;
    uint32_t max_vt_pairs;   // 0 = auto (vertex_count * K); query the result with fcd_get_pair_capacity
    uint32_t max_ee_pairs;   // 0 = auto (edge_count * K); K = the resolved bvh_top_k (4 at the defaults) (grid-hash stops at this cap)
    uint32_t hash_stride;    // ST-kNN: rebuild hash every N steps (default 2; 1 = every step; 0 = hash-free)
    uint32_t bvh_stride;     // BVH8: refit+query every N steps (default 1 = exact every step; 2 = amortized, keeps 4*N nearest per query)
    uint32_t meshlet_high_recall; // Meshlet-kNN: 0 = Tier 3 fast default, 1 = Tier 2 high-recall (>= 99.5% EE crit)
    uint32_t bvh_top_k;      // BVH8: nearest candidates kept per query (0 = auto: 4 * bvh_stride, max 16; else clamped to 4..16).
                             // With bvh_stride = 2, 16 keeps EE crit at 100% on the suite (auto 8 gives about 98%).
} FcdConfig;

typedef struct FcdDetectStats {
    uint32_t vt_count;
    uint32_t ee_count;
    double gpu_ms;
} FcdDetectStats;

// Fill a default configuration for the chosen backend.
void fcd_default_config(FcdBackend backend, float query_radius, FcdConfig* out_config);

// Create a GPU collision detector from triangle mesh topology + rest positions.
// rest_positions: float[vertex_count * 3] (x, y, z)
// faces:          uint32_t[face_count * 3] (v0, v1, v2), each index < vertex_count
// Returns NULL on failure (e.g., no GPU device) and on invalid input: a NULL rest_positions
// or faces, a zero vertex_count or face_count, or a face index >= vertex_count.
FcdDetector* fcd_create(
    const float* rest_positions,
    uint32_t vertex_count,
    const uint32_t* faces,
    uint32_t face_count,
    const FcdConfig* config
);

void fcd_destroy(FcdDetector* det);

// Switch backend at runtime without rebuilding mesh topology.
void fcd_set_backend(FcdDetector* det, FcdBackend backend);

// Toggle ST-kNN Tier-3 fast propagation budget (0 = standard Tier-2 budget, non-zero = fast Tier-3 budget).
void fcd_set_fast_budget(FcdDetector* det, int enabled);

// Reset temporal candidate caches (call on simulation reset / teleport).
void fcd_reset(FcdDetector* det);

// Pair capacity: the most VT / EE pairs fcd_detect will write (and the length
// the output arrays must have). Fixed at fcd_create and the same for every
// backend, so fcd_set_backend is safe. Size output arrays from this rather
// than recomputing the auto formula above.
void fcd_get_pair_capacity(const FcdDetector* det, uint32_t* out_max_vt, uint32_t* out_max_ee);

// Query mesh edge count and edge vertex index array (uint32_t[edge_count * 2]).
uint32_t fcd_edge_count(const FcdDetector* det);
void fcd_get_edges(const FcdDetector* det, uint32_t* out_edges);

// Run broad-phase + exact distance-filtered self-collision detection for the current frame.
// positions:    float[vertex_count * 3]
// query_radius: > 0 overrides config.query_radius for this step
// out_vt_v/f:   optional output arrays of length >= max_vt from fcd_get_pair_capacity (may be NULL to query counts/timing only)
// out_ee_0/1:   optional output arrays of length >= max_ee from fcd_get_pair_capacity
// Returns 0 on success.
int32_t fcd_detect(
    FcdDetector* det,
    const float* positions,
    float query_radius,
    uint32_t* out_vt_v,
    uint32_t* out_vt_f,
    uint32_t* out_ee_0,
    uint32_t* out_ee_1,
    FcdDetectStats* out_stats
);

#ifdef __APPLE__
// Full Metal result capacity, including both Top-K lists on a fast swept frame.
// Explicit configuration limits apply to both detection entry points.
void fcd_get_result_capacity(const FcdDetector* det, uint32_t* out_max_vt, uint32_t* out_max_ee);

// As fcd_detect, with caller-supplied lengths (in pairs) for the two output lists.
// Counts are clamped to these lengths even when the corresponding pointers are NULL.
int32_t fcd_detect_sized(
    FcdDetector* det,
    const float* positions,
    float query_radius,
    uint32_t* out_vt_v,
    uint32_t* out_vt_f,
    uint32_t* out_ee_0,
    uint32_t* out_ee_1,
    uint32_t vt_capacity,
    uint32_t ee_capacity,
    FcdDetectStats* out_stats
);
#endif

#ifdef __cplusplus
}
#endif

#endif // FAST_COLLISION_H
