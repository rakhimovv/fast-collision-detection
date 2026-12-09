#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>

#include "fast_collision.h"
#include "fast_collision_cuda.h"
#include "../src/collision_mesh.hpp"
#include "oracle.hpp"

using namespace fcd_bench;

// Suite v3 benchmark scenes: canonical copy lives in bench/scenes.hpp (shared with the
// GIPC reference baseline and, through warp_oracle.cpp, with python/bench_warp.py).
#include "../../bench/scenes.hpp"


struct AlgoSpec {
    std::string label;
    FcdBackend backend;
    uint32_t hashStride;
    uint32_t bvhStride;
    uint32_t meshletHighRecall = 0u;
    bool fastBudget = false;
    uint32_t bvhTopK = 0u;  // 0 = auto (4 * bvhStride, max 16)
};

struct AlgoScore {
    std::string label;
    double totalMs = 0.0;
    double vtCritSum = 0.0;
    double eeCritSum = 0.0;
    double vtRecSum = 0.0;
    double eeRecSum = 0.0;
    double bloatSum = 0.0;
    int invalidCount = 0;
    int sceneCount = 0;
};

// Fraction of oracle Top-K slots matched by pairs emitted within the window. A tie group's
// slots can be filled by any of its members, so the oracle's sort order among exactly tied
// targets does not decide the score.
static double windowRecall(
    const std::vector<TieGroup>& groups,
    const std::deque<std::unordered_set<uint64_t>>& window
) {
    int slots = 0;
    int hit = 0;
    for (const TieGroup& g : groups) {
        slots += g.slots;
        int found = 0;
        for (uint64_t key : g.members) {
            for (const auto& s : window) {
                if (s.find(key) != s.end()) {
                    ++found;
                    break;
                }
            }
            if (found == g.slots) break;
        }
        hit += found;
    }
    if (slots == 0) return 1.0;
    return static_cast<double>(hit) / static_cast<double>(slots);
}

static std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (static_cast<unsigned char>(c) < 0x20) {
            char escaped[7];
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned int>(c));
            out += escaped;
        } else out += c;
    }
    return out;
}

// Benchmark interchange format v1 (little-endian; u32 indices/counts, IEEE floats).
// FCD-FRM1: u32 scene count, then for each scene: u32 name length, name bytes,
// u32 vertex/face/edge/step counts, f32 radius, f32 rest xyz triples,
// u32 face triples, u32 edge endpoint pairs in CollisionMesh order, f32 frame
// xyz triples (all vertices per step). No padding or terminators.
// FCD-PR01: in the same scene and step order, each step has VT (vertex, face)
// then EE (edge, edge), each as u32 count, count u32 first indices, count u32
// second indices. Both formats start with the listed eight ASCII magic bytes.
// Each scene ends with its timing as f64 median milliseconds per step.
static bool exportFrames(const std::string& path, const std::vector<Scenario>& scenarios) {
    std::ofstream out(path, std::ios::binary);
    out.write("FCD-FRM1", 8);
    auto write = [&out](const auto* data, size_t count) {
        out.write(reinterpret_cast<const char*>(data), count * sizeof(*data));
    };
    const uint32_t sceneCount = static_cast<uint32_t>(scenarios.size());
    write(&sceneCount, 1);
    for (const auto& sc : scenarios) {
        const uint32_t vCount = static_cast<uint32_t>(sc.restPos.size() / 3);
        const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);
        const fcd::CollisionMesh mesh(sc.restPos.data(), vCount, sc.faces.data(), fCount);
        const uint32_t nameSize = static_cast<uint32_t>(sc.name.size());
        const uint32_t counts[]{vCount, fCount, mesh.edgeCount, static_cast<uint32_t>(sc.steps)};
        write(&nameSize, 1);
        write(sc.name.data(), sc.name.size());
        write(counts, 4);
        write(&sc.queryRadius, 1);
        write(sc.restPos.data(), sc.restPos.size());
        write(sc.faces.data(), sc.faces.size());
        write(mesh.edges.data(), mesh.edges.size());
        for (int step = 0; step < sc.steps; ++step) {
            const auto frame = sc.makeFrame(step);
            write(frame.data(), frame.size());
        }
    }
    out.close();
    return static_cast<bool>(out);
}

static bool readPairs(std::istream& in, std::streamoff end, uint32_t& count,
                      std::vector<uint32_t>& first, std::vector<uint32_t>& second) {
    if (!in.read(reinterpret_cast<char*>(&count), sizeof(count))) return false;
    const auto bytes = static_cast<std::streamoff>(count) * static_cast<std::streamoff>(sizeof(uint32_t));
    if (end - in.tellg() < 2 * bytes) return false;
    first.resize(count);
    second.resize(count);
    if (!count) return true;
    return static_cast<bool>(in.read(reinterpret_cast<char*>(first.data()), bytes)
                               .read(reinterpret_cast<char*>(second.data()), bytes));
}

int main(int argc, char** argv) {
    std::string jsonOutPath, framesPath, pairsPath, externalLabel = "external";
    int deviceId = -1;
    bool deviceOnly = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
            jsonOutPath = argv[++i];
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            deviceId = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--device-only") == 0) {
            deviceOnly = true;
        } else if (std::strcmp(argv[i], "--export-frames") == 0 ||
                   std::strcmp(argv[i], "--score-pairs") == 0 ||
                   std::strcmp(argv[i], "--label") == 0) {
            const std::string option = argv[i];
            if (i + 1 == argc || std::strncmp(argv[i + 1], "--", 2) == 0) {
                std::fprintf(stderr, "ERROR: Missing value for %s.\n", option.c_str());
                return 2;
            }
            if (option == "--export-frames") framesPath = argv[++i];
            else if (option == "--score-pairs") pairsPath = argv[++i];
            else externalLabel = argv[++i];
        }
    }

    if (!framesPath.empty()) {
        if (!pairsPath.empty() || !exportFrames(framesPath, makeScenarios())) {
            std::fprintf(stderr, "ERROR: Frame export failed.\n");
            return 2;
        }
        return 0;
    }

    const bool external = !pairsPath.empty();
    std::ifstream pairInput;
    std::streamoff pairEnd = 0;
    char devName[256] = "Unknown CUDA GPU";
    if (external) {
        pairInput.open(pairsPath, std::ios::binary | std::ios::ate);
        pairEnd = pairInput.tellg();
        pairInput.seekg(0);
        char magic[8];
        if (!pairInput.read(magic, sizeof(magic)) || std::memcmp(magic, "FCD-PR01", 8) != 0) {
            std::fprintf(stderr, "ERROR: Invalid pair stream header.\n");
            return 2;
        }
        std::strcpy(devName, "External detector");
    } else {
        if (deviceId >= 0) {
            if (fcd_cuda_set_device(deviceId) != 0) {
                std::fprintf(stderr, "ERROR: Failed to select CUDA device %d.\n", deviceId);
                return 2;
            }
        }

        if (fcd_cuda_device_name(devName, sizeof(devName)) != 0) {
            std::fprintf(stderr, "ERROR: No CUDA device available.\n");
            return 2;
        }
    }

    std::printf("# FastCollision CUDA Benchmark Scoreboard (`%s`%s)\n",
                devName, (deviceOnly && !external) ? ", zero-copy device stream" : "");
    if (external) std::printf("Independent frozen CPU spatial-hash oracle | External timing | 3-substep temporal recall | VT + EE\n\n");
    else std::printf("Independent frozen CPU spatial-hash oracle | Warmup + Median-of-3 GPU timing | 3-substep temporal recall | VT + EE\n\n");

    const auto scenarios = makeScenarios();
    std::vector<AlgoSpec> algoSpecs = {
        {"bvh8 (exact, s=1)",       FCD_BACKEND_BVH8,        2u, 1u, 0u, false},
        {"bvh8 (amort, s=2)",       FCD_BACKEND_BVH8,        2u, 2u, 0u, false},
        {"bvh8 (amort, s=2, K=16)", FCD_BACKEND_BVH8,        2u, 2u, 0u, false, 16u},
        {"st-knn (hash s=2)",       FCD_BACKEND_ST_KNN,      2u, 1u, 0u, false},
        {"st-knn (fast, s=6)",      FCD_BACKEND_ST_KNN,      6u, 1u, 0u, true},
        {"st-knn (hash s=1)",       FCD_BACKEND_ST_KNN,      1u, 1u, 0u, false},
        {"meshlet-knn (s=6)",       FCD_BACKEND_MESHLET_KNN, 1u, 1u, 0u, false},
        {"meshlet-knn (s=6, high)", FCD_BACKEND_MESHLET_KNN, 1u, 1u, 1u, false},
        {"grid-hash (exact)",       FCD_BACKEND_GRID_HASH,   1u, 1u, 0u, false},
    };
    if (external) algoSpecs = {{externalLabel, FCD_BACKEND_ST_KNN, 0u, 0u, 0u, false}};
    std::vector<AlgoScore> totals(algoSpecs.size());
    for (size_t i = 0; i < algoSpecs.size(); ++i) totals[i].label = algoSpecs[i].label;

    std::ostringstream jsonScenes;
    jsonScenes << "[\n";

    for (size_t sIdx = 0; sIdx < scenarios.size(); ++sIdx) {
        const auto& sc = scenarios[sIdx];
        const uint32_t vCount = static_cast<uint32_t>(sc.restPos.size() / 3);
        const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);
        fcd::CollisionMesh mesh(sc.restPos.data(), vCount, sc.faces.data(), fCount);

        std::vector<std::vector<float>> frames(sc.steps);
        for (int s = 0; s < sc.steps; ++s) frames[s] = sc.makeFrame(s);

        std::unordered_map<int, ExactOracleResult> oracles;
        for (int es : sc.evalSteps) {
            oracles.emplace(es, oracle::evaluate(mesh, frames[es], sc.queryRadius, 4));
        }

        std::printf("### %s (`%uV`, `%uF`, `%uE`, `qR=%.4f`)\n",
                    sc.name.c_str(), mesh.vertexCount, mesh.faceCount, mesh.edgeCount, sc.queryRadius);
        std::printf("| Backend | GPU ms/step | VT crit (<0.5r) | EE crit (<0.5r) | VT Top-4 | EE Top-4 | Bloat | Invalid |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        if (sIdx > 0) jsonScenes << ",\n";
        jsonScenes << "    {\"name\": \"" << jsonEscape(sc.name) << "\", \"results\": [\n";

        for (size_t aIdx = 0; aIdx < algoSpecs.size(); ++aIdx) {
            const auto& spec = algoSpecs[aIdx];
            const uint32_t kPerQuery = (spec.backend == FCD_BACKEND_BVH8)
                ? std::min<uint32_t>(16u, std::max<uint32_t>(4u, spec.bvhTopK ? spec.bvhTopK : 4u * spec.bvhStride))
                : 4u;
            const uint32_t maxVt = external ? 0u : std::max<uint32_t>(64u, mesh.vertexCount * kPerQuery);
            const uint32_t maxEe = external ? 0u : std::max<uint32_t>(64u, mesh.edgeCount * kPerQuery);
            FcdDetector* det = nullptr;
            if (!external) {
                FcdConfig cfg{};
                fcd_default_config(spec.backend, sc.queryRadius, &cfg);
                cfg.hash_stride = spec.hashStride;
                cfg.bvh_stride = spec.bvhStride;
                cfg.meshlet_high_recall = spec.meshletHighRecall;
                cfg.bvh_top_k = spec.bvhTopK;
                cfg.max_vt_pairs = maxVt;
                cfg.max_ee_pairs = maxEe;
                det = fcd_create(sc.restPos.data(), vCount, sc.faces.data(), fCount, &cfg);
                if (!det) {
                    std::fprintf(stderr, "ERROR: fcd_create failed for %s\n", spec.label.c_str());
                    return 3;
                }
                if (spec.fastBudget) {
                    fcd_set_fast_budget(det, 1);
                }
            }

            std::vector<uint32_t> vtV(maxVt), vtF(maxVt), ee0(maxEe), ee1(maxEe);
            auto getPairs = [&](int step, FcdDetectStats& stats) {
                if (external) {
                    return readPairs(pairInput, pairEnd, stats.vt_count, vtV, vtF)
                        && readPairs(pairInput, pairEnd, stats.ee_count, ee0, ee1);
                }
                return fcd_detect(det, frames[step].data(), sc.queryRadius,
                                  vtV.data(), vtF.data(), ee0.data(), ee1.data(), &stats) == 0;
            };
            std::vector<double> runAvgMs;
            double vtCritSum = 0.0, eeCritSum = 0.0, vtRecSum = 0.0, eeRecSum = 0.0, bloatSum = 0.0;
            int evalN = 0;
            int invalidCnt = 0;

            // Run 0: exact oracle quality check on the detected or replayed pairs.
            {
                if (det) fcd_reset(det);
                std::deque<std::unordered_set<uint64_t>> recentVt;
                std::deque<std::unordered_set<uint64_t>> recentEe;

                for (int s = 0; s < sc.steps; ++s) {
                    FcdDetectStats stats{};
                    if (!getPairs(s, stats)) {
                        if (external) {
                            std::fprintf(stderr, "ERROR: Pair stream read failed on %s step %d\n",
                                         sc.name.c_str(), s);
                        } else {
                            std::fprintf(stderr, "ERROR: fcd_detect failed on %s step %d\n",
                                         spec.label.c_str(), s);
                            fcd_destroy(det);
                        }
                        return 3;
                    }

                    std::unordered_set<uint64_t> vtSet;
                    vtSet.reserve(stats.vt_count);
                    for (uint32_t k = 0; k < stats.vt_count; ++k) {
                        const uint32_t v = vtV[k], f = vtF[k];
                        if (v >= mesh.vertexCount || f >= mesh.faceCount) { ++invalidCnt; continue; }
                        const uint32_t f0 = mesh.faces[f * 3 + 0];
                        const uint32_t f1 = mesh.faces[f * 3 + 1];
                        const uint32_t f2 = mesh.faces[f * 3 + 2];
                        if (v == f0 || v == f1 || v == f2) { ++invalidCnt; continue; }
                        vtSet.insert(oracle::packKey(v, f));
                    }

                    std::unordered_set<uint64_t> eeSet;
                    eeSet.reserve(stats.ee_count);
                    for (uint32_t k = 0; k < stats.ee_count; ++k) {
                        const uint32_t a = ee0[k], b = ee1[k];
                        if (a >= mesh.edgeCount || b >= mesh.edgeCount || a == b) { ++invalidCnt; continue; }
                        const uint32_t lo = std::min(a, b), hi = std::max(a, b);
                        const uint32_t u0 = mesh.edges[lo * 2 + 0], u1 = mesh.edges[lo * 2 + 1];
                        const uint32_t v0 = mesh.edges[hi * 2 + 0], v1 = mesh.edges[hi * 2 + 1];
                        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) { ++invalidCnt; continue; }
                        eeSet.insert(oracle::packKey(lo, hi));
                    }

                    recentVt.push_back(std::move(vtSet));
                    if (recentVt.size() > 3) recentVt.pop_front();
                    recentEe.push_back(std::move(eeSet));
                    if (recentEe.size() > 3) recentEe.pop_front();

                    auto orcIt = oracles.find(s);
                    if (orcIt != oracles.end()) {
                        const auto& orc = orcIt->second;
                        vtCritSum += windowRecall(orc.vtCritGroups, recentVt);
                        eeCritSum += windowRecall(orc.eeCritGroups, recentEe);
                        vtRecSum  += windowRecall(orc.vtTopKGroups, recentVt);
                        eeRecSum  += windowRecall(orc.eeTopKGroups, recentEe);
                        const int denom = std::max(1, orc.vtAllCount + orc.eeAllCount);
                        bloatSum += static_cast<double>(stats.vt_count + stats.ee_count) / static_cast<double>(denom);
                        ++evalN;
                    }
                }
            }

            double medianMs = 0.0;
            if (external) {
                if (!pairInput.read(reinterpret_cast<char*>(&medianMs), sizeof(medianMs)) ||
                    !std::isfinite(medianMs) || medianMs < 0.0) {
                    std::fprintf(stderr, "ERROR: Invalid pair stream timing for %s.\n", sc.name.c_str());
                    return 3;
                }
            } else if (deviceOnly) {
                // Zero-copy GPU-resident stream timing (mirrors solver-integrated encodeDetect)
                const size_t posBytes = static_cast<size_t>(vCount) * 3u * sizeof(float);
                std::vector<float*> dFrames(sc.steps, nullptr);
                for (int s = 0; s < sc.steps; ++s) {
                    cudaMalloc(reinterpret_cast<void**>(&dFrames[s]), posBytes);
                    cudaMemcpy(dFrames[s], frames[s].data(), posBytes, cudaMemcpyHostToDevice);
                }
                uint32_t *dVtV = nullptr, *dVtF = nullptr, *dEe0 = nullptr, *dEe1 = nullptr, *dCnt = nullptr;
                cudaMalloc(reinterpret_cast<void**>(&dVtV), maxVt * sizeof(uint32_t));
                cudaMalloc(reinterpret_cast<void**>(&dVtF), maxVt * sizeof(uint32_t));
                cudaMalloc(reinterpret_cast<void**>(&dEe0), maxEe * sizeof(uint32_t));
                cudaMalloc(reinterpret_cast<void**>(&dEe1), maxEe * sizeof(uint32_t));
                cudaMalloc(reinterpret_cast<void**>(&dCnt), 2 * sizeof(uint32_t));
                cudaStream_t stream = nullptr;
                cudaEvent_t evS = nullptr, evE = nullptr;
                cudaStreamCreate(&stream);
                cudaEventCreate(&evS);
                cudaEventCreate(&evE);

                // Warm up GPU boost clocks with back-to-back trajectories
                for (int w = 0; w < 6; ++w) {
                    fcd_reset(det);
                    for (int s = 0; s < sc.steps; ++s) {
                        fcd_cuda_encode_detect(det, dFrames[s], sc.queryRadius, dVtV, dVtF, dEe0, dEe1, dCnt, maxVt, maxEe, stream);
                    }
                }
                cudaStreamSynchronize(stream);

                // Median-of-3 runs, each averaged over steps 5..<steps (5 repeats per run to stay in P0)
                constexpr int kReps = 5;
                for (int runIdx = 0; runIdx < 3; ++runIdx) {
                    double totalElapsedMs = 0.0;
                    int totalSteps = 0;
                    for (int r = 0; r < kReps; ++r) {
                        fcd_reset(det);
                        for (int s = 0; s < 5 && s < sc.steps; ++s) {
                            fcd_cuda_encode_detect(det, dFrames[s], sc.queryRadius, dVtV, dVtF, dEe0, dEe1, dCnt, maxVt, maxEe, stream);
                        }
                        cudaEventRecord(evS, stream);
                        for (int s = 5; s < sc.steps; ++s) {
                            fcd_cuda_encode_detect(det, dFrames[s], sc.queryRadius, dVtV, dVtF, dEe0, dEe1, dCnt, maxVt, maxEe, stream);
                            ++totalSteps;
                        }
                        cudaEventRecord(evE, stream);
                        cudaStreamSynchronize(stream);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, evS, evE);
                        totalElapsedMs += static_cast<double>(ms);
                    }
                    runAvgMs.push_back(totalElapsedMs / static_cast<double>(std::max(1, totalSteps)));
                }

                cudaEventDestroy(evS);
                cudaEventDestroy(evE);
                cudaStreamDestroy(stream);
                cudaFree(dCnt);
                cudaFree(dEe1);
                cudaFree(dEe0);
                cudaFree(dVtF);
                cudaFree(dVtV);
                for (float* p : dFrames) cudaFree(p);
            } else {
                // Standalone synchronous C ABI timing: 1 warmup pass + median-of-3 runs
                for (int runIdx = 0; runIdx < 4; ++runIdx) {
                    fcd_reset(det);
                    double msSum = 0.0;
                    int msCount = 0;
                    for (int s = 0; s < sc.steps; ++s) {
                        FcdDetectStats stats{};
                        const int32_t rc = fcd_detect(
                            det, frames[s].data(), sc.queryRadius,
                            nullptr, nullptr, nullptr, nullptr, &stats
                        );
                        if (rc != 0) {
                            std::fprintf(stderr, "ERROR: fcd_detect failed on %s step %d\n", spec.label.c_str(), s);
                            fcd_destroy(det);
                            return 3;
                        }
                        if (runIdx >= 1 && s >= 5) {
                            msSum += stats.gpu_ms;
                            ++msCount;
                        }
                    }
                    if (runIdx >= 1) {
                        runAvgMs.push_back(msSum / static_cast<double>(std::max(1, msCount)));
                    }
                }
            }

            if (det) {
                fcd_destroy(det);
                std::sort(runAvgMs.begin(), runAvgMs.end());
                medianMs = runAvgMs[1];
            }
            const double vtCrit = 100.0 * vtCritSum / static_cast<double>(std::max(1, evalN));
            const double eeCrit = 100.0 * eeCritSum / static_cast<double>(std::max(1, evalN));
            const double vtRec  = 100.0 * vtRecSum  / static_cast<double>(std::max(1, evalN));
            const double eeRec  = 100.0 * eeRecSum  / static_cast<double>(std::max(1, evalN));
            const double bloat  = bloatSum / static_cast<double>(std::max(1, evalN));

            std::printf("| %-18s | %6.3f | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %4.2fx | %d |\n",
                        spec.label.c_str(), medianMs, vtCrit, eeCrit, vtRec, eeRec, bloat, invalidCnt);

            if (aIdx > 0) jsonScenes << ",\n";
            jsonScenes << std::fixed << std::setprecision(4)
                       << "      {\"backend\": \"" << jsonEscape(spec.label) << "\""
                       << ", \"gpu_ms\": " << medianMs
                       << ", \"vt_crit\": " << vtCrit
                       << ", \"ee_crit\": " << eeCrit
                       << ", \"vt_top4\": " << vtRec
                       << ", \"ee_top4\": " << eeRec
                       << ", \"bloat\": " << bloat
                       << ", \"invalid\": " << invalidCnt << "}";

            totals[aIdx].totalMs += medianMs;
            totals[aIdx].vtCritSum += vtCrit;
            totals[aIdx].eeCritSum += eeCrit;
            totals[aIdx].vtRecSum += vtRec;
            totals[aIdx].eeRecSum += eeRec;
            totals[aIdx].bloatSum += bloat;
            totals[aIdx].invalidCount += invalidCnt;
            totals[aIdx].sceneCount += 1;
        }
        jsonScenes << "\n    ]}";
        std::printf("\n");
    }
    if (external && pairInput.tellg() != pairEnd) {
        std::fprintf(stderr, "ERROR: Trailing data in pair stream.\n");
        return 3;
    }
    jsonScenes << "\n  ]";

    std::printf("### Overall PR Summary (CUDA — Suite v3, %zu scenes)\n", scenarios.size());
    std::printf("| Backend | Sum GPU ms (%zu scenes) | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |\n", scenarios.size());
    std::printf("|---|---:|---:|---:|---:|---:|---:|---|\n");

    bool anyFail = false;
    std::ostringstream jsonSummary;
    jsonSummary << "[\n";
    for (size_t i = 0; i < totals.size(); ++i) {
        const auto& t = totals[i];
        const double n = static_cast<double>(std::max(1, t.sceneCount));
        const double vtC = t.vtCritSum / n, eeC = t.eeCritSum / n;
        const double vtR = t.vtRecSum / n,  eeR = t.eeRecSum / n;
        const double bl  = t.bloatSum / n;
        const bool isFail = (t.invalidCount > 0 || bl > 2.5 || vtC < 50.0 || eeC < 20.0);
        const bool isPass = (!isFail && vtC >= 90.0 && eeC >= 80.0);
        if (isFail) anyFail = true;
        const char* statusStr = isFail ? "FAIL" : (isPass ? "PASS" : "WARN");

        std::printf("| %-18s | **%6.3f ms** | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %4.2fx | %s |\n",
                    t.label.c_str(), t.totalMs, vtC, eeC, vtR, eeR, bl, statusStr);

        if (i > 0) jsonSummary << ",\n";
        jsonSummary << std::fixed << std::setprecision(4)
                    << "    {\"backend\": \"" << jsonEscape(t.label) << "\""
                    << ", \"sum_gpu_ms\": " << t.totalMs
                    << ", \"avg_vt_crit\": " << vtC
                    << ", \"avg_ee_crit\": " << eeC
                    << ", \"avg_vt_top4\": " << vtR
                    << ", \"avg_ee_top4\": " << eeR
                    << ", \"avg_bloat\": " << bl
                    << ", \"invalid\": " << t.invalidCount
                    << ", \"status\": \"" << statusStr << "\"}";
    }
    jsonSummary << "\n  ]";

    if (!jsonOutPath.empty()) {
        std::ofstream ofs(jsonOutPath);
        if (ofs) {
            ofs << "{\n"
                << "  \"device\": \"" << jsonEscape(devName) << "\",\n"
                << "  \"scenes\": " << jsonScenes.str() << ",\n"
                << "  \"summary\": " << jsonSummary.str() << "\n"
                << "}\n";
        }
    }

    if (anyFail) {
        std::fprintf(stderr, "\nERROR: One or more backends returned FAIL.\n");
        return 1;
    }
    return 0;
}
