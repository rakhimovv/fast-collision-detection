"""Python + NumPy bindings for FastCollision (st-knn, bvh8 & grid-hash on Apple Metal and NVIDIA CUDA)."""

from __future__ import annotations
import ctypes
import os
from pathlib import Path
import sys
from typing import Literal, Optional, Tuple
import numpy as np


class FcdConfig(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_int32),
        ("query_radius", ctypes.c_float),
        ("max_vt_pairs", ctypes.c_uint32),
        ("max_ee_pairs", ctypes.c_uint32),
        ("hash_stride", ctypes.c_uint32),
        ("bvh_stride", ctypes.c_uint32),
        ("meshlet_high_recall", ctypes.c_uint32),
        ("bvh_top_k", ctypes.c_uint32),
    ]


class FcdDetectStats(ctypes.Structure):
    _fields_ = [
        ("vt_count", ctypes.c_uint32),
        ("ee_count", ctypes.c_uint32),
        ("gpu_ms", ctypes.c_double),
    ]


BACKEND_MAP = {
    "st-knn": 0,
    "st_knn": 0,
    "bvh8": 1,
    "bvh": 1,
    "grid-hash": 2,
    "grid_hash": 2,
    "meshlet-knn": 3,
    "meshlet_knn": 3,
}


def _find_library() -> Path:
    root = Path(__file__).resolve().parent.parent
    if sys.platform == "darwin":
        candidates = [
            root / ".build" / "release" / "libFastCollisionC.dylib",
            root / ".build" / "arm64-apple-macosx" / "release" / "libFastCollisionC.dylib",
            root / ".build" / "debug" / "libFastCollisionC.dylib",
            root / "libFastCollisionC.dylib",
        ]
        hint = "bash scripts/build.sh"
    elif sys.platform == "win32":
        candidates = [
            root / ".build" / "cuda" / "FastCollisionCUDA.dll",
            root / ".build" / "cuda" / "Release" / "FastCollisionCUDA.dll",
            root / "FastCollisionCUDA.dll",
        ]
        hint = "powershell -File scripts/build_cuda.ps1"
    else:
        candidates = [
            root / ".build" / "cuda" / "libFastCollisionCUDA.so",
            root / "libFastCollisionCUDA.so",
        ]
        hint = "bash scripts/build_cuda.sh"
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"FastCollision shared library not found. Run `{hint}` in {root}."
    )


_LIB: Optional[ctypes.CDLL] = None
_DLL_DIRS: list = []


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib_path = _find_library()
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            _DLL_DIRS.append(os.add_dll_directory(str(lib_path.parent)))
            cuda_path = os.environ.get("CUDA_PATH")
            if cuda_path:
                cuda_bin = Path(cuda_path) / "bin"
                if cuda_bin.is_dir():
                    _DLL_DIRS.append(os.add_dll_directory(str(cuda_bin)))
        lib = ctypes.CDLL(str(lib_path))
        lib.fcd_default_config.argtypes = [ctypes.c_int32, ctypes.c_float, ctypes.POINTER(FcdConfig)]
        lib.fcd_default_config.restype = None

        lib.fcd_create.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.POINTER(FcdConfig),
        ]
        lib.fcd_create.restype = ctypes.c_void_p

        lib.fcd_destroy.argtypes = [ctypes.c_void_p]
        lib.fcd_destroy.restype = None

        lib.fcd_set_backend.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        lib.fcd_set_backend.restype = None

        lib.fcd_reset.argtypes = [ctypes.c_void_p]
        lib.fcd_reset.restype = None

        lib.fcd_get_pair_capacity.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
        lib.fcd_get_pair_capacity.restype = None

        lib.fcd_edge_count.argtypes = [ctypes.c_void_p]
        lib.fcd_edge_count.restype = ctypes.c_uint32

        lib.fcd_get_edges.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        lib.fcd_get_edges.restype = None

        lib.fcd_detect.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(FcdDetectStats),
        ]
        lib.fcd_detect.restype = ctypes.c_int32
        if hasattr(lib, "fcd_detect_sized"):
            lib.fcd_get_result_capacity.argtypes = lib.fcd_get_pair_capacity.argtypes
            lib.fcd_get_result_capacity.restype = None
            lib.fcd_detect_sized.argtypes = [
                *lib.fcd_detect.argtypes[:-1], ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(FcdDetectStats)
            ]
            lib.fcd_detect_sized.restype = ctypes.c_int32
        _LIB = lib
    return _LIB


class CollisionDetector:
    """GPU self-collision detector supporting `st-knn` and `bvh8` backends."""

    def __init__(
        self,
        rest_positions: np.ndarray,
        faces: np.ndarray,
        backend: Literal["st-knn", "bvh8", "grid-hash", "meshlet-knn"] = "st-knn",
        query_radius: float = 0.0075,
        hash_stride: int = 2,
        bvh_stride: int = 1,
        max_vt_pairs: int = 0,
        max_ee_pairs: int = 0,
        meshlet_high_recall: bool = False,
        bvh_top_k: int = 0,
    ):
        self._lib = _get_lib()
        pos = np.ascontiguousarray(rest_positions, dtype=np.float32).reshape(-1, 3)
        tris = np.ascontiguousarray(faces, dtype=np.uint32).reshape(-1, 3)
        self.vertex_count = int(pos.shape[0])
        self.face_count = int(tris.shape[0])

        b_id = BACKEND_MAP[backend.lower()]
        cfg = FcdConfig()
        self._lib.fcd_default_config(b_id, float(query_radius), ctypes.byref(cfg))
        cfg.hash_stride = int(hash_stride)
        cfg.bvh_stride = int(bvh_stride)
        cfg.max_vt_pairs = int(max_vt_pairs)
        cfg.max_ee_pairs = int(max_ee_pairs)
        cfg.meshlet_high_recall = 1 if meshlet_high_recall else 0
        cfg.bvh_top_k = int(bvh_top_k)

        handle = self._lib.fcd_create(
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.vertex_count,
            tris.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self.face_count,
            ctypes.byref(cfg),
        )
        if not handle:
            raise RuntimeError(
                "Failed to initialize FastCollision GPU detector "
                "(no GPU device, an empty mesh, or a face index >= vertex count)."
            )
        self._handle = handle
        self.edge_count = int(self._lib.fcd_edge_count(self._handle))
        # Ask the library how many pairs it may write instead of re-deriving its formula.
        cap_vt, cap_ee = ctypes.c_uint32(0), ctypes.c_uint32(0)
        get_capacity = getattr(self._lib, "fcd_get_result_capacity", self._lib.fcd_get_pair_capacity)
        get_capacity(self._handle, ctypes.byref(cap_vt), ctypes.byref(cap_ee))
        self._detect = getattr(self._lib, "fcd_detect_sized", self._lib.fcd_detect)
        self._output_sizes = (cap_vt.value, cap_ee.value) if hasattr(self._lib, "fcd_detect_sized") else ()
        self.max_vt_pairs = int(cap_vt.value)
        self.max_ee_pairs = int(cap_ee.value)

        self._vt_v = np.empty(self.max_vt_pairs, dtype=np.uint32)
        self._vt_f = np.empty(self.max_vt_pairs, dtype=np.uint32)
        self._ee_0 = np.empty(self.max_ee_pairs, dtype=np.uint32)
        self._ee_1 = np.empty(self.max_ee_pairs, dtype=np.uint32)

    @property
    def edges(self) -> np.ndarray:
        out = np.empty((self.edge_count, 2), dtype=np.uint32)
        self._lib.fcd_get_edges(
            self._handle, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))
        )
        return out

    def set_backend(self, backend: Literal["st-knn", "bvh8", "grid-hash", "meshlet-knn"]) -> None:
        self._lib.fcd_set_backend(self._handle, BACKEND_MAP[backend.lower()])

    def reset(self) -> None:
        self._lib.fcd_reset(self._handle)

    def detect(
        self,
        positions: np.ndarray,
        query_radius: float = 0.0,
        copy: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Run self-collision detection for the current frame.

        Returns:
            vt_pairs: uint32 array of shape (N_vt, 2) -> (vertex_id, face_id)
            ee_pairs: uint32 array of shape (N_ee, 2) -> (edge0_id, edge1_id)
            gpu_ms:   exact hardware GPU command-buffer execution time in ms
        """
        pos = np.ascontiguousarray(positions, dtype=np.float32).reshape(-1, 3)
        if pos.shape[0] != self.vertex_count:
            raise ValueError(f"Expected {self.vertex_count} vertices, got {pos.shape[0]}")

        stats = FcdDetectStats()
        rc = self._detect(
            self._handle,
            pos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            float(query_radius),
            self._vt_v.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self._vt_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self._ee_0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            self._ee_1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            *self._output_sizes,
            ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"fcd_detect failed with code {rc}")

        vt = np.stack([self._vt_v[: stats.vt_count], self._vt_f[: stats.vt_count]], axis=1)
        ee = np.stack([self._ee_0[: stats.ee_count], self._ee_1[: stats.ee_count]], axis=1)
        if copy:
            vt = vt.copy()
            ee = ee.copy()
        return vt, ee, float(stats.gpu_ms)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.fcd_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
