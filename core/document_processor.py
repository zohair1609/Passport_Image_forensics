# optimized_hybrid_document_processor.py
# Optimized version with speed improvements while maintaining accuracy
# Includes parallel processing, caching, and performance profiling

from __future__ import annotations

import os
import time
import base64
import uuid
from typing import Dict, Optional, Tuple, List
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

# OpenCV performance optimizations
try:
    cv2.setUseOptimized(True)
    cv2.setNumThreads(cv2.getNumberOfCPUs())
except Exception:
    pass


@dataclass
class ProcessingConfig:
    """Configuration for processing optimization"""
    detect_max_side: int = 480  # Reduced from 610 for speed
    skew_thumbnail_size: int = 200  # Reduced from 300
    confidence_threshold: float = 0.85  # Early exit threshold
    grabcut_iterations: int = 2  # Reduced from 3
    enable_profiling: bool = True
    parallel_batch: bool = True
    n_workers: Optional[int] = None  # None = auto-detect


class OptimizedHybridDocumentProcessor:
    def __init__(
        self,
        padding: int = 10,
        config: Optional[ProcessingConfig] = None,
        use_mrz_orientation: bool = False,  # kept for API compatibility
    ):
        self.default_padding = int(padding)
        self.config = config or ProcessingConfig()
        
        # Aspect gates for minAreaRect
        self.ASPECT_MIN = 0.45
        self.ASPECT_MAX = 2.40
        
        # Cache for resized images
        self._cache = {}
        self._timings = {}

    def _start_timer(self, name: str):
        """Start timing a section"""
        if self.config.enable_profiling:
            self._timings[name] = time.perf_counter()

    def _end_timer(self, name: str):
        """End timing a section"""
        if self.config.enable_profiling and name in self._timings:
            self._timings[name] = (time.perf_counter() - self._timings[name]) * 1000

    # ---------- Core helpers with caching ----------
    def _resize_for_analysis(self, img: np.ndarray, side: Optional[int] = None, 
                            cache_key: Optional[str] = None) -> Tuple[np.ndarray, float]:
        """
        Returns (small_image, scale) with optional caching.
        """
        if cache_key and cache_key in self._cache:
            return self._cache[cache_key]
        
        if side is None:
            side = self.config.detect_max_side
        
        h, w = img.shape[:2]
        s = max(h, w)
        if s <= side:
            result = (img.copy(), 1.0)
        else:
            sc = side / float(s)
            small = cv2.resize(img, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
            result = (small, sc)
        
        if cache_key:
            self._cache[cache_key] = result
        
        return result
        

    @staticmethod
    @lru_cache(maxsize=128)
    def _create_kernel(shape: Tuple[int, int], type_: int = cv2.MORPH_RECT) -> np.ndarray:
        """Cached kernel creation"""
        return cv2.getStructuringElement(type_, shape)

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        s = pts.sum(axis=1)
        d = np.diff(pts, axis=1).ravel()
        return np.array([
            pts[np.argmin(s)],  # TL
            pts[np.argmin(d)],  # TR
            pts[np.argmax(s)],  # BR
            pts[np.argmax(d)],  # BL
        ], dtype=np.float32)

    @staticmethod
    def _add_padding(img: np.ndarray, pad: int) -> np.ndarray:
        if pad <= 0 or img is None or img.size == 0:
            return img
        return cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    def _warp_from_rect(self, full_img: np.ndarray, rect, scale_small: float) -> np.ndarray:
        """Perspective-warp document from a minAreaRect"""
        box_small = cv2.boxPoints(rect).astype(np.float32)
        box_full = (box_small / max(scale_small, 1e-6)).astype(np.float32)
        quad = self._order_points(box_full)

        W = int(max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])))
        H = int(max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1])))
        W, H = max(120, W), max(120, H)

        dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
        M = cv2.getPerspectiveTransform(quad, dst)
        return cv2.warpPerspective(full_img, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))

    # ---------- Optimized post-warp tightening ----------
    @staticmethod
    def _tighten_after_warp(cropped: np.ndarray) -> np.ndarray:
        if cropped is None or cropped.size == 0:
            return cropped
        h, w = cropped.shape[:2]
        if min(h, w) < 120:
            return cropped

        # small preview for speed
        max_side = 400  # Reduced from 600
        scale = 1.0
        if max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            small = cv2.resize(cropped, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            small = cropped

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        S, V = hsv[:, :, 1], hsv[:, :, 2]
        m1 = cv2.inRange(S, 0, 90)
        m2 = cv2.inRange(V, 160, 255)
        mask = cv2.bitwise_and(m1, m2)

        # Smaller kernels for speed
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, 1)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return cropped

        c = max(cnts, key=cv2.contourArea)
        x, y, ww, hh = cv2.boundingRect(c)
        area_ratio = (ww * hh) / float(mask.shape[0] * mask.shape[1])
        if area_ratio < 0.55:
            return cropped

        # map back to full-res
        x = int(x / scale); y = int(y / scale)
        ww = int(ww / scale); hh = int(hh / scale)

        margin = max(4, int(0.01 * min(cropped.shape[:2])))
        x = max(0, x + margin); y = max(0, y + margin)
        ww = max(1, ww - 2 * margin); hh = max(1, hh - 2 * margin)
        x2 = min(cropped.shape[1], x + ww); y2 = min(cropped.shape[0], y + hh)
        return cropped[y:y2, x:x2]

    # ---------- Optimized skew detection ----------
    @staticmethod
    def _skew_hough(gray: np.ndarray) -> Optional[float]:
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, 80)  # Reduced threshold from 100
        if lines is None:
            return None
        angs = []
        for l in lines[:32]:  # Reduced from 64
            rho, theta = l[0]
            deg = (theta * 180.0 / np.pi) - 90.0
            if -45 <= deg <= 45:
                angs.append(deg)
        if not angs:
            return None
        return float(np.median(angs))

    @staticmethod
    def _skew_projection(gray: np.ndarray) -> Optional[float]:
        h, w = gray.shape[:2]
        edges = cv2.Canny(gray, 50, 150)
        best_a, best_s = 0.0, -1.0
        center = (w / 2.0, h / 2.0)
        # Reduced range and increased step for speed
        for a in range(-10, 11, 3):  # Changed from range(-12, 13, 2)
            M = cv2.getRotationMatrix2D(center, a, 1.0)
            r = cv2.warpAffine(edges, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
            proj = np.sum(r, axis=1)
            s = float(np.var(proj))
            if s > best_s:
                best_s, best_a = s, float(a)
        return best_a

    def _estimate_skew_fast(self, gray_full: np.ndarray) -> float:
        """Optimized skew estimation"""
        h, w = gray_full.shape[:2]
        s = max(h, w)
        # Use configured thumbnail size
        scale = self.config.skew_thumbnail_size / s if s > self.config.skew_thumbnail_size else 1.0
        gray = cv2.resize(gray_full, (int(w * scale), int(h * scale)), cv2.INTER_AREA)

        a = self._skew_hough(gray)
        if a is None:
            a = self._skew_projection(gray)
        if a is None:
            return 0.0
        return float(np.clip(a, -20.0, 20.0))

    # ---------- Optimized boundary detection ----------
    def _edge_based_detection(self, img_full: np.ndarray) -> Optional[np.ndarray]:
        self._start_timer('edge_detection')
        
        small, scale = self._resize_for_analysis(img_full, cache_key='main')
        Hs, Ws = small.shape[:2]
        img_area = float(Hs * Ws)
        
        # Fast color quantization to separate document from background
        data = small.reshape((-1, 3))
        data = np.float32(data)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 5, 1.0)
        _, labels, centers = cv2.kmeans(data, 6, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
        centers = np.uint8(centers)
        quantized = centers[labels.flatten()].reshape(small.shape)
        
        # Use quantized image for edge detection
        gray = cv2.cvtColor(quantized, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Standard edge detection
        med = float(np.median(gray))
        lo = int(max(0, 0.66 * med))
        hi = int(min(255, 1.33 * med))
        edges = cv2.Canny(gray, lo, hi)
        edges = cv2.dilate(edges, self._create_kernel((3, 3)), 1)

        # HSV mask with expanded ranges
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        S, V = hsv[:, :, 1], hsv[:, :, 2]
        
        # Original HSV mask for white/neutral documents
        m1 = cv2.inRange(S, 0, 110)
        m2 = cv2.inRange(V, 150, 255)
        hsv_mask1 = cv2.bitwise_and(m1, m2)
        
        # Uniform region detection for passports
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        window_size = 15
        mean = cv2.blur(gray_small, (window_size, window_size))
        mean_sq = cv2.blur(gray_small.astype(np.float32)**2, (window_size, window_size))
        std_dev = np.sqrt(np.maximum(mean_sq - mean.astype(np.float32)**2, 0))
        
        # Low std dev = uniform region (likely document)
        _, uniform_mask = cv2.threshold(std_dev.astype(np.uint8), 25, 255, cv2.THRESH_BINARY_INV)
        
        # Combine masks
        hsv_mask = cv2.bitwise_or(hsv_mask1, uniform_mask)
        
        kernel_open = self._create_kernel((3, 3))
        kernel_close = self._create_kernel((3, 3))
        hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_OPEN, kernel_open, 1)
        hsv_mask = cv2.morphologyEx(hsv_mask, cv2.MORPH_CLOSE, kernel_close, 1)

        # Fuse all detection methods
        fused = cv2.bitwise_or(edges, hsv_mask)

        def border_touch_frac(c) -> float:
            pts = c.reshape(-1, 2)
            on = ((pts[:, 0] <= 1) | (pts[:, 0] >= Ws - 2) | 
                (pts[:, 1] <= 1) | (pts[:, 1] >= Hs - 2)).sum()
            return on / float(max(1, len(pts)))

        cnts, _ = cv2.findContours(fused, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            self._end_timer('edge_detection')
            return None

        best = None
        best_score = -1.0
        
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
        
        for c in cnts[:20]:
            area = cv2.contourArea(c)
            if area < 0.015 * img_area:
                continue
            if border_touch_frac(c) > 0.18:
                continue

            rect = cv2.minAreaRect(c)
            (wr, hr) = rect[1]
            if wr < 20 or hr < 20:
                continue
            aspect = max(wr, hr) / max(1.0, min(wr, hr))
            
            # Bonus for passport aspect ratio
            passport_bonus = 0.1 if 1.3 <= aspect <= 1.5 else 0.0
            
            if not (self.ASPECT_MIN <= aspect <= self.ASPECT_MAX):
                continue

            rect_area = wr * hr
            rectangularity = float(area) / (rect_area + 1e-6)
            area_ratio = float(area) / img_area

            # Whiteness bonus
            box_small = cv2.boxPoints(rect).astype(np.float32)
            quad_small = self._order_points(box_small).astype(np.int32)
            mask_q = np.zeros((Hs, Ws), np.uint8)
            cv2.fillPoly(mask_q, [quad_small], 255)
            if (mask_q > 0).any():
                mean_s = float(S[mask_q > 0].mean())
                mean_v = float(V[mask_q > 0].mean())
            else:
                mean_s, mean_v = 128.0, 128.0
            whiteness = (max(0.0, 200.0 - mean_s) / 200.0) * (min(255.0, mean_v) / 255.0)

            score = 0.55 * rectangularity + 0.25 * min(area_ratio, 0.6) + 0.20 * whiteness + passport_bonus
            
            if score > self.config.confidence_threshold:
                self._end_timer('edge_detection')
                return self._warp_from_rect(img_full, rect, scale)
            
            if score > best_score:
                best_score, best = score, rect

        self._end_timer('edge_detection')
        
        if best is None:
            return None
        return self._warp_from_rect(img_full, best, scale)

    def _grabcut_detection(self, img_full: np.ndarray) -> Optional[np.ndarray]:
        self._start_timer('grabcut_detection')
        
        small, scale = self._resize_for_analysis(img_full, side=480)  # Reduced from 640
        Hs, Ws = small.shape[:2]

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        S, V = hsv[:, :, 1], hsv[:, :, 2]
        fg = cv2.bitwise_and(cv2.inRange(S, 0, 120), cv2.inRange(V, 140, 255))
        
        # Smaller kernels
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._create_kernel((3, 3)), 1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self._create_kernel((5, 5)), 1)

        gc = np.full((Hs, Ws), cv2.GC_PR_BGD, np.uint8)
        gc[0:8, :] = cv2.GC_BGD; gc[-8:, :] = cv2.GC_BGD
        gc[:, 0:8] = cv2.GC_BGD; gc[:, -8:] = cv2.GC_BGD
        gc[fg > 0] = cv2.GC_PR_FGD

        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        
        # Use configured iterations (reduced from 3)
        cv2.grabCut(small, gc, None, bgdModel, fgdModel, 
                   self.config.grabcut_iterations, cv2.GC_INIT_WITH_MASK)

        mask = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 1, 0).astype("uint8")
        seg = small * mask[:, :, None]

        gray = cv2.cvtColor(seg, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 30, 100)
        edges = cv2.dilate(edges, self._create_kernel((3, 3)), 1)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        self._end_timer('grabcut_detection')
        
        if not cnts:
            return None

        c = max(cnts, key=cv2.contourArea)
        rect = cv2.minAreaRect(c)
        return self._warp_from_rect(img_full, rect, scale)

    def _detect_document(self, img_full: np.ndarray) -> np.ndarray:
        crop = self._edge_based_detection(img_full)
        if crop is not None:
            # Check if crop is too similar to original (poor cropping)
            orig_area = img_full.shape[0] * img_full.shape[1]
            crop_area = crop.shape[0] * crop.shape[1]
            
            if crop_area > 0.8 * orig_area:  # Barely cropped
                # Try GrabCut for better segmentation
                crop = self._grabcut_detection(img_full)
                if crop is None:
                    crop = self._edge_based_detection(img_full)
            return crop if crop is not None else img_full
            
        crop = self._grabcut_detection(img_full)
        if crop is not None:
            return crop
        return img_full

    # ---------- Main processing pipeline ----------
    def process_image(self, path: str, padding: Optional[int] = None, 
                     debug: bool = False) -> Dict:
        self._cache.clear()  # Clear cache for new image
        self._timings.clear()
        
        self._start_timer('total')
        self._start_timer('read')
        
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to read image: {path}")
        
        self._end_timer('read')
        
        pad = self.default_padding if padding is None else int(padding)

        if debug:
            print(f"Processing {os.path.basename(path)}...")

        # PHASE 1: small-angle deskew
        self._start_timer('skew')
        small, _ = self._resize_for_analysis(img, cache_key='main')
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        skew_angle = self._estimate_skew_fast(gray)
        self._end_timer('skew')

        self._start_timer('rotation')
        if abs(skew_angle) > 0.5:
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), skew_angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))
            if debug:
                print(f"  Deskew: {skew_angle:.2f}°")
        else:
            rotated = img
            skew_angle = 0.0
        self._end_timer('rotation')

        # PHASE 2: border detection and crop
        self._start_timer('detection')
        cropped = self._detect_document(rotated)
        self._end_timer('detection')
        
        self._start_timer('tighten')
        cropped = self._tighten_after_warp(cropped)
        self._end_timer('tighten')
        
        self._start_timer('padding')
        cropped = self._add_padding(cropped, pad)
        self._end_timer('padding')

        self._end_timer('total')
        
        total_angle = float(skew_angle)
        ms = self._timings.get('total', 0)

        if debug and self.config.enable_profiling:
            print(f"  Timing breakdown (ms):")
            for k, v in self._timings.items():
                if k != 'total':
                    print(f"    {k}: {v:.1f}")
            print(f"  Total: {ms:.1f}ms | Shape: {img.shape[:2]} → {cropped.shape[:2]}")

        return {
            "rotation_angle": float(round(total_angle, 2)),
            "skew_angle": float(round(skew_angle, 2)),
            "canonical_rotation": 0,
            "cropped_image": cropped,
            "processing_time_ms": float(round(ms, 2)),
            "original_shape": img.shape,
            "final_shape": cropped.shape,
            "mrz_detected": False,
            "mrz_confidence": 0.0,
            "timings": dict(self._timings) if self.config.enable_profiling else {}
        }


# =======================
#   PARALLEL BATCH PROCESSING
# =======================
def process_single_file(args: Tuple[str, str, str, int, ProcessingConfig]) -> Tuple[str, Dict]:
    """Process a single file (for parallel execution)"""
    fname, input_dir, output_dir, padding, config = args
    processor = OptimizedHybridDocumentProcessor(padding=padding, config=config)
    
    src = os.path.join(input_dir, fname)
    res = processor.process_image(src, padding=padding, debug=False)
    
    out_path = os.path.join(output_dir, "deskew_" + fname)
    cv2.imwrite(out_path, res["cropped_image"])
    
    return fname, res


def process_batch_parallel(
    input_dir: str,
    output_dir: str,
    padding: int = 10,
    include_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"),
    config: Optional[ProcessingConfig] = None,
) -> None:
    """Process batch with parallel processing"""
    os.makedirs(output_dir, exist_ok=True)
    config = config or ProcessingConfig()
    
    files: List[str] = [f for f in sorted(os.listdir(input_dir)) 
                        if f.lower().endswith(include_extensions)]
    
    if not files:
        print("No files found to process")
        return
    
    print(f"Found {len(files)} files to process")
    
    if config.parallel_batch and len(files) > 1:
        # Parallel processing
        n_workers = config.n_workers or max(1, mp.cpu_count() - 1)
        print(f"Using {n_workers} parallel workers")
        
        # Prepare arguments for parallel processing
        args_list = [(f, input_dir, output_dir, padding, config) for f in files]
        
        total_ms = 0.0
        processed = 0
        
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(process_single_file, args): args[0] 
                      for args in args_list}
            
            for future in as_completed(futures):
                try:
                    fname, res = future.result()
                    processed += 1
                    total_ms += res["processing_time_ms"]
                    
                    print(f"[{processed:3d}/{len(files)}] {fname}")
                    print(f"    Deskew: {res['skew_angle']:.2f}° | Time: {res['processing_time_ms']:.1f} ms")
                    print(f"    Shape: {res['original_shape'][:2]} → {res['final_shape'][:2]}")
                    
                except Exception as e:
                    fname = futures[future]
                    print(f"Error processing {fname}: {e}")
    else:
        # Sequential processing
        processor = OptimizedHybridDocumentProcessor(padding=padding, config=config)
        total_ms = 0.0
        
        for i, fname in enumerate(files, 1):
            try:
                src = os.path.join(input_dir, fname)
                res = processor.process_image(src, padding=padding, debug=False)
                out_path = os.path.join(output_dir, "deskew_" + fname)
                cv2.imwrite(out_path, res["cropped_image"])
                
                total_ms += res["processing_time_ms"]
                print(f"[{i:3d}/{len(files)}] {fname}")
                print(f"    Deskew: {res['skew_angle']:.2f}° | Time: {res['processing_time_ms']:.1f} ms")
                print(f"    Shape: {res['original_shape'][:2]} → {res['final_shape'][:2]}")
                
            except Exception as e:
                print(f"Error processing {fname}: {e}")
    
    if files:
        print("=" * 60)
        print(f"Average time: {total_ms/len(files):.1f} ms per image")
        if config.parallel_batch and len(files) > 1:
            print(f"Total wall time saved by parallel processing!")


# =======================
#  PERFORMANCE TESTING
# =======================
def benchmark_configurations(test_image: str, n_runs: int = 5) -> None:
    """Benchmark different configurations to find optimal settings"""
    
    configs = [
        ("Original", ProcessingConfig(detect_max_side=610, skew_thumbnail_size=300, 
                                     grabcut_iterations=3, enable_profiling=True)),
        ("Balanced", ProcessingConfig(detect_max_side=480, skew_thumbnail_size=250, 
                                      grabcut_iterations=2, enable_profiling=True)),
        ("Fast", ProcessingConfig(detect_max_side=400, skew_thumbnail_size=200, 
                                 grabcut_iterations=2, confidence_threshold=0.80, 
                                 enable_profiling=True)),
        ("Ultra-Fast", ProcessingConfig(detect_max_side=320, skew_thumbnail_size=150, 
                                       grabcut_iterations=1, confidence_threshold=0.75, 
                                       enable_profiling=True)),
    ]
    
    print(f"Benchmarking with image: {test_image}")
    print(f"Running {n_runs} iterations per configuration\n")
    
    for name, config in configs:
        processor = OptimizedHybridDocumentProcessor(config=config)
        times = []
        
        for _ in range(n_runs):
            res = processor.process_image(test_image)
            times.append(res["processing_time_ms"])
        
        avg_time = sum(times) / len(times)
        min_time = min(times)
        max_time = max(times)
        
        print(f"{name:12} | Avg: {avg_time:6.1f}ms | Min: {min_time:6.1f}ms | Max: {max_time:6.1f}ms")
        if config.enable_profiling and res.get("timings"):
            print(f"{'':12} | Breakdown: ", end="")
            for k, v in res["timings"].items():
                if k != 'total':
                    print(f"{k}: {v:.0f}ms ", end="")
            print()
    print()


# =======================
#  CLI
# =======================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Optimized Hybrid Document Processor")
    parser.add_argument("--input_dir", "-i", default="input_images")
    parser.add_argument("--output_dir", "-o", default="output_images")
    parser.add_argument("--padding", type=int, default=10)
    parser.add_argument("--ext", nargs="*",
                        default=[".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"])
    
    # Performance options
    parser.add_argument("--speed", choices=["original", "balanced", "fast", "ultra-fast"],
                        default="balanced", help="Speed vs accuracy preset")
    parser.add_argument("--parallel", action="store_true", help="Enable parallel processing")
    parser.add_argument("--workers", type=int, help="Number of parallel workers")
    parser.add_argument("--profile", action="store_true", help="Enable profiling")
    parser.add_argument("--benchmark", type=str, help="Run benchmark on specified image")
    
    args = parser.parse_args()
    
    # Run benchmark if requested
    if args.benchmark:
        benchmark_configurations(args.benchmark)
        exit(0)
    
    # Configure based on speed preset
    config_presets = {
        "original": ProcessingConfig(detect_max_side=610, skew_thumbnail_size=300, 
                                    grabcut_iterations=3),
        "balanced": ProcessingConfig(detect_max_side=480, skew_thumbnail_size=250, 
                                    grabcut_iterations=2),
        "fast": ProcessingConfig(detect_max_side=400, skew_thumbnail_size=200, 
                                grabcut_iterations=2, confidence_threshold=0.80),
        "ultra-fast": ProcessingConfig(detect_max_side=320, skew_thumbnail_size=150, 
                                      grabcut_iterations=1, confidence_threshold=0.75),
    }
    
    config = config_presets[args.speed]
    config.enable_profiling = args.profile
    config.parallel_batch = args.parallel
    if args.workers:
        config.n_workers = args.workers
    
    include_ext = tuple(e.lower() for e in args.ext)
    
    print(f"Configuration: {args.speed}")
    print(f"Parallel processing: {config.parallel_batch}")
    if config.enable_profiling:
        print("Profiling enabled")
    print()
    
    # Process batch
    process_batch_parallel(
        args.input_dir,
        args.output_dir,
        padding=args.padding,
        include_extensions=include_ext,
        config=config
    )