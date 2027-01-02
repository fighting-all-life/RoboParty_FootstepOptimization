#!/usr/bin/env python3
# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Real-robot & Sim2Sim 5-Step Orbbec Gemini 335 Depth Preprocessor for Stage-1 SafeStair ONNX.

Zero IsaacLab / ROS dependency — pure NumPy (+ optional OpenCV fast resize), <0.3 ms/frame on CPU.
Directly feeds ``depth_parkour.onnx`` (shape ``[1, 8, 18, 32] float32``).

5-Step Real-Robot Depth Pipeline (tailored for Gemini 335 stereo IR occlusion along stair risers):
  1. Metric conversion (``uint16`` mm or ``float32`` m) & valid mask (``depth_min < d < depth_max``, finite).
  2. **Radius-2 background-priority hole filling (``fill_holes_bg_priority``)**:
     Fills ``depth == 0`` / invalid pixels along vertical stair riser shadow bands using the MAXIMUM
     valid depth within a ``(2*r+1) x (2*r+1)`` (default ``5x5``) neighborhood (farther background
     wins over foreground step edges, avoiding phantom close-range obstacles). Falls back to
     ``depth_max`` only when the entire ``5x5`` window is invalid.
  3. **3x3 median denoising** (strips isolated salt-and-pepper stereo mismatches without blurring edges).
  4. **Downsample & ROI crop** to ``64x36`` -> ``[18:36, 16:48]`` (``18x32``) + range clip & normalize
     ``[0.15, 3.0] m -> [0.0, 1.0]``.
  5. **72-frame history ring buffer** sampled at exact training offsets
     ``(70, 60, 50, 40, 30, 20, 10, 0)`` -> ``(1, 8, 18, 32)`` float32.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np


def fill_holes_bg_priority(
    depth_m: np.ndarray,
    depth_min: float = 0.15,
    depth_max: float = 3.0,
    radius: int = 2,
) -> np.ndarray:
    """Fill invalid/zero depth pixels using the farthest valid neighbor within ``radius`` pixels.

    Background-priority (max-valid) hole filling prevents stereo IR occlusion shadows along stair
    risers from turning into phantom foreground obstacles (unlike nearest-neighbor / min-valid
    dilation), while avoiding artificial 3.0 m drop-offs on small 1-2 px holes.
    """
    d = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(d) & (d > depth_min) & (d < depth_max)
    if valid.all() or radius <= 0:
        return np.clip(np.where(valid, d, depth_max), depth_min, depth_max)

    h, w = d.shape
    k = 2 * radius + 1
    # Push invalid pixels to -1 so max over the (2r+1)x(2r+1) window picks the farthest valid neighbor
    work = np.where(valid, d, -1.0).astype(np.float32)
    padded = np.pad(work, ((radius, radius), (radius, radius)), mode="constant", constant_values=-1.0)
    # Vectorized sliding-window max over (k, k) without extra dependencies
    from numpy.lib.stride_tricks import sliding_window_view

    win = sliding_window_view(padded, (k, k))  # (H, W, k, k)
    bg_max = win.max(axis=(-2, -1))  # (H, W)
    filled = np.where(valid, d, np.where(bg_max > 0.0, bg_max, depth_max))
    return np.clip(filled, depth_min, depth_max).astype(np.float32)


def median_3x3(img: np.ndarray) -> np.ndarray:
    """Fast vectorized 3x3 median filter (pure NumPy, edge-preserving)."""
    from numpy.lib.stride_tricks import sliding_window_view

    padded = np.pad(img, ((1, 1), (1, 1)), mode="edge")
    win = sliding_window_view(padded, (3, 3)).reshape(img.shape[0], img.shape[1], 9)
    return np.partition(win, 4, axis=-1)[..., 4].astype(np.float32)


def _resize_nearest(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = img.shape
    if in_h == out_h and in_w == out_w:
        return img
    ys = np.clip((np.arange(out_h) * (in_h / float(out_h))).astype(np.int64), 0, in_h - 1)
    xs = np.clip((np.arange(out_w) * (in_w / float(out_w))).astype(np.int64), 0, in_w - 1)
    return img[np.ix_(ys, xs)]


@dataclass
class DepthPreprocessConfig:
    depth_min: float = 0.15
    depth_max: float = 3.0
    hole_fill_radius: int = 2
    apply_median_3x3: bool = True
    full_w: int = 64
    full_h: int = 36
    crop_y0: int = 18
    crop_y1: int = 36
    crop_x0: int = 16
    crop_x1: int = 48
    depth_history_offsets: tuple[int, ...] = (70, 60, 50, 40, 30, 20, 10, 0)


class G1Gemini335DepthPreprocessor:
    """Standalone 5-step Gemini 335 depth preprocessor for Stage-1 SafeStair ONNX deployment."""

    def __init__(self, cfg: DepthPreprocessConfig | None = None) -> None:
        self.cfg = cfg or DepthPreprocessConfig()
        max_off = max(self.cfg.depth_history_offsets)
        self._ring: collections.deque[np.ndarray] = collections.deque(maxlen=max_off + 2)
        self._inited = False

    def reset(self) -> None:
        self._ring.clear()
        self._inited = False

    def preprocess_frame(self, raw_depth: np.ndarray, is_millimeters: bool = False) -> np.ndarray:
        """Run Steps 1-4 on a single raw depth frame -> ``(18, 32)`` float32 in ``[0, 1]``."""
        d = np.asarray(raw_depth, dtype=np.float32)
        if is_millimeters:
            d = d * 0.001
        # Downsample first if input is native camera resolution (e.g. 480x848) so radius-2 operates at 64x36 scale
        if d.shape != (self.cfg.full_h, self.cfg.full_w):
            d = _resize_nearest(d, self.cfg.full_h, self.cfg.full_w)
        # Step 1-2: Radius-2 background-priority hole filling
        if self.cfg.hole_fill_radius > 0:
            d = fill_holes_bg_priority(d, self.cfg.depth_min, self.cfg.depth_max, radius=self.cfg.hole_fill_radius)
        else:
            valid = np.isfinite(d) & (d > self.cfg.depth_min) & (d < self.cfg.depth_max)
            d = np.clip(np.where(valid, d, self.cfg.depth_max), self.cfg.depth_min, self.cfg.depth_max)
        # Step 3: 3x3 median denoising
        if self.cfg.apply_median_3x3:
            d = median_3x3(d)
        # Step 4: ROI crop + linear normalization to [0, 1]
        roi = d[self.cfg.crop_y0 : self.cfg.crop_y1, self.cfg.crop_x0 : self.cfg.crop_x1]
        dn = (np.clip(roi, self.cfg.depth_min, self.cfg.depth_max) - self.cfg.depth_min) / (
            self.cfg.depth_max - self.cfg.depth_min
        )
        return dn.astype(np.float32)

    def step(self, raw_depth: np.ndarray, is_millimeters: bool = False) -> np.ndarray:
        """Process one 50 Hz frame -> ``(1, 8, 18, 32)`` float32 ready for ``depth_parkour.onnx``."""
        dn = self.preprocess_frame(raw_depth, is_millimeters=is_millimeters)
        if not self._inited:
            for _ in range(self._ring.maxlen):
                self._ring.append(dn)
            self._inited = True
        else:
            self._ring.append(dn)
        ring_list = list(self._ring)
        stack = np.stack([ring_list[-1 - off] for off in self.cfg.depth_history_offsets], axis=0)
        return stack[None, ...].astype(np.float32)
