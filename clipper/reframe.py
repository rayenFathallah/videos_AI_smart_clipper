"""Speaker auto-reframe: follow the main face with a full-height 9:16 crop (free, local, CPU).

1. Sample the clip at ~6 fps, detect faces with OpenCV YuNet (Haar cascade fallback).
2. Detect scene cuts, pick + stick to the main speaker per shot.
3. Plan a "camera operator" path: still while the face stays in a dead zone, smooth glide when it
   leaves, hard cut on scene cuts.
4. Emit an FFmpeg sendcmd file that moves the crop window every frame.
"""
from __future__ import annotations

import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

MODEL_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
MODEL = Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
SAMPLE_FPS = 6
ANALYSIS_W = 640


@dataclass
class Track:
    crop_w: int            # crop width in source pixels (full height is used)
    src_w: int
    src_h: int
    xs: np.ndarray         # crop x (source px) per output frame at 30 fps
    face_ratio: float      # share of samples with a face
    crop_on: np.ndarray    # per output frame: True = tracked crop, False = full frame (no speaker in shot)

    def crop_ranges(self) -> list[tuple[float, float]]:
        out, start = [], None
        for i, on in enumerate(list(self.crop_on) + [False]):
            if on and start is None:
                start = i
            elif not on and start is not None:
                out.append((start / 30, i / 30))
                start = None
        return out


def _probe_size(ffmpeg: str, video: Path) -> tuple[int, int]:
    import re
    r = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", r.stderr)
    if not m:
        raise RuntimeError("Could not read video size")
    return int(m.group(1)), int(m.group(2))


def _detector():
    import cv2
    if not MODEL.exists():
        try:
            MODEL.parent.mkdir(exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL)
        except Exception:
            pass
    if MODEL.exists():
        det = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), score_threshold=0.6, nms_threshold=0.3)

        def detect(img):
            h, w = img.shape[:2]
            det.setInputSize((w, h))
            _, faces = det.detect(img)
            return [] if faces is None else [(f[0], f[1], f[2], f[3], f[14]) for f in faces]
        return detect
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def detect(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return [(x, y, w, h, 0.8) for x, y, w, h in cascade.detectMultiScale(gray, 1.15, 5, minSize=(30, 30))]
    return detect


def _sample_frames(ffmpeg: str, video: Path, start: float, dur: float, w: int, h: int):
    ah = int(round(ANALYSIS_W * h / w / 2) * 2)
    p = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", f"{dur:.2f}",
                        "-i", str(video), "-vf", f"fps={SAMPLE_FPS},scale={ANALYSIS_W}:{ah}",
                        "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    n = len(p.stdout) // (ANALYSIS_W * ah * 3)
    return np.frombuffer(p.stdout[:n * ANALYSIS_W * ah * 3], np.uint8).reshape(n, ah, ANALYSIS_W, 3)


def _scene_cuts(frames: np.ndarray) -> np.ndarray:
    """Boolean per sample: True where a new shot starts."""
    small = frames[:, ::8, ::8].astype(np.float32).mean(axis=3)
    cuts = np.zeros(len(frames), bool)
    if len(frames) > 1:
        diff = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2))
        thr = max(28.0, float(np.median(diff) * 4))
        cuts[1:] = diff > thr
    cuts[0] = True
    return cuts


def _pick_targets(dets: list, cuts: np.ndarray, aw: int) -> np.ndarray:
    """Normalized face center x per sample (NaN if none), sticking to the same person within a shot."""
    cx = np.full(len(dets), np.nan)
    prev: Optional[tuple[float, float]] = None   # (center x, size)
    for i, faces in enumerate(dets):
        if cuts[i]:
            prev = None
        if not faces:
            continue
        cands = [((x + w / 2) / aw, w / aw, s) for x, y, w, h, s in faces]
        if prev is None:
            best = max(cands, key=lambda c: c[1] * c[2])           # biggest, most confident face
        else:
            # stay on the same person unless someone else is clearly more prominent
            best = min(cands, key=lambda c: abs(c[0] - prev[0]) - 0.6 * (c[1] - prev[1]))
            biggest = max(cands, key=lambda c: c[1])
            if biggest[1] > prev[1] * 1.8:
                best = biggest
        cx[i] = best[0]
        prev = (best[0], best[1])
    return cx


def _camera_path(cx: np.ndarray, cuts: np.ndarray, crop_frac: float) -> np.ndarray:
    """Dead-zone follower per shot -> smooth normalized crop center per sample."""
    n = len(cx)
    out = np.full(n, 0.5)
    starts = list(np.flatnonzero(cuts)) + [n]
    dead = crop_frac * 0.18
    for a, b in zip(starts[:-1], starts[1:]):
        seg = cx[a:b].copy()
        if np.all(np.isnan(seg)):
            out[a:b] = out[a - 1] if a > 0 else 0.5
            continue
        idx = np.arange(len(seg))
        ok = ~np.isnan(seg)
        seg = np.interp(idx, idx[ok], seg[ok])                     # fill gaps inside the shot
        if np.ptp(seg) < dead * 1.2:                                # barely moves -> locked-off shot
            out[a:b] = np.median(seg)
            continue
        cam = seg[0]
        path = np.empty(len(seg))
        for i, x in enumerate(seg):
            off = x - cam
            if abs(off) > dead:
                cam += (off - np.sign(off) * dead) * 0.35           # glide toward the face
            path[i] = cam
        k = min(len(path), 5)
        if k > 2:
            pad = np.pad(path, (k // 2, k // 2), mode="edge")
            path = np.convolve(pad, np.ones(k) / k, mode="valid")[:len(path)]
        out[a:b] = path
    return out


def analyze(ffmpeg: str, video: Path, start: float, dur: float) -> Optional[Track]:
    w, h = _probe_size(ffmpeg, video)
    crop_w = int(h * 9 / 16) // 2 * 2
    if crop_w >= w:                     # source already vertical/narrow
        return None
    frames = _sample_frames(ffmpeg, video, start, dur, w, h)
    if len(frames) == 0:
        return None
    detect = _detector()
    dets = [detect(f) for f in frames]
    face_ratio = sum(1 for d in dets if d) / len(dets)
    cuts = _scene_cuts(frames)
    cx = _pick_targets(dets, cuts, frames.shape[2])
    centers = _camera_path(cx, cuts, crop_w / w)

    # upsample to 30 fps; keep cuts as hard jumps (nearest sample), glide otherwise (linear)
    n_out = max(1, int(round(dur * 30)))
    t_out = np.arange(n_out) / 30
    t_in = np.arange(len(centers)) / SAMPLE_FPS
    lin = np.interp(t_out, t_in, centers)
    shot_id = np.cumsum(cuts) - 1
    nearest = np.clip(np.round(t_out * SAMPLE_FPS).astype(int), 0, len(centers) - 1)
    nxt = np.clip(np.floor(t_out * SAMPLE_FPS).astype(int) + 1, 0, len(centers) - 1)
    crossing = shot_id[np.clip(np.floor(t_out * SAMPLE_FPS).astype(int), 0, len(centers) - 1)] != shot_id[nxt]
    c = np.where(crossing, centers[nearest], lin)
    xs = np.clip(c * w - crop_w / 2, 0, w - crop_w)

    # per shot: crop only if a speaker is visible in a good share of it
    has_face = np.array([bool(d) for d in dets])
    shot_on = {sid: has_face[shot_id == sid].mean() >= 0.35 for sid in np.unique(shot_id)}
    sample_on = np.array([shot_on[sid] for sid in shot_id])
    crop_on = sample_on[nearest]
    return Track(crop_w, w, h, xs, face_ratio, crop_on)


def write_sendcmd(track: Track, path: Path, target: str = "crop@spk") -> None:
    lines, last = [], None
    for i, x in enumerate(track.xs):
        xi = int(round(x))
        if xi != last:
            lines.append(f"{i / 30:.4f} {target} x {xi};")
            last = xi
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def layout_filter(track: Track, cmd_name: str, fallback_graph: str) -> str:
    """fallback_graph: a '[0:v]...[v0]' layout used for shots without a speaker."""
    x0 = int(round(track.xs[0]))
    crop = (f"fps=30,sendcmd=f={cmd_name},crop@spk=w={track.crop_w}:h={track.src_h}:x={x0}:y=0,"
            f"scale=1080:1920,setsar=1")
    ranges = track.crop_ranges()
    if len(ranges) == 1 and ranges[0][0] == 0 and ranges[0][1] >= len(track.crop_on) / 30:
        return f"[0:v]{crop}[v0]"                     # speaker visible the whole clip
    enable = "+".join(f"between(t,{a:.3f},{b - 0.001:.3f})" for a, b in ranges) or "0"
    fb = fallback_graph.replace("[0:v]", "[rf_src1]", 1).replace("[v0]", "[rf_fb]")
    return (f"[0:v]fps=30,split[rf_src1][rf_src2];{fb};[rf_src2]{crop}[rf_crop];"
            f"[rf_fb][rf_crop]overlay=0:0:enable='{enable}',setsar=1[v0]")
