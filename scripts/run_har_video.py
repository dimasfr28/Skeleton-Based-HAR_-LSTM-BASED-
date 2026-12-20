#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_har_video.py - Inference Human Activity Recognition (HAR) dari VIDEO
==========================================================================

Alur:
  video -> YOLOv8 Pose (17 keypoint / frame) -> resample ke 30 fps
        -> preprocessing (confidence < threshold / NaN / (0,0) -> interpolasi)
        -> fitur E7 (sudut sendi + kecepatan sudut + gerak global = 25 fitur)
        -> standardisasi (scaler dari training) -> sliding window T frame
        -> model LSTM/GRU (.keras) -> probabilitas 7 kelas
        -> label per window, per frame, dan rangkuman kejadian (termasuk alarm jatuh)

Semua fungsi preprocessing & feature engineering DISALIN APA ADANYA dari notebook
HAR_Skeleton_YOLOv8.ipynb, supaya fitur saat inference identik dengan saat training.

Batas interpolasi (SAMA dengan notebook, MAX_INTERP_GAP = 0.5 detik):
  keypoint yang hilang > 0.5 detik tidak diinterpolasi (dibiarkan NaN -> 0 setelah scaling),
  kecuali frame 'no_person' (seluruh kerangka hilang) yang tetap diinterpolasi.

Tambahan khusus inference (video panjang, bisa ada > 1 orang):
  --person track      ikuti orang yang sama antar frame (dulu: box terbesar tiap frame,
                      sehingga bisa loncat ke orang lain)
  --max-jump 0.5      pecah segmen bila keypoint loncat > 0.5 x tinggi orang dalam 1 frame
                      (ganti orang / potongan video)
  Pakai --person largest --max-jump 0 --max-interp-gap -1 untuk perilaku versi lama.

Konfigurasi default = hasil notebook:
  fitur      : E7_ang_temp  -> blok ang + vel_ang + glob (25 fitur)
  confidence : thr0.5_interp (threshold 0.5 + interpolasi)
  window     : T = 50 frame (data training direkam/diambil pada 30 fps)

Contoh pemakaian:
  python scripts/run_har_video.py --video input.mp4
  python scripts/run_har_video.py --video input.mp4 --model outputs/models/lstm_model.keras --save-video
  python scripts/run_har_video.py --keypoints-csv keypoints.csv      # lewati YOLO, pakai keypoint yang sudah ada

  REALTIME (kamera):
  python scripts/run_har_video.py --camera 0                         # webcam
  python scripts/run_har_video.py --camera rtsp://user:pass@ip/stream # kamera IP
  python scripts/run_har_video.py --camera 0 --device 0 --save-video # YOLO di GPU + rekam hasil
  python scripts/run_har_video.py --video input.mp4 --realtime       # uji mode realtime pakai file video

Output (default di folder outputs/inference/<nama_video>/):
  keypoints.csv          keypoint per frame (format sama dengan sheet 'Frames')
  window_predictions.csv probabilitas tiap window
  frame_predictions.csv  label & probabilitas per frame (rata-rata semua window yang mencakup frame)
  events.csv             rangkuman: label berurutan beserta waktu mulai/selesai
  annotated.mp4          video dengan skeleton + label (jika --save-video)
  Mode realtime: realtime_predictions.csv (1 baris tiap prediksi) & realtime_annotated.mp4 (jika --save-video)

Kebutuhan: pip install ultralytics opencv-python tensorflow pandas numpy
"""
import os
import json
import argparse
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"     # CPU saja (YOLO & TensorFlow); harus sebelum import keduanya
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Konstanta (sama dengan notebook)
# ----------------------------------------------------------------------------
KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear",
             "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
             "left_wrist", "right_wrist", "left_hip", "right_hip",
             "left_knee", "right_knee", "left_ankle", "right_ankle"]
KP = {k: i for i, k in enumerate(KEYPOINTS)}
N_KP = len(KEYPOINTS)

CLASS_NAMES = ["sitting_down", "sitting", "standing", "standing_up",
               "walking", "falling", "falling_down"]          # index == class_id
FALL_CLASSES = [5, 6]                                        # falling, falling_down
N_CLASSES = len(CLASS_NAMES)

ANGLE_DEFS = {
    "left_elbow_angle":     ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow_angle":    ("right_shoulder", "right_elbow", "right_wrist"),
    "left_shoulder_angle":  ("left_hip", "left_shoulder", "left_elbow"),
    "right_shoulder_angle": ("right_hip", "right_shoulder", "right_elbow"),
    "left_hip_angle":       ("left_shoulder", "left_hip", "left_knee"),
    "right_hip_angle":      ("right_shoulder", "right_hip", "right_knee"),
    "left_knee_angle":      ("left_hip", "left_knee", "left_ankle"),
    "right_knee_angle":     ("right_hip", "right_knee", "right_ankle"),
}

MAX_INTERP_GAP = 0.5   # detik; HARUS sama dengan MAX_INTERP_GAP di notebook saat training
DEFAULT_CONF = {"name": "thr0.5_interp", "threshold": 0.5, "max_gap": MAX_INTERP_GAP}
PAD_VALUE = -99.0      # nilai padding untuk lapisan Masking (sama dengan training)
CLIP = 10.0            # clip z-score (sama dengan training)

COCO_EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11),
              (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


# ----------------------------------------------------------------------------
# Preprocessing & feature engineering (DISALIN DARI NOTEBOOK)
# ----------------------------------------------------------------------------
def _interp_nan_1d(t, v):
    ok = np.isfinite(v)
    if ok.sum() == 0:
        return v
    if ok.sum() == 1:
        return np.full_like(v, v[ok][0])
    return np.interp(t, t[ok], v[ok])


def _long_gap_mask(t, valid, max_gap):
    """True pada (frame, keypoint) yang berada di jeda tidak-valid lebih panjang dari
    max_gap detik, TETAPI hanya di frame yang orangnya terdeteksi (ada keypoint lain valid).

    * Panjang jeda = waktu frame valid sesudah - waktu frame valid sebelum.
      Jeda di ujung sequence diukur dari ujung sequence ke frame valid terdekat.
    * Frame 'no_person' (semua keypoint kosong) tidak ikut dikosongkan: seluruh kerangka
      diinterpolasi bersama-sama, jadi bentuk tubuh tetap utuh seperti sebelumnya."""
    n, k = valid.shape
    person = valid.any(axis=1)
    out = np.zeros_like(valid)
    for j in range(k):
        v = valid[:, j]
        if not v.any():
            continue                                    # tidak pernah valid -> sudah NaN
        i = 0
        while i < n:
            if v[i]:
                i += 1
                continue
            e = i
            while e < n and not v[e]:
                e += 1
            t0 = t[i - 1] if i > 0 else t[0]            # frame valid sebelum jeda / ujung awal
            t1 = t[e] if e < n else t[n - 1]            # frame valid sesudah jeda / ujung akhir
            if t1 - t0 > max_gap:
                out[i:e, j] = person[i:e]
            i = e
    return out


def preprocess_keypoints(r, threshold=0.3, max_gap=MAX_INTERP_GAP):
    """Menangani keypoint hilang / confidence rendah.

    * Koordinat NaN (frame 'no_person') atau (0,0) TIDAK dianggap valid.
    * Keypoint dengan confidence < threshold dianggap hilang.
    * Keypoint hilang diisi interpolasi linear terhadap waktu di dalam sequence
      (tepi diisi nilai valid terdekat).
    * BATAS INTERPOLASI: jika keypoint hilang lebih lama dari max_gap detik (mis. wajah
      saat orang membelakangi kamera), keypoint itu TIDAK diinterpolasi dan dibiarkan NaN.
      max_gap=None -> interpolasi tanpa batas (perilaku versi lama).
    * Keypoint yang tidak pernah valid di seluruh sequence tetap NaN.
      NaN nanti diisi 0 (= rata-rata) setelah standardisasi.
    Return: X, Y (imputasi), valid mask (bool)."""
    X, Y, C, t = r["X"], r["Y"], r["C"], r["t"]
    valid = np.isfinite(X) & np.isfinite(Y) & np.isfinite(C) & ~((X == 0) & (Y == 0))
    valid &= np.nan_to_num(C, nan=0.0) >= threshold
    Xm = np.where(valid, X, np.nan)
    Ym = np.where(valid, Y, np.nan)
    Xi = np.column_stack([_interp_nan_1d(t, Xm[:, j]) for j in range(N_KP)])
    Yi = np.column_stack([_interp_nan_1d(t, Ym[:, j]) for j in range(N_KP)])
    if max_gap is not None:
        long_gap = _long_gap_mask(t, valid, max_gap)
        Xi[long_gap] = np.nan
        Yi[long_gap] = np.nan
    return Xi, Yi, valid


def _rolling(a, w, fn="mean"):
    """Rolling (centered) per kolom, NaN-aware, panjang tetap."""
    df = pd.DataFrame(a)
    r = df.rolling(w, center=True, min_periods=1)
    return (r.mean() if fn == "mean" else r.median()).values


def _mid(X, Y, a, b):
    """Titik tengah dua keypoint; bila salah satu hilang pakai yang tersedia."""
    mx = np.nanmean(np.column_stack([X[:, KP[a]], X[:, KP[b]]]), axis=1)
    my = np.nanmean(np.column_stack([Y[:, KP[a]], Y[:, KP[b]]]), axis=1)
    return mx, my


def body_reference(X, Y):
    """Pusat tubuh (pelvis = midpoint hip kiri-kanan) dan skala tubuh (torso length).
    Fallback pusat: mid-shoulder -> centroid keypoint valid.
    Skala: jarak mid-shoulder ke mid-hip, dihaluskan rolling median (31 frame, ~1 s)
    agar stabil; dibatasi minimal 25% median sequence; fallback = 1/3 tinggi bbox."""
    with np.errstate(all="ignore"):
        px, py = _mid(X, Y, "left_hip", "right_hip")
        sx, sy = _mid(X, Y, "left_shoulder", "right_shoulder")
        cx, cy = np.nanmean(X, axis=1), np.nanmean(Y, axis=1)
        px = np.where(np.isfinite(px), px, np.where(np.isfinite(sx), sx, cx))
        py = np.where(np.isfinite(py), py, np.where(np.isfinite(sy), sy, cy))
        torso = np.hypot(sx - px, sy - py)
        bw = np.nanmax(X, axis=1) - np.nanmin(X, axis=1)
        bh = np.nanmax(Y, axis=1) - np.nanmin(Y, axis=1)
        diag = np.hypot(bw, bh)
        torso = np.where(np.isfinite(torso) & (torso > 1), torso, np.nan)
        sc = _rolling(torso[:, None], 31, "median")[:, 0]
        med = np.nanmedian(sc) if np.isfinite(sc).any() else np.nan
        if np.isfinite(med):
            sc = np.where(np.isfinite(sc), sc, med)
            sc = np.maximum(sc, 0.25 * med)
        else:
            sc = diag / 3.0
        sc = np.where(np.isfinite(sc) & (sc > 1), sc, 100.0)
    return px, py, sc, bw, bh


def normalize_bbox(X, Y):
    """E2a - Normalisasi bounding box: pusat bbox sebagai origin, dibagi sisi terpanjang
    bbox (aspect ratio dipertahankan, penting untuk membedakan tegak vs berbaring)."""
    with np.errstate(all="ignore"):
        x0, x1 = np.nanmin(X, 1, keepdims=True), np.nanmax(X, 1, keepdims=True)
        y0, y1 = np.nanmin(Y, 1, keepdims=True), np.nanmax(Y, 1, keepdims=True)
        S = np.maximum(np.maximum(x1 - x0, y1 - y0), 1.0)
        return (X - (x0 + x1) / 2) / S, (Y - (y0 + y1) / 2) / S


def normalize_body_size(X, Y):
    """E2b - Normalisasi dimensi tubuh: centroid keypoint sebagai origin, dibagi
    RMS jarak keypoint ke centroid (ukuran tubuh ala Procrustes)."""
    with np.errstate(all="ignore"):
        cx, cy = np.nanmean(X, 1, keepdims=True), np.nanmean(Y, 1, keepdims=True)
        s = np.sqrt(np.nanmean((X - cx) ** 2 + (Y - cy) ** 2, axis=1, keepdims=True))
        s = np.maximum(np.nan_to_num(s, nan=1.0), 1.0)
        return (X - cx) / s, (Y - cy) / s


def normalize_body_centered(X, Y, ref):
    """E3 - Body-centered: translasi ke pelvis lalu dibagi torso length."""
    px, py, sc = ref[0], ref[1], ref[2]
    return (X - px[:, None]) / sc[:, None], (Y - py[:, None]) / sc[:, None]


def extract_joint_angles(X, Y):
    """Sudut sendi 2D (radian / pi -> [0,1]) dari triplet keypoint dengan rumus
    theta = arccos( (BA . BC) / (|BA| |BC|) ). NaN bila keypoint hilang.
    Body inclination: sudut vektor pelvis->mid-shoulder terhadap arah vertikal atas
    gambar (0 = tegak, 0.5 = horizontal / berbaring, 1 = terbalik)."""
    out, names = [], []
    with np.errstate(all="ignore"):
        for name, (a, b, c) in ANGLE_DEFS.items():
            bax, bay = X[:, KP[a]] - X[:, KP[b]], Y[:, KP[a]] - Y[:, KP[b]]
            bcx, bcy = X[:, KP[c]] - X[:, KP[b]], Y[:, KP[c]] - Y[:, KP[b]]
            den = np.hypot(bax, bay) * np.hypot(bcx, bcy)
            cosv = np.where(den > 1e-9, (bax * bcx + bay * bcy) / den, np.nan)
            out.append(np.arccos(np.clip(cosv, -1, 1)) / np.pi)
            names.append(name)
        px, py = _mid(X, Y, "left_hip", "right_hip")
        sx, sy = _mid(X, Y, "left_shoulder", "right_shoulder")
        vx, vy = sx - px, sy - py
        n = np.hypot(vx, vy)
        cosv = np.where(n > 1e-9, -vy / n, np.nan)       # sumbu y gambar mengarah ke bawah
        out.append(np.arccos(np.clip(cosv, -1, 1)) / np.pi)
        names.append("body_inclination")
    return np.column_stack(out), names


def _deriv(a, t):
    """Turunan terhadap waktu nyata (detik) dengan np.gradient (aman utk jeda frame)."""
    if len(t) < 2:
        return np.zeros_like(a)
    return np.gradient(a, t, axis=0)


def extract_temporal_features(P, t, smooth=5):
    """Velocity & acceleration (per detik) dari matriks fitur P (n, d).
    P dihaluskan rolling mean (5 frame) sebelum diturunkan untuk meredam jitter pose."""
    Ps = _rolling(P, smooth, "mean")
    v = _deriv(Ps, t)
    a = _deriv(_rolling(v, smooth, "mean"), t)
    return v, a


def global_motion_features(X, Y, t, ref, smooth=5):
    """Fitur gerak global (invarian skala kamera):
    - kecepatan & percepatan pelvis (dalam satuan torso-length / detik)
    - tinggi relatif tubuh  h_rel = tinggi bbox / torso length
    - aspect ratio bbox (lebar / tinggi)
    - laju perubahan tinggi relatif  d(h_rel)/dt"""
    px, py, sc, bw, bh = ref
    P = np.column_stack([px / sc, py / sc])
    v, a = extract_temporal_features(P, t, smooth)
    with np.errstate(all="ignore"):
        h_rel = bh / sc
        aspect = bw / np.maximum(bh, 1.0)
    dh = _deriv(_rolling(h_rel[:, None], smooth, "mean"), t)
    return np.column_stack([v, a, h_rel, aspect, dh])


def compute_feature_blocks(r, conf_cfg=DEFAULT_CONF):
    """Menghitung semua blok fitur level-frame untuk satu sequence."""
    X, Y, _ = preprocess_keypoints(r, conf_cfg["threshold"], conf_cfg.get("max_gap", MAX_INTERP_GAP))
    t = r["t"]
    ref = body_reference(X, Y)
    B = {}
    B["raw"] = np.column_stack([X, Y])
    bx, by = normalize_bbox(X, Y);            B["bbox"] = np.column_stack([bx, by])
    cx, cy = normalize_body_size(X, Y);       B["cent"] = np.column_stack([cx, cy])
    ex, ey = normalize_body_centered(X, Y, ref); B["body"] = np.column_stack([ex, ey])
    ang, _ = extract_joint_angles(X, Y);      B["ang"] = ang
    for k in ["bbox", "cent", "body"]:
        v, a = extract_temporal_features(B[k], t)
        B["vel_" + k], B["acc_" + k] = v, a
    va, _ = extract_temporal_features(ang, t); B["vel_ang"] = va
    B["glob"] = global_motion_features(X, Y, t, ref)
    return {k: v.astype(np.float32) for k, v in B.items()}


class FeatureScaler:
    """Standardisasi z-score NaN-aware yang di-FIT HANYA pada frame training.
    NaN setelah scaling -> 0 (rata-rata), nilai di-clip ke [-CLIP, CLIP]."""

    def fit(self, feats, train_ids):
        A = np.concatenate([feats[s] for s in train_ids], axis=0).astype(np.float64)
        A[~np.isfinite(A)] = np.nan
        self.mean_ = np.nan_to_num(np.nanmean(A, 0), nan=0.0)
        sd = np.nan_to_num(np.nanstd(A, 0), nan=1.0)
        self.std_ = np.where(sd < 1e-8, 1.0, sd)
        return self

    def transform_one(self, a):
        z = (a - self.mean_) / self.std_
        z = np.where(np.isfinite(z), z, 0.0)
        return np.clip(z, -CLIP, CLIP).astype(np.float32)

    def transform(self, feats, ids=None):
        ids = feats.keys() if ids is None else ids
        return {s: self.transform_one(feats[s]) for s in ids}

    def to_dict(self):
        return {"mean": self.mean_.tolist(), "std": self.std_.tolist()}

# ----------------------------------------------------------------------------
# 1. Ekstraksi keypoint dari video dengan YOLOv8 Pose
# ----------------------------------------------------------------------------
def _frame_times(video_fps, n_frames, target_fps):
    """Pilih frame supaya laju sampling = target_fps (data training 30 fps).
    Return: list (indeks_frame_video, waktu_detik)."""
    keep, next_t = [], 0.0
    step = 1.0 / target_fps
    for i in range(n_frames):
        t = i / video_fps
        if t + 1e-9 >= next_t:
            keep.append((i, t))
            next_t += step
    return keep


def _pick_person(res, mode="track", prev=None):
    """Pilih satu orang dari hasil YOLO (dataset training berisi 1 orang per video).
    mode 'track'    : orang yang paling dekat dengan orang di frame sebelumnya (prev = pusat
                      box & tinggi box); jika belum ada / hilang -> box terbesar.
                      Mencegah model 'loncat' ke orang lain di tengah video.
    mode 'largest'  : box terbesar di setiap frame (versi lama, bisa berganti orang).
    mode 'confident': box dengan confidence deteksi tertinggi."""
    if res.keypoints is None or res.boxes is None or len(res.boxes) == 0:
        return None
    xy = res.keypoints.xy.cpu().numpy()                     # (n, 17, 2), piksel frame asli
    conf = res.keypoints.conf
    conf = conf.cpu().numpy() if conf is not None else np.ones(xy.shape[:2])
    boxes = res.boxes.xyxy.cpu().numpy()
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    if mode == "confident":
        k = int(np.argmax(res.boxes.conf.cpu().numpy()))
    elif mode == "track" and prev is not None:
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        d = np.hypot(cx - prev[0], cy - prev[1])
        k = int(np.argmin(d))
        if d[k] > 0.5 * prev[2]:                             # tidak ada yang dekat -> anggap hilang
            return None
    else:
        k = int(np.argmax(area))
    b = boxes[k]
    return xy[k], conf[k], ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[3] - b[1], 1.0))


def extract_keypoints(video_path, yolo_path, target_fps=30.0, device=None, imgsz=640,
                      det_conf=0.25, person="track", lost_after=1.0, verbose=True):
    """Menjalankan YOLOv8 Pose pada video. Frame tanpa orang -> NaN (sama seperti 'no_person'
    di dataset). Koordinat dalam piksel frame asli. Return DataFrame format sheet 'Frames'."""
    import cv2
    from ultralytics import YOLO
    model = YOLO(yolo_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Video tidak bisa dibuka: {video_path}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    keep = dict(_frame_times(vfps, n, min(target_fps, vfps)))
    if verbose:
        print(f"Video: {W}x{H}, {vfps:.2f} fps, {n} frame -> diproses {len(keep)} frame (~{min(target_fps, vfps):.0f} fps)")
    rows, i = [], 0
    prev, prev_t = None, -np.inf                  # orang yang sedang diikuti (mode 'track')
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in keep:
            res = model.predict(frame, imgsz=imgsz, conf=det_conf, device=device, verbose=False)[0]
            if prev is not None and keep[i] - prev_t > lost_after:
                prev = None                          # hilang terlalu lama -> cari ulang (box terbesar)
            p = _pick_person(res, person, prev)
            if p is not None:
                prev, prev_t = p[2], keep[i]
            row = {"frame_index": i, "time_seconds": keep[i], "pose_status": "detected" if p else "no_person"}
            for j, k in enumerate(KEYPOINTS):
                if p is None:
                    row[k + "_x"] = row[k + "_y"] = row[k + "_conf"] = np.nan
                else:
                    row[k + "_x"], row[k + "_y"], row[k + "_conf"] = float(p[0][j, 0]), float(p[0][j, 1]), float(p[1][j])
            rows.append(row)
            if verbose and len(rows) % 300 == 0:
                print(f"  {len(rows)}/{len(keep)} frame")
        i += 1
    cap.release()
    df = pd.DataFrame(rows)
    df.attrs.update(width=W, height=H, video_fps=vfps)
    return df


# ----------------------------------------------------------------------------
# 2. Segmentasi: pisahkan bagian video yang orangnya hilang terlalu lama
# ----------------------------------------------------------------------------
def identity_jumps(kp, max_jump=0.5):
    """Frame di mana pinggul 'pindah' > max_jump x tinggi orang hanya dalam 1 frame.
    Itu bukan gerakan manusia (jalan ~0.01 x tinggi/frame, jatuh ~0.05), melainkan YOLO
    berpindah ke orang lain / objek lain. Return array indeks baris (awal identitas baru)."""
    X = kp[[k + "_x" for k in KEYPOINTS]].values.astype(float)
    Y = kp[[k + "_y" for k in KEYPOINTS]].values.astype(float)
    with np.errstate(all="ignore"):
        hx = np.nanmean(X[:, [KP["left_hip"], KP["right_hip"]]], 1)
        hy = np.nanmean(Y[:, [KP["left_hip"], KP["right_hip"]]], 1)
        h = np.nanmax(Y, 1) - np.nanmin(Y, 1)
    ok = np.where(np.isfinite(hx))[0]
    jumps = []
    for a, b in zip(ok[:-1], ok[1:]):
        hh = np.nanmax([h[a], h[b], 1.0])
        if np.hypot(hx[b] - hx[a], hy[b] - hy[a]) > max_jump * hh:
            jumps.append(b)
    return np.array(jumps, dtype=int)


def split_segments(kp, max_gap=1.0, min_frames=5, max_jump=0.5):
    """Interpolasi hanya dilakukan di dalam segmen (seperti di dalam sequence saat training).
    Video dipecah jika (1) orang tidak terdeteksi > max_gap detik, atau (2) terjadi lompatan
    identitas (lihat identity_jumps), supaya fitur tidak mencampur dua orang berbeda.
    Return list array indeks baris kp."""
    present = kp[[k + "_x" for k in KEYPOINTS]].notna().any(axis=1).values
    t = kp["time_seconds"].values
    cut = set(identity_jumps(kp, max_jump).tolist()) if max_jump else set()
    segs, cur, last_t = [], [], None
    for i in range(len(kp)):
        if present[i]:
            if cur and ((last_t is not None and t[i] - last_t > max_gap) or i in cut):
                segs.append(cur); cur = []
            cur.append(i); last_t = t[i]
        elif cur and t[i] - last_t > max_gap:
            segs.append(cur); cur = []
    if cur:
        segs.append(cur)
    # sertakan frame kosong pendek di antara frame terdeteksi (akan diinterpolasi)
    out = []
    for s in segs:
        idx = np.arange(s[0], s[-1] + 1)
        if len(idx) >= min_frames:
            out.append(idx)
    return out


# ----------------------------------------------------------------------------
# 3. Fitur -> window -> prediksi
# ----------------------------------------------------------------------------
def load_model(model_path):
    import keras
    model = keras.models.load_model(model_path)
    with open(model_path + ".scaler.json") as f:
        sc = json.load(f)
    scaler = FeatureScaler()
    scaler.mean_, scaler.std_ = np.array(sc["mean"]), np.array(sc["std"])
    return model, scaler


def segment_features(kp_seg, blocks, conf_cfg, scaler):
    t = kp_seg["time_seconds"].values.astype(np.float64)
    r = dict(t=t - t[0],
             X=kp_seg[[k + "_x" for k in KEYPOINTS]].values.astype(np.float64),
             Y=kp_seg[[k + "_y" for k in KEYPOINTS]].values.astype(np.float64),
             C=kp_seg[[k + "_conf" for k in KEYPOINTS]].values.astype(np.float64))
    B = compute_feature_blocks(r, conf_cfg)
    F = np.concatenate([B[b] for b in blocks], axis=1)
    if F.shape[1] != len(scaler.mean_):
        raise ValueError(f"Jumlah fitur {F.shape[1]} tidak sama dengan scaler ({len(scaler.mean_)}). "
                         "Periksa --blocks (harus sama dengan saat training).")
    return scaler.transform_one(F)


def window_starts(n, T, stride):
    """Sama dengan create_sequences di notebook: window terakhir selalu menutup akhir segmen;
    segmen lebih pendek dari T -> 1 window (di-padding + masking)."""
    if n <= T:
        return [0]
    st = list(range(0, n - T + 1, stride))
    if st[-1] != n - T:
        st.append(n - T)
    return st


def predict_segment(model, Z, T, stride, batch=256):
    starts = window_starts(len(Z), T, stride)
    X = np.full((len(starts), T, Z.shape[1]), PAD_VALUE, dtype=np.float32)
    for k, s0 in enumerate(starts):
        w = Z[s0:s0 + T]
        X[k, :len(w)] = w
    P = np.concatenate([model.predict_on_batch(X[k:k + batch]) for k in range(0, len(X), batch)])
    return starts, P


def run_inference(kp, model, scaler, T=50, stride=10, blocks=("ang", "vel_ang", "glob"),
                  conf_cfg=DEFAULT_CONF, max_gap=1.0, fall_threshold=0.5, max_jump=0.5):
    """Return (window_df, frame_df)."""
    win_rows = []
    Pf = np.zeros((len(kp), N_CLASSES)); cnt = np.zeros(len(kp))
    for sid, idx in enumerate(split_segments(kp, max_gap, max_jump=max_jump)):
        seg = kp.iloc[idx]
        Z = segment_features(seg, list(blocks), conf_cfg, scaler)
        starts, P = predict_segment(model, Z, T, stride)
        tt = seg["time_seconds"].values
        for s0, p in zip(starts, P):
            e = min(s0 + T, len(seg)) - 1
            win_rows.append(dict(segment=sid, start_time=tt[s0], end_time=tt[e],
                                 start_frame=int(seg["frame_index"].iloc[s0]), end_frame=int(seg["frame_index"].iloc[e]),
                                 pred=CLASS_NAMES[int(p.argmax())], confidence=float(p.max()),
                                 fall_prob=float(p[FALL_CLASSES].sum()),
                                 **{f"p_{c}": float(p[i]) for i, c in enumerate(CLASS_NAMES)}))
            Pf[idx[s0:e + 1]] += p; cnt[idx[s0:e + 1]] += 1
    win = pd.DataFrame(win_rows)
    has = cnt > 0
    Pf[has] /= cnt[has, None]
    fr = kp[["frame_index", "time_seconds"]].copy()
    fr["pred"] = np.where(has, np.array(CLASS_NAMES)[Pf.argmax(1)], "no_person")
    fr["confidence"] = np.where(has, Pf.max(1), np.nan)
    fr["fall_prob"] = np.where(has, Pf[:, FALL_CLASSES].sum(1), np.nan)
    fr["fall_alarm"] = fr["fall_prob"] >= fall_threshold
    for i, c in enumerate(CLASS_NAMES):
        fr[f"p_{c}"] = np.where(has, Pf[:, i], np.nan)
    return win, fr


def summarize_events(fr):
    """Gabungkan frame berurutan dengan label sama menjadi satu kejadian."""
    ev, start = [], 0
    labels, t = fr["pred"].values, fr["time_seconds"].values
    for i in range(1, len(fr) + 1):
        if i == len(fr) or labels[i] != labels[start]:
            ev.append(dict(label=labels[start], start_time=round(float(t[start]), 3),
                           end_time=round(float(t[i - 1]), 3), duration=round(float(t[i - 1] - t[start]), 3),
                           n_frames=i - start, fall_alarm=bool(fr["fall_alarm"].values[start:i].any())))
            start = i
    return pd.DataFrame(ev)


# ----------------------------------------------------------------------------
# 4. Video beranotasi
# ----------------------------------------------------------------------------
def write_annotated_video(video_path, kp, fr, out_path, target_fps=30.0):
    import cv2
    cap = cv2.VideoCapture(video_path)
    vfps = cap.get(cv2.CAP_PROP_FPS) or target_fps
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = min(target_fps, vfps)
    vw = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))
    by_frame = {int(f): i for i, f in enumerate(kp["frame_index"].values)}
    X = kp[[k + "_x" for k in KEYPOINTS]].values; Y = kp[[k + "_y" for k in KEYPOINTS]].values
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in by_frame:
            j = by_frame[i]
            for a, b in COCO_EDGES:
                if np.isfinite([X[j, a], Y[j, a], X[j, b], Y[j, b]]).all():
                    cv2.line(frame, (int(X[j, a]), int(Y[j, a])), (int(X[j, b]), int(Y[j, b])), (0, 255, 0), 2)
            for k in range(N_KP):
                if np.isfinite(X[j, k]):
                    cv2.circle(frame, (int(X[j, k]), int(Y[j, k])), 4, (0, 200, 255), -1)
            lab, cf, fp = fr["pred"].iloc[j], fr["confidence"].iloc[j], fr["fall_prob"].iloc[j]
            alarm = bool(fr["fall_alarm"].iloc[j])
            txt = f"{lab}" + (f" ({cf:.2f})" if np.isfinite(cf) else "")
            cv2.rectangle(frame, (10, 10), (520, 95), (0, 0, 0), -1)
            cv2.putText(frame, txt, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
            if np.isfinite(fp):
                cv2.putText(frame, f"P(jatuh) = {fp:.2f}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
            if alarm:
                cv2.rectangle(frame, (0, 0), (W - 1, H - 1), (0, 0, 255), 12)
                cv2.putText(frame, "FALL DETECTED", (W // 2 - 220, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
            vw.write(frame)
        i += 1
    cap.release(); vw.release()


# ----------------------------------------------------------------------------
# 5. Mode REALTIME (kamera / stream / video yang diputar seperti kamera)
# ----------------------------------------------------------------------------
# Bedanya dengan mode offline:
#   * offline : semua frame video diproses YOLO dulu -> baru fitur & prediksi untuk seluruh video.
#   * realtime: setiap frame langsung diproses YOLO lalu disimpan di BUFFER beberapa detik terakhir.
#               Setiap `stride` frame, fitur dihitung ulang dari buffer dan model memprediksi
#               window T frame terakhir. Tidak ada tahap "extract semua frame dulu".
# Agar fitur sama dengan saat training (rolling median torso 31 frame, smoothing 5 frame,
# interpolasi <= 0,5 s butuh frame SESUDAH-nya), window yang diprediksi adalah window yang
# berakhir `lag` detik yang lalu (default 0,5 s). Jadi label yang tampil terlambat +-0,5 s.

def resample_keypoints(ts, XY, C, grid):
    """Menyamakan laju sampling ke grid 30 fps (data training 30 fps).
    Jika YOLO hanya sanggup mis. 15 fps, posisi keypoint di antara dua frame diisi interpolasi
    linear; jika salah satu tetangga kosong (NaN) dipakai frame terdekat.
    ts (n,), XY (n,17,2), C (n,17), grid (m,) -> X, Y, C (m,17)."""
    ts = np.asarray(ts, dtype=np.float64)
    j = np.clip(np.searchsorted(ts, grid), 1, len(ts) - 1)
    i0, i1 = j - 1, j
    w = np.clip((grid - ts[i0]) / np.maximum(ts[i1] - ts[i0], 1e-9), 0, 1)[:, None]
    near = np.where(w[:, 0] < 0.5, i0, i1)
    out = []
    for A in (XY[..., 0], XY[..., 1], C):
        a0, a1 = A[i0], A[i1]
        lin = a0 * (1 - w) + a1 * w
        out.append(np.where(np.isfinite(a0) & np.isfinite(a1), lin, A[near]))
    return out


class RealtimeHAR:
    """Buffer keypoint + prediksi berkala untuk input streaming."""

    def __init__(self, model, scaler, T=50, stride=10, blocks=("ang", "vel_ang", "glob"),
                 conf_cfg=DEFAULT_CONF, fps=30.0, lag=0.5, context=0.6, max_gap=1.0,
                 max_jump=0.5, smooth=3, fall_threshold=0.5):
        self.model, self.scaler = model, scaler
        self.T, self.stride, self.blocks, self.conf_cfg = T, stride, list(blocks), conf_cfg
        self.fps, self.lag, self.context = fps, lag, context
        self.max_gap, self.max_jump, self.smooth = max_gap, max_jump, smooth
        self.fall_threshold = fall_threshold
        self.span = T / fps + lag + context          # detik data yang disimpan di buffer
        self.reset("mulai")

    def reset(self, reason=""):
        self.ts, self.xy, self.cf = [], [], []
        self.last_seen, self.last_hip, self.last_h = None, None, None
        self.last_pred_t, self.recent = -np.inf, []
        self.reset_reason = reason

    def push(self, t, xy=None, conf=None):
        """Tambah satu frame. xy (17,2) & conf (17,) dalam piksel; None jika tidak ada orang."""
        if xy is not None:
            ok = conf >= self.conf_cfg["threshold"]
            hips = [KP["left_hip"], KP["right_hip"]]
            if ok[hips].any():
                hip = xy[hips][ok[hips]].mean(0)
                h = float(np.ptp(xy[ok, 1])) if ok.sum() >= 2 else None
                # sama dengan split_segments: orang hilang terlalu lama / keypoint loncat -> buffer baru
                if self.last_seen is not None and t - self.last_seen > self.max_gap:
                    self.reset("orang hilang > %.1f s" % self.max_gap)
                elif (self.max_jump and self.last_hip is not None and self.last_h and
                      np.hypot(*(hip - self.last_hip)) > self.max_jump * max(self.last_h, h or 0, 1.0)):
                    self.reset("ganti orang (keypoint loncat)")
                self.last_hip, self.last_h = hip, h or self.last_h
            self.last_seen = t
            self.ts.append(t); self.xy.append(np.asarray(xy, float)); self.cf.append(np.asarray(conf, float))
        else:
            if self.last_seen is not None and t - self.last_seen > self.max_gap:
                self.reset("orang hilang > %.1f s" % self.max_gap)
                return
            if self.ts:                                 # frame kosong pendek -> nanti diinterpolasi
                self.ts.append(t); self.xy.append(np.full((N_KP, 2), np.nan)); self.cf.append(np.full(N_KP, np.nan))
        while self.ts and t - self.ts[0] > self.span + 1.0:   # buang data lama
            self.ts.pop(0); self.xy.pop(0); self.cf.pop(0)

    def ready(self):
        return len(self.ts) >= 2 and self.ts[-1] - self.ts[0] >= self.T / self.fps + self.lag

    def predict(self, t_now, force=False):
        """Prediksi window T frame yang berakhir lag detik sebelum t_now (tiap `stride` frame).
        Return dict hasil atau None."""
        if not self.ready() or (not force and t_now - self.last_pred_t < self.stride / self.fps - 1e-6):
            return None
        self.last_pred_t = t_now
        t_end = self.ts[-1]
        grid = t_end - np.arange(int(round((t_end - max(self.ts[0], t_end - self.span)) * self.fps)), -1, -1) / self.fps
        X, Y, C = resample_keypoints(self.ts, np.stack(self.xy), np.stack(self.cf), grid)
        r = dict(t=grid - grid[0], X=X, Y=Y, C=C)
        B = compute_feature_blocks(r, self.conf_cfg)
        Z = self.scaler.transform_one(np.concatenate([B[b] for b in self.blocks], axis=1))
        e = len(grid) - int(round(self.lag * self.fps))           # akhir window (eksklusif)
        s = max(0, e - self.T)
        w = np.full((1, self.T, Z.shape[1]), PAD_VALUE, dtype=np.float32)
        w[0, :e - s] = Z[s:e]
        p = self.model.predict_on_batch(w)[0]
        self.recent = (self.recent + [p])[-self.smooth:]
        ps = np.mean(self.recent, axis=0)                          # haluskan beberapa window terakhir
        k = int(ps.argmax())
        return dict(time=float(t_now), window_start=float(grid[s]), window_end=float(grid[e - 1]),
                    pred=CLASS_NAMES[k], confidence=float(ps[k]), fall_prob=float(ps[FALL_CLASSES].sum()),
                    fall_alarm=bool(ps[FALL_CLASSES].sum() >= self.fall_threshold),
                    **{f"p_{c}": float(ps[i]) for i, c in enumerate(CLASS_NAMES)},
                    **{f"raw_p_{c}": float(p[i]) for i, c in enumerate(CLASS_NAMES)})


class _LatestFrameReader:
    """Membaca kamera di thread terpisah dan hanya menyimpan frame TERBARU.
    Jika YOLO lebih lambat dari kamera, frame lama dilewati (tidak menumpuk), sehingga
    tampilan tidak makin lama makin tertinggal."""

    def __init__(self, cap):
        import threading
        self.cap, self.frame, self.t, self.ok = cap, None, None, True
        self.lock, self.new = threading.Lock(), threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True); self.th.start()

    def _run(self):
        import time
        while self.ok:
            ok, f = self.cap.read()
            if not ok:
                self.ok = False; self.new.set(); break
            with self.lock:
                self.frame, self.t = f, time.monotonic()
            self.new.set()

    def read(self, timeout=2.0):
        if not self.new.wait(timeout):
            return False, None, None
        with self.lock:
            self.new.clear()
            return self.frame is not None, self.frame, self.t

    def stop(self):
        self.ok = False


def _draw(frame, xy, conf, res, info, thr):
    import cv2
    if xy is not None:
        for a, b in COCO_EDGES:
            if conf[a] >= thr and conf[b] >= thr:
                cv2.line(frame, tuple(int(v) for v in xy[a]), tuple(int(v) for v in xy[b]), (0, 255, 0), 2)
        for k in range(N_KP):
            if conf[k] >= thr:
                cv2.circle(frame, tuple(int(v) for v in xy[k]), 4, (0, 200, 255), -1)
    H, W = frame.shape[:2]
    cv2.rectangle(frame, (10, 10), (560, 120), (0, 0, 0), -1)
    txt = f"{res['pred']} ({res['confidence']:.2f})" if res else "mengumpulkan data..."
    cv2.putText(frame, txt, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
    if res:
        cv2.putText(frame, f"P(jatuh) = {res['fall_prob']:.2f}", (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)
    cv2.putText(frame, info, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1)
    if res and res["fall_alarm"]:
        cv2.rectangle(frame, (0, 0), (W - 1, H - 1), (0, 0, 255), 12)
        cv2.putText(frame, "FALL DETECTED", (W // 2 - 220, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
    return frame


def run_realtime(source, yolo_path, model, scaler, out_dir, T=50, stride=10, blocks=("ang", "vel_ang", "glob"),
                 conf_cfg=DEFAULT_CONF, fps=30.0, lag=0.5, max_gap=1.0, max_jump=0.5, smooth=3,
                 fall_threshold=0.5, person="track", device=None, imgsz=640, det_conf=0.25,
                 display=True, save_video=False, is_camera=True, max_seconds=None):
    """source: indeks kamera (0, 1, ...), URL stream (rtsp://..., http://...) atau path video.
    Kamera/stream -> waktu nyata (frame lama dilewati jika proses lambat).
    Video file    -> semua frame diproses berurutan dengan waktu dari timestamp video
                     (untuk mencoba mode realtime tanpa kamera)."""
    import time, cv2
    from ultralytics import YOLO
    yolo = YOLO(yolo_path)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError(f"Sumber tidak bisa dibuka: {source}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or fps
    reader = _LatestFrameReader(cap) if is_camera else None
    har = RealtimeHAR(model, scaler, T, stride, blocks, conf_cfg, fps, lag, max_gap=max_gap,
                      max_jump=max_jump, smooth=smooth, fall_threshold=fall_threshold)
    os.makedirs(out_dir, exist_ok=True)
    log, writer, res = [], None, None
    prev, prev_t, t0, n, i_file, next_t = None, -np.inf, None, 0, -1, 0.0
    proc_times = []
    print("Realtime berjalan. Tekan 'q' di jendela video (atau Ctrl+C) untuk berhenti.")
    try:
        while True:
            if is_camera:
                ok, frame, tcap = reader.read()
                if not ok:
                    print("Kamera/stream berhenti."); break
                t0 = tcap if t0 is None else t0
                t = tcap - t0
            else:
                ok, frame = cap.read(); i_file += 1
                if not ok:
                    break
                t = i_file / vfps
                if t + 1e-9 < next_t:                    # video > 30 fps -> ambil 30 fps saja
                    continue
                next_t += 1.0 / fps
            if max_seconds and t > max_seconds:
                break
            tp = time.perf_counter()
            r = yolo.predict(frame, imgsz=imgsz, conf=det_conf, device=device, verbose=False)[0]
            if prev is not None and t - prev_t > 1.0:
                prev = None
            p = _pick_person(r, person, prev)
            if p is not None:
                prev, prev_t = p[2], t
                har.push(t, p[0], p[1])
            else:
                har.push(t)
            out = har.predict(t)
            if out is not None:
                res = out; log.append(out)
            proc_times.append(time.perf_counter() - tp); n += 1
            proc_fps = 1.0 / max(np.mean(proc_times[-30:]), 1e-6)
            if is_camera and n == 60 and proc_fps < 20:
                print(f"PERINGATAN: hanya {proc_fps:.1f} frame/detik yang sanggup diproses (< 20). Keypoint "
                      "di-resample ke 30 fps, tetapi gerakan cepat bisa kurang akurat. Pakai GPU (--device 0) "
                      "atau --imgsz lebih kecil (mis. 480).")
            if display or save_video:
                info = f"proses {proc_fps:.1f} fps | label terlambat ~{lag:.1f} s"
                vis = _draw(frame, p[0] if p else None, p[1] if p else None, res, info, conf_cfg["threshold"])
                if save_video:
                    if writer is None:
                        Hh, Ww = vis.shape[:2]
                        writer = cv2.VideoWriter(os.path.join(out_dir, "realtime_annotated.mp4"),
                                                 cv2.VideoWriter_fourcc(*"mp4v"), fps if not is_camera else max(proc_fps, 5), (Ww, Hh))
                    writer.write(vis)
                if display:
                    # perkecil HANYA tampilan (maks. 960x540); video yang disimpan tetap resolusi asli
                    k = min(1.0, 960 / vis.shape[1], 540 / vis.shape[0])
                    cv2.imshow("HAR realtime", cv2.resize(vis, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if res is not None and out is not None and out["fall_alarm"] and \
                    (len(log) < 2 or not log[-2]["fall_alarm"]):
                print(f"[{t:7.1f} s] ALARM JATUH  ({res['pred']}, P(jatuh)={res['fall_prob']:.2f})")
    except KeyboardInterrupt:
        pass
    finally:
        if reader:
            reader.stop()
        cap.release()
        if writer:
            writer.release()
        if display:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
    df = pd.DataFrame(log)
    df.to_csv(os.path.join(out_dir, "realtime_predictions.csv"), index=False)
    if proc_times:
        print(f"Selesai: {n} frame, rata-rata {1000 * np.mean(proc_times):.0f} ms/frame "
              f"({1 / np.mean(proc_times):.1f} fps). Log: {os.path.join(out_dir, 'realtime_predictions.csv')}")
    return df


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Inference HAR (LSTM/GRU) dari video dengan YOLOv8 Pose")
    ap.add_argument("--video", help="path video input (mp4/avi/...)")
    ap.add_argument("--camera", help="REALTIME dari kamera: indeks kamera (0, 1, ...) atau URL stream (rtsp://...)")
    ap.add_argument("--realtime", action="store_true",
                    help="proses --video dengan mode realtime (frame per frame, untuk uji tanpa kamera)")
    ap.add_argument("--lag", type=float, default=0.5,
                    help="realtime: window yang diprediksi berakhir sekian detik lalu (supaya fitur = training)")
    ap.add_argument("--smooth", type=int, default=3, help="realtime: rata-rata probabilitas N window terakhir")
    ap.add_argument("--no-display", action="store_true", help="realtime: tanpa jendela video (mis. di server)")
    ap.add_argument("--max-seconds", type=float, default=None, help="realtime: berhenti otomatis setelah N detik")
    ap.add_argument("--keypoints-csv", help="lewati YOLO: pakai CSV keypoint (format sheet Frames / keypoints.csv)")
    ap.add_argument("--yolo", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "yolov8n-pose.pt"), help="path model YOLOv8 Pose")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "models", "gru_model.keras"),
                    help="model .keras hasil notebook (scaler dibaca dari <model>.scaler.json)")
    ap.add_argument("--T", type=int, default=50, help="panjang window (frame) - harus sama dengan T_best di notebook")
    ap.add_argument("--stride", type=int, default=10, help="jarak antar window saat inference (frame)")
    ap.add_argument("--threshold", type=float, default=0.5, help="threshold confidence keypoint (conf_best di notebook)")
    ap.add_argument("--blocks", default="ang,vel_ang,glob", help="blok fitur (urutan sama dengan training)")
    ap.add_argument("--fps", type=float, default=30.0, help="laju sampling (data training 30 fps)")
    ap.add_argument("--max-gap", type=float, default=1.0, help="detik tanpa orang sebelum video dipecah jadi segmen baru")
    ap.add_argument("--fall-threshold", type=float, default=0.5, help="alarm jika P(falling)+P(falling_down) >= nilai ini")
    ap.add_argument("--person", choices=["track", "largest", "confident"], default="track",
                    help="cara memilih orang jika > 1 (track = ikuti orang yang sama antar frame)")
    ap.add_argument("--max-interp-gap", type=float, default=MAX_INTERP_GAP,
                    help="detik: keypoint yang tidak valid lebih lama dari ini TIDAK diinterpolasi (jadi NaN). "
                         "Harus sama dengan MAX_INTERP_GAP di notebook. Isi -1 untuk interpolasi tanpa batas "
                         "(hanya untuk model lama yang dilatih tanpa batas interpolasi)")
    ap.add_argument("--max-jump", type=float, default=0.5,
                    help="pecah segmen jika pinggul pindah > nilai ini x tinggi orang dalam 1 frame (ganti orang). 0 = mati")
    ap.add_argument("--device", default=None, help="device YOLO, mis. 0 atau cpu")
    ap.add_argument("--imgsz", type=int, default=640, help="ukuran input YOLO")
    ap.add_argument("--det-conf", type=float, default=0.25, help="confidence minimum deteksi orang YOLO")
    ap.add_argument("--out-dir", default=None, help="folder output (default: outputs/inference/<nama_video>)")
    ap.add_argument("--save-video", action="store_true", help="simpan video beranotasi")
    a = ap.parse_args(argv)
    if not a.video and not a.keypoints_csv and a.camera is None:
        ap.error("isi --video, --camera, atau --keypoints-csv")

    # ---- mode realtime (kamera / stream / --realtime) ----
    if a.camera is not None or a.realtime:
        model, scaler = load_model(a.model)
        conf_cfg = {"name": f"thr{a.threshold}_interp", "threshold": a.threshold,
                    "max_gap": None if a.max_interp_gap < 0 else a.max_interp_gap}
        is_cam = a.camera is not None
        src = (int(a.camera) if str(a.camera).isdigit() else a.camera) if is_cam else a.video
        out = a.out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "inference", "camera" if is_cam else
                                        os.path.splitext(os.path.basename(a.video))[0] + "_realtime")
        run_realtime(src, a.yolo, model, scaler, out, T=a.T, stride=a.stride, blocks=a.blocks.split(","),
                     conf_cfg=conf_cfg, fps=a.fps, lag=a.lag, max_gap=a.max_gap, max_jump=a.max_jump,
                     smooth=a.smooth, fall_threshold=a.fall_threshold, person=a.person, device=a.device,
                     imgsz=a.imgsz, det_conf=a.det_conf, display=not a.no_display, save_video=a.save_video,
                     is_camera=is_cam, max_seconds=a.max_seconds)
        return

    name = os.path.splitext(os.path.basename(a.video or a.keypoints_csv))[0]
    out = a.out_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "inference", name)
    os.makedirs(out, exist_ok=True)

    # 1. keypoint
    if a.keypoints_csv:
        kp = pd.read_csv(a.keypoints_csv)
        if "frame_index" not in kp:
            kp["frame_index"] = np.arange(len(kp))
        kp = kp.sort_values("time_seconds").reset_index(drop=True)
    else:
        kp = extract_keypoints(a.video, a.yolo, a.fps, a.device, a.imgsz, a.det_conf, a.person)
        kp.to_csv(os.path.join(out, "keypoints.csv"), index=False)
    print(f"Keypoint: {len(kp)} frame, orang terdeteksi di {kp['nose_x'].notna().mean():.1%} frame")

    # 2-3. fitur + prediksi
    model, scaler = load_model(a.model)
    conf_cfg = {"name": f"thr{a.threshold}_interp", "threshold": a.threshold,
                "max_gap": None if a.max_interp_gap < 0 else a.max_interp_gap}
    nj = len(identity_jumps(kp, a.max_jump)) if a.max_jump else 0
    if nj:
        print(f"PERINGATAN: {nj} kali keypoint 'loncat' ke orang/objek lain "
              f"(video dipecah di titik itu). Pastikan hanya 1 orang yang terlihat di video.")
    win, fr = run_inference(kp, model, scaler, T=a.T, stride=a.stride, blocks=a.blocks.split(","),
                            conf_cfg=conf_cfg, max_gap=a.max_gap, fall_threshold=a.fall_threshold,
                            max_jump=a.max_jump)
    ev = summarize_events(fr)
    win.to_csv(os.path.join(out, "window_predictions.csv"), index=False)
    fr.to_csv(os.path.join(out, "frame_predictions.csv"), index=False)
    ev.to_csv(os.path.join(out, "events.csv"), index=False)

    # ringkasan
    print("\nUrutan aktivitas terdeteksi:")
    print(ev[["label", "start_time", "end_time", "duration", "fall_alarm"]].to_string(index=False))
    falls = ev[ev["fall_alarm"]]
    print(f"\nAlarm jatuh: {len(falls)} kejadian" + ("" if falls.empty else
          " pada detik " + ", ".join(f"{s:.1f}-{e:.1f}" for s, e in zip(falls.start_time, falls.end_time))))

    # 4. video beranotasi
    if a.save_video and a.video:
        p = os.path.join(out, "annotated.mp4")
        write_annotated_video(a.video, kp, fr, p, a.fps)
        print("Video beranotasi:", p)
    print("Output disimpan di:", out)


if __name__ == "__main__":
    main()
