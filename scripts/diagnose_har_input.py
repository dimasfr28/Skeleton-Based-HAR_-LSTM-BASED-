#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
diagnose_har_input.py - Membandingkan keypoint video baru dengan data training
==============================================================================
Tujuan: mencari tahu apakah prediksi yang salah disebabkan perbedaan data
(YOLO lebih goyang, confidence berbeda, orang terlihat lebih kecil, fitur di luar
rentang training), bukan karena modelnya.

Pemakaian:
  python scripts/diagnose_har_input.py --keypoints outputs/inference/<video>/keypoints.csv \
      --dataset data/dataset/har_dataset_Subjek1-3xlsx.xlsx --model outputs/models/gru_model.keras \
      [--predictions outputs/inference/<video>/frame_predictions.csv]

Opsional: --still 3.0-8.0  -> rentang detik saat orang di video BERDIRI DIAM,
          supaya jitter keypoint bisa dibandingkan langsung dengan 'standing' di dataset.
Hasil dicetak ke layar dan disimpan ke <folder keypoints>/diagnosis.txt
"""
import os, sys, argparse, io
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_har_video as RV

FACE, ARM, LEG = RV.KEYPOINTS[:5], RV.KEYPOINTS[5:11], RV.KEYPOINTS[11:]


def person_height(kp):
    Y = kp[[k + "_y" for k in RV.KEYPOINTS]].values
    return np.nanmax(Y, 1) - np.nanmin(Y, 1)


def jitter(kp, threshold=0.5):
    """Median perpindahan keypoint antar frame / panjang torso (orang diam -> murni noise)."""
    r = dict(t=kp.time_seconds.values - kp.time_seconds.values[0],
             X=kp[[k + "_x" for k in RV.KEYPOINTS]].values.astype(float),
             Y=kp[[k + "_y" for k in RV.KEYPOINTS]].values.astype(float),
             C=kp[[k + "_conf" for k in RV.KEYPOINTS]].values.astype(float))
    X, Y, _ = RV.preprocess_keypoints(r, threshold)
    sc = np.nanmedian(RV.body_reference(X, Y)[2])
    d = np.hypot(np.diff(X, axis=0), np.diff(Y, axis=0)) / sc
    return float(np.nanmedian(d))


def feature_z(kp, scaler, blocks, threshold):
    Z = RV.segment_features(kp, blocks, {"name": "x", "threshold": threshold}, scaler)
    return Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keypoints", required=True)
    ap.add_argument("--dataset", required=True, help="Excel dataset (sheet Frames & Sequences)")
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "models", "gru_model.keras"))
    ap.add_argument("--predictions", help="frame_predictions.csv (opsional)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--blocks", default="ang,vel_ang,glob")
    ap.add_argument("--still", help="rentang detik orang berdiri diam, mis. 3.0-8.0")
    a = ap.parse_args()
    out = io.StringIO()
    def p(*s):
        print(*s); print(*s, file=out)

    new = pd.read_csv(a.keypoints).sort_values("time_seconds").reset_index(drop=True)
    xl = a.dataset
    fr = pd.read_pickle(xl) if xl.endswith(".pkl") else pd.read_excel(xl, sheet_name="Frames")
    _, scaler = RV.load_model(a.model)
    blocks = a.blocks.split(",")

    # 1. info dasar
    dt = new.time_seconds.diff().median()
    p("=" * 78); p("1. INFO DASAR"); p("=" * 78)
    p(f"fps (dari time_seconds)       : video baru {1/dt:.1f} | dataset 30")
    hn, hd = np.nanmedian(person_height(new)), np.nanmedian(person_height(fr))
    p(f"tinggi orang di frame (piksel): video baru {hn:.0f} | dataset {hd:.0f}  "
      f"(rasio {hn/hd:.2f}; < 0.5 -> orang jauh lebih kecil, keypoint cenderung lebih goyang)")
    p(f"frame tanpa orang             : video baru {new.nose_x.isna().mean():.1%} | dataset {fr.nose_x.isna().mean():.1%}")

    # 2. confidence keypoint
    p("\n" + "=" * 78); p(f"2. CONFIDENCE KEYPOINT (fraksi conf < {a.threshold} -> diinterpolasi)"); p("=" * 78)
    p(f"{'bagian':10s} {'video baru':>12s} {'dataset':>10s}")
    for nm, g in [("wajah", FACE), ("lengan", ARM), ("kaki", LEG)]:
        cn = new[[k + "_conf" for k in g]].values; cd = fr[[k + "_conf" for k in g]].values
        p(f"{nm:10s} {np.nanmean(cn < a.threshold):12.1%} {np.nanmean(cd < a.threshold):10.1%}")
    p("-> Jika kaki/lengan di video baru jauh lebih sering di bawah threshold, keypoint itu banyak")
    p("   tertutup/tidak terlihat atau setting YOLO berbeda dari saat dataset dibuat.")

    # 3. jitter
    p("\n" + "=" * 78); p("3. JITTER KEYPOINT (median perpindahan per frame / panjang torso)"); p("=" * 78)
    ref = {}
    for cls in ["standing", "sitting", "walking"]:
        vals = [jitter(d.sort_values("sequence_frame_index"), a.threshold)
                for _, d in fr[fr["class"] == cls].groupby("sequence_id") if len(d) >= 10]
        ref[cls] = float(np.nanmedian(vals))
        p(f"dataset {cls:9s}: {ref[cls]:.4f}")
    p(f"video baru (semua frame) : {jitter(new, a.threshold):.4f}")
    if a.still:
        s0, s1 = map(float, a.still.split("-"))
        seg = new[(new.time_seconds >= s0) & (new.time_seconds <= s1)]
        j = jitter(seg, a.threshold)
        p(f"video baru (berdiri diam {s0}-{s1}s): {j:.4f}  -> {j/ref['standing']:.1f}x standing dataset"
          + ("   <-- JAUH LEBIH GOYANG" if j > 1.5 * ref["standing"] else ""))
    else:
        p("(tambahkan --still <detik_awal>-<detik_akhir> saat orang berdiri diam untuk perbandingan langsung)")

    # 4. fitur yang masuk model (z-score)
    p("\n" + "=" * 78); p("4. FITUR MODEL (z-score; data training rata-rata 0, std 1)"); p("=" * 78)
    names = []
    for b in blocks:
        names += ([*RV.ANGLE_DEFS, "body_inclination"] if b == "ang" else
                  [f"vel_ang_{n}" for n in [*RV.ANGLE_DEFS, "body_inclination"]] if b == "vel_ang" else
                  ["pelvis_vx", "pelvis_vy", "pelvis_ax", "pelvis_ay", "height_rel", "bbox_aspect", "d_height_rel"])
    Zn = feature_z(new, scaler, blocks, a.threshold)
    groups = {"semua frame": np.ones(len(new), bool)}
    if a.predictions:
        pr = pd.read_csv(a.predictions)
        for lab in ["standing", "walking", "sitting_down", "falling"]:
            m = (pr["pred"] == lab).values
            if m.sum() >= 10:
                groups[f"diprediksi {lab}"] = m
    ds_std = {}
    for cls in ["standing", "walking", "sitting_down", "falling"]:
        zs = [feature_z(d.sort_values("sequence_frame_index"), scaler, blocks, a.threshold)
              for _, d in fr[fr["class"] == cls].groupby("sequence_id") if len(d) >= 5]
        ds_std[cls] = np.concatenate(zs)
    tab = pd.DataFrame(index=names)
    for cls in ["standing", "walking"]:
        tab[f"dataset {cls}"] = np.abs(ds_std[cls]).mean(0)
    for g, m in groups.items():
        tab[f"baru: {g}"] = np.abs(Zn[m]).mean(0)
    p("rata-rata |z| per fitur (makin besar = makin jauh dari rata-rata training):")
    p(tab.round(2).to_string())
    vel = [n for n in names if n.startswith("vel_ang") or n.startswith("pelvis")]
    p(f"\nrata-rata |z| fitur KECEPATAN: dataset standing {tab.loc[vel, 'dataset standing'].mean():.2f} | "
      f"dataset walking {tab.loc[vel, 'dataset walking'].mean():.2f} | video baru {tab.loc[vel, 'baru: semua frame'].mean():.2f}")
    p("-> Jika fitur kecepatan video baru (saat orang diam) mendekati/melebihi 'dataset walking',")
    p("   model akan menganggap orang berdiri sebagai berjalan.")
    p(f"fraksi nilai |z| > 3 (di luar rentang training): video baru {np.mean(np.abs(Zn) > 3):.1%}")

    path = os.path.join(os.path.dirname(os.path.abspath(a.keypoints)), "diagnosis.txt")
    open(path, "w").write(out.getvalue())
    print("\nDisimpan ke:", path)


if __name__ == "__main__":
    main()
