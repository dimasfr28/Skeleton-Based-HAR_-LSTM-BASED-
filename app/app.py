"""
Aplikasi labeling Human Activity Recognition (HAR) - satu file.

Fungsi: browse frame di /extract, labeling jadi sequence (variable-length),
ekstraksi 17 keypoint YOLOv8-Pose, pemindahan (move) gambar ke /labeling,
penyimpanan SQLite dan ekspor dataset Excel.

Jalankan:
    .venv/bin/python app/app.py
lalu buka http://127.0.0.1:5000
"""

import math
import os
import re
import shutil
import sqlite3
import statistics
import threading
import time
import uuid
from functools import lru_cache

from flask import Flask, Response, abort, jsonify, request
from openpyxl import Workbook
from PIL import Image

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
# Default: folder tempat app.py berada (jalan di Linux/Windows/macOS tanpa ubah kode)
BASE_DIR = os.environ.get("HAR_BASE_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
EXTRACT_DIR = os.path.join(BASE_DIR, "extract")
LABELING_DIR = os.path.join(BASE_DIR, "labeling")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
XLSX_PATH = os.path.join(DATASET_DIR, "har_dataset.xlsx")
DB_PATH = os.path.join(DATASET_DIR, "har_dataset.db")
ROOTS = {"extract": EXTRACT_DIR, "labeling": LABELING_DIR}

# FPS video sumber. fps_count di nama file BUKAN FPS video, hanya indeks frame.
SOURCE_FPS = 30

# Model dibaca dari folder model/. Untuk ganti model: taruh file .pt di folder itu lalu
# ubah MODEL_NAME (atau set env HAR_MODEL), mis. "yolov8m-pose.pt".
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
MODEL_NAME = os.environ.get("HAR_MODEL", "yolov8n-pose.pt")
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

CLASS_MAPPING = {
    "sitting_down": 0,
    "sitting": 1,
    "standing": 2,
    "standing_up": 3,
    "walking": 4,
    "falling": 5,  # proses sedang jatuh
    "falling_down": 6,  # kondisi setelah jatuh
}

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
KP_COLS = [f"{n}_{s}" for n in KEYPOINT_NAMES for s in ("x", "y", "conf")]  # 51 kolom

FRAME_META_COLS = [
    "id", "vid_id", "frame_name", "frame_index", "time_seconds", "sequence_id",
    "sequence_group", "sequence_frame_index", "path", "class_id", "class", "pose_status",
]
SEQ_COLS = [
    "sequence_id", "sequence_group", "vid_id", "class_id", "class", "start_frame_index",
    "end_frame_index", "start_time_seconds", "end_time_seconds", "duration_seconds",
    "frame_count", "sampling_fps", "sequence_path", "label_status", "keypoint_status",
]

IMG_EXTS = (".jpg", ".jpeg", ".png")

# ---------------------------------------------------------------------------
# Parsing metadata nama file
#   [<vid_id>]_<hh>-<mm>-<ss>[-<ms>]_fps=<fps_count>.jpg
# - pemisah waktu '-' (aman untuk Windows); pemisah ':' dari nama lama tetap dibaca.
# - ms opsional (nama lama tidak punya milidetik); jika ada dibaca sebagai
#   bilangan bulat milidetik (032 -> 32 ms).
# - fps_count = urutan frame pada detik tersebut (indeks), bukan FPS video.
# ---------------------------------------------------------------------------
FILENAME_RE = re.compile(
    r"^\[(?P<vid>.+)\]_(?P<h>\d+)[:-](?P<m>\d+)[:-](?P<s>\d+)(?:[:-](?P<ms>\d+))?"
    r"_fps=(?P<fps>\d+)\.(?:jpe?g|png)$",
    re.IGNORECASE,
)


def parse_frame(folder_vid, filename):
    """Parse nama file; raise ValueError jika tidak valid."""
    m = FILENAME_RE.match(filename)
    if not m:
        raise ValueError("format nama file tidak dikenali")

    vid_id = m.group("vid")
    if vid_id != folder_vid:
        raise ValueError(f"vid_id '{vid_id}' tidak sama dengan nama folder '{folder_vid}'")

    hour, minute, second = int(m.group("h")), int(m.group("m")), int(m.group("s"))
    if minute > 59 or second > 59:
        raise ValueError("menit/detik di luar rentang")
    fps_count = int(m.group("fps"))
    if fps_count < 1:
        raise ValueError("fps_count harus >= 1")

    has_ms = m.group("ms") is not None
    ms = int(m.group("ms")) if has_ms else None
    if has_ms and ms > 999:
        raise ValueError("milidetik harus 0-999")

    base = hour * 3600 + minute * 60 + second
    if has_ms:
        time_seconds = base + ms / 1000
    else:
        # tanpa milidetik: waktu diperkirakan dari urutan frame dalam detik
        time_seconds = base + (fps_count - 1) / SOURCE_FPS
    frame_index = round(time_seconds * SOURCE_FPS)

    warnings = []
    if fps_count > SOURCE_FPS:
        warnings.append(f"fps_count={fps_count} > {SOURCE_FPS}, dianggap indeks frame")

    return {
        "vid_id": vid_id,
        "frame_name": filename,
        "hour": hour,
        "minute": minute,
        "second": second,
        "ms": ms,
        "has_ms": has_ms,
        "fps_count": fps_count,
        "time_seconds": round(time_seconds, 6),
        "frame_index": frame_index,
        "frame_in_second": frame_index - base * SOURCE_FPS,
        "warnings": warnings,
    }


def order_key(f):
    return (f["time_seconds"], f["fps_count"], f["frame_name"])


def fmt_time(t):
    total_ms = round(t * 1000)
    h, rem = divmod(total_ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


# ---------------------------------------------------------------------------
# Path aman (cegah path traversal)
# ---------------------------------------------------------------------------
def safe_dir(root, rel):
    if root not in ROOTS:
        abort(400, "root tidak valid")
    base = os.path.realpath(ROOTS[root])
    path = os.path.realpath(os.path.join(base, rel))
    if path != base and not path.startswith(base + os.sep):
        abort(400, "folder di luar root")
    return path


def rel_path(p):
    """Path yang disimpan di database: relatif terhadap BASE_DIR, pemisah '/'."""
    return os.path.relpath(p, BASE_DIR).replace(os.sep, "/")


def abs_path(p):
    """Kembalikan path penuh. Path absolut lama (dari komputer lain) dipetakan ulang
    lewat bagian 'labeling/' agar baris database tidak salah dianggap hilang."""
    if os.path.isabs(p):
        q = p.replace("\\", "/")
        i = q.rfind("/labeling/")
        return os.path.join(BASE_DIR, *q[i + 1:].split("/")) if i >= 0 else p
    return os.path.join(BASE_DIR, *p.split("/"))


def vid_of(root, rel):
    """Ambil vid_id dari path relatif: extract/<vid>/..., labeling/<class>/<vid>/<sq>."""
    parts = [p for p in rel.split("/") if p]
    if root == "extract":
        return parts[0] if parts else None
    return parts[1] if len(parts) >= 2 else None


# ---------------------------------------------------------------------------
# Database SQLite
# ---------------------------------------------------------------------------
def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    os.makedirs(DATASET_DIR, exist_ok=True)
    for cls in CLASS_MAPPING:
        os.makedirs(os.path.join(LABELING_DIR, cls), exist_ok=True)

    kp_defs = ", ".join(f"{c} REAL" for c in KP_COLS)
    with get_db() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            f"""CREATE TABLE IF NOT EXISTS frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vid_id TEXT NOT NULL,
                frame_name TEXT NOT NULL,
                hour INTEGER, minute INTEGER, second INTEGER, ms INTEGER,
                has_ms INTEGER, fps_count INTEGER, frame_in_second INTEGER,
                time_seconds REAL NOT NULL,
                frame_index INTEGER NOT NULL,
                sequence_id TEXT NOT NULL,
                sequence_group TEXT NOT NULL,
                sequence_frame_index INTEGER NOT NULL,
                path TEXT NOT NULL,
                class_id INTEGER NOT NULL,
                class TEXT NOT NULL,
                pose_status TEXT NOT NULL,
                {kp_defs},
                UNIQUE (vid_id, frame_name)
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS sequences (
                sequence_id TEXT PRIMARY KEY,
                sequence_group TEXT NOT NULL,
                vid_id TEXT NOT NULL,
                class_id INTEGER NOT NULL,
                class TEXT NOT NULL,
                start_frame_index INTEGER, end_frame_index INTEGER,
                start_time_seconds REAL, end_time_seconds REAL,
                duration_seconds REAL,
                frame_count INTEGER,
                sampling_fps REAL,
                sequence_path TEXT,
                label_status TEXT,
                keypoint_status TEXT
            )"""
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_frames_seq ON frames (sequence_id)")


# ---------------------------------------------------------------------------
# Sequence: statistik dan penamaan
# ---------------------------------------------------------------------------
def sampling_fps_of(frame_indexes):
    diffs = [b - a for a, b in zip(frame_indexes, frame_indexes[1:]) if b > a]
    if not diffs:
        return None
    return round(SOURCE_FPS / statistics.median(diffs), 4)


def sequence_stats(rows):
    """rows: list dict dengan frame_index, time_seconds, pose_status (sudah terurut)."""
    times = [r["time_seconds"] for r in rows]
    idx = [r["frame_index"] for r in rows]
    ok = sum(1 for r in rows if r["pose_status"] == "ok")
    if ok == len(rows):
        kp_status = "complete"
    elif ok == 0:
        kp_status = "failed"
    else:
        kp_status = "partial"
    return {
        "start_frame_index": idx[0],
        "end_frame_index": idx[-1],
        "start_time_seconds": times[0],
        "end_time_seconds": times[-1],
        "duration_seconds": round(times[-1] - times[0], 6),
        "frame_count": len(rows),
        "sampling_fps": sampling_fps_of(idx),
        "keypoint_status": kp_status,
    }


def next_sequence_group(vid_id, class_name):
    nums = [0]
    with get_db() as conn:
        for r in conn.execute(
            "SELECT sequence_group FROM sequences WHERE vid_id=? AND class=?", (vid_id, class_name)
        ):
            m = re.fullmatch(r"sq_(\d+)", r["sequence_group"])
            if m:
                nums.append(int(m.group(1)))
    vid_dir = os.path.join(LABELING_DIR, class_name, vid_id)
    if os.path.isdir(vid_dir):
        for d in os.listdir(vid_dir):
            m = re.fullmatch(r"sq_(\d+)", d)
            if m:
                nums.append(int(m.group(1)))
    return f"sq_{max(nums) + 1:03d}"


def make_sequence_id(vid_id, class_name, group):
    # unik global walaupun 'sq_001' dipakai ulang di video/kelas lain
    return f"{vid_id}__{class_name}__{group}"


# ---------------------------------------------------------------------------
# YOLOv8-Pose
# ---------------------------------------------------------------------------
_model = None
_device = "cpu"
_model_lock = threading.Lock()


def get_model():
    global _model, _device
    with _model_lock:
        if _model is None:
            from ultralytics import YOLO
            import torch

            if not os.path.isfile(MODEL_PATH):
                raise FileNotFoundError(f"model tidak ditemukan: {MODEL_PATH}")
            _model = YOLO(MODEL_PATH)
            _device = 0 if torch.cuda.is_available() else "cpu"
        return _model, _device


def extract_keypoints(image_path):
    """Return (pose_status, 51 nilai [x, y, conf] x17). X,Y dalam piksel gambar asli (tanpa normalisasi)."""
    empty = [None] * len(KP_COLS)
    try:
        model, device = get_model()
        result = model(image_path, verbose=False, device=device)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return "no_person", empty

        best = int(result.boxes.conf.argmax())  # orang dengan confidence tertinggi
        kp = result.keypoints.data[best].cpu().tolist()  # 17 x (x, y, conf) dalam piksel
        values = []
        for x, y, c in kp:
            values += [round(x, 3), round(y, 3), round(c, 6)]
        return "ok", values
    except Exception as e:  # satu frame gagal tidak menghentikan seluruh job
        print(f"[pose] gagal pada {image_path}: {e}")
        return "error", empty


# ---------------------------------------------------------------------------
# Validasi pilihan frame
# ---------------------------------------------------------------------------
def list_images(path):
    try:
        return sorted(f for f in os.listdir(path) if f.lower().endswith(IMG_EXTS))
    except FileNotFoundError:
        return []


def vid_universe(vid_id):
    """Semua frame yang diketahui untuk satu video (sisa di extract + sudah dilabeli),
    terurut. Dipakai untuk mengecek kontinuitas."""
    names = set(list_images(os.path.join(EXTRACT_DIR, vid_id)))
    with get_db() as conn:
        names |= {r["frame_name"] for r in conn.execute(
            "SELECT frame_name FROM frames WHERE vid_id=?", (vid_id,))}
    parsed = []
    for n in names:
        try:
            parsed.append(parse_frame(vid_id, n))
        except ValueError:
            pass
    # Satu frame bisa ada dua kali (nama dengan dan tanpa milidetik, dari ekstraksi berbeda).
    # Dedup berdasarkan frame_index, utamakan nama yang punya milidetik.
    by_idx = {}
    for f in sorted(parsed, key=lambda f: (not f["has_ms"], f["frame_name"])):
        by_idx.setdefault(f["frame_index"], f)
    return sorted(by_idx.values(), key=order_key)


def validate_selection(root, rel, names):
    errors, warnings = [], []
    info = {}
    folder = safe_dir(root, rel)
    vid_id = vid_of(root, rel)
    if vid_id:
        sync_dataset(vid_id)

    if not vid_id:
        return {"ok": False, "errors": ["pilih folder video terlebih dahulu"], "warnings": [], "info": {}}
    if not names:
        return {"ok": False, "errors": ["belum ada frame dipilih"], "warnings": [], "info": {}}
    if len(set(names)) != len(names):
        errors.append("ada nama frame yang dipilih lebih dari sekali")

    frames = []
    for n in dict.fromkeys(names):
        if os.path.basename(n) != n or not os.path.isfile(os.path.join(folder, n)):
            errors.append(f"file tidak ditemukan: {n}")
            continue
        try:
            frames.append(parse_frame(vid_id, n))
        except ValueError as e:
            errors.append(f"{n}: {e}")
    if errors:
        return {"ok": False, "errors": errors[:10], "warnings": warnings, "info": {}}

    frames.sort(key=order_key)

    idx = [f["frame_index"] for f in frames]
    if len(set(idx)) != len(idx):
        errors.append("ada dua gambar dengan frame_index yang sama (penomoran bentrok)")

    with get_db() as conn:
        marks = ",".join("?" * len(frames))
        rows = conn.execute(
            f"SELECT frame_name, sequence_id FROM frames WHERE vid_id=? AND frame_name IN ({marks})",
            [vid_id] + [f["frame_name"] for f in frames],
        ).fetchall()
    if root == "extract":
        if rows:
            errors.append(f"{len(rows)} frame sudah pernah dilabeli (duplikasi), mis. {rows[0]['frame_name']}")
        else:
            with get_db() as conn:
                marks = ",".join("?" * len(idx))
                twin = conn.execute(
                    f"SELECT frame_name FROM frames WHERE vid_id=? AND frame_index IN ({marks}) LIMIT 1",
                    [vid_id] + idx).fetchone()
            if twin:
                errors.append(f"frame yang sama sudah dilabeli dengan nama lain: {twin['frame_name']}")
    if root == "labeling" and len(rows) != len(frames):
        errors.append("sebagian frame tidak ada di database")

    # kontinuitas: frame terpilih harus berurutan rapat dalam daftar frame video
    universe = vid_universe(vid_id)
    pos = {f["frame_index"]: i for i, f in enumerate(universe)}
    positions = sorted(pos[f["frame_index"]] for f in frames if f["frame_index"] in pos)
    if len(positions) == len(frames):
        gaps = [(a, b) for a, b in zip(positions, positions[1:]) if b - a > 1]
        if gaps:
            a, b = gaps[0]
            errors.append(
                f"urutan frame tidak kontinu: {b - a - 1} frame antara "
                f"{fmt_time(universe[a]['time_seconds'])} dan {fmt_time(universe[b]['time_seconds'])} tidak ikut dipilih"
            )

    diffs = [y - x for x, y in zip(idx, idx[1:])]
    if diffs and max(diffs) > 1.5 * min(diffs) and max(diffs) - min(diffs) > 1:
        warnings.append(f"jarak antar frame tidak seragam ({min(diffs)}-{max(diffs)} frame)")
    for f in frames:
        warnings += f["warnings"]
    if any(not f["has_ms"] for f in frames):
        warnings.append("sebagian nama file tanpa milidetik, waktu diperkirakan dari fps_count")

    info = {
        "vid_id": vid_id,
        "frame_count": len(frames),
        "start_time": fmt_time(frames[0]["time_seconds"]),
        "end_time": fmt_time(frames[-1]["time_seconds"]),
        "start_frame_index": frames[0]["frame_index"],
        "end_frame_index": frames[-1]["frame_index"],
        "duration_seconds": round(frames[-1]["time_seconds"] - frames[0]["time_seconds"], 3),
        "sampling_fps": sampling_fps_of(idx),
    }
    return {
        "ok": not errors,
        "errors": errors[:10],
        "warnings": list(dict.fromkeys(warnings))[:5],
        "info": info,
        "frames": frames,
    }


# ---------------------------------------------------------------------------
# Job labeling (jalan di thread, progres dipoll oleh browser)
# ---------------------------------------------------------------------------
JOBS = {}
JOB_LOCK = threading.Lock()
EXPORT_LOCK = threading.Lock()


def rollback_moves(moved):
    failed = []
    for src, dst in reversed(moved):
        try:
            shutil.move(dst, src)
        except Exception as e:
            failed.append(f"{dst} ({e})")
    return failed


def rmdir_if_empty(path):
    try:
        os.rmdir(path)
        return True
    except OSError:
        return False


def refresh_sequence(conn, seq_id):
    """Hitung ulang sequence dari frame yang masih ada; hapus sequence jika sudah kosong."""
    rest = [dict(r) for r in conn.execute(
        "SELECT id, frame_index, time_seconds, pose_status FROM frames WHERE sequence_id=? "
        "ORDER BY time_seconds, fps_count, frame_name", (seq_id,))]
    if not rest:
        conn.execute("DELETE FROM sequences WHERE sequence_id=?", (seq_id,))
        return
    for i, r in enumerate(rest):
        conn.execute("UPDATE frames SET sequence_frame_index=? WHERE id=?", (i, r["id"]))
    st = sequence_stats(rest)
    conn.execute(
        "UPDATE sequences SET start_frame_index=?, end_frame_index=?, start_time_seconds=?, "
        "end_time_seconds=?, duration_seconds=?, frame_count=?, sampling_fps=?, keypoint_status=? "
        "WHERE sequence_id=?",
        (st["start_frame_index"], st["end_frame_index"], st["start_time_seconds"],
         st["end_time_seconds"], st["duration_seconds"], st["frame_count"], st["sampling_fps"],
         st["keypoint_status"], seq_id))


def reconcile_db(vid_id=None):
    """Hapus baris database yang file gambarnya sudah tidak ada (mis. dihapus manual),
    supaya frame yang diekstrak ulang tidak dianggap duplikat. Dilewati saat ada job labeling
    (file sedang dipindah). Return jumlah baris yang dihapus."""
    if not JOB_LOCK.acquire(blocking=False):
        return 0
    try:
        with get_db() as conn:
            if vid_id:
                rows = conn.execute("SELECT id, path, sequence_id FROM frames WHERE vid_id=?", (vid_id,)).fetchall()
            else:
                rows = conn.execute("SELECT id, path, sequence_id FROM frames").fetchall()
            gone = [r for r in rows if not os.path.isfile(abs_path(r["path"]))]
            if not gone:
                return 0
            conn.executemany("DELETE FROM frames WHERE id=?", [(r["id"],) for r in gone])
            for sid in {r["sequence_id"] for r in gone}:
                refresh_sequence(conn, sid)
        print(f"[sync] {len(gone)} baris database dihapus karena file gambar sudah tidak ada")
        return len(gone)
    finally:
        JOB_LOCK.release()


def sync_dataset(vid_id=None):
    n = reconcile_db(vid_id)
    if n:
        try:
            export_excel()
        except Exception as e:
            print(f"[sync] ekspor Excel gagal: {e}")
    return n


def save_to_db(root, vid_id, class_name, group, seq_id, dest_dir, frames, kps):
    """Satu transaksi: insert/update frames, update sequence lama, insert sequence baru.
    Return daftar sequence_path lama yang mungkin kosong (untuk relabel)."""
    class_id = CLASS_MAPPING[class_name]
    old_paths = []
    with get_db() as conn:
        old_seq_ids = set()
        if root == "labeling":
            marks = ",".join("?" * len(frames))
            old_seq_ids = {r["sequence_id"] for r in conn.execute(
                f"SELECT DISTINCT sequence_id FROM frames WHERE vid_id=? AND frame_name IN ({marks})",
                [vid_id] + [f["frame_name"] for f in frames])}

        for i, (f, (status, values)) in enumerate(zip(frames, kps)):
            path = rel_path(os.path.join(dest_dir, f["frame_name"]))
            if root == "extract":
                cols = (
                    ["vid_id", "frame_name", "hour", "minute", "second", "ms", "has_ms", "fps_count",
                     "frame_in_second", "time_seconds", "frame_index", "sequence_id", "sequence_group",
                     "sequence_frame_index", "path", "class_id", "class", "pose_status"] + KP_COLS
                )
                vals = [vid_id, f["frame_name"], f["hour"], f["minute"], f["second"], f["ms"],
                        int(f["has_ms"]), f["fps_count"], f["frame_in_second"], f["time_seconds"],
                        f["frame_index"], seq_id, group, i, path, class_id, class_name, status] + values
                conn.execute(
                    f"INSERT INTO frames ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)
            else:
                conn.execute(
                    "UPDATE frames SET sequence_id=?, sequence_group=?, sequence_frame_index=?, path=?, "
                    "class_id=?, class=? WHERE vid_id=? AND frame_name=?",
                    (seq_id, group, i, path, class_id, class_name, vid_id, f["frame_name"]))

        # sequence lama: hitung ulang atau hapus jika kosong
        for old_id in old_seq_ids:
            old = conn.execute("SELECT sequence_path FROM sequences WHERE sequence_id=?", (old_id,)).fetchone()
            if old:
                old_paths.append(abs_path(old["sequence_path"]))
            refresh_sequence(conn, old_id)

        st = sequence_stats([
            {"frame_index": f["frame_index"], "time_seconds": f["time_seconds"], "pose_status": s}
            for f, (s, _) in zip(frames, kps)])
        conn.execute(
            "INSERT INTO sequences VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (seq_id, group, vid_id, class_id, class_name, st["start_frame_index"], st["end_frame_index"],
             st["start_time_seconds"], st["end_time_seconds"], st["duration_seconds"], st["frame_count"],
             st["sampling_fps"], rel_path(dest_dir), "labeled", st["keypoint_status"]))
    return old_paths


def run_label_job(job, root, rel, frames, class_name):
    try:
        src_dir = safe_dir(root, rel)
        vid_id = frames[0]["vid_id"]
        n = len(frames)

        # 1. keypoint (relabel memakai keypoint yang sudah tersimpan)
        job.update(phase="Ekstraksi keypoint", done=0, total=n, progress=0)
        kps = []
        if root == "labeling":
            with get_db() as conn:
                for i, f in enumerate(frames):
                    r = conn.execute("SELECT * FROM frames WHERE vid_id=? AND frame_name=?",
                                     (vid_id, f["frame_name"])).fetchone()
                    kps.append((r["pose_status"], [r[c] for c in KP_COLS]))
            job.update(done=n, progress=70)
        else:
            get_model()  # gagal di sini (mis. model tidak ada) -> job dibatalkan sebelum file dipindah
            for i, f in enumerate(frames):
                kps.append(extract_keypoints(os.path.join(src_dir, f["frame_name"])))
                job.update(done=i + 1, progress=round(70 * (i + 1) / n))

        # 2. tujuan
        group = next_sequence_group(vid_id, class_name)
        seq_id = make_sequence_id(vid_id, class_name, group)
        dest_dir = os.path.join(LABELING_DIR, class_name, vid_id, group)
        for f in frames:
            if os.path.exists(os.path.join(dest_dir, f["frame_name"])):
                raise RuntimeError(f"file tujuan sudah ada: {f['frame_name']}")

        # 3. pindahkan file (rollback jika gagal), lalu 4. database
        job.update(phase="Memindahkan file", done=0)
        os.makedirs(dest_dir, exist_ok=True)
        moved = []
        try:
            for i, f in enumerate(frames):
                src = os.path.join(src_dir, f["frame_name"])
                dst = os.path.join(dest_dir, f["frame_name"])
                shutil.move(src, dst)
                moved.append((src, dst))
                job.update(done=i + 1, progress=70 + round(25 * (i + 1) / n))

            job.update(phase="Menyimpan database", progress=96)
            old_paths = save_to_db(root, vid_id, class_name, group, seq_id, dest_dir, frames, kps)
        except Exception as e:
            failed = rollback_moves(moved)
            rmdir_if_empty(dest_dir)
            msg = f"Gagal: {e}. File dikembalikan ke folder asal."
            if failed:
                msg += f" PERINGATAN, gagal dikembalikan: {'; '.join(failed)}"
            raise RuntimeError(msg)

        for p in old_paths:  # bersihkan folder sequence lama yang kosong
            if p and rmdir_if_empty(p):
                rmdir_if_empty(os.path.dirname(p))

        # 5. ekspor Excel (kegagalan di sini tidak membatalkan labeling)
        job.update(phase="Ekspor Excel", progress=99)
        warning = None
        try:
            export_excel()
        except Exception as e:
            warning = f"Labeling berhasil, tetapi ekspor Excel gagal: {e}"

        statuses = [s for s, _ in kps]
        failed_pose = sum(1 for s in statuses if s != "ok")
        msg = f"{n} frame dilabeli '{class_name}' sebagai {group}."
        if failed_pose:
            msg += f" {failed_pose} frame tanpa pose terdeteksi."
        job.update(status="done", progress=100, phase="Selesai", message=msg, warning=warning)
    except Exception as e:
        job.update(status="error", message=str(e))
    finally:
        JOB_LOCK.release()


# ---------------------------------------------------------------------------
# Ekspor Excel
# ---------------------------------------------------------------------------
def export_excel():
    with EXPORT_LOCK:
        _export_excel()


def _export_excel():
    os.makedirs(DATASET_DIR, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "Frames"
    ws.append(FRAME_META_COLS + KP_COLS)  # 12 + 51 = 63 kolom
    ws2 = wb.create_sheet("Sequences")
    ws2.append(SEQ_COLS)  # 15 kolom

    with get_db() as conn:
        for r in conn.execute(
            f"SELECT {','.join(FRAME_META_COLS + KP_COLS)} FROM frames "
            "ORDER BY vid_id, time_seconds, fps_count, frame_name"
        ):
            ws.append(list(r))  # NULL -> sel kosong (keypoint tidak terdeteksi)
        for r in conn.execute(f"SELECT {','.join(SEQ_COLS)} FROM sequences ORDER BY vid_id, class, sequence_group"):
            ws2.append(list(r))

    tmp = XLSX_PATH + ".tmp"
    wb.save(tmp)
    os.replace(tmp, XLSX_PATH)  # tulis atomik agar file lama tidak rusak


# ---------------------------------------------------------------------------
# Gambar (thumbnail/preview) - hanya untuk tampilan, file asli tidak diubah
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1500)
def thumb_bytes(path, mtime, size):
    import io

    with Image.open(path) as im:
        im.draft("RGB", (size, size))
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=78)
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Flask
# ---------------------------------------------------------------------------
app = Flask(__name__)


@app.get("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


@app.get("/api/classes")
def api_classes():
    return jsonify([{"name": k, "id": v} for k, v in CLASS_MAPPING.items()])


def build_tree(path, rel=""):
    node = {"name": os.path.basename(path) or path, "path": rel, "count": 0, "total": 0, "children": []}
    try:
        entries = sorted(os.scandir(path), key=lambda e: e.name)
    except FileNotFoundError:
        return node
    for e in entries:
        if e.is_dir():
            child = build_tree(e.path, f"{rel}/{e.name}".lstrip("/"))
            node["children"].append(child)
            node["total"] += child["total"]
        elif e.name.lower().endswith(IMG_EXTS):
            node["count"] += 1
    node["total"] += node["count"]
    return node


@app.get("/api/tree")
def api_tree():
    root = request.args.get("root", "extract")
    path = safe_dir(root, "")
    tree = build_tree(path)
    tree["name"] = root
    return jsonify(tree)


@app.get("/api/frames")
def api_frames():
    root = request.args.get("root", "extract")
    rel = request.args.get("folder", "")
    folder = safe_dir(root, rel)
    vid_id = vid_of(root, rel)
    if vid_id:
        sync_dataset(vid_id)
    items = []
    for name in list_images(folder):
        item = {"name": name, "ok": True}
        try:
            if not vid_id:
                raise ValueError("bukan folder video")
            f = parse_frame(vid_id, name)
            item.update(
                time_seconds=f["time_seconds"], fps_count=f["fps_count"], frame_index=f["frame_index"],
                label=fmt_time(f["time_seconds"]) + ("" if f["has_ms"] else " ~"),
                warnings=f["warnings"],
            )
        except ValueError as e:
            item.update(ok=False, error=str(e), time_seconds=1e18, fps_count=0, label=name)
        items.append(item)
    # Tandai duplikat: frame_index sama dengan gambar lain (nama dengan/tanpa milidetik)
    # atau sudah ada di dataset. Duplikat dilewati oleh Select All dan Shift+Click.
    labeled = set()
    if vid_id and root == "extract":
        with get_db() as conn:
            labeled = {r["frame_index"] for r in conn.execute(
                "SELECT frame_index FROM frames WHERE vid_id=?", (vid_id,))}
    best = {}
    for i in items:
        if i["ok"]:
            k = i["frame_index"]
            rank = (i["label"].endswith("~"), i["name"])  # utamakan nama yang punya milidetik
            if k not in best or rank < best[k][0]:
                best[k] = (rank, i["name"])
    for i in items:
        i["dup"] = False
        if i["ok"]:
            if i["frame_index"] in labeled:
                i["dup"], i["dup_reason"] = True, "frame ini sudah dilabeli"
            elif best[i["frame_index"]][1] != i["name"]:
                i["dup"], i["dup_reason"] = True, "duplikat: frame yang sama ada dengan nama lain"
    items.sort(key=lambda i: (i["time_seconds"], i["fps_count"], i["name"]))
    return jsonify({"vid_id": vid_id, "frames": items})


def image_response(size):
    root = request.args.get("root", "extract")
    folder = safe_dir(root, request.args.get("folder", ""))
    name = request.args.get("name", "")
    path = os.path.join(folder, name)
    if os.path.basename(name) != name or not os.path.isfile(path):
        abort(404)
    data = thumb_bytes(path, os.path.getmtime(path), size)
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/thumb")
def thumb():
    return image_response(320)


@app.get("/preview")
def preview():
    return image_response(960)


@app.post("/api/validate")
def api_validate():
    d = request.get_json(force=True)
    res = validate_selection(d.get("root", "extract"), d.get("folder", ""), d.get("frames", []))
    res.pop("frames", None)
    return jsonify(res)


@app.post("/api/label")
def api_label():
    d = request.get_json(force=True)
    root, rel = d.get("root", "extract"), d.get("folder", "")
    class_name = d.get("class")
    if class_name not in CLASS_MAPPING:
        return jsonify({"error": "kelas tidak valid"}), 400

    res = validate_selection(root, rel, d.get("frames", []))
    if not res["ok"]:
        return jsonify({"error": "; ".join(res["errors"]), "errors": res["errors"]}), 400

    if not JOB_LOCK.acquire(timeout=3):  # sinkronisasi database singkat bisa sedang memegang kunci
        return jsonify({"error": "masih ada proses labeling yang berjalan"}), 409

    job_id = uuid.uuid4().hex[:8]
    job = JOBS[job_id] = {"status": "running", "phase": "Mulai", "progress": 0, "done": 0,
                          "total": len(res["frames"]), "message": "", "warning": None}
    try:
        threading.Thread(target=run_label_job, args=(job, root, rel, res["frames"], class_name),
                         daemon=True).start()
    except Exception:
        JOB_LOCK.release()
        raise
    return jsonify({"job_id": job_id})


@app.get("/api/job/<job_id>")
def api_job(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "job tidak ditemukan"}), 404
    return jsonify(job)


@app.post("/api/export")
def api_export():
    try:
        export_excel()
    except Exception as e:
        return jsonify({"error": f"ekspor gagal: {e}"}), 500
    return jsonify({"path": XLSX_PATH})


@app.get("/api/summary")
def api_summary():
    with get_db() as conn:
        frames = conn.execute("SELECT COUNT(*) c FROM frames").fetchone()["c"]
        seqs = conn.execute("SELECT COUNT(*) c FROM sequences").fetchone()["c"]
    return jsonify({"frames": frames, "sequences": seqs, "xlsx": XLSX_PATH})


# ---------------------------------------------------------------------------
# Halaman web (HTML + CSS + JavaScript)
# ---------------------------------------------------------------------------
INDEX_HTML = r"""<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HAR Labeling</title>
<style>
:root {
  --accent: #7c3aed; --accent-soft: #f5f0ff; --border: #e5e7eb; --text: #1f2937;
  --muted: #6b7280; --bad: #dc2626; --warn: #b45309; --good: #15803d;
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body { background: #fff; color: var(--text); font: 14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
.app { display: grid; grid-template-columns: 25% 50% 25%; height: 100vh; min-width: 900px; }
.panel { display: flex; flex-direction: column; min-height: 0; border-right: 1px solid var(--border); }
.panel:last-child { border-right: 0; }
.panel > header { padding: 12px 14px; border-bottom: 1px solid var(--border); display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.panel h2 { margin: 0; font-size: 13px; font-weight: 600; letter-spacing: .02em; text-transform: uppercase; color: var(--muted); }
.scroll { flex: 1; overflow: auto; padding: 10px 14px; min-height: 0; }
button { font: inherit; cursor: pointer; border: 1px solid var(--border); background: #fff; color: var(--text); padding: 5px 10px; border-radius: 6px; }
button:hover { border-color: var(--accent); color: var(--accent); }
button.primary { background: var(--accent); border-color: var(--accent); color: #fff; padding: 9px 12px; width: 100%; font-weight: 600; }
button.primary:hover { filter: brightness(1.08); color: #fff; }
button:disabled { opacity: .45; cursor: not-allowed; }
button.primary:disabled:hover { filter: none; }
.seg { display: inline-flex; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; margin-left: auto; }
.seg button { border: 0; border-radius: 0; padding: 4px 10px; }
.seg button.on { background: var(--accent); color: #fff; }

/* tree */
ul.tree, ul.tree ul { list-style: none; margin: 0; padding-left: 14px; }
ul.tree { padding-left: 0; }
.node { display: flex; align-items: center; gap: 4px; padding: 3px 6px; border-radius: 6px; cursor: pointer; }
.node:hover { background: var(--accent-soft); }
.node.sel { background: var(--accent-soft); color: var(--accent); font-weight: 600; }
.caret { width: 14px; color: var(--muted); user-select: none; text-align: center; }
.badge { margin-left: auto; font-size: 11px; color: var(--muted); border: 1px solid var(--border); border-radius: 10px; padding: 0 7px; }
.node.sel .badge { border-color: var(--accent); color: var(--accent); }

/* grid */
.toolbar { gap: 8px; }
.path { color: var(--muted); font-size: 12px; margin-left: auto; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(130px, 1fr)); gap: 10px; align-content: start; }
.card { position: relative; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; cursor: zoom-in; background: #fff; user-select: none; }
.card:hover { border-color: #c4b5fd; }
.card.sel { border-color: var(--accent); box-shadow: 0 0 0 2px var(--accent) inset; }
.card.prev { outline: 2px dashed #c4b5fd; outline-offset: 1px; }
.card.bad { opacity: .45; cursor: not-allowed; }
.card.dup img { opacity: .5; }
.card .tag { position: absolute; top: 6px; right: 6px; font-size: 10px; padding: 0 6px; border-radius: 8px; background: #fff; border: 1px solid var(--border); color: var(--warn); }
.card img { display: block; width: 100%; aspect-ratio: 16/10; object-fit: cover; background: #f3f4f6; }
.card input { position: absolute; top: 6px; left: 6px; width: 20px; height: 20px; margin: 0; accent-color: var(--accent); cursor: pointer; z-index: 2; }
.card input:disabled { cursor: not-allowed; }
.card .cap { padding: 4px 6px; font-size: 11px; display: flex; justify-content: space-between; gap: 4px; color: var(--muted); }
.card .cap b { color: var(--text); font-weight: 600; }
.empty { color: var(--muted); padding: 30px 0; text-align: center; }

/* labeling panel */
.preview { border: 1px solid var(--border); border-radius: 8px; min-height: 120px; display: grid; place-items: center; color: var(--muted); overflow: hidden; }
.preview img { width: 100%; display: block; }
.fname { font-size: 11px; color: var(--muted); margin: 4px 0 12px; word-break: break-all; min-height: 14px; }
.label { font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; margin: 14px 0 6px; }
.cls { display: flex; align-items: center; gap: 8px; padding: 6px 8px; border: 1px solid var(--border); border-radius: 6px; margin-bottom: 5px; cursor: pointer; }
.cls:hover { border-color: #c4b5fd; }
.cls.on { border-color: var(--accent); background: var(--accent-soft); }
.cls input { accent-color: var(--accent); }
.cls b { margin-left: auto; font-size: 11px; color: var(--muted); font-weight: 500; }
.count { font-size: 22px; font-weight: 700; color: var(--accent); }
dl { display: grid; grid-template-columns: auto 1fr; gap: 3px 10px; margin: 0; font-size: 12px; }
dt { color: var(--muted); } dd { margin: 0; text-align: right; word-break: break-all; }
.msg { font-size: 12px; margin-top: 6px; }
.msg.bad { color: var(--bad); } .msg.warn { color: var(--warn); } .msg.good { color: var(--good); }
.bar { height: 6px; background: #f3f4f6; border-radius: 4px; overflow: hidden; margin-top: 10px; display: none; }
.bar i { display: block; height: 100%; width: 0; background: var(--accent); transition: width .2s; }
.phase { font-size: 12px; color: var(--muted); margin-top: 4px; display: none; }
.foot { border-top: 1px solid var(--border); padding: 10px 14px; font-size: 12px; color: var(--muted); display: flex; gap: 8px; align-items: center; }
.foot button { margin-left: auto; }
#toast { position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%); max-width: 560px; padding: 10px 16px; border-radius: 8px; border: 1px solid var(--border); background: #fff; box-shadow: 0 4px 16px rgba(0,0,0,.12); display: none; z-index: 10; font-size: 13px; }
#toast.ok { border-color: var(--accent); } #toast.err { border-color: var(--bad); color: var(--bad); }
</style>
</head>
<body>
<div class="app">

  <section class="panel" id="p-folders">
    <header>
      <h2>Folder Explorer</h2>
      <div class="seg" title="extract = frame baru, labeling = relabel">
        <button id="root-extract" class="on">extract</button>
        <button id="root-labeling">labeling</button>
      </div>
    </header>
    <div class="scroll"><ul class="tree" id="tree"></ul></div>
  </section>

  <section class="panel" id="p-frames">
    <header class="toolbar">
      <h2>Frame Selection</h2>
      <button id="btn-all">Select All</button>
      <button id="btn-none">Deselect All</button>
      <button id="btn-sort">Timestamp ↑</button>
      <span class="path" id="cur-path">-</span>
    </header>
    <div class="scroll"><div class="grid" id="grid"></div></div>
  </section>

  <section class="panel" id="p-label">
    <header><h2>Labeling</h2></header>
    <div class="scroll">
      <div class="preview" id="preview">Klik frame untuk preview</div>
      <div class="fname" id="fname"></div>

      <div class="label">Kelas aktivitas</div>
      <div id="classes"></div>

      <div class="label">Frame terpilih</div>
      <div class="count" id="count">0</div>

      <div class="label">Informasi sequence</div>
      <dl id="info"><dt>-</dt><dd>-</dd></dl>
      <div id="msgs"></div>

      <div style="margin-top:16px">
        <button class="primary" id="btn-label" disabled>Labeling</button>
        <div class="bar" id="bar"><i id="bar-i"></i></div>
        <div class="phase" id="phase"></div>
      </div>
    </div>
    <div class="foot">
      <span id="summary">-</span>
      <button id="btn-export">Export Excel</button>
    </div>
  </section>
</div>
<div id="toast"></div>

<script>
const $ = (s) => document.querySelector(s);
const state = {
  root: "extract", folder: "", frames: [], view: [], sel: new Set(), anchor: null,
  asc: true, cls: null, preview: null, expanded: new Set(), vid: null, valid: false, busy: false,
};
let validateSeq = 0, validateTimer = null;

async function api(url, opts) {
  const r = await fetch(url, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(j.error || r.statusText); e.data = j; throw e; }
  return j;
}
const q = (o) => new URLSearchParams(o).toString();

function toast(msg, kind = "ok", ms = 4500) {
  const t = $("#toast");
  t.textContent = msg; t.className = kind; t.style.display = "block";
  clearTimeout(toast.t); toast.t = setTimeout(() => (t.style.display = "none"), ms);
}

/* ---------- folder explorer ---------- */
async function loadTree() {
  const tree = await api("/api/tree?" + q({ root: state.root }));
  const ul = $("#tree"); ul.innerHTML = "";
  const build = (node, depth) => {
    const li = document.createElement("li");
    const row = document.createElement("div");
    row.className = "node" + (node.path === state.folder ? " sel" : "");
    const hasKids = node.children.length > 0;
    const open = state.expanded.has(node.path) || (depth === 0 && !state.expanded.has("__init" + state.root));
    const caret = document.createElement("span");
    caret.className = "caret"; caret.textContent = hasKids ? (open ? "▾" : "▸") : "";
    caret.onclick = (e) => { e.stopPropagation(); toggleNode(node.path, open); };
    const name = document.createElement("span"); name.textContent = node.name;
    const badge = document.createElement("span"); badge.className = "badge"; badge.textContent = node.total;
    row.append(caret, name, badge);
    row.onclick = () => selectFolder(node.path);
    li.append(row);
    if (hasKids && open) {
      const sub = document.createElement("ul");
      node.children.forEach((c) => sub.append(build(c, depth + 1)));
      li.append(sub);
    }
    return li;
  };
  ul.append(build(tree, 0));
}
function toggleNode(path, wasOpen) {
  state.expanded.add("__init" + state.root);
  if (wasOpen) state.expanded.delete(path); else state.expanded.add(path);
  loadTree();
}
/* semua folder terbuka saat pertama dimuat */
async function expandAll() {
  const tree = await api("/api/tree?" + q({ root: state.root }));
  const walk = (n) => { state.expanded.add(n.path); n.children.forEach(walk); };
  walk(tree); state.expanded.add("__init" + state.root);
}

async function selectFolder(path) {
  state.folder = path; state.sel.clear(); state.anchor = null; state.preview = null;
  $("#cur-path").textContent = state.root + "/" + path;
  await loadFrames(); loadTree(); showPreview(null); scheduleValidate();
}

/* ---------- frame grid ---------- */
async function loadFrames() {
  const d = await api("/api/frames?" + q({ root: state.root, folder: state.folder }));
  state.frames = d.frames; state.vid = d.vid_id; renderGrid();
}
function applyView() { state.view = state.asc ? [...state.frames] : [...state.frames].reverse(); }
function imgUrl(kind, name) { return `/${kind}?` + q({ root: state.root, folder: state.folder, name }); }

function renderGrid() {
  applyView();
  const g = $("#grid"); g.innerHTML = "";
  if (!state.view.length) { g.innerHTML = '<div class="empty" style="grid-column:1/-1">Tidak ada gambar di folder ini</div>'; updateCount(); return; }
  const frag = document.createDocumentFragment();
  state.view.forEach((f, i) => {
    const c = document.createElement("div");
    c.className = "card" + (f.ok ? "" : " bad") + (f.dup ? " dup" : "") + (state.sel.has(f.name) ? " sel" : "") + (state.preview === f.name ? " prev" : "");
    c.dataset.i = i; c.title = f.ok ? (f.dup ? f.dup_reason + "\n" + f.name : f.name) : f.error;
    c.innerHTML = `<input type="checkbox" title="Pilih frame (Shift+Click untuk rentang)" ${f.ok ? "" : "disabled"} ${state.sel.has(f.name) ? "checked" : ""}>${f.dup ? '<span class="tag">dup</span>' : ""}
      <img loading="lazy" src="${imgUrl("thumb", f.name)}" alt="">
      <div class="cap"><b>${esc(f.label)}</b><span>${f.ok ? "#" + f.fps_count : "!"}</span></div>`;
    c.onclick = (e) => (e.target.tagName === "INPUT" ? onCheck(i, e.shiftKey) : onPreview(i));
    frag.append(c);
  });
  g.append(frag); updateCount();
}

/* klik gambar = preview saja; memilih frame hanya lewat checkbox */
function onPreview(i) {
  const f = state.view[i];
  state.preview = f.name; showPreview(f.name); refreshCards();
}
function onCheck(i, shift) {
  const f = state.view[i]; if (!f.ok) return;
  if (shift && state.anchor !== null) {
    const [a, b] = [Math.min(state.anchor, i), Math.max(state.anchor, i)];
    for (let k = a; k <= b; k++) if (state.view[k].ok && !state.view[k].dup) state.sel.add(state.view[k].name);
  } else {
    state.sel.has(f.name) ? state.sel.delete(f.name) : state.sel.add(f.name);
    state.anchor = i;
  }
  state.preview = f.name; showPreview(f.name);
  refreshCards(); scheduleValidate();
}
function refreshCards() {
  document.querySelectorAll(".card").forEach((c) => {
    const f = state.view[+c.dataset.i]; if (!f) return;
    const on = state.sel.has(f.name);
    c.classList.toggle("sel", on); c.classList.toggle("prev", state.preview === f.name);
    c.querySelector("input").checked = on;
  });
  updateCount();
}
function updateCount() { $("#count").textContent = state.sel.size; updateButton(); }

function showPreview(name) {
  const p = $("#preview");
  if (!name) { p.textContent = "Klik frame untuk preview"; $("#fname").textContent = ""; return; }
  p.innerHTML = `<img src="${imgUrl("preview", name)}" alt="">`; $("#fname").textContent = name;
}

/* ---------- validasi & info sequence ---------- */
function scheduleValidate() {
  clearTimeout(validateTimer); validateTimer = setTimeout(runValidate, 200);
}
async function runValidate() {
  const my = ++validateSeq;
  if (!state.sel.size) { state.valid = false; renderInfo(null); updateButton(); return; }
  try {
    const r = await api("/api/validate", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root: state.root, folder: state.folder, frames: [...state.sel] }) });
    if (my !== validateSeq) return;
    state.valid = r.ok; renderInfo(r);
  } catch (e) { if (my === validateSeq) { state.valid = false; renderInfo({ errors: [e.message], warnings: [], info: {} }); } }
  updateButton();
}
function renderInfo(r) {
  const dl = $("#info"), m = $("#msgs"); m.innerHTML = "";
  if (!r) { dl.innerHTML = "<dt>-</dt><dd>-</dd>"; return; }
  const i = r.info || {};
  const rows = [["Video", i.vid_id], ["Frame", i.frame_count], ["Mulai", i.start_time], ["Selesai", i.end_time],
    ["Durasi", i.duration_seconds != null ? i.duration_seconds + " dtk" : null],
    ["Frame index", i.start_frame_index != null ? i.start_frame_index + " → " + i.end_frame_index : null],
    ["Sampling", i.sampling_fps != null ? i.sampling_fps + " fps" : null]].filter((x) => x[1] != null);
  dl.innerHTML = rows.length ? rows.map(([k, v]) => `<dt>${k}</dt><dd>${esc(v)}</dd>`).join("") : "<dt>-</dt><dd>-</dd>";
  (r.errors || []).forEach((t) => m.insertAdjacentHTML("beforeend", `<div class="msg bad">✕ ${esc(t)}</div>`));
  (r.warnings || []).forEach((t) => m.insertAdjacentHTML("beforeend", `<div class="msg warn">! ${esc(t)}</div>`));
  if (r.ok) m.insertAdjacentHTML("afterbegin", '<div class="msg good">✓ Sequence valid &amp; kontinu</div>');
}
const esc = (s) => String(s).replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

function updateButton() {
  const b = $("#btn-label");
  b.textContent = state.root === "labeling" ? "Relabel" : "Labeling";
  b.disabled = state.busy || !state.valid || !state.cls;
}

/* ---------- labeling ---------- */
async function doLabel() {
  state.busy = true; updateButton();
  const bar = $("#bar"), bi = $("#bar-i"), ph = $("#phase");
  bar.style.display = "block"; ph.style.display = "block"; bi.style.width = "0"; ph.textContent = "Memulai...";
  try {
    const { job_id } = await api("/api/label", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root: state.root, folder: state.folder, frames: [...state.sel], class: state.cls }) });
    let job;
    do {
      await new Promise((r) => setTimeout(r, 400));
      job = await api("/api/job/" + job_id);
      bi.style.width = job.progress + "%";
      ph.textContent = job.phase + (job.total && job.phase !== "Selesai" ? ` (${job.done}/${job.total})` : "");
    } while (job.status === "running");
    if (job.status === "done") {
      toast(job.message + (job.warning ? " " + job.warning : ""), job.warning ? "err" : "ok", 6000);
      state.sel.clear(); state.anchor = null;
      await loadFrames(); await loadTree(); loadSummary(); renderInfo(null); state.valid = false;
    } else toast(job.message || "Labeling gagal", "err", 9000);
  } catch (e) { toast(e.message, "err", 9000); }
  state.busy = false; updateButton();
  setTimeout(() => { bar.style.display = "none"; ph.style.display = "none"; }, 1500);
}

async function loadSummary() {
  const s = await api("/api/summary");
  $("#summary").textContent = `Dataset: ${s.frames} frame · ${s.sequences} sequence`;
}

/* ---------- init ---------- */
async function setRoot(root) {
  state.root = root; state.folder = ""; state.sel.clear(); state.frames = []; state.preview = null;
  $("#root-extract").classList.toggle("on", root === "extract");
  $("#root-labeling").classList.toggle("on", root === "labeling");
  $("#cur-path").textContent = root + "/"; $("#grid").innerHTML = ""; showPreview(null); renderInfo(null);
  state.valid = false; updateCount();
  await expandAll(); await loadTree();
}

async function init() {
  const classes = await api("/api/classes");
  $("#classes").innerHTML = classes.map((c) =>
    `<label class="cls"><input type="radio" name="cls" value="${c.name}"><span>${c.name}</span><b>${c.id}</b></label>`).join("");
  document.querySelectorAll(".cls input").forEach((r) => r.onchange = () => {
    state.cls = r.value;
    document.querySelectorAll(".cls").forEach((l) => l.classList.toggle("on", l.querySelector("input").checked));
    updateButton();
  });
  $("#root-extract").onclick = () => setRoot("extract");
  $("#root-labeling").onclick = () => setRoot("labeling");
  $("#btn-all").onclick = () => { state.view.forEach((f) => f.ok && !f.dup && state.sel.add(f.name)); refreshCards(); scheduleValidate(); };
  $("#btn-none").onclick = () => { state.sel.clear(); state.anchor = null; refreshCards(); scheduleValidate(); };
  $("#btn-sort").onclick = () => { state.asc = !state.asc; $("#btn-sort").textContent = "Timestamp " + (state.asc ? "↑" : "↓"); state.anchor = null; renderGrid(); };
  $("#btn-label").onclick = doLabel;
  $("#btn-export").onclick = async () => {
    try { const r = await api("/api/export", { method: "POST" }); toast("Excel disimpan: " + r.path); }
    catch (e) { toast(e.message, "err"); }
  };
  await setRoot("extract"); loadSummary();
}
init();
</script>
</body>
</html>
"""


def sync_loop(interval=5):
    """Pantau folder labeling: file yang dihapus manual ikut dihapus dari database."""
    while True:
        time.sleep(interval)
        try:
            sync_dataset()
        except Exception as e:
            print(f"[sync] gagal: {e}")


if __name__ == "__main__":
    init_db()
    sync_dataset()
    threading.Thread(target=sync_loop, daemon=True).start()
    print("Buka http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
