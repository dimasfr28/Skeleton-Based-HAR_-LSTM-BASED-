"""
Ekstraksi frame dari semua video di folder video/.
Hasil disimpan sebagai JPG di extract/[nama_file]/ dengan format nama:
    [nama_file]_hh-mm-ss-mmm_fps=urutan.jpg
(nama file asli ditulis di dalam tanda [] karena nama bisa mengandung "_")
"""

import math
import os

import cv2

# ---------------------------------------------------------------------------
# Langkah 1: Pengaturan
# Folder sumber video, folder hasil, dan ekstensi video yang dianggap valid.
# Path relatif terhadap lokasi script dijalankan.
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO_DIR = os.path.join(ROOT_DIR, "data", "videos")
OUTPUT_ROOT = os.path.join(ROOT_DIR, "data", "extract")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")


# ---------------------------------------------------------------------------
# Langkah 2: Daftar video
# Kumpulkan semua file video di VIDEO_DIR, diurutkan berdasarkan nama
# supaya urutan proses konsisten.
# ---------------------------------------------------------------------------
def list_videos(video_dir):
    return sorted(f for f in os.listdir(video_dir) if f.lower().endswith(VIDEO_EXTS))


# ---------------------------------------------------------------------------
# Langkah 3: Informasi video
# Baca FPS, jumlah frame, dan durasi (total_frames / fps) tiap video.
# Video yang gagal dibuka hanya ditandai, tidak menghentikan proses.
# ---------------------------------------------------------------------------
def print_video_info(video_dir, video_files):
    for name in video_files:
        cap = cv2.VideoCapture(os.path.join(video_dir, name))

        if not cap.isOpened():
            print(f"{name}: gagal dibuka!\n")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        print(f"File          : {name}")
        print(f"FPS Video     : {fps:.2f}")
        print(f"Total Frame   : {total_frames}")
        print(f"Durasi Video  : {duration:.2f} detik ({duration / 60:.2f} menit)\n")

        cap.release()


# ---------------------------------------------------------------------------
# Langkah 4: Pilih mode ekstraksi (ditanya sekali, berlaku untuk semua video)
#   1. Extract Frame berdasarkan fps : semua frame diambil
#   2. Custom Extraction             : tentukan jumlah frame yang diambil per detik
# ---------------------------------------------------------------------------
def ask_mode():
    print("Pilih mode ekstraksi:")
    print("1. Extract Frame berdasarkan fps")
    print("2. Custom Extraction")
    mode = input("Masukkan pilihan (1/2): ").strip()

    per_second = None
    if mode == "2":
        per_second = int(input("1 detik extract berapa frame? "))
    elif mode != "1":
        raise ValueError("Pilihan harus 1 atau 2")

    return mode, per_second


# ---------------------------------------------------------------------------
# Langkah 4b: Pilih rentang waktu (ditanya sekali, berlaku untuk semua video)
# Format "mm:ss-mm:ss" atau "hh:mm:ss-hh:mm:ss" (titik juga boleh, mis. 1.30-1.32).
# Dikosongkan -> full video. Mengembalikan (start_sec, end_sec); (None, None) = full.
# ---------------------------------------------------------------------------
def parse_time(text):
    seconds = 0
    for part in text.strip().replace(".", ":").split(":"):
        seconds = seconds * 60 + int(part)
    return seconds


def ask_range():
    text = input("Rentang waktu (mis. 1:30-1:32), kosongkan untuk full video: ").strip()
    if not text:
        return None, None

    start_text, end_text = text.split("-")
    start_sec, end_sec = parse_time(start_text), parse_time(end_text)
    if not 0 <= start_sec < end_sec:
        raise ValueError("Rentang tidak valid: awal harus lebih kecil dari akhir")

    return start_sec, end_sec


# ---------------------------------------------------------------------------
# Langkah 5: Pilih frame yang akan diambil
# Mode 1 -> None (semua frame diambil).
# Mode 2 -> jika 1 detik ingin diambil N frame, frame dipilih dengan jarak merata:
#     step          = fps / N
#     target_frames = { int(i * step) untuk i = 0, 1, 2, ... }
# Contoh: 25 fps dan N = 5 -> step = 5 -> frame 0, 5, 10, ... (5 frame tiap detik).
# N harus di antara 1 dan fps. Hasilnya set agar pengecekan "in" cepat.
# ---------------------------------------------------------------------------
def build_target_frames(mode, per_second, fps, total_frames):
    if mode == "1":
        return None  # semua frame diambil

    if not 1 <= per_second <= fps:
        raise ValueError(f"jumlah frame per detik harus 1-{int(fps)}")

    step = fps / per_second
    return {int(i * step) for i in range(int(total_frames / step) + 1)}


# ---------------------------------------------------------------------------
# Langkah 6: Penamaan file
# Format: [nama_file]_hh-mm-ss-mmm_fps=urutan.jpg
# - nama_file diletakkan di dalam [] karena nama video bisa mengandung "_",
#   sehingga batas antara nama dan waktu tetap jelas.
# - hh-mm-ss dari sec_total (detik ke-berapa), dipecah dengan divmod.
# - pemisah waktu memakai '-' (bukan ':') karena ':' tidak boleh ada di nama file Windows.
# - mmm adalah milidetik (3 digit, 000-999) waktu frame di dalam detik itu:
#   ms_total = frame_idx * 1000 / fps, lalu dikurangi sec_total * 1000.
# - urutan (fps=) adalah urutan frame di dalam detik itu, mulai dari 1 dan
#   kembali ke 1 setiap pergantian detik (bukan nomor frame keseluruhan).
# ---------------------------------------------------------------------------
def make_filename(video_name, sec_total, ms, pos_in_sec):
    h, rem = divmod(sec_total, 3600)
    m, s = divmod(rem, 60)
    return f"[{video_name}]_{h:02d}-{m:02d}-{s:02d}-{ms:03d}_fps={pos_in_sec}.jpg"


# ---------------------------------------------------------------------------
# Langkah 7: Ekstraksi satu video
# Video dibaca frame demi frame. Untuk setiap frame:
#   - hitung detik ke-berapa: sec_total = int(frame_idx / fps)
#   - jika detik berganti, reset pos_in_sec ke 0, lalu tambah 1 untuk setiap
#     frame yang dibaca (termasuk yang tidak disimpan), sehingga di mode 2
#     nilainya tetap posisi asli frame dalam detiknya
#   - jika frame termasuk target_frames (atau mode 1), simpan sebagai JPG
# Mengembalikan jumlah frame yang tersimpan.
# ---------------------------------------------------------------------------
def extract_video(video_path, mode, per_second, start_sec=None, end_sec=None):
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    output_dir = os.path.join(OUTPUT_ROOT, video_name)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"{video_name}: gagal dibuka, dilewati")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0:
        print(f"{video_name}: FPS tidak terbaca, dilewati")
        cap.release()
        return 0

    try:
        target_frames = build_target_frames(mode, per_second, fps, total_frames)
    except ValueError as e:
        print(f"{video_name}: {e}, dilewati")
        cap.release()
        return 0

    # Batas frame sesuai rentang waktu (full video jika start_sec None)
    start_frame, end_frame = 0, total_frames
    if start_sec is not None:
        # ceil: frame pertama yang waktunya >= start (untuk fps non-bulat seperti 29.97)
        start_frame = math.ceil(start_sec * fps - 1e-6)
        end_frame = min(math.ceil(end_sec * fps - 1e-6), total_frames)
        if start_frame >= total_frames:
            print(f"{video_name}: waktu awal melebihi durasi video, dilewati")
            cap.release()
            return 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    os.makedirs(output_dir, exist_ok=True)

    frame_idx = start_frame
    saved = 0
    # Mulai di tengah video: hitung posisi frame awal di dalam detiknya
    current_sec = int(start_frame / fps)
    pos_in_sec = max(0, start_frame - math.ceil(current_sec * fps))

    while frame_idx < end_frame:
        ok, frame = cap.read()
        if not ok:
            break

        sec_total = int(frame_idx / fps)
        if sec_total != current_sec:
            current_sec = sec_total
            pos_in_sec = 0
        pos_in_sec += 1  # urutan frame dalam detik tersebut (mulai dari 1)

        if target_frames is None or frame_idx in target_frames:
            # +1e-6 menghindari galat float (mis. 39.9999 -> 39 ms, seharusnya 40)
            ms = int(frame_idx * 1000 / fps + 1e-6) - sec_total * 1000
            ms = min(max(ms, 0), 999)
            filename = make_filename(video_name, sec_total, ms, pos_in_sec)
            # imwrite mengembalikan False (tanpa error) jika gagal, mis. path/nama tidak valid
            if not cv2.imwrite(os.path.join(output_dir, filename), frame):
                cap.release()
                raise RuntimeError(f"gagal menyimpan {filename} di {os.path.abspath(output_dir)}")
            saved += 1
            if saved % 500 == 0:
                print(f"  {video_name}: {saved} frame tersimpan...")

        frame_idx += 1

    cap.release()
    print(f"{video_name}: {saved} frame disimpan di {os.path.abspath(output_dir)}")
    return saved


# ---------------------------------------------------------------------------
# Langkah 8: Jalankan untuk semua video
# Setiap video diproses berurutan dengan mode yang dipilih di Langkah 4,
# lalu ditampilkan total frame yang tersimpan.
# ---------------------------------------------------------------------------
def main():
    video_files = list_videos(VIDEO_DIR)
    print(f"Ditemukan {len(video_files)} video di '{VIDEO_DIR}/':")
    for name in video_files:
        print(" -", name)
    print()

    print_video_info(VIDEO_DIR, video_files)
    mode, per_second = ask_mode()
    start_sec, end_sec = ask_range()

    grand_total = 0
    for name in video_files:
        grand_total += extract_video(
            os.path.join(VIDEO_DIR, name), mode, per_second, start_sec, end_sec
        )

    print(f"\nSelesai. Total {grand_total} frame dari {len(video_files)} video.")


if __name__ == "__main__":
    main()
