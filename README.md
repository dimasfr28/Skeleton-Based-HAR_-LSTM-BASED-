<div align="center">

# 🏃 Skeleton-Based Human Activity Recognition

**Recognize human activities and detect falls from video, using body keypoints.**

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Pose-00BFFF)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?logo=tensorflow&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Labeling_App-000000?logo=flask)

[Quick Start](#-quick-start) •
[Extract Frames](#-step-1-extract-frames) •
[Label](#️-step-2-label-the-data) •
[Train](#-step-3-train-the-model) •
[Inference](#-step-4-run-inference) •
[Troubleshooting](#-troubleshooting)

</div>

---

## 📖 About

YOLOv8 Pose finds **17 body keypoints** in every frame. An **LSTM / GRU** model then reads how
those points move over time and decides which activity is happening.
Because the model works on the skeleton rather than raw pixels, it focuses on body movement
instead of clothing or background.

```mermaid
flowchart LR
    A[🎥 Video] --> B[🖼️ Extract frames]
    B --> C[🏷️ Label sequences]
    C --> D[📊 Excel dataset]
    D --> E[🧠 Train LSTM / GRU]
    E --> F[🚨 Inference and fall alarm]
```

## 🎯 Activity Classes

| ID | Class | Meaning |
|:--:|---|---|
| 0 | `sitting_down` | 🪑 Moving from standing to sitting |
| 1 | `sitting` | 🧘 Sitting |
| 2 | `standing` | 🧍 Standing |
| 3 | `standing_up` | ⬆️ Getting up |
| 4 | `walking` | 🚶 Walking |
| 5 | `falling` | ⚠️ **The fall is happening** |
| 6 | `falling_down` | 🆘 **After the fall, the person is down** |

> [!IMPORTANT]
> Do not mix up `falling` and `falling_down`. `falling` is the motion of falling, while
> `falling_down` is the state after the fall. Every annotator must use the same definition.

## 🗂️ Project Structure

```text
.
├── 📁 app/             app.py, the web labeling tool
├── 📁 scripts/         frame_extraction.py, run_har_video.py, diagnose_har_input.py
├── 📁 notebooks/       HAR_Skeleton_YOLOv8.ipynb (training)
├── 📁 data/
│   ├── videos/         videos to be extracted
│   ├── videos_uji/     videos for testing inference
│   ├── extract/        extracted frames, not yet labeled
│   ├── labeling/       labeled frames, grouped by class
│   └── dataset/        database and Excel files
├── 📁 model/           YOLOv8 Pose weights (.pt)
├── 📁 outputs/         trained HAR models, cache, figures, results, inference
└── 📁 docs/            notes
```

## 🚀 Quick Start

> [!NOTE]
> Run every command from the **project root**, the folder that contains this README.

**1. Create a virtual environment** (Python 3.10)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

**2. Install the libraries** (CPU version)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install ultralytics opencv-python tensorflow==2.22.0 keras==3.12.4 numpy pandas \
    scikit-learn matplotlib flask pillow openpyxl ipython ipykernel
```

On Windows, write the second command on one line without the `\`.

**3. Try it on a video**

```bash
python scripts/run_har_video.py --video data/videos_uji/video_uji.mp4 --realtime
```

---

## 🖼️ Step 1: Extract Frames

1. Put your videos (`.mp4`, `.avi`, `.mov`, `.mkv`) in `data/videos/`.
   **Every** video in this folder is processed.
2. Run:

   ```bash
   python scripts/frame_extraction.py
   ```

3. Choose an extraction mode:

   | Option | Result |
   |:--:|---|
   | `1` | Keep all frames (**recommended**, matches the 30 fps training data) |
   | `2` | Keep only the number of frames per second that you choose |

4. Enter a time range such as `1:30-1:45`, or press **Enter** for the whole video.
   The mode and range apply to all videos.

Frames are saved to `data/extract/<video_name>/`:

```text
[S01_FL_BW]_00-00-02-033_fps=2.jpg
 └ video ┘  └ hh-mm-ss-ms ┘  └ frame order within that second
```

> [!WARNING]
> Do not rename the frames. The labeling tool reads the timestamp from the file name.

### Video naming rule

Use the format `SUBJECT_TYPE_CODE`, for example `S01_FL_BW`:

| Part | Position | Used by the notebook as |
|---|---|---|
| `S01` | characters 1-3 | subject code |
| `FL` | characters 5-6 | recording type |

Record at **30 fps**. The labeling tool assumes 30 fps when it numbers the frames.

---

## 🏷️ Step 2: Label the Data

```bash
python app/app.py
```

Then open **http://127.0.0.1:5000** in your browser. Press `Ctrl+C` in the terminal to stop.

### The screen

| Panel | What it does |
|---|---|
| ⬅️ **Folder Explorer** | Choose a video folder, in the `extract` or `labeling` tab |
| ⏺️ **Frame Selection** | Browse and select frames |
| ➡️ **Labeling** | Preview, choose a class, check the sequence, save |

### How to label

1. In the **extract** tab, click a video folder.
2. Click an **image** to preview it. This does not select it.
3. Tick the **checkbox** of the first frame of the activity, then **Shift + click** the
   checkbox of the last one. Everything in between is selected.
4. Pick the **activity class**.
5. Check that the panel shows `✓ Sequence valid & kontinu` (valid and continuous).
6. Click **Labeling** and wait until it finishes.

A **sequence** is one unbroken run of frames showing one activity.
For example, a person who walks and then falls becomes three sequences:

```text
walking  ➜  falling  ➜  falling_down
```

### What happens when you save

- 🦴 Keypoints are extracted with YOLOv8 Pose. If several people are visible,
  the detection with the highest confidence is used.
- 📦 Images are **moved** (not copied) to `data/labeling/<class>/<video>/sq_xxx/`.
- 💾 Data is stored in `data/dataset/har_dataset.db` and exported to
  `data/dataset/har_dataset.xlsx`.

### Fixing a wrong label

Open the **labeling** tab, pick the sequence folder, select the frames, choose the right
class, and click **Relabel**. If you delete a labeled image by hand, its database row is
removed as well.

> [!TIP]
> Record **one person** at a time, with the whole body visible. It gives much cleaner keypoints.

<details>
<summary>Use a different pose model</summary>

```bash
HAR_MODEL=yolov8m-pose.pt python app/app.py
```

The file must be in the `model/` folder.

</details>

---

## 🧠 Step 3: Train the Model

1. Open `notebooks/HAR_Skeleton_YOLOv8.ipynb` in VS Code or Jupyter.
2. Select the `.venv` kernel.
3. Set the dataset in the configuration cell (`DATA_PATH`):

   | Dataset | `DATA_PATH` |
   |---|---|
   | Provided (subjects 1-3) | `../data/dataset/har_dataset_Subjek1-3xlsx.xlsx` |
   | Your own labels | `../data/dataset/har_dataset.xlsx` |

   The two files are **not merged automatically**.

4. Click **Run All**.

Models are saved to `outputs/models/` (`lstm_model.keras`, `gru_model.keras`).
When you move a model, also copy the `.scaler.json` file next to it.

---

## 🚨 Step 4: Run Inference

```bash
# Process a video and save an annotated copy
python scripts/run_har_video.py --video data/videos_uji/video_uji.mp4 --save-video

# Watch the predictions live on a video file
python scripts/run_har_video.py --video data/videos_uji/video_uji.mp4 --realtime

# Live from a webcam
python scripts/run_har_video.py --camera 0
```

Press `q` in the video window to stop. The script runs on the **CPU**.

**Output** (in `outputs/inference/<name>/`):

| File | Content |
|---|---|
| `events.csv` | Activities in order, with start and end times |
| `frame_predictions.csv` | Label for every frame |
| `annotated.mp4` | Video with skeleton and label (`--save-video`) |
| `realtime_predictions.csv` | Results from live mode |

**Useful options**

| Option | Effect |
|---|---|
| `--model outputs/models/lstm_model.keras` | Use another model (default is GRU) |
| `--imgsz 480` | Faster, possibly a little less accurate |
| `--fall-threshold 0.7` | Stricter fall alarm (default 0.5) |

---

## 🔧 Troubleshooting

| Problem | Cause and fix |
|---|---|
| `unrecognized arguments: --video_uji.mp4` | Missing space: write `--video name.mp4` |
| `FileNotFoundError` | Check the path and run from the project root |
| `format nama file tidak dikenali` | An image was renamed; extract the frames again |
| `urutan frame tidak kontinu` | Some frames were skipped in the selection |
| `Dnn is not supported` in the notebook | TensorFlow failed to use the GPU; run it on the CPU |
| Predictions jump around | Keep only one person in view, with the whole body visible |

<div align="center">

---

⭐ **Happy labeling and training!**

</div>
