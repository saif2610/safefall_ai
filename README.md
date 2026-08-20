# SafeFall AI - Elderly Fall Detection System

AI-powered computer vision system for elderly fall detection and healthcare
monitoring, built with **MediaPipe Pose**, a **Keras deep learning classifier**,
and deployed as an interactive **Streamlit** dashboard.

Built for the CareVision HealthTech / SafeFall AI assignment (FA-1 + FA-2).

---

## How the system works

1. **Pose estimation (MediaPipe Pose)** detects 33 body landmarks
   (shoulders, elbows, hips, knees, ankles, etc.) in every frame.
2. Each landmark's `(x, y, z, visibility)` is flattened into a **132-value
   feature vector** describing the person's posture in that frame.
3. A **Dense Neural Network** (trained in Colab) classifies that feature
   vector into one of five activities:
   `Fall Detected`, `Walking`, `Sitting`, `Standing`, `Normal Activity`.
4. The **Streamlit dashboard** runs this pipeline on uploaded images/videos,
   overlays the detected skeleton, raises an emergency alert when a fall is
   detected, and shows live monitoring analytics.

Using pose landmarks instead of raw pixels keeps the model small and fast
enough to run in real time on Streamlit Cloud's free CPU-only tier, and
makes predictions more robust to lighting/background changes than a raw
image CNN would be.

---

## Repository structure

```
├── app.py                  # Streamlit dashboard (deployment entry point)
├── utils.py                # Shared pose-extraction functions (Colab + app)
├── requirements.txt        # Python dependencies for Streamlit Cloud
├── packages.txt            # System (apt) dependencies for OpenCV/MediaPipe
├── .gitignore
├── model/
│   ├── fall_detection_model.h5   # <- produced by the Colab notebook
│   ├── scaler.pkl                 # <- produced by the Colab notebook
│   └── classes.json               # <- produced by the Colab notebook
└── SafeFall_AI_Training.ipynb     # Colab notebook: FA-1 preprocessing + FA-2 training
```

---

## Step-by-step: from Colab to a live website

### 1. Train the model in Google Colab
1. Upload `SafeFall_AI_Training.ipynb` to [Google Colab](https://colab.research.google.com).
2. Run the cells **in order** (Runtime → Run all, or cell by cell).
3. You will need a free [Kaggle](https://www.kaggle.com) account and API
   token (`kaggle.json`) to download the **Le2i Fall Dataset**
   (`https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia`) - the
   notebook tells you exactly where to upload it.
4. The notebook extracts frames, runs pose estimation, trains the
   classifier, evaluates it (accuracy/precision/recall/F1/confusion matrix),
   and finally saves three files into `/content/model/`:
   - `fall_detection_model.h5`
   - `scaler.pkl`
   - `classes.json`
5. Download those three files (the last notebook cell zips and downloads
   them automatically).

### 2. Push the project to GitHub
1. Create a new **public** GitHub repository, e.g. `safefall-ai`.
2. Download all files from this project (the ones listed above) and add
   them to the repo, **including the three model files** inside `model/`.
3. From your local machine / Colab:
   ```bash
   git init
   git add .
   git commit -m "SafeFall AI - fall detection system"
   git branch -M main
   git remote add origin https://github.com/<your-username>/safefall-ai.git
   git push -u origin main
   ```
   (You can also just use GitHub's "Add file → Upload files" web UI - no
   command line needed.)

### 3. Deploy on Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   GitHub.
2. Click **New app** → select your `safefall-ai` repo → branch `main` →
   main file path `app.py`.
3. Click **Deploy**. Streamlit Cloud will install `requirements.txt` and
   `packages.txt` automatically and give you a public URL such as:
   `https://<your-app-name>.streamlit.app`
4. Share that link - this is what you submit as your "Link to your deployed
   project on Streamlit."

---

## Running locally (optional, for testing before deployment)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## Important note on the 5 activity classes

The Le2i dataset itself only distinguishes **fall vs. activities of daily
living (ADL)** using its annotation files (fall start/end frame numbers).
It does not come pre-labeled into `walking / sitting / standing` sub-classes.

The Colab notebook therefore:
- Uses the annotation files to reliably label **`fall`** frames.
- Labels the remaining frames **`normal`** by default.
- Includes an **optional** rule-based step (Cell 9B) that further splits
  `normal` frames into `walking`, `sitting`, and `standing` using simple
  pose-geometry heuristics (hip/knee/ankle vertical alignment), so you end
  up with the full 5-class system the assignment asks for.

If you want higher-quality labels for `walking/sitting/standing`, you can
manually review a sample of extracted frames per folder and correct any
mislabeled ones - the notebook tells you exactly which folder to check.

---

## Future improvements (FA-2, Step 8)

- Add more labeled videos, especially for `sitting`/`standing`/`walking`.
- Fine-tune pose-detection confidence thresholds for low-light footage.
- Add temporal smoothing (e.g. majority vote over the last N frames) to
  reduce false fall alerts from single noisy frames.
- Support live RTSP/CCTV camera feeds instead of only file uploads.
- Periodically retrain on newly collected, caregiver-verified footage.
