
<div align="right">
  <details>
    <summary >🌐 Language</summary>
    <div>
      <div align="center">
        <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=en">English</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=zh-CN">简体中文</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=zh-TW">繁體中文</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=ja">日本語</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=ko">한국어</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=hi">हिन्दी</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=th">ไทย</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=fr">Français</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=de">Deutsch</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=es">Español</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=it">Italiano</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=ru">Русский</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=pt">Português</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=nl">Nederlands</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=pl">Polski</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=ar">العربية</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=fa">فارسی</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=tr">Türkçe</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=vi">Tiếng Việt</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=id">Bahasa Indonesia</a>
        | <a href="https://openaitx.github.io/view.html?user=WYKwong&project=LoLTrackGuard&lang=as">অসমীয়া</
      </div>
    </div>
  </details>
</div>

## 🛡️ LoLTrackGuard: Detecting Scripted Behavior in LoL

**LoLTrackGuard** is a lightweight system for detecting suspicious mouse behavior in *League of Legends* gameplay videos. It combines YOLOv8-based cursor detection with a PyTorch LSTM autoencoder to identify anomalies in cursor movement patterns — no game logs or invasive tools required.

- 🎯 Input: 1080p 30FPS gameplay video
- 🖱️ Step 1: Detect cursor positions using a trained YOLO model
- 📐 Step 2: Extract and normalize motion features (velocity, acceleration, etc.)
- 🧠 Step 3: Feed into LSTM autoencoder to score anomalies
- 📊 Output: Interactive chart mapping anomaly scores over time

Trained on real pro player data, LoLTrackGuard offers a non-intrusive way to flag potential automation behavior in gameplay footage.

---

## 📁 Project Structure

```bash
LoLTrackGuard/
├── core/                           # Core pipeline logic
│   ├── loader.py                   # Async video frame loader
│   ├── detector.py                 # PyTorch YOLO cursor detector
│   ├── processor.py                # Feature calculation & PyTorch LSTM model inference
│   └── pipeline.py                 # Orchestrator binding everything together
├── model/                          # Trained models
│   └── tracker_lstm.pt             # Trained PyTorch LSTM autoencoder
├── utils/                          # Utility components
│   ├── detector.pt                 # YOLOv8 cursor detection weights
│   ├── FakeDataGenerator.py        # Script to generate synthetic training data for YOLO
│   └── universal_scaler.joblib     # Pre-fitted Scikit-Learn standardizer
├── webui.py                        # Gradio-based Web UI for video uploading and visualization
├── analyze.py                      # CLI tool for script-based analysis
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

---

## ⚙️ Project Setup

### 1. Install Git LFS (for large model files)

```bash
# Install Git LFS from: https://git-lfs.github.com/
git lfs install
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔍 How to Use: Web UI (`webui.py`)

### 🎯 Purpose

Detect anomalies in mouse movement from gameplay recordings using an intuitive web interface.

> ⚠️ **Important:** Your input video **must be in 1080p 30 FPS** to ensure proper cursor detection and feature alignment.

### 🚀 Run

```bash
python webui.py
```

Open a browser and navigate to the provided local URL (typically `http://127.0.0.1:7860`).
Drag and drop your gameplay video file, click **Analyze**, and the system will run the end-to-end processing. The result is a plotted line graph highlighting anomaly levels.

### 📊 Alternative: CLI Analysis

If you prefer to run analyses from the command line:

```bash
python analyze.py path/to/your/video.mp4
```

This will output the peak anomaly score generated during the length of the video.

---

## 🧪 How This Works

### 1. Cursor Detection via YOLOv8 and Synthetic Data

We generated over **70,000 labeled synthetic images** using `FakeDataGenerator.py` (overlaying random cursor templates on league screenshots with varied sizes, blur, and opacity) to train a robust **YOLOv8** model. This reliably detects a player's cursor across shifting combat scenes.

### 2. Behavioral Modeling via LSTM Autoencoder

We trained an **LSTM autoencoder** purely on **verified human data** (non-cheating matches, such as professional replays).
The model learns to reconstruct normal human mouse movement patterns. During inference, if a sequence of mechanics is fed representing a highly unnatural or instant lock-on, the network will struggle to reconstruct the signal. This outputs a high **reconstruction error** (MSE).

### 3. Feature Engineering

We use `core/processor.py` to calculate moving properties over 1-second (10 frame) sliding windows:
- Frame-to-frame Time Deltas
- Velocity (X/Y)
- Acceleration (X/Y)
- Angular Velocity
- Euclid Distance

After generating features, we apply `universal_scaler.joblib` and pass the data directly to the autoencoder.

### 4. Interpretation

- **Low error** → natural, similar to learned human patterns.
- **High error** → abnormal, potentially scripted, mechanical, or assisted aiming.
