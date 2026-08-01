# Face-recognition-and-classification---Haar-Cascade-Algorithm
This module implements real-time face detection using OpenCV's pre-trained haarcascade_frontalface_default.xml model. It captures a video stream from the webcam, processes each frame, and draws bounding boxes around detected human faces.

# 🎯 Real-Time Face Detection & Recognition

A real-time face detection and recognition system built with OpenCV Haar Cascades and EfficientNetB0-based deep feature embeddings, run live on a webcam feed. 📹✨

---

## ❓ Problem Statement

Traditional identity verification methods like passwords or ID cards are prone to theft, duplication, and human error, making them unreliable for high-security applications. This project builds a facial detection and recognition system that can identify individuals in real time despite variations in lighting, expression, angle, and partial occlusion — with applications in attendance systems, surveillance, and access control. 🔐

---

## 🧠 Approach

The system is built in two stages:

1. **🟩 Face Detection (Haar Cascade)**
   Frames are converted to grayscale and passed through OpenCV's pre-trained `haarcascade_frontalface_default.xml` classifier to locate faces. This stage is fast, requires no training, and works well for frontal faces under normal lighting. ⚡

2. **🧬 Face Recognition (Deep Feature Embeddings)**
   Detected face regions are cropped, preprocessed (CLAHE-based illumination normalization), and passed through an **EfficientNetB0** backbone (ImageNet weights, no top layer, global average pooling) to produce an L2-normalized embedding vector. New faces are matched against registered identities using **cosine similarity**. 📐

The notebook progressively builds up this pipeline:
- 🟢 Basic Haar Cascade face detection with bounding boxes and face count overlay
- 🔵 Adding EfficientNetB0 feature extraction on top of detected faces
- 🟡 Single-identity registration and matching (press `s` to register, live similarity score shown)
- 🟠 Averaged multi-sample registration (10 samples) for a more stable embedding
- 🔴 A final, optimized version with:
  - ⚙️ Frame-skipping and detection-scale controls for performance
  - 📦 Box smoothing (exponential smoothing of bounding boxes across frames)
  - 🎯 Best-face selection heuristic (largest / closest to previous position)
  - 👥 Multi-identity support (up to 4 people, 15 samples each)
  - 📊 Automatic run metrics logging (FPS, detection/embedding latency, identification rate, similarity stats) exported to JSON/TXT

---

## 🛠️ Tech Stack

| Component | Library |
|---|---|
| 👁️ Face detection | OpenCV (Haar Cascade) |
| 🧬 Feature extraction | TensorFlow / Keras — EfficientNetB0 |
| 📐 Similarity matching | SciPy (`scipy.spatial.distance.cosine`) |
| 🎥 Video I/O | OpenCV `VideoCapture` |
| 🔢 Numerics | NumPy |

---

## 📦 Requirements

```bash
pip install opencv-python numpy tensorflow scipy tf-keras
```

> 📷 A webcam is required to run the live detection/recognition cells. This project was developed and tested using OpenCV's `CAP_DSHOW` backend on Windows; on Linux/macOS you can drop this flag and use `cv2.VideoCapture(0)`.

---

## 🚀 Usage

1. Open `Face_Recognition.ipynb` in Jupyter. 📓
2. Run the cells in order. Earlier cells demonstrate plain Haar Cascade detection; later cells build up to full EfficientNet-based recognition.
3. In the recognition cells:
   - A webcam window will open with a live feed. 🎬
   - Press **`s`** ✅ to register a face (multiple samples are averaged into one embedding per identity).
   - Once registered, the system displays `Match: <similarity>` in 🟢 green for recognized faces and `Unknown: <similarity>` in 🔴 red otherwise.
   - Press **`q`** 🛑 to quit and release the camera.
4. The final optimized cell also writes run performance metrics to `haar_run_metrics.json` and `haar_run_metrics.txt` after the session ends. 📄

---

## 📊 Method Comparison

| Method | Accuracy | Speed | Complexity | Best Use |
|---|---|---|---|---|
| Haar Cascade | Medium | ⚡ Very Fast | 🟢 Easy | Real-time apps |
| LBP | Medium | Fast | 🟢 Easy | Embedded systems |
| Eigenfaces (PCA) | Low | Fast | Simple | Academic use |
| Fisherfaces (LDA) | Medium | Moderate | 🟡 Medium | Controlled environments |
| HOG + SVM | Good | Moderate | 🟡 Medium | Structured detection |
| CNN (Deep Learning) | 🏆 Very High | Slow (CPU) / Fast (GPU) | 🔴 Hard | Production systems |

---

## ✅ Results

- 🎯 Reliable real-time detection of multiple frontal faces under normal lighting conditions.
- 🧬 EfficientNetB0 embeddings + cosine similarity provide effective face matching without needing a supervised classifier per identity.
- ⚠️ Main limitations: reduced accuracy under poor lighting, extreme head angles, or partial occlusion — inherent to the rigid, non-learned nature of Haar Cascades at the detection stage.

---

## 📚 Learning Outcomes

- 🔍 How Haar-like features and integral images enable fast object detection, and how cascade stages reject non-face regions early to save computation.
- 🎥 Hands-on experience with real-time video capture, frame processing, and annotation using OpenCV.
- 💡 Understanding the distinction between **detection** algorithms (Haar Cascade) and **recognition** algorithms (PCA/Eigenfaces, LDA/Fisherfaces, deep embeddings), and why combining a fast detector with a strong feature extractor is an effective practical pipeline.

---

## 🏁 Conclusion

Haar Cascade offers a fast, lightweight, and training-free approach to real-time face detection, making it well suited to low-resource or embedded environments. Pairing it with EfficientNetB0 embeddings adds strong recognition accuracy without needing to train a classifier from scratch, resulting in a practical end-to-end face recognition system for tasks like attendance tracking and access control. 🎉

---

## 📖 References

- Sander Soo, *"Object Detection using Haar-cascade Classifier"* — case study on Haar-cascade-based vehicle detection and counting.
- 🎬 [Haar Cascade Visualisation (YouTube)](https://youtu.be/hPCTwxF0qf4)
