# 🛡️ Face Anti-Spoofing Detector
A deep learning–based system to detect real vs. spoofed faces.
Built with PyTorch, exported to ONNX, and served via an interactive Gradio app.

https://huggingface.co/spaces/TurboAmi/Face-Anti-Spoofing-Detector

# 📂 Project Structure
```
├── src/
│   ├── dataset.py        # Data pipeline & augmentation:contentReference[oaicite:0]{index=0}
│   ├── model.py          # ResNet18-based binary classifier:contentReference[oaicite:1]{index=1}
│   ├── train.py          # Training loop with warmup & cosine scheduler:contentReference[oaicite:2]{index=2}
│   └── evaluate.py       # Model evaluation + confusion matrix:contentReference[oaicite:3]{index=3}
├── requirements.txt      # Dependencies:contentReference[oaicite:7]{index=7}
├── data/                 # Dataset folder (train/val/test)
├── README.md             # Documentation
├── export_onnx.py    # Convert PyTorch model → ONNX:contentReference[oaicite:4]{index=4}
├── app.py            # Gradio + ONNX Runtime demo app:contentReference[oaicite:5]{index=5}
└── main.py           # Entry point to train & evaluate:contentReference[oaicite:6]{index=6}
```

# ⚙️ Installation
Clone the repo and install dependencies:
```
git clone https://github.com/yourusername/anti-face-spoofing.git
cd anti-face-spoofing
pip install -r requirements.txt
```

# 📊 Dataset Format
The dataset should be structured as:
```
data/
 ├── train/
 │   ├── real/
 │   └── spoof/
 ├── val/
 │   ├── real/
 │   └── spoof/
 └── test/   # optional
     ├── real/
     └── spoof/
```
- Images are automatically cropped to faces (using MediaPipe) unless disabled.
- Standard ImageNet normalization and data augmentation are applied during training.

# 🚀 Training
Train the model on your dataset:
```
python -m src.main
```
or directly:
```
python -m src.train --data_dir data --epochs 15 --lr 3e-4
```
- ResNet18 backbone (pretrained on ImageNet).
- Label smoothing + AdamW optimizer.
- Warmup epochs (frozen backbone) before fine-tuning.
- Cosine Annealing LR scheduler.
- Best model saved as face_antispoof.pth.

# ✅ Evaluation
Evaluate trained model:
```
python -m src.evaluate --data_dir data --model_path face_antispoof.pth
```
- Reports accuracy on validation & test sets.
- Displays confusion matrix.

# 🔄 Export to ONNX
Convert model to ONNX format:
```
python -m src.export_onnx
```
- Outputs: face_antispoof.onnx.
- Exports with dynamic batch size, opset 17.

# 🌐 Gradio Demo (ONNX Inference)
Run the interactive web app:
```
python -m src.app
```
Features:
- Upload one or more images.
- Automatic face detection & cropping.
- Predictions: Real / Spoof with confidence scores.
- Displays:
  - Detected faces.
  - Cropped regions.
  - Prediction table.
- Supports GPU via ONNX Runtime if available.

# 🛠️ Requirements
Dependencies are in requirements.txt.
- torch, torchvision
- onnxruntime
- mediapipe
- gradio
- opencv-python-headless
- numpy, pillow, protobuf
Install with:
```
pip install -r requirements.txt
```
