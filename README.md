# Face Recognition Project

A PyTorch-based computer vision application designed for face detection, dataset management, custom CNN training, and real-time inference using OpenCV. This project features a custom Convolutional Neural Network (CNN) architecture and integrates YOLOv8 for face detection/alignment.

---

## 📁 Project Structure

```text
Face Recognition/
│
├── dataset/                  # Structured image dataset for training
│   ├── train/                # Training split (organized by class folders)
│   ├── val/                  # Validation split
│   └── test/                 # Test split
│
├── model/                    # Saved weights and model definitions
│   ├── best_model.pt         # Your custom trained CNN weights
│   └── yolov8n-face.pt       # Pre-trained YOLOv8 face detection weights
│
├── chat_graphs/              # Evaluation visualizations
│   ├── confusion matrix.png
│   └── training vs validation loss.png
│
├── screen_shot/              # Saved screenshots from live inference
│   └── [timestamp].jpg
│
├── crop_faces.py             # Script to extract and align faces from raw images
├── detection.py              # Main pipeline script for handling face tasks
├── model.py                  # Custom PyTorch CNN architecture definition
├── train.ipynb               # Notebook for training the custom network
├── eval.ipynb                # Notebook for model evaluation and metrics
├── inference_test.ipynb      # Notebook for quick prototyping/testing
├── requirments.txt           # Project dependencies
└── README.md                 # Project documentation

🚀 Features
Custom CNN Architecture: Handcrafted and trained from scratch using PyTorch to recognize specific faces.

Real-time Processing: Smooth video stream handling powered by OpenCV.

Face Detection Integration: Employs YOLOv8 (yolov8n-face.pt) for high-accuracy bounding box predictions in real-time.

Interactive Controls: Capture what's on your screen dynamically during a live session.

Pressing s automatically saves a timed screenshot to the screen_shot/ directory.

🛠️ Installation & Setup
1. Clone the Repository
git clone <your-repository-url>
cd "Face Recognition"

💻 How to Use
Data Preparation
Run crop_faces.py to isolate and prepare faces from your raw images.

Ensure your dataset/ directory is split into train, val, and test folders with subdirectories named after each subject/class.

Training the Model
Open and execute the cells in train.ipynb to train your custom CNN (model.py). The best model weights will automatically save to model/best_model.pth.

Running Real-time Inference
To start face recognition using your webcam or a video file, run the detection script:

Bash
python detection.py
Hotkeys During Live Stream:
s : Take a screenshot (saved directly to screen_shot/).

q : Quit the video stream application.

📊 Results & Evaluation
Model performance graphs can be found inside the chat_graphs/ folder:

training vs validation loss.png: Review loss trends to check for overfitting/underfitting.

confusion matrix.png: Detailed class-by-class breakdown of classification accuracy.

Further evaluations can be replicated or tweaked inside eval.ipynb.