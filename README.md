# 🚦 Intelligent Traffic Flow Edge Analysis System

This project is a high-performance edge computing solution for real-time traffic analysis, capable of running at **60+ FPS** on RTX 4060 Laptop GPU.

It integrates **YOLOv8**, **TensorRT (C++)**, and **Flask/Streamlit (Python)** to achieve millisecond-level detection and zero-latency video streaming.

## 🚀 Key Features
- **Core:** Pure C++ implementation with TensorRT acceleration (FP16).
- **Frontend:** Responsive Streamlit dashboard with MJPEG streaming.
- **Algorithm:** Adaptive Traffic Light Control based on real-time vehicle counting.
- **Performance:** 5x faster than standard PyTorch inference.

## 🛠️ Prerequisites
- TensorRT 8.6.x
- CUDA 12.x + cuDNN 8.x
- OpenCV 4.x (C++)
- Python 3.8+

## 📦 Installation

1. **Clone the repo**
   ```bash
   git clone [https://github.com/你的用户名/Edge-Traffic-Analysis-System.git](https://github.com/你的用户名/Edge-Traffic-Analysis-System.git)
   cd Edge-Traffic-Analysis-System