# NeuroWatch - Human Activity Recognition

NeuroWatch is a Human Activity Recognition (HAR) project that uses computer vision and deep learning to identify and classify 15 different human activities in real time.

## Features
- **Real-Time Webcam Recognition**: Classify activities live using your webcam.
- **Image Upload Testing**: Upload images to test the model's predictions.
- **Live Confidence Bars**: View real-time probability distributions across all supported classes.
- **Deep Learning Powered**: Utilizes a fine-tuned PyTorch MobileNetV2 model combined with MediaPipe for posture and feature extraction.

## Supported Activities (15 Classes)
The model is trained to recognize the following activities:
1. Calling
2. Clapping
3. Cycling
4. Dancing
5. Drinking
6. Eating
7. Fighting
8. Hugging
9. Laughing
10. Listening to music
11. Running
12. Sitting
13. Sleeping
14. Texting
15. Using laptop

## Project Structure
- `human_activity_recognition/`: The main directory containing the application code, models, and dashboard.
  - `verify_app.py`: The Flask web application for the dashboard.
  - `start_dashboard.command`: Mac executable script to launch the dashboard.
  - `cnn_model_finetuned.pth`: The PyTorch MobileNetV2 fine-tuned model weights.
  - `venv/`: Python virtual environment with all required dependencies.

## Installation & Setup

1. **Activate the Virtual Environment**
   Navigate to the project directory and activate the virtual environment:
   ```bash
   cd "human_activity_recognition"
   source venv/bin/activate
   ```

2. **Install Requirements**
   If dependencies are missing, install them:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: Ensure PyTorch is installed correctly for your operating system.)*

## Running the Dashboard

### On macOS
Simply run the provided bash script to start the server:
```bash
cd "human_activity_recognition"
./start_dashboard.command
```

### Manual Start
Alternatively, run the Flask app directly using Python:
```bash
cd "human_activity_recognition"
source venv/bin/activate
python verify_app.py
```

Once started, open your web browser and navigate to:
**http://localhost:5050**

## Requirements
- Python 3.9+
- PyTorch
- OpenCV (`opencv-python`)
- MediaPipe (`mediapipe-silicon` for Mac M-series)
- Flask
- Pandas & NumPy
