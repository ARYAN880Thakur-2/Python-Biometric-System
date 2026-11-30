# Python Biometric Authentication System

A Python-based biometric authentication application that demonstrates biometric recognition and authentication using computer vision, image processing, and audio processing technologies.

## Features

- Face detection using OpenCV Haar Cascade.
- Face recognition using LBPH (Local Binary Patterns Histograms).
- Biometric data management using SQLite.
- Image processing and analysis.
- Audio processing and biometric functionality.
- Graphical user interface using Tkinter.

## Technologies Used

- Python
- OpenCV Contrib
- NumPy
- SciPy
- Scikit-image
- Matplotlib
- Pillow
- Librosa
- SoundDevice
- SoundFile
- SQLite3
- Tkinter
- Requests

## Libraries and Their Uses

| Library | Purpose |
|---|---|
| opencv-contrib-python | Face detection and LBPH recognition |
| numpy | Numerical and image-array operations |
| matplotlib | Image visualization |
| scikit-image | Image processing and skeletonization |
| requests | HTTP requests |
| Pillow | Image manipulation |
| scipy | Scientific computing and cosine distance |
| librosa | Audio analysis |
| sounddevice | Audio recording and playback |
| soundfile | Audio file handling |
| sqlite3 | Database management |
| tkinter | Graphical user interface |
| os | File and directory management |

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Python-Biometric-System
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

## Run the Application

```bash
python biometric_system.py
```

## Database

The application uses SQLite for local database operations.

## Author

Aryan Thakur

## Disclaimer

This project is developed for educational purposes. Additional security, privacy and accuracy testing is required before using it in a real-world biometric authentication environment.