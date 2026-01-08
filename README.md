# Drowsiness Detection System

## Overview
This project is a real-time Drowsiness Detection System that uses computer vision to monitor a person's face and detect signs of drowsiness. It combines multiple cues such as eye closure (PERCLOS), yawning, head pose (chin drop and nodding), and fuses them to provide a robust drowsiness alert. The system is suitable for applications like driver monitoring.

## Features
- Eye Aspect Ratio (EAR) and PERCLOS for eye closure detection
- Mouth Aspect Ratio (MAR) for yawning detection
- Head pose estimation for chin drop and nodding
- Weighted fusion of all cues for robust drowsiness decision
- Real-time video processing with UI overlay
- Continuous alert sound when drowsiness is detected

## Problem Solved
Drowsiness and fatigue are major causes of accidents in transportation and other safety-critical environments. This system provides an automated, non-intrusive way to detect early signs of drowsiness and alert the user, helping to prevent accidents and improve safety.

## Setup Instructions

### 1. Clone the Repository
```
git clone <your-repo-url>
cd Drowsiness
```

### 2. Create a Virtual Environment (Recommended)
```
python -m venv .venv
.venv\Scripts\activate  # On Windows
# Or
source .venv/bin/activate  # On macOS/Linux
```

### 3. Install Dependencies
```
pip install -r requirement.txt
```

### 4. Run the System
```
python -m main
```

## Usage
- The system will start with a short calibration phase. Look at the camera with eyes open and mouth closed.
- If drowsiness is detected, a continuous alert sound will play until you are alert again.
- Press `q` or `ESC` to quit, or `r` to reset calibration.

## Project Structure
- `main.py` — Main entry point
- `drowsiness/` — Contains modularized analysis and utility code
- `.gitignore` — Standard Python and IDE ignores
- `requirement.txt` — Python dependencies

## Requirements
- Python 3.8+
- Webcam
- Windows OS (for alert sound; can be adapted for other OS)

## License
Mustakim Bin Mohsin

## Acknowledgements
- Uses [MediaPipe](https://google.github.io/mediapipe/) for face mesh detection
- Inspired by academic research on drowsiness detection
