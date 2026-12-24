
# Face Recognition and Authentication System

## Description

This project implements a biometric authentication system using Python and OpenCV. The system detects faces, extracts facial features and compares them with previously enrolled facial templates to verify a user's identity.

## Features

- Real-time face detection using OpenCV.
- Facial feature extraction using Local Binary Patterns (LBP).
- User enrollment and identity verification.
- Image preprocessing and histogram equalization.
- Chi-square distance-based face matching.
- Webcam and image-based authentication.
- Evaluation using FAR and FRR.

## Technologies Used

- Python
- OpenCV
- NumPy
- Digital Image Processing
- Haar Cascade Classifier
- Local Binary Patterns (LBP)

## System Workflow

```mermaid
graph TD
    A[Face Capture] --> B[Face Detection]
    B --> C[Image Preprocessing]
    C --> D[Feature Extraction]
    D --> E[Face Matching]
    E --> F{Match Found?}
    F -->|Yes| G[Identity Matched]
    F -->|No| H[Identity Not Matched]
```

## Project Structure

```text
Face-Recognition-Authentication-System/
├── face_utils.py
├── enroll.py
├── verify.py
├── evaluate.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

## Execution

### User Enrollment

```bash
python enroll.py demo --consent
```

### Face Verification

```bash
python verify.py demo --consent
```

### Performance Evaluation

```bash
python evaluate.py trials.csv --threshold 0.30 --consent
```

## Applications

- Biometric authentication
- Digital identity verification
- Access control systems
- Security systems
- E-governance applications

## Future Scope

- Integration of deep learning algorithms.
- Implementation of liveness detection.
- Encrypted storage of biometric templates.
- Improved performance under different lighting conditions.

## Limitations

This project is an educational prototype. It is not an official Aadhaar or UIDAI authentication system. Only consented facial samples should be used, and biometric data should not be uploaded to GitHub.
