# Face Recognition and Authentication System

Educational one-to-one biometric verification using Haar face detection, local binary pattern histograms and chi-square distance. Use only your own or explicitly consented samples. Do not use real Aadhaar data. No liveness detection, production security, or validated threshold; photos can spoof the demo. Templates are sensitive biometric data and stored locally, not encrypted; never publish them. Delete the `data/` directory after testing.

## Setup and run

Use Python 3.10+ on a desktop with a webcam (or use photo files).

```sh
python -m pip install -r requirements.txt
python enroll.py demo --consent
python verify.py demo --consent
```

Press Space to capture; Q to quit. Capture varied poses and lighting. For file mode:

```sh
python enroll.py demo2 --images a.jpg b.jpg c.jpg --consent
python verify.py demo2 --image heldout.jpg --consent
```

Use distinct held-out images for evaluation, not enrollment photos. Create a CSV with headers `image,identity,genuine` where genuine is 1 for a matching claim and 0 otherwise. Run `python evaluate.py trials.csv --consent`. Tune the threshold on a separate development set and report results on held-out trials. A lower distance is a closer match; the default threshold is illustrative only.

Files: `face_utils.py` (detection and feature extraction), `enroll.py` (registration), `verify.py` (verification), `evaluate.py` (FAR/FRR), `requirements.txt` (dependencies).
