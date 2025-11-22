# IRIS_Pay_DL_MediaPipe

Demo Flask app for iris-based biometric verification (prototype).

## Features
- Frontend iris guidance & capture using MediaPipe FaceMesh (client-side).
- DL embedding extraction using MobileNetV2 (TensorFlow).
- MongoDB Atlas stores user profiles and 128-dim embeddings only (no raw images).
- Registration with 3 captures (averaged embedding).
- Payment verification with popup using SweetAlert2 showing the matched user's name.
- Simple liveness check (blink detection) on the client.

## Setup (local)
1. Create and activate virtualenv:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# mac/linux
source venv/bin/activate
```

2. Install requirements:
```bash
pip install -r requirements.txt
```

3. Edit `.env` and put your MongoDB URI (or use the provided one). `.env` already contains `MONGO_URI`, `PORT`, and `THRESHOLD`.

4. Run:
```bash
python app.py
```

5. Open `http://127.0.0.1:5000` and test Register and Payment flows.

## Notes
- This is a prototype — for production you must add secure handling of card data, encryption of embeddings, liveness hardening, and legal consent.
- Model uses MobileNetV2 backbone with a 128-d embedding head. GPU is used automatically if available.
