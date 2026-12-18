# Simple Forensic Face Authentication & Noise Analysis

**Forensic Analysis Project — Dr. Mohamed Yas**

A clean, easy-to-understand Face Recognition project built with **Python, Streamlit, and OpenCV/DeepFace** that covers every requirement of the project:

1. **Face Enrollment & Identification (1:N):** Recognize who a person is from an image against `database/`.
2. **Face Verification (1:1):** Determine whether a person is **Authenticated** or **Not Authenticated** using a tunable threshold.
3. **Authentication Error Detection:** Automatically detects `FALSE_ACCEPT`, `FALSE_REJECT`, `MISIDENTIFICATION`, and `NO_FACE_ERROR` and logs them.
4. **Noise Injection (5 Models):** Applies Gaussian Noise, Salt & Pepper, Gaussian Blur, Motion Blur, and Low Light / Darkness, and measures PSNR (dB).
5. **Error Rate Measurement:** Automatically measures **Accuracy (%)**, **Error Rate (%)**, **FAR (%)**, and **FRR (%)** across noise levels `[0.0, 0.2, 0.4, 0.6, 0.8]` with clean plots and CSV export.

## Project Files (Only 4 Python Files)

```text
Forensic-Face-Auth-Simple/
├── app.py              # 4-tab Streamlit web app
├── face_auth.py        # Enrollment, 1:1 Verification & 1:N Identification
├── noise_utils.py      # 5 noise functions + PSNR calculation
├── error_analysis.py   # Auth error detector, JSON log & noise error-rate experiment
├── database/           # Enrolled face images ({username}.jpg)
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

*(By default it runs immediately using OpenCV with zero heavy model downloads; if `deepface` is installed, it switches to DeepFace ArcFace automatically.)*
