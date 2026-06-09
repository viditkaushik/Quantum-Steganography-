# Quantum QOTP-LSQ Steganography (Qiskit + Streamlit)

This repository contains:

- A standalone research demo (`quantum_steganography_qotp_demo.py`) that builds a Qiskit quantum circuit to demonstrate **quantum steganography** using **Quantum One-Time Pad (QOTP)** and **LSQ/LSB embedding**.
- A Streamlit dashboard (`streamlit_quantum_stego_app.py`) that runs the same logic interactively and shows the generated cover/stego/extracted artifacts, audio recovery, and a small quantum “proof batch”.

> This project is a simulation/validation demo (Qiskit Aer statevector), not execution on physical quantum hardware.

## What this demo does (high level)

1. Generates a tiny synthetic grayscale video (4 frames of 8×8 pixels).
2. Generates a small 2-bit quantized “audio” payload (128 samples) and packs it into payload bits.
3. Encrypts the payload qubits with QOTP (X and Z key bits).
4. Embeds the encrypted payload into the **least significant bit** (LSQ) of the video’s pixels using address-controlled reversible quantum logic.
5. Validates the embedding rule using a **small quantum proof batch**.
6. Recovers the payload via batched inverse-QOTP decryption and reconstructs the recovered audio.
7. Computes image/audio quality metrics and saves artifacts (videos, GIFs, WAVs, arrays).

## Requirements

- Python 3.9+ recommended (the repo uses `>=` constraints in `requirements.txt`)
- A C compiler is usually not needed for the current dependencies.

Install dependencies (recommended: virtual environment)

```bash
python -m venv .venv
.
.
```

### Install dependencies

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Windows (cmd.exe):

```bat
python -m venv .venv
.\.venv\Scripts\activate.bat
pip install -r requirements.txt
```

## Run the standalone demo

This runs the full pipeline end-to-end and writes outputs to `quantum_stego_outputs/`.

```bash
python quantum_steganography_qotp_demo.py
```

### Output locations

- `quantum_stego_outputs/`
  - `*.npy` arrays (cover/stego/extracted, audio quantized)
  - `*.gif` and `*.mp4` for video artifacts (MP4 export may be skipped if ffmpeg/codecs are unavailable)
  - `*.wav` audio files (original, recovered with correct key, recovered with wrong key/noise)
  - `qotp_secret_key.npz` containing `x_key` and `z_key`
  - `quantum_stego_dashboard.png`

## Run the Streamlit dashboard (interactive)

The dashboard exposes controls like frame count, image size, audio samples, duration, and a random seed.

```bash
streamlit run streamlit_quantum_stego_app.py
```

Then open the printed local URL (typically `http://localhost:8501`).

### Streamlit outputs

The app writes its generated media and audio to:

- `streamlit_outputs/`

It also logs to:

- `streamlit_app.log`
- `streamlit_app.err.log`

## Notes / common issues

1. **MP4 export may fail**
   - In such cases the code prints a message and still saves GIF/PNG/WAV/NPY artifacts.

2. **Long run times**
   - The demo uses Qiskit Aer simulation and also measures decryption circuits in small batches.
   - If you change Streamlit parameters to larger sizes, runtime will increase.

3. **Version compatibility**
   - If you hit import/runtime errors, ensure your environment installs exactly what is allowed by `requirements.txt`.

## Project files

- `quantum_steganography_qotp_demo.py`
  - Core implementation and standalone entrypoint.
- `streamlit_quantum_stego_app.py`
  - Streamlit UI wrapper that calls into the same core logic.
- `requirements.txt`
  - Dependency list.
- `docs/`
  - Extended documentation: `docs/quantum_steganography_qotp_documentation.md` (and PDF/HTML versions).

## Quick commands summary

```bash
# 1) Standalone demo
python quantum_steganography_qotp_demo.py

# 2) Dashboard
streamlit run streamlit_quantum_stego_app.py
```

