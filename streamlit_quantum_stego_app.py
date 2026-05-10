"""
Interactive Streamlit dashboard for QOTP-secured quantum LSQ steganography.

Run with:
    streamlit run streamlit_quantum_stego_app.py

The app lets a user vary the video/image size, frame count, payload size, and
key seed.  It then shows frame-by-frame stego comparisons, LSQ payload maps,
correct-key recovery, wrong-key attacker recovery, and a small statevector
quantum proof batch using the same functions as quantum_steganography_qotp_demo.
"""

from __future__ import annotations

import io
import math
import threading
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

import quantum_steganography_qotp_demo as core


APP_DIR = Path(__file__).resolve().parent
APP_OUTPUT_DIR = APP_DIR / "streamlit_outputs"


def configure_core(frames: int, image_size: int, audio_samples: int, duration: float) -> None:
    """Patch the research module constants so its functions follow the UI."""
    core.FRAMES = frames
    core.HEIGHT = image_size
    core.WIDTH = image_size
    core.Y_BITS = int(math.log2(image_size))
    core.X_BITS = int(math.log2(image_size))
    core.F_BITS = int(math.log2(frames))
    core.AUDIO_PAYLOAD_SAMPLES = audio_samples
    core.VIDEO_SECONDS = duration
    core.ARTIFACT_DIR = APP_OUTPUT_DIR


def generate_video(frames: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Create a visible synthetic grayscale video with motion and texture."""
    yy, xx = np.indices((size, size))
    output = []
    for frame in range(frames):
        phase = frame / max(frames - 1, 1)
        gradient = 72 + 110 * (0.55 * xx / max(size - 1, 1) + 0.45 * yy / max(size - 1, 1))
        wave = 38 * np.sin(2 * np.pi * (xx / max(size, 1) + phase))
        block = np.zeros((size, size), dtype=float)
        block_size = max(2, size // 3)
        start = min(size - block_size, int(round(phase * (size - block_size))))
        block[size // 3 : size // 3 + block_size, start : start + block_size] = 60
        noise = rng.normal(0, 3, size=(size, size))
        output.append(np.clip(gradient + wave + block + noise, 0, 255).astype(np.uint8))
    return np.stack(output, axis=0)


def generate_audio(audio_samples: int, bits_per_sample: int) -> np.ndarray:
    """Generate a varied quantized audio payload."""
    t = np.linspace(0.0, 1.0, audio_samples, endpoint=False)
    wave = 0.5 + 0.3 * np.sin(2 * np.pi * 4 * t) + 0.2 * np.sin(2 * np.pi * 13 * t + 0.4)
    return np.rint(np.clip(wave, 0.0, 1.0) * ((1 << bits_per_sample) - 1)).astype(int)


def payload_map(bits: list[int], frames: int, size: int) -> np.ndarray:
    """Map a payload bitstream into the frame/y/x LSQ address order."""
    mapped = np.full((frames, size, size), np.nan)
    index = 0
    for frame in range(frames):
        for y in range(size):
            for x in range(size):
                if index < len(bits):
                    mapped[frame, y, x] = bits[index]
                index += 1
    return mapped


def make_line_plot(original: np.ndarray, recovered: np.ndarray, wrong: np.ndarray):
    fig, ax = plt.subplots(figsize=(10, 3.4))
    x = np.arange(len(original))
    ax.plot(x, original, color="#1f77b4", linewidth=2, label="Original")
    ax.plot(x, recovered, color="#2ca02c", linestyle="--", linewidth=1.8, label="Recovered, correct key")
    ax.plot(x, wrong, color="#d62728", linestyle=":", linewidth=1.8, label="Attacker, wrong QOTP")
    ax.set_xlabel("Audio sample index")
    ax.set_ylabel("2-bit amplitude")
    ax.set_ylim(-0.25, 3.25)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    return fig


def make_spectrogram_plot(original: np.ndarray, wrong: np.ndarray):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, data, title, color in [
        (axes[0], original, "Correct-key audio payload", "#2ca02c"),
        (axes[1], wrong, "Wrong-key attacker payload", "#d62728"),
    ]:
        ax.specgram(data.astype(float), NFFT=min(32, max(8, len(data) // 4)), Fs=1, noverlap=4, cmap="viridis")
        ax.set_title(title)
        ax.set_xlabel("Payload time")
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Frequency bin")
    return fig


def make_state_histogram(histogram: dict[str, float]):
    top = sorted(histogram.items(), key=lambda item: item[1], reverse=True)[:10]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    labels = [state[-12:] for state, _ in top]
    values = [prob for _, prob in top]
    ax.barh(np.arange(len(values)), values, color="#6b7280")
    ax.set_yticks(np.arange(len(values)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Probability")
    ax.set_title("Top quantum proof-batch state probabilities")
    return fig


def video_path(prefix: str, ext: str) -> Path:
    return APP_OUTPUT_DIR / f"{prefix}.{ext}"


@st.cache_data(show_spinner=False)
def run_pipeline(frames: int, image_size: int, audio_samples: int, duration: float, seed: int):
    configure_core(frames, image_size, audio_samples, duration)
    rng = np.random.default_rng(seed)

    video = generate_video(frames, image_size, rng)
    audio = generate_audio(audio_samples, core.AUDIO_BITS_PER_SAMPLE)
    audio_bits = core.flatten_audio_to_bits(audio, core.AUDIO_BITS_PER_SAMPLE)

    x_key = rng.integers(0, 2, size=len(audio_bits), dtype=int)
    z_key = rng.integers(0, 2, size=len(audio_bits), dtype=int)
    encrypted_bits = [int(bit) ^ int(x_key[i]) for i, bit in enumerate(audio_bits)]

    stego_video = core.make_classical_stego_video(video, encrypted_bits)
    extracted_video = stego_video.copy()
    extracted_bits = core.extract_lsq_payload_from_video(stego_video, len(audio_bits))

    recovered_bits = core.decrypt_payload_in_quantum_batches(
        extracted_bits, x_key, z_key, "app_correct"
    )
    recovered_audio = core.bits_to_audio_samples(recovered_bits, core.AUDIO_BITS_PER_SAMPLE)

    wrong_x_key = 1 - x_key
    wrong_z_key = rng.integers(0, 2, size=len(audio_bits), dtype=int)
    wrong_bits = core.decrypt_payload_in_quantum_batches(
        extracted_bits, wrong_x_key, wrong_z_key, "app_wrong"
    )
    wrong_audio = core.bits_to_audio_samples(wrong_bits, core.AUDIO_BITS_PER_SAMPLE)

    proof_bits = audio_bits[: core.QUANTUM_PROOF_BITS]
    proof_x = x_key[: core.QUANTUM_PROOF_BITS]
    proof_z = z_key[: core.QUANTUM_PROOF_BITS]
    qc, _, proof_stego, proof_encrypted = core.build_stego_circuit(video, proof_bits, proof_x, proof_z)
    statevector = core.simulate_statevector(qc)
    quantum_video, expectation_bits, histogram, expectation_error = core.extract_video_by_address_expectations(
        statevector, qc.num_qubits, len(proof_bits)
    )

    simulator = core.AerSimulator(method="statevector")
    compiled = core.transpile(qc, simulator)

    APP_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    size_tag = f"{image_size}x{image_size}_{frames}f"
    cover_prefix = f"app_cover_{size_tag}"
    stego_prefix = f"app_stego_{size_tag}"
    extracted_prefix = f"app_extracted_{size_tag}"
    core.save_video_media(cover_prefix, video)
    core.save_video_media(stego_prefix, stego_video)
    core.save_video_media(extracted_prefix, extracted_video)
    core.save_wav(APP_OUTPUT_DIR / "app_original_audio.wav", audio)
    core.save_wav(APP_OUTPUT_DIR / "app_recovered_audio_correct.wav", recovered_audio)
    core.save_wav(APP_OUTPUT_DIR / "app_attacker_wrong_qotp.wav", wrong_audio)

    metrics = {
        "psnr": core.psnr(video, stego_video),
        "ssim": core.ssim_global(video, stego_video),
        "audio_mse": core.mse(audio, recovered_audio),
        "wrong_audio_mse": core.mse(audio, wrong_audio),
        "audio_snr": core.snr_db(audio, recovered_audio),
        "wrong_audio_snr": core.snr_db(audio, wrong_audio),
        "circuit_qubits": qc.num_qubits,
        "circuit_depth": qc.depth(),
        "transpiled_depth": compiled.depth(),
        "gate_count": dict(qc.count_ops()),
        "transpiled_gate_count": dict(compiled.count_ops()),
        "expectation_error": expectation_error,
        "proof_matches": bool(
            np.array_equal(quantum_video, proof_stego) and expectation_bits == proof_encrypted
        ),
    }

    return {
        "video": video,
        "stego_video": stego_video,
        "extracted_video": extracted_video,
        "audio": audio,
        "recovered_audio": recovered_audio,
        "wrong_audio": wrong_audio,
        "audio_bits": audio_bits,
        "encrypted_bits": encrypted_bits,
        "extracted_bits": extracted_bits,
        "wrong_bits": wrong_bits,
        "x_key": x_key,
        "z_key": z_key,
        "wrong_x_key": wrong_x_key,
        "quantum_video": quantum_video,
        "proof_stego": proof_stego,
        "histogram": histogram,
        "metrics": metrics,
        "cover_prefix": cover_prefix,
        "stego_prefix": stego_prefix,
        "extracted_prefix": extracted_prefix,
    }


def show_video(prefix: str, label: str) -> None:
    st.caption(label)
    mp4 = video_path(prefix, "mp4")
    gif = video_path(prefix, "gif")
    if mp4.exists():
        st.video(str(mp4))
    elif gif.exists():
        st.image(str(gif))
    else:
        st.warning("Video artifact was not generated.")


def main() -> None:
    st.set_page_config(page_title="Quantum QOTP LSQ Steganography", layout="wide")
    st.title("Quantum QOTP-LSQ Steganography Lab")
    st.caption(
        "Interactive 8-bit NEQR video steganography with correct-key recovery and wrong-key "
        "attacker simulation."
    )

    # Session state
    if "run_status" not in st.session_state:
        st.session_state.run_status = "IDLE"  # IDLE | RUNNING | DONE | FAILED
    if "data" not in st.session_state:
        st.session_state.data = None
    if "error" not in st.session_state:
        st.session_state.error = None
    if "logs" not in st.session_state:
        st.session_state.logs = []

    with st.sidebar:
        st.header("Experiment Controls")
        image_size = st.selectbox(
            "Image size", [4, 8], index=1, help="Power-of-two sizes keep the NEQR address register compact."
        )
        frames = st.selectbox("Video frames", [2, 4], index=1)
        capacity_samples = (frames * image_size * image_size) // core.AUDIO_BITS_PER_SAMPLE
        audio_samples = st.slider("Audio samples", 8, capacity_samples, capacity_samples, step=4)
        duration = st.slider("Video duration", 3.0, 5.0, 4.0, step=0.5)
        seed = st.number_input(
            "Random seed", min_value=0, max_value=99999999, value=20260510, step=1
        )
        st.info(f"Capacity: {frames * image_size * image_size} LSQs = {capacity_samples} two-bit samples.")

        start_clicked = st.button("Start", type="primary", use_container_width=True)

    # Status + Backend log UI
    st.subheader("Run status")
    status_col1, status_col2 = st.columns([1, 2])
    with status_col1:
        st.write({"IDLE": "Idle", "RUNNING": "Running…", "DONE": "Completed", "FAILED": "Failed"}.get(st.session_state.run_status, st.session_state.run_status))
    with status_col2:
        if st.session_state.run_status == "FAILED" and st.session_state.error:
            st.error(str(st.session_state.error))

    log_expander = st.expander("Backend logs", expanded=False)
    log_container = log_expander.empty()
    if st.session_state.logs:
        log_container.code("\n".join(st.session_state.logs[-500:]), language="text")
    else:
        log_container.info("Logs will appear here after you click Start.")

    # Only run when Start is clicked
    if start_clicked:
        st.session_state.run_status = "RUNNING"
        st.session_state.data = None
        st.session_state.error = None
        st.session_state.logs = []

        # Capture stdout/stderr into in-memory buffers and stream into UI.
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()

        result_container: dict[str, object] = {"data": None}
        error_container: dict[str, BaseException | None] = {"error": None}

        def _worker() -> None:
            try:
                with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                    result_container["data"] = run_pipeline(
                        frames, image_size, audio_samples, duration, int(seed)
                    )
            except Exception as e:
                error_container["error"] = e

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

        spinner_placeholder = st.empty()
        while t.is_alive():
            # Poll captured output buffers
            out_text = stdout_buf.getvalue()
            err_text = stderr_buf.getvalue()

            combined = (out_text + ("\n" if out_text and err_text else "") + err_text).splitlines()
            st.session_state.logs = combined

            with spinner_placeholder:
                st.info("Running QOTP embedding, extraction, attacker simulation, and quantum proof batch…")

            # Let Streamlit breathe
            time.sleep(0.2)

        # Final poll
        out_text = stdout_buf.getvalue()
        err_text = stderr_buf.getvalue()
        combined = (out_text + ("\n" if out_text and err_text else "") + err_text).splitlines()
        st.session_state.logs = combined

        # Update session state only from the main thread
        if error_container["error"] is None:
            st.session_state.data = result_container["data"]
            st.session_state.run_status = "DONE"
        else:
            st.session_state.error = error_container["error"]
            st.session_state.run_status = "FAILED"

    # Render results only after completion
    if st.session_state.run_status == "DONE" and st.session_state.data is not None:
        data = st.session_state.data
        metrics = data["metrics"]
        cols = st.columns(6)
        cols[0].metric("PSNR", f"{metrics['psnr']:.2f} dB")
        cols[1].metric("SSIM", f"{metrics['ssim']:.6f}")
        cols[2].metric("Correct MSE", f"{metrics['audio_mse']:.3f}")
        cols[3].metric("Attacker MSE", f"{metrics['wrong_audio_mse']:.3f}")
        cols[4].metric("Proof Qubits", metrics["circuit_qubits"])
        cols[5].metric("Proof Depth", metrics["circuit_depth"])

        st.subheader("Playable Video Artifacts")
        video_cols = st.columns(3)
        with video_cols[0]:
            show_video(data["cover_prefix"], "Input cover video")
        with video_cols[1]:
            show_video(data["stego_prefix"], "Embedded stego video")
        with video_cols[2]:
            show_video(data["extracted_prefix"], "Extracted/reconstructed stego video")

        st.subheader("Frame-by-Frame Comparison")
        selected_frame = st.slider("Frame", 0, frames - 1, 0)
        diff = np.abs(data["video"].astype(int) - data["stego_video"].astype(int))
        bit_map = payload_map(data["encrypted_bits"], frames, image_size)
        attacker_mismatch = (
            np.asarray(data["wrong_bits"][: len(data["audio_bits"])]) != np.asarray(data["audio_bits"])
        )
        attacker_map = payload_map(attacker_mismatch.astype(int).tolist(), frames, image_size)

        frame_cols = st.columns(5)
        frame_cols[0].image(
            data["video"][selected_frame], caption="Cover frame", clamp=True, width=220
        )
        frame_cols[1].image(
            data["stego_video"][selected_frame], caption="Stego frame", clamp=True, width=220
        )
        frame_cols[2].image(
            diff[selected_frame] * 255, caption="Changed pixels", clamp=True, width=220
        )
        frame_cols[3].image(
            np.nan_to_num(bit_map[selected_frame]) * 255,
            caption="Encrypted LSQ payload map",
            clamp=True,
            width=220,
        )
        frame_cols[4].image(
            np.nan_to_num(attacker_map[selected_frame]) * 255,
            caption="Wrong-key mismatch map",
            clamp=True,
            width=220,
        )

        st.subheader("Audio Recovery and Attacker View")
        st.pyplot(make_line_plot(data["audio"], data["recovered_audio"], data["wrong_audio"]))
        spec_cols = st.columns(2)
        with spec_cols[0]:
            st.audio(str(APP_OUTPUT_DIR / "app_original_audio.wav"))
            st.audio(str(APP_OUTPUT_DIR / "app_recovered_audio_correct.wav"))
        with spec_cols[1]:
            st.audio(str(APP_OUTPUT_DIR / "app_attacker_wrong_qotp.wav"))
            st.pyplot(make_spectrogram_plot(data["recovered_audio"], data["wrong_audio"]))

        st.subheader("Quantum Proof Batch")
        proof_cols = st.columns(3)
        proof_cols[0].metric("Expectation rounding error", f"{metrics['expectation_error']:.2e}")
        proof_cols[1].metric("Proof validation", "PASS" if metrics["proof_matches"] else "FAIL")
        proof_cols[2].metric("Transpiled depth", metrics["transpiled_depth"])
        st.pyplot(make_state_histogram(data["histogram"]))

        with st.expander("Gate Counts"):
            st.write("Logical gate count", metrics["gate_count"])
            st.write("Transpiled gate count", metrics["transpiled_gate_count"])

        with st.expander("What the attacker sees with the wrong QOTP"):
            st.write(
                "The attacker can read LSQs from the stego video, but without the correct X-key "
                "the extracted bitstream is flipped in the wrong places. The red audio trace and "
                "mismatch map show that the payload becomes structured noise rather than the secret."
            )
            st.write("First 64 original bits", data["audio_bits"][:64])
            st.write("First 64 encrypted LSQ bits", data["encrypted_bits"][:64])
            st.write("First 64 wrong-key bits", data["wrong_bits"][:64])


if __name__ == "__main__":
    main()
