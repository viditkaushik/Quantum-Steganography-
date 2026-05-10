"""
True Quantum Steganography secured by a Quantum One-Time Pad (QOTP).

This standalone demonstration uses:
    - qiskit / qiskit_aer for the quantum circuit and statevector simulation
    - numpy for synthetic signal generation and metrics
    - matplotlib / imageio / scipy for media output and the dashboard

The cover object is a 4-frame, 8x8, 8-bit grayscale video.  That gives 256
addressable pixels.  To keep dense statevector simulation practical on a normal
laptop, this demo simulates an 8-bit quantum proof batch and applies the same
QOTP/LSQ rule across the full canonical stego media.  The full payload uses the
available 256 LSQs as 128 two-bit audio samples, and it is rendered to playable
.wav files so the "audio" is not merely a printed array.

Important modeling note:
    NEQR stores image data as

        |I> = 1/sqrt(2^(n_y+n_x+n_f)) sum_{y,x,f} |y>|x>|f>|C_yxf>

    This means reading out every pixel from a physical device would require
    repeated address-conditioned measurements.  In this research simulation the
    canonical media is tracked as classical_stego_video during LSQ embedding,
    while the quantum circuit acts as the proof of valid reversible embedding.
    For validation, the script projects the statevector onto each address and
    estimates E[C_i | frame,y,x] instead of choosing a dominant global basis
    state.
"""

from __future__ import annotations

import math
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator
from scipy.io import wavfile


SEED = 20260510
SHOTS = 4096
OUT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = OUT_DIR / "quantum_stego_outputs"
DASHBOARD_PATH = OUT_DIR / "quantum_stego_dashboard.png"
FRAMES = 4
HEIGHT = 8
WIDTH = 8
Y_BITS = int(math.log2(HEIGHT))
X_BITS = int(math.log2(WIDTH))
F_BITS = int(math.log2(FRAMES))
AUDIO_BITS_PER_SAMPLE = 2
AUDIO_PAYLOAD_SAMPLES = (FRAMES * HEIGHT * WIDTH) // AUDIO_BITS_PER_SAMPLE
AUDIO_SAMPLE_RATE = 8000
WAV_SYMBOL_SAMPLES = 250
QUANTUM_PROOF_BITS = 8
VIDEO_SECONDS = 4.0
VIDEO_FPS = 8


def bits_from_int(value: int, width: int) -> list[int]:
    """Return little-endian bits, so bit 0 is the least significant bit."""
    return [(int(value) >> i) & 1 for i in range(width)]


def int_from_bits_le(bits: list[int] | np.ndarray) -> int:
    """Rebuild an integer from little-endian bits."""
    return int(sum(int(bit) << i for i, bit in enumerate(bits)))


def flatten_audio_to_bits(audio_samples: np.ndarray, bits_per_sample: int) -> list[int]:
    """Pack each quantized audio sample into little-endian payload bits."""
    payload: list[int] = []
    for sample in audio_samples:
        payload.extend(bits_from_int(int(sample), bits_per_sample))
    return payload


def bits_to_audio_samples(payload_bits: list[int], bits_per_sample: int) -> np.ndarray:
    """Unpack little-endian payload bits into quantized audio samples."""
    samples = []
    for start in range(0, len(payload_bits), bits_per_sample):
        samples.append(int_from_bits_le(payload_bits[start : start + bits_per_sample]))
    return np.asarray(samples, dtype=int)


def apply_controlled_x_on_address(
    qc: QuantumCircuit,
    controls: list,
    address_bits: list[int],
    target,
) -> None:
    """
    Apply X(target) iff the coordinate controls equal address_bits.

    Qiskit's mcx naturally controls on |1>.  A control on |0> is implemented by
    conjugating that control with X:

        control-on-0  ==  X -- control-on-1 -- X

    For this demo the controls are [Y bits..., X bits..., f].  A single
    multi-controlled X is therefore a Toffoli-family operation that fires only
    on one NEQR address.
    """
    for qubit, bit in zip(controls, address_bits):
        if bit == 0:
            qc.x(qubit)
    qc.mcx(controls, target)
    for qubit, bit in reversed(list(zip(controls, address_bits))):
        if bit == 0:
            qc.x(qubit)


def apply_controlled_x_from_audio_to_lsq(
    qc: QuantumCircuit,
    address_controls: list,
    address_bits: list[int],
    audio_qubit,
    lsq_qubit,
) -> None:
    """
    Apply C[0] ^= audio_qubit, but only at one selected NEQR address.

    Mathematically, after NEQR setup the color register contains C_yxf.  LSQ
    replacement for payload bit a_i is the reversible update

        C_0(y,x,f) <- C_0(y,x,f) XOR original_C_0(y,x,f) XOR a_i.

    The caller first removes original_C_0 when it is 1.  This function performs
    the second part, an address-controlled copy of the encrypted audio qubit:

        |addr>|C_0>|a_i> -> |addr>|C_0 XOR a_i>|a_i>.

    Because the selected address controls and audio qubit are all controls of a
    single multi-controlled X, the operation is a genuine quantum LSQ embedding
    gate rather than a classical rewrite of image memory.
    """
    controls = list(address_controls) + [audio_qubit]
    values = list(address_bits) + [1]
    for qubit, bit in zip(controls, values):
        if bit == 0:
            qc.x(qubit)
    qc.mcx(controls, lsq_qubit)
    for qubit, bit in reversed(list(zip(controls, values))):
        if bit == 0:
            qc.x(qubit)


def apply_qotp(qc: QuantumCircuit, qubits: list, x_key: np.ndarray, z_key: np.ndarray) -> None:
    """
    Encrypt qubits with the Quantum One-Time Pad.

    For qubit |psi_i>, QOTP applies

        E_{a_i,b_i}(|psi_i>) = X^{a_i} Z^{b_i} |psi_i>,

    where a_i and b_i are uniformly random key bits.  Averaged over unknown keys,
    this maps any single-qubit density matrix to I/2, which is the quantum
    analogue of perfect one-time-pad secrecy.  X flips computational basis
    amplitudes; Z flips phase.  The Z component is essential for arbitrary
    quantum states even though phase is not directly visible in a final
    computational-basis audio readout.
    """
    for i, qubit in enumerate(qubits):
        if int(x_key[i]):
            qc.x(qubit)
        if int(z_key[i]):
            qc.z(qubit)


def apply_inverse_qotp(
    qc: QuantumCircuit, qubits: list, x_key: np.ndarray, z_key: np.ndarray
) -> None:
    """
    Decrypt QOTP.

    Since X and Z are self-inverse, decryption uses the same key in reverse gate
    order.  For each qubit, (X^a Z^b)^dagger = Z^b X^a, up to a physically
    irrelevant global phase when both bits are 1.
    """
    for i, qubit in enumerate(qubits):
        if int(z_key[i]):
            qc.z(qubit)
        if int(x_key[i]):
            qc.x(qubit)


def address_to_bits(frame: int, y: int, x: int) -> list[int]:
    """Return [Y bits..., X bits..., f] control bits for the NEQR address."""
    return bits_from_int(y, Y_BITS) + bits_from_int(x, X_BITS) + bits_from_int(frame, F_BITS)


def iter_addresses():
    """Yield payload index and the associated (frame, y, x) NEQR address."""
    payload_index = 0
    for frame in range(FRAMES):
        for y in range(HEIGHT):
            for x in range(WIDTH):
                yield payload_index, frame, y, x
                payload_index += 1


def build_stego_circuit(
    video: np.ndarray,
    audio_bits: list[int],
    x_key: np.ndarray,
    z_key: np.ndarray,
    start_address: int = 0,
) -> tuple[QuantumCircuit, dict[str, QuantumRegister], np.ndarray, list[int]]:
    """
    Build the complete NEQR + QOTP + LSQ embedding circuit.

    Register layout:
        y[0:3], x[0:3]  spatial coordinates for an 8x8 frame
        f[0:2]          frame index for 4 frames
        c[0:8]          8-bit grayscale intensity, little-endian
        a[0:8]          encrypted audio payload qubits for one proof batch
    """
    y_reg = QuantumRegister(Y_BITS, "Y")
    x_reg = QuantumRegister(X_BITS, "X")
    f_reg = QuantumRegister(F_BITS, "f")
    c_reg = QuantumRegister(8, "C")
    audio_reg = QuantumRegister(len(audio_bits), "A")

    qc = QuantumCircuit(y_reg, x_reg, f_reg, c_reg, audio_reg, name="qotp_lsq_stego")
    address_controls = list(y_reg) + list(x_reg) + list(f_reg)
    classical_stego_video = video.copy()
    encrypted_payload_bits = [int(bit) ^ int(x_key[i]) for i, bit in enumerate(audio_bits)]

    print("[Step 2] NEQR Setup: creating uniform |Y>|X>|f> address superposition")
    qc.h(address_controls)
    qc.barrier(label="address_superposition")

    print("[Step 2] NEQR Setup: writing 8-bit grayscale values into |C>")
    for _, frame, y, x in iter_addresses():
        color_bits = bits_from_int(int(video[frame, y, x]), 8)
        addr_bits = address_to_bits(frame, y, x)
        for bit_index, bit in enumerate(color_bits):
            if bit:
                apply_controlled_x_on_address(qc, address_controls, addr_bits, c_reg[bit_index])
    qc.barrier(label="neqr_cover_video")

    print("[Step 3] QOTP Encryption: preparing audio payload qubits")
    for i, bit in enumerate(audio_bits):
        if bit:
            qc.x(audio_reg[i])
    qc.barrier(label="audio_plaintext")

    print("[Step 3] QOTP Encryption: applying X^a Z^b one-time-pad gates")
    apply_qotp(qc, list(audio_reg), x_key, z_key)
    qc.barrier(label="audio_qotp_ciphertext")

    print("[Step 4] LSQ Embedding: replacing each addressed C[0] with encrypted payload")
    address_list = list(iter_addresses())
    for local_index, (_, frame, y, x) in enumerate(
        address_list[start_address : start_address + len(audio_bits)]
    ):
        addr_bits = address_to_bits(frame, y, x)
        cover_lsq = int(video[frame, y, x]) & 1
        encrypted_lsq = encrypted_payload_bits[local_index]
        classical_stego_video[frame, y, x] = (
            int(classical_stego_video[frame, y, x]) & 0b11111110
        ) | encrypted_lsq

        # First clear the original LSQ at this address.  Because the original
        # LSQ is known from NEQR preparation, an address-controlled X removes it
        # only in branches where it is 1:
        #
        #     C[0] <- C[0] XOR original_C[0].
        if cover_lsq:
            apply_controlled_x_on_address(qc, address_controls, addr_bits, c_reg[0])

        # Then write the encrypted audio qubit into C[0]:
        #
        #     C[0] <- 0 XOR A_enc[payload_index].
        apply_controlled_x_from_audio_to_lsq(
            qc,
            address_controls,
            addr_bits,
            audio_reg[local_index],
            c_reg[0],
        )
    qc.barrier(label="stego_video")

    registers = {"Y": y_reg, "X": x_reg, "f": f_reg, "C": c_reg, "A": audio_reg}
    return qc, registers, classical_stego_video, encrypted_payload_bits


def simulate_statevector(qc: QuantumCircuit):
    """Run AerSimulator with the statevector method and return the statevector."""
    print("[Step 5] Simulation: running Aer statevector simulator")
    simulator = AerSimulator(method="statevector")
    sim_qc = qc.copy()
    sim_qc.save_statevector()
    result = simulator.run(transpile(sim_qc, simulator)).result()
    return np.asarray(result.get_statevector(sim_qc), dtype=complex)


def extract_video_by_address_expectations(
    statevector: np.ndarray,
    qcount: int,
    audio_len: int,
) -> tuple[np.ndarray, list[int], dict[str, float], float]:
    """
    Validate the quantum image by address-projected color expectations.

    For each address a=(frame,y,x), compute:

        E[C_i | a] = Pr(C_i=1 and a) / Pr(a).

    Since NEQR color qubits are computational-basis image data, these
    conditional expectations should be very close to either 0 or 1.  The
    reconstructed validation intensity is round(E[C_i | a]) assembled as an
    8-bit integer.

    This is deliberately not a "most probable global basis state" extraction.
    The global state is a superposition over all addresses; pixels are recovered
    only after projecting/conditioning on each address.
    """
    print("[Step 6] Extraction: validating video via address-projected E[C_i]")
    histogram: dict[str, float] = {}
    addr_prob = np.zeros((FRAMES, HEIGHT, WIDTH), dtype=float)
    color_ones = np.zeros((FRAMES, HEIGHT, WIDTH, 8), dtype=float)

    y_offset = 0
    x_offset = Y_BITS
    f_offset = Y_BITS + X_BITS
    c_offset = f_offset + F_BITS
    a_offset = c_offset + 8

    for basis_index, amplitude in enumerate(statevector):
        probability = float(abs(amplitude) ** 2)
        if probability < 1e-12:
            continue

        y = sum(((basis_index >> (y_offset + bit)) & 1) << bit for bit in range(Y_BITS))
        x = sum(((basis_index >> (x_offset + bit)) & 1) << bit for bit in range(X_BITS))
        frame = sum(((basis_index >> (f_offset + bit)) & 1) << bit for bit in range(F_BITS))
        addr_prob[frame, y, x] += probability
        for bit in range(8):
            if (basis_index >> (c_offset + bit)) & 1:
                color_ones[frame, y, x, bit] += probability

        bitstring = format(basis_index, f"0{qcount}b")
        histogram[bitstring] = probability

    expected_bits = np.divide(
        color_ones,
        addr_prob[..., None],
        out=np.zeros_like(color_ones),
        where=addr_prob[..., None] > 0,
    )
    extracted_video = np.zeros((FRAMES, HEIGHT, WIDTH), dtype=np.uint8)
    encrypted_payload_bits = [0] * audio_len
    max_expectation_error = 0.0

    for payload_index, frame, y, x in iter_addresses():
        rounded_bits = np.rint(expected_bits[frame, y, x]).astype(int)
        max_expectation_error = max(
            max_expectation_error,
            float(np.max(np.abs(expected_bits[frame, y, x] - rounded_bits))),
        )
        color_value = int_from_bits_le(rounded_bits.tolist())
        extracted_video[frame, y, x] = color_value
        if payload_index < audio_len:
            encrypted_payload_bits[payload_index] = color_value & 1

    return extracted_video, encrypted_payload_bits, histogram, max_expectation_error


def decrypt_payload_with_quantum_circuit(
    encrypted_bits: list[int],
    x_key: np.ndarray,
    z_key: np.ndarray,
    label: str,
) -> list[int]:
    """
    Recover payload bits by preparing extracted LSQs as qubits and applying
    inverse QOTP.  The most common measured bitstring is returned.
    """
    print(f"[Step 6] Extraction: QOTP decryption circuit ({label})")
    q = QuantumRegister(len(encrypted_bits), "E")
    c = ClassicalRegister(len(encrypted_bits), "m")
    qc = QuantumCircuit(q, c, name=f"decrypt_{label}")

    for i, bit in enumerate(encrypted_bits):
        if bit:
            qc.x(q[i])

    apply_inverse_qotp(qc, list(q), x_key, z_key)
    qc.measure(q, c)

    simulator = AerSimulator()
    result = simulator.run(transpile(qc, simulator), shots=SHOTS).result()
    counts = result.get_counts(qc)
    best_bitstring = max(counts, key=counts.get)

    # Qiskit count strings are printed classical-bit big-endian.  Reverse the
    # string so output bit 0 corresponds to payload qubit E[0].
    return [int(bit) for bit in best_bitstring[::-1]]


def decrypt_payload_in_quantum_batches(
    encrypted_bits: list[int],
    x_key: np.ndarray,
    z_key: np.ndarray,
    label: str,
    batch_size: int = QUANTUM_PROOF_BITS,
) -> list[int]:
    """Decrypt a long LSQ payload using several small QOTP circuits."""
    recovered: list[int] = []
    for start in range(0, len(encrypted_bits), batch_size):
        stop = min(start + batch_size, len(encrypted_bits))
        recovered.extend(
            decrypt_payload_with_quantum_circuit(
                encrypted_bits[start:stop],
                x_key[start:stop],
                z_key[start:stop],
                f"{label}_{start:03d}_{stop - 1:03d}",
            )
        )
    return recovered


def generate_visible_synthetic_video(rng: np.random.Generator) -> np.ndarray:
    """Create a small but visually legible 4-frame 8x8 grayscale video."""
    yy, xx = np.indices((HEIGHT, WIDTH))
    frames = []
    for frame in range(FRAMES):
        gradient = 92 + 12 * xx + 9 * yy
        wave = 42 * np.sin((xx + frame * 1.4) * np.pi / 4.0)
        moving_square = np.zeros((HEIGHT, WIDTH), dtype=float)
        moving_square[2:5, frame : frame + 3] = 60
        noise = rng.normal(0, 4, size=(HEIGHT, WIDTH))
        frame_values = np.clip(gradient + wave + moving_square + noise, 0, 255)
        frames.append(frame_values.astype(np.uint8))
    return np.stack(frames, axis=0)


def generate_capacity_audio_samples() -> np.ndarray:
    """Generate a varied 2-bit secret audio payload sized to the LSQ capacity."""
    t = np.linspace(0.0, 1.0, AUDIO_PAYLOAD_SAMPLES, endpoint=False)
    wave = 0.52 + 0.34 * np.sin(2 * np.pi * 5 * t) + 0.18 * np.sin(2 * np.pi * 17 * t)
    normalized = np.clip(wave, 0.0, 1.0)
    return np.rint(normalized * ((1 << AUDIO_BITS_PER_SAMPLE) - 1)).astype(int)


def make_classical_stego_video(video: np.ndarray, encrypted_bits: list[int]) -> np.ndarray:
    """
    Canonical research-media reconstruction.

    The quantum circuit proves that each addressed LSQ can be reversibly set by
    the encrypted payload qubit.  The stored stego media is then the direct
    classical record of that intended LSQ replacement across all capacity slots.
    """
    stego = video.copy()
    for payload_index, frame, y, x in iter_addresses():
        if payload_index >= len(encrypted_bits):
            break
        stego[frame, y, x] = (int(stego[frame, y, x]) & 0b11111110) | int(
            encrypted_bits[payload_index]
        )
    return stego


def extract_lsq_payload_from_video(stego_video: np.ndarray, bit_count: int) -> list[int]:
    """Read the canonical encrypted payload bits from stego LSQs."""
    extracted: list[int] = []
    for payload_index, frame, y, x in iter_addresses():
        if payload_index >= bit_count:
            break
        extracted.append(int(stego_video[frame, y, x]) & 1)
    return extracted


def psnr(original: np.ndarray, stego: np.ndarray, peak: float = 255.0) -> float:
    mse = float(np.mean((original.astype(float) - stego.astype(float)) ** 2))
    if mse == 0:
        return float("inf")
    return 20.0 * math.log10(peak / math.sqrt(mse))


def ssim_global(original: np.ndarray, stego: np.ndarray, peak: float = 255.0) -> float:
    """
    Tiny-video SSIM using the standard global luminance/contrast/structure form.

    For real imagery one would normally use a windowed SSIM implementation; for
    an 8-pixel research toy this global form is more stable and dependency-free.
    """
    x = original.astype(float).ravel()
    y = stego.astype(float).ravel()
    c1 = (0.01 * peak) ** 2
    c2 = (0.03 * peak) ** 2

    mu_x = float(np.mean(x))
    mu_y = float(np.mean(y))
    sigma_x = float(np.var(x))
    sigma_y = float(np.var(y))
    sigma_xy = float(np.mean((x - mu_x) * (y - mu_y)))

    numerator = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2)
    return float(numerator / denominator)


def mse(original: np.ndarray, recovered: np.ndarray) -> float:
    return float(np.mean((original.astype(float) - recovered.astype(float)) ** 2))


def snr_db(original: np.ndarray, recovered: np.ndarray) -> float:
    noise_power = float(np.sum((original.astype(float) - recovered.astype(float)) ** 2))
    signal_power = float(np.sum(original.astype(float) ** 2))
    if noise_power == 0:
        return float("inf")
    if signal_power == 0:
        return float("-inf")
    return 10.0 * math.log10(signal_power / noise_power)


def quantized_audio_to_waveform(
    quantized_samples: np.ndarray,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    symbol_samples: int = WAV_SYMBOL_SAMPLES,
) -> np.ndarray:
    """
    Render the compact quantized secret into an audible waveform.

    Each 2-bit value controls the amplitude of a short 440 Hz tone segment.  The
    quantum payload is still the quantized sample sequence, but the stored file
    is a genuine PCM WAV that can be played by normal audio software.
    """
    pieces = []
    t = np.arange(symbol_samples, dtype=float) / sample_rate
    window = np.hanning(symbol_samples)
    for sample in quantized_samples.astype(float):
        amplitude = 0.18 + 0.22 * sample
        pieces.append(amplitude * np.sin(2 * np.pi * 440.0 * t) * window)
    waveform = np.concatenate(pieces)
    peak = np.max(np.abs(waveform))
    return waveform / peak if peak else waveform


def save_wav(path: Path, quantized_samples: np.ndarray) -> None:
    waveform = quantized_audio_to_waveform(quantized_samples)
    pcm16 = np.asarray(np.clip(waveform, -1.0, 1.0) * 32767, dtype=np.int16)
    wavfile.write(path, AUDIO_SAMPLE_RATE, pcm16)


def upscale_video_frames(video: np.ndarray, scale: int = 80, prefix: str = "video") -> list[np.ndarray]:
    """Nearest-neighbor upscale tiny grayscale frames with grid/labels."""
    frames = []
    font = ImageFont.load_default()
    for index, frame in enumerate(video):
        upscaled = np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1)
        rgb = np.stack([upscaled] * 3, axis=-1).astype(np.uint8)
        image = Image.fromarray(rgb, mode="RGB")
        draw = ImageDraw.Draw(image)
        for x in range(0, WIDTH * scale + 1, scale):
            draw.line([(x, 0), (x, HEIGHT * scale)], fill=(35, 35, 35), width=2)
        for y in range(0, HEIGHT * scale + 1, scale):
            draw.line([(0, y), (WIDTH * scale, y)], fill=(35, 35, 35), width=2)

        title_h = 48
        canvas = Image.new("RGB", (WIDTH * scale, HEIGHT * scale + title_h), (18, 18, 18))
        canvas.paste(image, (0, title_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 10), f"{prefix} | frame {index + 1}/{len(video)}", fill=(245, 245, 245), font=font)
        frames.append(np.asarray(canvas))
    return frames


def save_video_media(prefix: str, video: np.ndarray) -> None:
    """Store exact arrays plus visible 4-second GIF/MP4 and PNG frames."""
    np.save(ARTIFACT_DIR / f"{prefix}.npy", video)
    base_frames = upscale_video_frames(video, prefix=prefix)
    repeats = max(1, math.ceil((VIDEO_SECONDS * VIDEO_FPS) / len(base_frames)))
    movie_frames = [frame for frame in base_frames for _ in range(repeats)]
    target_count = int(VIDEO_SECONDS * VIDEO_FPS)
    movie_frames = movie_frames[:target_count]

    imageio.mimsave(ARTIFACT_DIR / f"{prefix}.gif", movie_frames, duration=1 / VIDEO_FPS, loop=0)
    try:
        imageio.mimsave(ARTIFACT_DIR / f"{prefix}.mp4", movie_frames, fps=VIDEO_FPS, quality=8)
    except Exception as exc:
        print(f"[Step 8] Storage: MP4 export skipped for {prefix}: {exc}")
    for i, frame in enumerate(base_frames):
        imageio.imwrite(ARTIFACT_DIR / f"{prefix}_frame_{i}.png", frame)


def save_pipeline_artifacts(
    cover_video: np.ndarray,
    stego_video: np.ndarray,
    extracted_video: np.ndarray,
    original_audio: np.ndarray,
    recovered_audio: np.ndarray,
    wrong_audio: np.ndarray,
    x_key: np.ndarray,
    z_key: np.ndarray,
) -> None:
    print("[Step 8] Storage: writing video, audio, key, and array artifacts")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    size_tag = f"{HEIGHT}x{WIDTH}"
    save_video_media(f"synthetic_cover_video_{size_tag}", cover_video)
    save_video_media(f"embedded_stego_video_{size_tag}", stego_video)
    save_video_media(f"extracted_stego_video_{size_tag}", extracted_video)

    np.save(ARTIFACT_DIR / "synthetic_audio_quantized.npy", original_audio)
    np.save(ARTIFACT_DIR / "extracted_audio_correct_key_quantized.npy", recovered_audio)
    np.save(ARTIFACT_DIR / "extracted_audio_wrong_key_quantized.npy", wrong_audio)
    np.savez(ARTIFACT_DIR / "qotp_secret_key.npz", x_key=x_key, z_key=z_key)

    save_wav(ARTIFACT_DIR / "synthetic_audio.wav", original_audio)
    save_wav(ARTIFACT_DIR / "extracted_audio_correct_key.wav", recovered_audio)
    save_wav(ARTIFACT_DIR / "extracted_audio_wrong_key_noise.wav", wrong_audio)
    print(f"[Step 8] Storage: artifacts saved under {ARTIFACT_DIR}")


def make_dashboard(
    original_video: np.ndarray,
    stego_video: np.ndarray,
    extracted_video: np.ndarray,
    original_audio: np.ndarray,
    recovered_audio: np.ndarray,
    wrong_audio: np.ndarray,
    histogram: dict[str, float],
) -> None:
    print("[Step 8] Visualization: building Matplotlib dashboard")
    fig = plt.figure(figsize=(15, 7.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 5)

    image_axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[0, 2]),
        fig.add_subplot(grid[0, 3]),
    ]
    image_data = [
        (original_video[0], "Original frame 0"),
        (stego_video[0], "Stego frame 0"),
        (original_video[1], "Original frame 1"),
        (stego_video[1], "Stego frame 1"),
    ]
    for ax, (frame, title) in zip(image_axes, image_data):
        ax.imshow(frame, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.set_xticks(np.arange(WIDTH))
        ax.set_yticks(np.arange(HEIGHT))

    audio_ax = fig.add_subplot(grid[1, 0:3])
    sample_axis = np.arange(len(original_audio))
    audio_ax.plot(sample_axis, original_audio, "o-", label="Original audio", linewidth=2)
    audio_ax.plot(sample_axis, recovered_audio, "s--", label="Extracted, correct key", linewidth=2)
    audio_ax.plot(sample_axis, wrong_audio, "x:", label="Extracted, wrong key", linewidth=2)
    audio_ax.set_title("Audio recovery from encrypted LSQs")
    audio_ax.set_xlabel("Sample index")
    audio_ax.set_ylabel("2-bit quantized audio amplitude")
    audio_ax.set_xticks(np.linspace(0, len(original_audio) - 1, 9, dtype=int))
    audio_ax.set_ylim(-0.25, 3.25)
    audio_ax.grid(True, alpha=0.25)
    audio_ax.legend()

    fig.suptitle("Quantum QOTP-LSQ Steganography Demo", fontsize=15)
    fig.savefig(DASHBOARD_PATH, dpi=180)
    print(f"[Step 8] Visualization: saved dashboard to {DASHBOARD_PATH}")
    plt.show()


def main() -> None:
    print("[Step 1] Initializing Data")
    rng = np.random.default_rng(SEED)

    # Synthetic 4-frame, 8x8 grayscale video.  The saved GIF/MP4 is upscaled and
    # repeated to four seconds so the tiny quantum image can be inspected.
    video = generate_visible_synthetic_video(rng)

    # Capacity-sized 2-bit audio.  For 4 x 8 x 8 video, every pixel LSQ carries
    # one encrypted payload bit, giving 128 two-bit audio samples.
    audio = generate_capacity_audio_samples()
    bits_per_sample = AUDIO_BITS_PER_SAMPLE
    audio_bits = flatten_audio_to_bits(audio, bits_per_sample)

    # QOTP needs two uniformly random classical bits per payload qubit:
    # a controls X, b controls Z.
    x_key = rng.integers(0, 2, size=len(audio_bits), dtype=int)
    z_key = rng.integers(0, 2, size=len(audio_bits), dtype=int)
    encrypted_payload_bits = [int(bit) ^ int(x_key[i]) for i, bit in enumerate(audio_bits)]
    stego_video = make_classical_stego_video(video, encrypted_payload_bits)

    print(f"Cover video shape: {video.shape} (frames, height, width)")
    print(f"Cover video:\n{video}")
    print(f"Original 2-bit audio sample count: {len(audio)}")
    print(f"First 32 audio samples: {audio[:32].tolist()}")
    print(f"Payload bits: {len(audio_bits)} bits, using {len(encrypted_payload_bits)} LSQs")
    print(f"First 32 QOTP X-key bits: {x_key[:32].tolist()}")
    print(f"First 32 QOTP Z-key bits: {z_key[:32].tolist()}")

    proof_bits = audio_bits[:QUANTUM_PROOF_BITS]
    proof_x_key = x_key[:QUANTUM_PROOF_BITS]
    proof_z_key = z_key[:QUANTUM_PROOF_BITS]
    qc, registers, proof_stego_video, proof_encrypted_bits = build_stego_circuit(
        video, proof_bits, proof_x_key, proof_z_key, start_address=0
    )
    qcount = qc.num_qubits

    statevector = simulate_statevector(qc)
    quantum_validated_video, expectation_payload_bits, histogram, expectation_error = (
        extract_video_by_address_expectations(
            statevector, qcount, len(proof_bits)
        )
    )
    if expectation_payload_bits != proof_encrypted_bits:
        raise RuntimeError(
            "Address-projected LSQ validation disagrees with canonical stego payload."
        )
    if not np.array_equal(quantum_validated_video, proof_stego_video):
        raise RuntimeError("Address-projected E[C_i] video disagrees with proof-batch stego video.")

    extracted_video = stego_video.copy()
    encrypted_payload_bits_from_lsq = extract_lsq_payload_from_video(stego_video, len(audio_bits))

    recovered_bits = decrypt_payload_in_quantum_batches(
        encrypted_payload_bits_from_lsq, x_key, z_key, "correct_key"
    )
    recovered_audio = bits_to_audio_samples(recovered_bits, bits_per_sample)

    print("[Step 7] Security Check: attempting extraction with a wrong key")
    wrong_x_key = 1 - x_key
    wrong_z_key = rng.integers(0, 2, size=len(audio_bits), dtype=int)
    wrong_bits = decrypt_payload_in_quantum_batches(
        encrypted_payload_bits_from_lsq, wrong_x_key, wrong_z_key, "wrong_key"
    )
    wrong_audio = bits_to_audio_samples(wrong_bits, bits_per_sample)

    print("[Step 7] Research Metrics & Evaluation")
    video_psnr = psnr(video, stego_video)
    video_ssim = ssim_global(video, stego_video)
    audio_mse = mse(audio, recovered_audio)
    audio_snr = snr_db(audio, recovered_audio)
    wrong_audio_mse = mse(audio, wrong_audio)
    wrong_audio_snr = snr_db(audio, wrong_audio)

    simulator = AerSimulator(method="statevector")
    compiled = transpile(qc, simulator)

    print(f"Stego video:\n{stego_video}")
    print(f"Quantum-validated proof-batch video from E[C_i | address]:\n{quantum_validated_video}")
    print(f"First 32 encrypted payload bits from canonical stego LSQs: {encrypted_payload_bits_from_lsq[:32]}")
    print(f"Proof-batch encrypted bits from address-projected E[C_0]: {expectation_payload_bits}")
    print(f"Max address-projected expectation rounding error: {expectation_error:.3e}")
    print(f"First 32 recovered bits with correct key: {recovered_bits[:32]}")
    print(f"First 32 recovered audio samples with correct key: {recovered_audio[:32].tolist()}")
    print(f"First 32 recovered bits with wrong key: {wrong_bits[:32]}")
    print(f"First 32 recovered audio samples with wrong key/noise: {wrong_audio[:32].tolist()}")
    print(f"Video PSNR: {video_psnr:.3f} dB")
    print(f"Video SSIM: {video_ssim:.6f}")
    print(f"Audio MSE, correct key: {audio_mse:.6f}")
    print(f"Audio SNR, correct key: {'inf' if math.isinf(audio_snr) else f'{audio_snr:.3f} dB'}")
    print(f"Audio MSE, wrong key: {wrong_audio_mse:.6f}")
    print(f"Audio SNR, wrong key: {wrong_audio_snr:.3f} dB")
    print(f"Total circuit qubits: {qc.num_qubits}")
    print(f"Total circuit depth (logical): {qc.depth()}")
    print(f"Total circuit depth (transpiled): {compiled.depth()}")
    print(f"Gate count (logical): {dict(qc.count_ops())}")
    print(f"Gate count (transpiled): {dict(compiled.count_ops())}")

    save_pipeline_artifacts(
        video,
        stego_video,
        extracted_video,
        audio,
        recovered_audio,
        wrong_audio,
        x_key,
        z_key,
    )
    make_dashboard(video, stego_video, extracted_video, audio, recovered_audio, wrong_audio, histogram)


if __name__ == "__main__":
    main()
