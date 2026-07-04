import asyncio
import json
import threading
import time

import librosa
import noisereduce as nr
import numpy as np
import sounddevice as sd
import websockets
from scipy.signal import butter, sosfilt

SAMPLE_RATE = 16000
BLOCK_SIZE = 1024
ARRAY_SIZE = 256

pitch = np.zeros(ARRAY_SIZE, dtype=np.float32)
frequency = np.zeros(ARRAY_SIZE, dtype=np.float32)
amplitude = np.zeros(ARRAY_SIZE, dtype=np.float32)
fft_magnitude = np.zeros(ARRAY_SIZE, dtype=np.float32)
mic_level = 0.0  # raw (pre-gate) RMS, used to drive the meter in the UI

lock = threading.Lock()
clients = set()

# ---------------------------------------------------------------------
# Denoising pipeline: high-pass filter -> noise gate -> spectral reduction
# ---------------------------------------------------------------------

HIGHPASS_CUTOFF = 100  # Hz — strips fan/engine/HVAC rumble below this
_sos = butter(4, HIGHPASS_CUTOFF, btype="highpass", fs=SAMPLE_RATE, output="sos")

# The noise gate threshold is adjustable live from the browser slider.
noise_gate_threshold = 0.01
threshold_lock = threading.Lock()


def get_threshold():
    with threshold_lock:
        return noise_gate_threshold


def set_threshold(value):
    global noise_gate_threshold
    with threshold_lock:
        noise_gate_threshold = float(value)


# Noise profile capture: assume the first couple seconds are "room tone"
# (fan, hum, etc. with no target signal) and use that as a fixed noise
# fingerprint for spectral subtraction. This is far more effective and
# cheaper than re-estimating noise from every 64ms block on its own.
CALIBRATION_SECONDS = 1.5
calibration_buffer = []
calibration_done = False
noise_profile = None


def denoise_block(filtered):
    """Applies the noise gate, then spectral noise reduction against the
    captured noise profile. Returns (cleaned_audio, raw_rms)."""
    raw_rms = float(np.sqrt(np.mean(filtered**2)))

    if raw_rms < get_threshold():
        return np.zeros_like(filtered), raw_rms

    if noise_profile is not None:
        try:
            cleaned = nr.reduce_noise(
                y=filtered,
                y_noise=noise_profile,
                sr=SAMPLE_RATE,
                stationary=True,
            )
            return cleaned.astype(np.float32), raw_rms
        except Exception:
            return filtered, raw_rms

    return filtered, raw_rms


def process(indata):
    global pitch, frequency, amplitude, fft_magnitude, mic_level
    global calibration_done, calibration_buffer, noise_profile

    raw_audio = indata[:, 0].astype(np.float32)
    filtered = sosfilt(_sos, raw_audio).astype(np.float32)

    # Still calibrating: stash the block, report the level, but don't
    # run pitch/FFT yet since we don't have a noise profile.
    if not calibration_done:
        calibration_buffer.append(filtered)
        with lock:
            mic_level = float(np.sqrt(np.mean(filtered**2)))
        total_samples = sum(len(b) for b in calibration_buffer)
        if total_samples >= int(SAMPLE_RATE * CALIBRATION_SECONDS):
            noise_profile = np.concatenate(calibration_buffer)
            calibration_done = True
            print("Noise profile captured — denoising active.\n")
        return

    audio, raw_rms = denoise_block(filtered)

    amp = np.interp(
        np.linspace(0, len(audio) - 1, ARRAY_SIZE),
        np.arange(len(audio)),
        audio,
    )
    fft = np.abs(np.fft.rfft(audio))
    freqs = np.fft.rfftfreq(len(audio), 1 / SAMPLE_RATE)

    freq_bins = np.interp(
        np.linspace(0, len(freqs) - 1, ARRAY_SIZE),
        np.arange(len(freqs)),
        freqs,
    )
    fft_bins = np.interp(
        np.linspace(0, len(freqs) - 1, ARRAY_SIZE),
        np.arange(len(freqs)),
        fft,
    )

    try:
        f0 = librosa.yin(
            audio,
            fmin=50,
            fmax=1000,
            sr=SAMPLE_RATE,
        )

        valid = f0[~np.isnan(f0)]

        if len(valid):
            p = float(np.median(valid))
        else:
            p = 0.0

    except Exception:
        p = 0.0

    pitch_array = np.full(ARRAY_SIZE, p, dtype=np.float32)

    with lock:
        amplitude[:] = amp
        frequency[:] = freq_bins
        pitch[:] = pitch_array
        fft_magnitude[:] = fft_bins
        mic_level = raw_rms


def callback(indata, frames, time_info, status):
    if status:
        print(status)

    process(indata.copy())


async def broadcast_loop():
    """Pushes the latest readings to every connected browser ~20x/sec."""
    while True:
        with lock:
            payload = json.dumps(
                {
                    "pitch": float(pitch[0]),
                    "amplitude": amplitude.tolist(),
                    "frequency": frequency.tolist(),
                    "fft": fft_magnitude.tolist(),
                    "rms": float(np.sqrt(np.mean(amplitude**2))),
                    "mic_level": mic_level,
                    "threshold": get_threshold(),
                    "calibrating": not calibration_done,
                }
            )
        if clients:
            await asyncio.gather(
                *[c.send(payload) for c in clients],
                return_exceptions=True,
            )
        await asyncio.sleep(0.05)


async def handler(websocket):
    clients.add(websocket)
    print(f"Client connected ({len(clients)} total)")
    try:
        async for message in websocket:
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                continue
            if data.get("type") == "set_threshold" and "value" in data:
                set_threshold(data["value"])
    finally:
        clients.discard(websocket)
        print(f"Client disconnected ({len(clients)} total)")


async def run_server():
    async with websockets.serve(handler, "localhost", 8765):
        print("WebSocket server ready at ws://localhost:8765")
        await broadcast_loop()


def start_audio_stream():
    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        blocksize=BLOCK_SIZE,
        callback=callback,
    ):
        print(f"Calibrating noise profile — stay quiet for {CALIBRATION_SECONDS}s...")
        while True:
            time.sleep(1)


def main():
    # Audio capture runs on its own thread since sounddevice's callback
    # and asyncio's event loop don't share well otherwise.
    audio_thread = threading.Thread(target=start_audio_stream, daemon=True)
    audio_thread.start()

    asyncio.run(run_server())


if __name__ == "__main__":
    main()
