import asyncio
import json
import threading
import time

import librosa
import numpy as np
import sounddevice as sd
import websockets

SAMPLE_RATE = 16000
BLOCK_SIZE = 1024
ARRAY_SIZE = 256

pitch = np.zeros(ARRAY_SIZE, dtype=np.float32)
frequency = np.zeros(ARRAY_SIZE, dtype=np.float32)
amplitude = np.zeros(ARRAY_SIZE, dtype=np.float32)
fft_magnitude = np.zeros(ARRAY_SIZE, dtype=np.float32)

lock = threading.Lock()
clients = set()


def process(indata):
    global pitch, frequency, amplitude, fft_magnitude

    audio = indata[:, 0].astype(np.float32)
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
        async for _ in websocket:
            pass  # we don't expect incoming messages, just keep the socket open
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
        print("Listening on microphone...")
        while True:
            time.sleep(1)


def main():
    # Audio capture runs on its own thread since sounddevice's callback
    # and asyncio's event loop don't share well otherwise.
    audio_thread = threading.Thread(target=start_audio_stream, daemon=True)
    audio_thread.start()

    print("Open audio_visualizer.html in your browser to see the graphs.\n")
    asyncio.run(run_server())


if __name__ == "__main__":
    main()
