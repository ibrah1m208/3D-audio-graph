# Audio Visualizer 3D

## How It Works

```
Microphone -> [High-pass Filter > Noise Gate > Noise Reduction] -> Parameters Extraction -> Websockets Server
```
## Technology Stack

### Backend

* Python 3.13
* NumPy
* Noisereduce
* SoundDevice
* WebSockets

## Installation
Clone repo
Install dependencies using **uv**:

```bash
uv sync
```

## Running

Start the backend:

```bash
uv run main.py
```
Open index.html in preferred browser.
Once connected, microphone data begins streaming in real time.

## Project Structure

```
.
├── main.py
├── index.html
├── pyproject.toml
├── uv.lock
└── README.md
```
