# PVAD: Personal Voice Activity Detection (Target Speaker VAD)

This is a lightweight, real-time Voice Activity Detection (VAD) module that is locked onto a specific target speaker's voice using Hugging Face's Pyannote Embedding model.

It effectively ignores background noises and other people's voices by maintaining a dynamic energy gate and using a long-short sliding buffer to smoothly extract stable acoustic features for real-time verification.

**录入主说话人声音，根据声纹识别**
```python
python live_demo.py
```

**前10秒通过silero vad积攒主说话人声音，然后开始升温拒识**
```python
python live_telephone_demo.py
```

## Features
- **Energy Gating**: Automatically rejects low-energy chunks (background noise or breaths) before triggering heavy neural network extraction, saving compute overhead.
- **Dynamic Context Buffering**: Audio is captured and processed in rapid **0.5-second slices** for low latency, but is piped into a **3-second sliding window buffer** to form a highly-stable context. This allows Pyannote to extract fully-fledged voice embeddings.
- **Exponential Moving Average**: The main speaker's average energy is smoothed continuously to adapt to microphone distance changes over time.
- **Lightweight Inference**: Relies solely on Pyannote's `pyannote/embedding` wrapped gracefully in its own `Inference` api.

## Setup

1. **Install Dependencies**:
   ```bash
   # Make sure you have PyAudio system requirements (e.g. portaudio for mac)
   brew install portaudio 

   pip install -r requirements.txt
   pip install PyAudio
   ```

2. **Hugging Face Authentication**:
   The `pyannote/embedding` model is gated, which means you need to:
   - Accept conditions on the [Pyannote Hugging Face Model Page](https://huggingface.co/pyannote/embedding).
   - Login to the CLI with your HF token so the script can access it:
     ```bash
     huggingface-cli login
     ```
     *(Or pass the token using the `HF_TOKEN` environment variable).*

## Usage

Run the live microphone demo to test out the detection logic:
```bash
python live_demo.py
```

### Flow:
1. **Enrollment**: The system will prompt you and start recording 3 seconds of reference audio. Speak clearly into the microphone. It registers this initial audio's energy level and extracts its anchor acoustic footprint.
2. **Real-time Recognition**: The system will continually listen in 0.5s chunks. It checks the chunks against the primary energy threshold, stitches them to a rolling buffer, and compares the embedding similarity over time. The terminal will log output such as `🟢 [识别结果] 主说话人 正在讲话...` or `🔴 [识别结果] 安静 或 旁人声音`.
