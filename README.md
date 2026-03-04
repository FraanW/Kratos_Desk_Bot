# Kratos Desk (Voice Journal Agent)

Kratos Desk is a powerful, character-driven neural voice journal agent designed for mental resilience and personal growth. It features high-fidelity voice cloning (XTTS v2), real-time STT (Whisper), and a "Wise Mentor" personality powered by Llama 3.1.

<img width="2752" height="1536" alt="Gemini_Generated_Image_4x4xyj4x4xyj4x4x" src="https://github.com/user-attachments/assets/fcbda66c-213b-4ed7-a677-917d20d57a1b" />


## 🚀 Key Features
- **Neural Voice Engine**: High-fidelity speaker-cloned voice using Coqui XTTS v2 by any provided >6s voice sample.
- **Wake-Word Activation**: Passive listening mode activated by "Kratos".
- **Half-Duplex Flow**: Strict sequential conversation (Listen -> Process -> Speak) for crystal clear interaction.
- **Memory Retention**: Uses a RAG (Retrieval-Augmented Generation) pipeline with SQLite and FAISS to remember past conversations.
- **Real-time Interruption**: Instant cutoff when "Stop" or "Wait" is detected.

https://github.com/user-attachments/assets/092ab3d8-68f5-4f45-844f-7a67b51adaed


---


## 💻 System Requirements

### Suggested Hardware
- **GPU**: NVIDIA RTX 3060 / 4050 or higher (8GB+ VRAM highly recommended).
- **RAM**: 16GB+.
- **Storage**: ~10GB for models (Whisper, XTTS, Llama 3.1).
- **OS**: Windows 10/11 (for optimized CUDA support).

### Software Pre-requisites
- **Python**: 3.10 or 3.11.
- **CUDA**: 12.1+ (with matching cuDNN 9 libraries).
- **Ollama**: Installed and running locally.

---

## 🛠️ Local Installation

### 1. External Dependencies
Ensure **Ollama** is installed and the model is downloaded:
```powershell
ollama pull llama3.1
```

### 2. Environment Setup
Create a virtual environment and install dependencies:
```powershell
python -m venv kratos_env
.\kratos_env\Scripts\activate
pip install -r requirements.txt
```

### 3. Voice Sample
Place a 10-15 second clean `.wav` sample of the target voice in the root directory. Update `app/config.py` or your `.env` to point to it:
```python
SPEAKER_WAV="D:/Kratos_Desk/kratos_15s_sample.wav"
```

### 4. CUDA Setup (Windows)
The system is optimized for cuDNN 9. Ensure `nvidia-cudnn-cu12` and `nvidia-cublas-cu12` are installed (handled by `requirements.txt`).

---

## 🏃 Running Kratos

Start the application:
```powershell
.\kratos_env\Scripts\python.exe app/main.py
```

### Modes of Operation:
1. **Wake Mode**: Kratos listens silently until he hears "Kratos".
2. **Active Mode**: He will process your request, search his memory, and speak.
3. **Journaling**: Include keywords like "record this" or "journal" to save entries specifically to the long-term memory.

---

## 🛠️ Troubleshooting
- **Missing DLLs (Error 127)**: Ensure you have initialized the paths correctly in `app/main.py`. The app is designed to look for cuDNN 9 symbols in the `nvidia` python packages.
- **Audio Overlap**: The system uses a sequential queue worker. If audio cuts off, ensure your speaker sample rate is supported by `sounddevice`.

---
*Death can have me, when it earns me.     - Kratos*




