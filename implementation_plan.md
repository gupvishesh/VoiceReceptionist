# Voice Receptionist — Implementation Plan

A real-time conversational voice receptionist that listens via microphone, understands intent, fills appointment slots through natural dialogue, and responds with synthesized speech. Runs in Docker (Ubuntu) with configurable GPU/CPU support.

---

## Architecture Evaluation & Recommendations

### Your Plan — What's Strong ✅

| Aspect | Verdict |
|---|---|
| **3-layer pipeline (STT → Brain → TTS)** | Clean separation of concerns; each layer can be swapped independently |
| **Orchestrator as central coordinator** | Correct — avoids spaghetti data flow |
| **Slot-filling dialog management** | Perfect for structured tasks like clinic reception |
| **Faster Whisper for STT** | Excellent — CTranslate2 backend is 4× faster than vanilla Whisper, built-in Silero VAD for pause detection |
| **Indic Parler TTS** | Good choice for Indian language support (23 languages, 69 voices) |

### Recommendations & Improvements 🔧

#### 1. NLU Model — DistilBERT vs Alternatives

> [!IMPORTANT]
> **DistilBERT is a solid starting point** — it's fast (~60M params), CPU-friendly, and fine-tunable. However, for joint intent-classification + slot-filling (NER), consider these alternatives:

| Model | Params | Pros | Cons | Recommendation |
|---|---|---|---|---|
| **DistilBERT** | 66M | Fast, CPU-friendly, well-documented | Slightly lower accuracy than newer models | ✅ **Good default for CPU mode** |
| **ModernBERT-base** | 139M | Rotary embeddings, faster inference, better downstream | Newer, less community fine-tuning examples | 🔶 Consider for GPU mode |
| **DeBERTa-v3-small** | 44M | Better accuracy than DistilBERT at similar size | Marginally slower | 🔶 Great compromise |
| **TinyBERT** | 14M | 13% of BERT size, 96% performance | Limited entity extraction quality | Only if extreme CPU constraints |

**My recommendation**: Start with **DistilBERT** for a working prototype. It gives you the best speed/accuracy trade-off for a structured domain like clinic reception where intents are limited (~10-15 intents). We can fine-tune it on your specific domain data later.

#### 2. TTS — Indic Parler Latency Warning

> [!WARNING]
> Indic Parler TTS can take **10-15 seconds per sentence** without optimization. We must implement:
> - **Streaming generation** (time-to-first-audio < 500ms on GPU)
> - **`torch.compile`** for inference speed-up
> - **Short sentence chunking** — break Generator output into short clauses before sending to TTS
> - **Fallback**: For CPU-only mode, consider using **pyttsx3** or **gTTS** as a lightweight fallback since Parler is GPU-heavy

#### 3. STT Chunking Strategy — Enhanced Approach

Your "pauses and punctuation" strategy is right. Here's the refined implementation:

```
Audio Stream → Silero VAD → Speech Segments → Faster Whisper → Text Chunks
                  ↓
         min_silence_duration_ms=500   (detect pauses)
         speech_pad_ms=200             (capture trailing words)
         max_speech_duration_s=15      (force chunk for long speech)
```

The VAD is already built into faster-whisper — no separate library needed.

#### 4. Brain Architecture — Enhanced Flow

```mermaid
graph TD
    A[🎤 STT - Faster Whisper] -->|text chunks| B[🧠 Orchestrator]
    B -->|raw text| C[📖 Interpreter - DistilBERT NLU]
    C -->|intent + entities| D[📋 Planner - Slot Manager]
    D -->|next action/question| E[✍️ Generator - Template + Style]
    E -->|response text| F[🔊 TTS - Indic Parler]
    
    D -->|slot status| B
    B -->|conversation state| D
    
    style A fill:#4CAF50,color:white
    style B fill:#2196F3,color:white
    style C fill:#FF9800,color:white
    style D fill:#9C27B0,color:white
    style E fill:#E91E63,color:white
    style F fill:#00BCD4,color:white
```

**Key additions to your original design:**
1. **Conversation Memory** in the Orchestrator — tracks full dialog history for context
2. **Confidence Thresholds** in Interpreter — if NLU confidence < 0.6, ask for clarification instead of guessing
3. **Generator uses templates + style adaptation** — not a full LLM (that would be overkill and slow for this structured task)

---

## User Review Required

> [!IMPORTANT]
> **Questions before I proceed:**
> 1. **What are the exact slots for your clinic receptionist?** I'll assume: `patient_name`, `is_correct_clinic` (confirmation), `reason_for_visit`, `preferred_date`, `preferred_time`, `doctor_preference`, `phone_number`. Please confirm or modify.
> 2. **Language**: Should the receptionist handle Hindi/English code-switching, or English-only for v1?
> 3. **Generator style**: You mentioned "conversational style of the user" — should the Generator mirror formal/informal tone, or always be professionally friendly?
> 4. **TTS CPU fallback**: On Mac (no GPU), Indic Parler will be very slow. Should I implement a pyttsx3/gTTS fallback for CPU mode, or are you okay with slower Parler inference?

---

## Proposed Changes

### Project Structure

```
Voice Receptionist/
├── docker-compose.yml          # GPU/CPU profiles
├── Dockerfile                  # Ubuntu 22.04 base
├── .env.example                # Configuration template
├── requirements.txt            # Python dependencies
├── src/
│   ├── __init__.py
│   ├── main.py                 # Entry point — starts pipeline
│   ├── config.py               # Env-based configuration
│   ├── stt/
│   │   ├── __init__.py
│   │   ├── microphone.py       # PyAudio mic capture
│   │   └── transcriber.py      # Faster Whisper + VAD chunking
│   ├── brain/
│   │   ├── __init__.py
│   │   ├── orchestrator.py     # Pipeline coordinator
│   │   ├── interpreter.py      # DistilBERT NLU (intent + entities)
│   │   ├── planner.py          # Slot filling + next-action logic
│   │   └── generator.py        # Response generation
│   ├── tts/
│   │   ├── __init__.py
│   │   └── speaker.py          # Indic Parler TTS + audio playback
│   └── utils/
│       ├── __init__.py
│       ├── audio.py            # Audio utilities
│       └── logging_config.py   # Structured logging
├── models/                     # Model cache directory (mounted volume)
├── data/
│   ├── intents.json            # Training data for NLU
│   └── slots_config.json       # Slot definitions
└── tests/
    ├── test_stt.py
    ├── test_interpreter.py
    ├── test_planner.py
    ├── test_generator.py
    └── test_integration.py
```

---

### Component: Configuration & Docker

#### [NEW] [.env.example](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/.env.example)
Environment variables controlling GPU/CPU mode, model sizes, VAD parameters, TTS voice selection, and logging level.

Key variables:
```env
USE_GPU=false                          # true for NVIDIA GPU, false for CPU
WHISPER_MODEL_SIZE=base                # tiny, base, small, medium, large-v3
WHISPER_DEVICE=cpu                     # auto-set from USE_GPU
WHISPER_COMPUTE_TYPE=int8              # int8 for CPU, float16 for GPU
NLU_MODEL=distilbert-base-uncased     # HuggingFace model ID
TTS_MODEL=ai4bharat/indic-parler-tts  # TTS model
TTS_VOICE=Meera                        # Speaker name
VAD_MIN_SILENCE_MS=500                 # Pause detection threshold
VAD_SPEECH_PAD_MS=200                  # Padding around speech
LOG_LEVEL=INFO
```

#### [NEW] [Dockerfile](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/Dockerfile)
Multi-stage Ubuntu 22.04 image:
- **Base stage**: Python 3.11, system audio libs (portaudio, libsndfile, ffmpeg)
- **GPU stage**: Extends base with CUDA 12.1 + cuDNN (FROM nvidia/cuda base)
- **CPU stage**: Extends base, installs CPU-only PyTorch
- Build-arg `TARGET=cpu|gpu` selects the stage

#### [NEW] [docker-compose.yml](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/docker-compose.yml)
Two profiles:
- `docker compose --profile cpu up` — CPU-only, no GPU runtime
- `docker compose --profile gpu up` — NVIDIA runtime, GPU passthrough
- Mounts `./models` for model cache persistence across rebuilds
- Passes through audio devices for mic/speaker access

---

### Component: STT (Speech-to-Text)

#### [NEW] [microphone.py](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/src/stt/microphone.py)
- Uses **PyAudio** to open a continuous mic stream (16kHz, mono, 16-bit)
- Runs in a dedicated thread, pushes raw audio frames into a `queue.Queue`
- Graceful shutdown on stop signal

#### [NEW] [transcriber.py](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/src/stt/transcriber.py)
- Loads `WhisperModel` with device/compute-type from config
- Consumes audio frames from the microphone queue
- Uses **built-in Silero VAD** (`vad_filter=True`) with configurable parameters:
  - `min_silence_duration_ms` — detects pauses (chunking boundary)
  - `speech_pad_ms` — avoids clipping trailing words
  - `max_speech_duration_s` — force-chunks long monologues
- Emits text chunks via a callback / async queue to the Orchestrator
- Logs every transcribed chunk to console in real-time

---

### Component: Brain

#### [NEW] [orchestrator.py](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/src/brain/orchestrator.py)
- **Main event loop**: receives text chunks from STT, orchestrates the pipeline
- Maintains **conversation history** (list of turns with role, text, timestamp)
- Flow: `text → Interpreter → Planner → Generator → TTS`
- Handles edge cases: empty input, low-confidence NLU, all slots filled (end conversation)
- Exposes `process_chunk(text: str) → str` as the core method

#### [NEW] [interpreter.py](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/src/brain/interpreter.py)
- Loads **DistilBERT** from HuggingFace Transformers
- Two tasks via fine-tuned heads:
  1. **Intent Classification** — sequence classification (greeting, identify_self, state_reason, provide_date, provide_time, confirm, deny, ask_question, farewell)
  2. **Entity Extraction** — token classification / NER (PERSON, DATE, TIME, REASON, PHONE)
- For v1 (before fine-tuning): uses **zero-shot classification** pipeline with candidate labels + **spaCy NER** for entity extraction as a practical bootstrap
- Returns: `NLUResult(intent: str, confidence: float, entities: Dict[str, str])`

#### [NEW] [planner.py](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/src/brain/planner.py)
- Defines the **slot schema** loaded from `data/slots_config.json`:
  ```json
  {
    "patient_name": {"required": true, "filled": false, "value": null},
    "reason_for_visit": {"required": true, "filled": false, "value": null},
    "preferred_date": {"required": true, "filled": false, "value": null},
    "preferred_time": {"required": false, "filled": false, "value": null},
    "doctor_preference": {"required": false, "filled": false, "value": null},
    "phone_number": {"required": true, "filled": false, "value": null}
  }
  ```
- `update_slots(entities)` — fills slots from extracted entities
- `get_next_action()` — returns the next question topic based on:
  1. Priority order of required unfilled slots
  2. Current conversation stage (greeting → info gathering → confirmation → farewell)
- `is_complete()` — returns true when all required slots are filled
- Tracks conversation **stage**: `GREETING → GATHERING → CONFIRMING → FAREWELL`

#### [NEW] [generator.py](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/src/brain/generator.py)
- Takes `(next_action, slot_state, conversation_history)` as input
- Uses **template-based generation** with dynamic slot insertion:
  ```python
  TEMPLATES = {
      "ask_reason": [
          "What can I help you with today, {patient_name}?",
          "How may I assist you today, {patient_name}?",
      ],
      "ask_date": [
          "When would you like to come in?",
          "What date works best for you?",
      ],
      ...
  }
  ```
- Randomly selects from template variants for natural variation
- Adapts formality based on detected user style (simple heuristic: sentence length, greetings used)
- Returns the final response string

---

### Component: TTS (Text-to-Speech)

#### [NEW] [speaker.py](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/src/tts/speaker.py)
- **GPU mode**: Loads `ai4bharat/indic-parler-tts` with `torch.compile` optimization
  - Uses streaming generation for low latency
  - Voice description prompt: configurable via env
- **CPU fallback**: Uses `pyttsx3` (offline, zero-latency, lower quality) when `USE_GPU=false`
- Plays audio via **sounddevice** (cross-platform, simpler than PyAudio for output)
- Exposes `speak(text: str)` — blocks until audio finishes playing

---

### Component: Utilities

#### [NEW] [config.py](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/src/config.py)
- Reads all env vars with sensible defaults
- Provides a `Config` dataclass used by all modules
- Auto-detects device: if `USE_GPU=true` and CUDA available → `cuda`, else `cpu`
- Validates configuration on startup

#### [NEW] [logging_config.py](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/src/utils/logging_config.py)
- Structured logging with component tags (`[STT]`, `[BRAIN]`, `[TTS]`)
- Color-coded console output
- Configurable log level via env

#### [NEW] [main.py](file:///Users/visheshgupta/Desktop/Voice%20Receptionist/src/main.py)
- Entry point: initializes all components, wires the pipeline
- Starts the microphone listener in a background thread
- Runs the orchestrator event loop
- Graceful shutdown on SIGINT/SIGTERM

---

## Data Flow — Full Example

```
User speaks: "Hi I am Vishesh, is this Rajesh Clinic?"
                    │
                    ▼
┌─────────────────────────────────────────┐
│  STT (Faster Whisper + VAD)             │
│  Detects pause → chunks:                │
│    chunk_1: "Hi I am Vishesh"           │
│    chunk_2: "is this Rajesh Clinic"     │
└──────────────┬──────────────────────────┘
               │ (text chunks queued)
               ▼
┌─────────────────────────────────────────┐
│  Orchestrator                           │
│  Buffers chunks → combines into turn    │
│  Sends to Interpreter                   │
└──────────────┬──────────────────────────┘
               ▼
┌─────────────────────────────────────────┐
│  Interpreter (DistilBERT NLU)           │
│  Intent: "identify_self" (0.87)         │
│  Entities: {PERSON: "Vishesh"}          │
└──────────────┬──────────────────────────┘
               ▼
┌─────────────────────────────────────────┐
│  Planner                                │
│  Fills: patient_name = "Vishesh"        │
│  Next: ask_reason (greeting + reason)   │
│  Stage: GREETING → GATHERING            │
└──────────────┬──────────────────────────┘
               ▼
┌─────────────────────────────────────────┐
│  Generator                              │
│  Template: greeting + ask_reason        │
│  Output: "Hi Vishesh! Yes, this is      │
│   Rajesh Clinic. What can I help you    │
│   with today?"                          │
└──────────────┬──────────────────────────┘
               ▼
┌─────────────────────────────────────────┐
│  TTS (Indic Parler / pyttsx3)           │
│  Converts to speech → plays on speaker  │
└─────────────────────────────────────────┘
```

---

## Verification Plan

### Automated Tests

All tests run inside the Docker container:

```bash
# Build for CPU testing
docker compose --profile cpu build
docker compose --profile cpu run app pytest tests/ -v
```

| Test File | What It Verifies | Command |
|---|---|---|
| `tests/test_interpreter.py` | Intent classification accuracy on sample inputs; entity extraction for names, dates, times | `pytest tests/test_interpreter.py -v` |
| `tests/test_planner.py` | Slot filling logic, stage transitions, next-action priority | `pytest tests/test_planner.py -v` |
| `tests/test_generator.py` | Template selection, slot interpolation, output format | `pytest tests/test_generator.py -v` |
| `tests/test_integration.py` | Full pipeline: text input → orchestrator → response text (no audio) | `pytest tests/test_integration.py -v` |

> [!NOTE]
> STT and TTS are hardware-dependent (mic/speaker). These are tested via manual verification below.

### Manual Verification

1. **STT Mic Test** — Run the app, speak into the mic, verify transcribed text appears in logs with correct chunking at pauses
2. **Full Conversation Test** — Walk through the clinic reception flow end-to-end:
   - Say your name → verify name slot fills
   - State reason → verify reason slot fills  
   - Provide date/time → verify booking slots fill
   - Verify the system asks for missing info and confirms when all slots are filled
3. **Docker CPU Build** — `docker compose --profile cpu up --build` on Mac → verify it runs without GPU
4. **Docker GPU Build** — `docker compose --profile gpu up --build` on a machine with NVIDIA GPU → verify CUDA is detected

> [!TIP]
> For manual testing without a microphone (e.g., in Docker), I'll add a `--text-mode` flag that reads from stdin instead of the mic.
