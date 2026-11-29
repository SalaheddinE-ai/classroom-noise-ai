<div align="center">

# Classroom-Noise-AI

**Real-time classroom noise monitoring with privacy-aware speaker identification**

![Version](https://img.shields.io/badge/version-2.1.1-blue)
![Python](https://img.shields.io/badge/python-3.10--3.12-3776AB?logo=python&logoColor=white)
![Backend](https://img.shields.io/badge/backend-FastAPI-009688?logo=fastapi&logoColor=white)
![Dashboard](https://img.shields.io/badge/dashboard-Next.js-000000?logo=nextdotjs&logoColor=white)
![Node](https://img.shields.io/badge/node-20%20%7C%2022%20LTS-5FA04E?logo=nodedotjs&logoColor=white)
![Inference](https://img.shields.io/badge/inference-100%25%20local-success)

[Overview](#1-overview) · [Quick Start](#3-quick-start) · [Running](#8-running-the-project) · [API](#12-api-reference) · [Privacy](#13-privacy-and-data-protection) · [Research](#16-research-background)

</div>

---

## Table of Contents

1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Quick Start](#3-quick-start)
4. [Optional Components](#4-optional-components)
5. [GPU Setup (Windows 11, NVIDIA RTX 4060)](#5-gpu-setup-windows-11-nvidia-rtx-4060)
6. [Configuration](#6-configuration)
7. [Database Migration](#7-database-migration)
8. [Running the Project](#8-running-the-project)
9. [How Identification Works](#9-how-identification-works)
10. [Overlapping Speech](#10-overlapping-speech)
11. [Evaluation](#11-evaluation)
12. [API Reference](#12-api-reference)
13. [Privacy and Data Protection](#13-privacy-and-data-protection)
14. [Troubleshooting](#14-troubleshooting)
15. [Tests](#15-tests)
16. [Research Background](#16-research-background)

---

## 1. Overview

Classroom-Noise-AI detects disruptive speech in a classroom, estimates **who** is speaking, groups detections into events and issues a local spoken warning, while keeping all audio processing on the local machine.

**Pipeline**

```
Silero VAD + loudness gate → overlap detection → ECAPA-TDNN embeddings
→ cosine matching against enrolled students → temporal tracking
→ grouped events → cooldowns → local TTS warning
```

**Stack:** FastAPI · Next.js · SQLite · SpeechBrain · Silero VAD

> [!IMPORTANT]
> Speaker recognition provides **estimates, not proof of identity**. A similarity score is the cosine similarity between two voice embeddings. It is **not** a probability or a confidence percentage.

### Key features

| Feature | Description |
|---|---|
| Voice activity detection | Silero VAD, with a supplementary dB gate |
| Speaker identification | ECAPA-TDNN embeddings, cosine matching with an acceptance threshold and a runner-up margin |
| Overlap handling | `sepformer`, `pyannote_slots` and `mixture_embedding` modes, selected automatically by `auto` |
| Temporal tracking | Identities move from *tentative* to *confirmed* as evidence accumulates |
| Event aggregation | Grouped events, global and per-speaker cooldowns, local TTS |
| Web dashboard | In-browser voice enrollment, live monitor, grouped alerts, analytics with CSV export, settings |
| Privacy by design | Local inference, no raw audio retention by default, full deletion on request |

---

## 2. Architecture

The diagram shows the complete V2.1 flow: audio capture, overlap detection, speaker identification, temporal tracking and alerting.

![Classroom-Noise-AI V2.1 architecture](Architecture%20Classroom-Noise-AI%20V2.1%20en%20fran%C3%A7ais.png)

### Repository layout

| Path | Content |
|---|---|
| `api/` | FastAPI backend (REST + WebSocket) |
| `web/` | Next.js dashboard |
| `database/` | SQLite models and migrations |
| `evaluation/` | Evaluation workflow on labelled recordings |
| `scripts/` | Utilities (`check_gpu.py`, …) |
| `docs/` | Privacy and consent documentation |
| `tests/` | Unit tests (heavy models mocked) |
| `main.py` | Command-line entry point (`devices`, `init-db`, `all`, `ui-legacy`) |

---

## 3. Quick Start

**Requirements:** Python **3.10–3.12**, Node.js **20 or 22 LTS** (for the dashboard), a microphone.

**Windows (cmd)**

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS**

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> [!TIP]
> On Linux, PyAudio requires PortAudio: `sudo apt install portaudio19-dev`.
> If PyAudio fails to build, remove it from `requirements.txt`; the default audio backend is `sounddevice`.

---

## 4. Optional Components

Nothing heavy is installed or loaded by default.

```bash
pip install -r requirements-optional.txt   # pyannote, Piper, Kokoro
```

| Component | Enables | Requires | Setting |
|---|---|---|---|
| pyannote segmentation | `pyannote_slots` overlap mode (who is active when) | Hugging Face token and accepted model terms | `HF_TOKEN`, `CNAI_OSD_BACKEND` |
| SepFormer (SpeechBrain, already a dependency) | `sepformer` overlap mode (isolated audio per voice) | Model download; GPU recommended | `CNAI_SEPARATION_ENABLED=true` |
| Piper / Kokoro | Fully offline TTS | Voice `.onnx` file / `espeak-ng` | `CNAI_TTS_BACKEND` |

Without these components, the lightweight `mixture_embedding` fallback is used.

> [!WARNING]
> Model licences (pyannote, SpeechBrain checkpoints, Kokoro, Piper voices) are the user's responsibility. Review them before any institutional deployment.

---

## 5. GPU Setup (Windows 11, NVIDIA RTX 4060)

If `torch.cuda.is_available()` returns `False`, a **CPU-only PyTorch** build is almost certainly installed. This is the default PyPI wheel on Windows, and `pip install -r requirements.txt` or a SpeechBrain / Silero VAD install can reinstall it.

In PowerShell, inside the activated `.venv`:

```powershell
nvidia-smi                                   # the driver must list the RTX 4060
pip uninstall -y torch torchaudio torchvision
pip cache purge
pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cu126
python scripts/check_gpu.py                  # must print cuda_available = True
```

- The CUDA toolkit is **not** required: the wheel bundles the runtime. Only a recent NVIDIA driver is needed.
- Always install `torch` and `torchaudio` together, from the same index.
- If `torch.__version__` ends in `+cpu` after installing the other requirements, repeat the `cu126` command with `--force-reinstall`.
- `GET /status` → `compute` reports the device actually in use.
- A ready-made profile is provided in `.env.rtx4060.example`.

---

## 6. Configuration

```bash
copy .env.example .env        # Windows
cp .env.example .env          # Linux / macOS

python main.py devices        # list microphone and speaker indices
```

`.env.example` documents **every** setting (prefix `CNAI_`) with its default value and a one-line explanation. Values are validated at start-up; invalid values are rejected.

| Group | Main settings |
|---|---|
| Thresholds | `CNAI_SPEAKER_MATCH_THRESHOLD`, `CNAI_MIN_MATCH_MARGIN` |
| Temporal tracking | `CNAI_TRACKER_*` |
| Overlap | `CNAI_OVERLAP_MODE`, `CNAI_OVERLAP_SENSITIVITY`, `CNAI_MAX_SIMULTANEOUS_SPEAKERS` |
| Warnings | `CNAI_COOLDOWN_SECONDS`, `CNAI_SPEAKER_COOLDOWN_SECONDS`, `CNAI_WARNING_*`, `CNAI_TTS_ANNOUNCE_NAMES` |
| Enrollment | `CNAI_ENROLLMENT_*`, `CNAI_MIN_VOICE_SAMPLES` |
| Privacy | `CNAI_STORE_ENROLLMENT_AUDIO`, `CNAI_RAW_AUDIO_RETENTION_SECONDS` |

> [!IMPORTANT]
> **Thresholds are not universal.** `0.75` is only a starting point. Measure FAR/FRR on your own consented recordings ([section 11](#11-evaluation)) before relying on it.

---

## 7. Database Migration

```bash
python main.py init-db        # equivalent: python -m database.db_session
```

Creates missing tables and **adds missing columns** (nullable, forward-only) to databases created by earlier versions. Existing students, voice profiles and logs remain valid. The API also runs this migration at start-up.

---

## 8. Running the Project

### Backend and dashboard

```bash
# Terminal 1 — backend (API docs: http://127.0.0.1:8000/docs)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — dashboard (http://localhost:3000)
cd web
copy .env.example .env.local     # Windows (cp on Linux / macOS)
npm install
npm run dev
```

Or start both at once (runs `npm install` on first launch):

```bash
python main.py all
```

`NEXT_PUBLIC_API_URL` in `web/.env.local` sets the backend address **as seen from the browser**.

> [!NOTE]
> The browser records the microphone itself and sends a mono WAV to the backend. Browsers only allow microphone access on `localhost` or over HTTPS.

### Dashboard pages

| Page | Content |
|---|---|
| **Student Registration** | Profiles, several voice samples per student (browser recording or file upload), *Test my voice* |
| **Live Monitor** | Noise gauge, WebSocket status, microphone waveform, speaker timeline, latency |
| **Recent Alerts** | Grouped, expandable events |
| **Analytics and Logs** | Historical analysis, CSV export |
| **Settings** | Runtime configuration |

### Front-end checks

```bash
cd web
npm run typecheck
npm run build
```

### Legacy Streamlit dashboard

The previous Streamlit interface is still available:

```bash
pip install -r requirements-legacy-ui.txt
python main.py ui-legacy
```

---

## 9. How Identification Works

```
capture → validation → dB gate (supplementary) → Silero VAD segments → overlap detection
        → embeddings → matching → temporal tracking → event aggregation → API / WebSocket → dashboard
```

### Enrollment

Each sample is checked for duration, level, clipping and dynamic range, and rejected with an explicit reason if unusable. Accepted samples receive a quality weight. A student's profile is the quality-weighted, normalised centroid of the latest `CNAI_SAMPLES_PER_STUDENT` samples, so a single poor recording cannot dominate it.

A new sample that does not resemble the student, or that matches *another* student, is refused unless `force=true`.

### Matching

- Cosine similarity is computed against every enrolled profile.
- A match is accepted only if it exceeds `CNAI_SPEAKER_MATCH_THRESHOLD` **and** beats the runner-up by at least `CNAI_MIN_MATCH_MARGIN`.
- A student is never assigned to two streams within the same window.
- Otherwise the result is `Unknown Speaker`, with a `rejection_reason`.
- Segments shorter than `CNAI_MIN_IDENTIFY_SECONDS` are not identified.

### Temporal tracking

An identity stays **tentative** until enough distinct speech and agreeing observations accumulate (`CNAI_TRACKER_CONFIRM_SECONDS` / `CNAI_TRACKER_CONFIRM_HITS`); it then becomes **confirmed**. Evidence from mixed audio can never confirm an identity. Tracking is causal: only past observations are used.

### Events and warnings

Consecutive detections within `CNAI_EVENT_MERGE_GAP_SECONDS` form a single event with stable speaker ids. A global cooldown, a per-speaker cooldown, a warning grace period and a minimum gap between warnings prevent repeated TTS announcements.

---

## 10. Overlapping Speech

Three distinct capabilities are involved and should not be confused:

| Capability | Question answered | Provided by |
|---|---|---|
| Speaker **identification** | *Who* is this voice? | ECAPA-TDNN + cosine matching |
| **Diarization / overlap detection** | *When* does each speaker talk? Are several active at once? | pyannote segmentation, or embedding dispersion (fallback) |
| Source **separation** | What is the *audio* of each speaker? | SepFormer (optional) |

> [!NOTE]
> ECAPA-TDNN is an embedding model: **it does not separate overlapping voices.**

### Overlap modes (`CNAI_OVERLAP_MODE`)

| Mode | Output | Limitations |
|---|---|---|
| `sepformer` | One estimated waveform per source, each embedded and matched (`signal_type=separated`) | Separation is an estimate; fixed number of sources (2 for the default model); artefacts can create or merge speakers; high CPU cost |
| `pyannote_slots` | Per-speaker activity and overlap timestamps; identity taken from regions where the speaker is alone (`masked_mixture`) | A mask on mixed audio is **not** isolated speech; speakers who never talk alone remain Unknown |
| `mixture_embedding` | Fallback: names a student only if they dominate an analysis window | Approximate; cannot confirm identities; overlap duration may be `null` |
| `auto` *(default)* | Best available mode among the above | Depends on installed components |

The dashboard labels each waveform accordingly: *separated audio*, *mixed microphone signal during this speaker's activity (not isolated audio)*, or timeline only.

The system does **not** claim to identify every speaker in arbitrary overlapping speech. When evidence is insufficient, the speaker remains `Unknown Speaker`.

---

## 11. Evaluation

Evaluation uses **real recordings only**.

```bash
python -m evaluation.run_eval --manifest evaluation/manifest.json --out results.json
```

The workflow runs the actual models on **your** labelled, consented recordings (manifest format described in the module docstring) and reports:

| Area | Metrics |
|---|---|
| Identification | Accuracy, FAR / FRR, threshold sweep, unknown-speaker rejection |
| Overlap | Precision / recall / F1, DER, overlap attribution |
| Events | Event duplication |
| Performance | Median and p95 latency, real-time factor |

> [!NOTE]
> No benchmark results are shipped or claimed in this repository. The `tests/` suite exercises the metric *code* with synthetic values only.

**Principle.** Evaluate each module separately, on consented recordings representative of the target environment. Do not lower identification thresholds solely to reduce `Unknown Speaker` results: doing so increases false identifications.

---

## 12. API Reference

Interactive documentation: `http://127.0.0.1:8000/docs`

### Endpoints

| Area | Endpoints |
|---|---|
| System | `GET /health` · `GET /status` · `GET /devices` · `WS /ws/stream` |
| Monitoring | `POST /monitor/start` · `POST /monitor/stop` |
| Students | `GET /students` · `GET` / `PATCH` / `DELETE /students/{id}` |
| Registration | `POST /students/register` — multipart: `name`, `age`, `student_code`, `audio`; optional: `notes`, `group_name`, `allow_duplicate_name`, `force` |
| Voice samples | `POST /students/{id}/voice` · `DELETE /students/{id}/voice/{sample_id}` · `GET /students/{id}/voice/{sample_id}/audio` *(only when enrollment audio is stored)* |
| Events | `GET /events` · `GET /events/{event_id}` · `GET /live/visualization` |
| Logs and settings | `GET /logs?start=&end=&event_type=GROUP` · `GET` / `PUT /settings` |

### Event schema (version 2.1, additive)

Legacy keys (`event_type`, `epoch`, `student`, `match_score`, `db`, `spoken`, …) are preserved for backward compatibility. Version 2.1 adds:

| Key | Description |
|---|---|
| `schema_version`, `event_id` | Schema version and unique event identifier |
| `started_at`, `ended_at`, `duration_ms` | ISO-8601 timestamps with UTC offset; duration in milliseconds |
| `speakers[]` | Per speaker: `similarity_score`, `runner_up_similarity`, `decision_status` (`confirmed` / `tentative` / `unknown`), `rejection_reason`, `signal_type` |
| `estimated_active_speaker_count`, `unknown_speaker_count` | Speaker counts |
| `overlap_duration_ms` | Overlap duration |
| `detection_method`, `identification_method` | Methods used |
| `warning_triggered`, `processing_latency_ms`, `metadata` | Warning state, latency, additional data |

> [!NOTE]
> An unavailable measurement is reported as `null`, never as a fabricated `0`.

---

## 13. Privacy and Data Protection

Classroom voices, particularly those of minors, are sensitive personal data. **Speaker embeddings are biometric data as well.**

- **Local processing.** All inference runs on the local machine; no audio leaves it. The online Edge-TTS fallback transmits only the warning text. Use Piper or Kokoro for fully offline operation.
- **No raw audio retention.** Classroom audio is not stored (`CNAI_RAW_AUDIO_RETENTION_SECONDS=0`).
- **Minimal enrollment data.** Enrollment WAVs are **not** kept by default (`CNAI_STORE_ENROLLMENT_AUDIO=false`); only the embedding is stored.
- **Right to erasure.** Deleting a student removes the profile, all samples, embeddings and recordings, and anonymises the student in stored events. Individual samples can also be deleted.
- **Input hardening.** Uploads are checked for size and format; file access is confined to the data directory.
- **Discreet warnings.** Spoken warnings can omit names (`CNAI_TTS_ANNOUNCE_NAMES=false`).

> [!WARNING]
> The API has **no authentication**. Keep it bound to `127.0.0.1` (default) or place it behind your own access control.

> [!IMPORTANT]
> Local storage alone does not make a deployment compliant. The responsible institution must review it. See [`docs/privacy-and-consent.md`](docs/privacy-and-consent.md) for the checklist: consent, institutional authorisation, retention, access control and Moroccan Law 09-08.

---

## 14. Troubleshooting

| Problem | Solution |
|---|---|
| SpeechBrain symlink error on Windows | Enable Developer Mode, or run the first start as administrator |
| `torchaudio` / `speechbrain` import errors | Install matching `torch` and `torchaudio` versions together |
| `cuda_available = False` | See [GPU Setup](#5-gpu-setup-windows-11-nvidia-rtx-4060) |
| Many `Unknown Speaker` results | Enroll 2–3 samples per student in the real room, inspect `rejection_reason`, then tune the threshold with the [evaluation workflow](#11-evaluation) rather than by guesswork |
| Source separation unavailable | The dashboard displays the reason; monitoring continues with the fallback mode |
| Microphone not detected in the dashboard | Open the dashboard on `localhost` or over HTTPS, and allow microphone access in the browser |
| Dashboard cannot reach the backend | Check `NEXT_PUBLIC_API_URL` in `web/.env.local` |
| Microphone diagnostic | `python check_mic.py [device_index]` |

---

## 15. Tests

```bash
pip install pytest
python -m pytest tests -v
```

Heavy models are mocked. Tests that require real `torch`, `soundfile`, `plotly` or `silero` are skipped automatically when those packages are unavailable.

---

## 16. Research Background

This section maps each component to the research and resources behind it. A reference provides scientific background; it does **not** imply that the paper's complete method is implemented here.

### Reference map

| Module | Resource | Role in this project | Type |
|---|---|---|---|
| Audio capture and VAD | [Silero VAD](https://github.com/snakers4/silero-vad) | Speech detection, segmentation, timestamps, streaming inference | Implementation |
| Diarization and overlap | [pyannote.audio (2019)](https://arxiv.org/abs/1911.01255) · [code](https://github.com/pyannote/pyannote-audio) | Speaker segmentation, speaker changes, overlap detection (optional mode) | Paper |
| Diarization and overlap | [EEND-EDA (2021)](https://arxiv.org/abs/2106.10654) | Background on end-to-end diarization — **not integrated** | Paper |
| Speaker identification | [ECAPA-TDNN (2020)](https://arxiv.org/abs/2005.07143) · [SpeechBrain model](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Speaker embeddings compared with student profiles by cosine similarity | Paper and model |
| Speaker identification | [VoxCeleb (2017)](https://arxiv.org/abs/1706.08612) · [dataset](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/) | Context on recording variability and noise | Dataset paper |
| Speech separation | [SepFormer (2020)](https://arxiv.org/abs/2010.13154) · [SpeechBrain model](https://huggingface.co/speechbrain/sepformer-wsj02mix) | Optional `sepformer` mode: one waveform per source before matching | Paper and model |
| Evaluation | [pyannote.metrics (2017)](https://github.com/pyannote/pyannote-metrics) · [docs](https://pyannote.github.io/pyannote-metrics/) | DER, false alarms, missed speech, speaker confusion | Toolkit |

### Notes per component

- **Silero VAD** — chunk processing, sample-rate requirements, speech thresholds and latency.
- **pyannote.audio** — overlap handling is optional and requires the model setup and accepted model terms.
- **ECAPA-TDNN** — channel attention and temporal statistics for speaker verification. The similarity score is not a probability; acceptance also depends on the threshold, runner-up margin, segment quality and temporal tracking.
- **VoxCeleb** — effects of recording conditions, background noise and capture devices.
- **SepFormer** — transformer-based separation modelling short- and long-term dependencies. Separated waveforms are estimates; artefacts can reduce identification accuracy. The default model assumes a fixed number of sources.
- **pyannote.metrics** — DER and reproducible error analysis. This project additionally reports identification accuracy, FAR/FRR, unknown rejection, overlap P/R/F1, event duplication, latency and real-time factor.

### Suggested reading order

1. **Silero VAD** — validate audio capture and speech segmentation.
2. **ECAPA-TDNN** — understand embeddings and cosine matching; the starting point when investigating `Unknown Speaker` results.
3. **pyannote.audio** — diarization and overlap detection.
4. **VoxCeleb** — speaker-recognition data and recording variability.
5. **SepFormer** — optional source separation for simultaneous speech.
6. **pyannote.metrics** — evaluation design and error analysis before tuning thresholds.

---

## Responsible Use

Voice recordings and speaker embeddings are sensitive biometric data, particularly in classrooms involving minors. Before any deployment: obtain informed consent and institutional authorisation, minimise retention, restrict access, and follow the [privacy and consent checklist](docs/privacy-and-consent.md) together with applicable local regulations.