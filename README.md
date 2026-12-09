# AI-Based Group Discussion Analysis and Candidate Ranking Dashboard

A final-year engineering project that automates **Group Discussion (GD) evaluation and candidate ranking** using **speaker diarization**, **speech-to-text transcription**, **acoustic & temporal vocal analysis**, and **NLP/LLM-based content evaluation**, surfaced through interactive **Streamlit** dashboards.

---

## Project Structure

```text
GD-Evaluation-Submission/
├── Audio Module/                   # Acoustic, temporal & ML-based vocal scoring
│   ├── app.py                      # Streamlit dashboard for Audio evaluation & ranking
│   ├── pipeline.py                 # End-to-end audio feature extraction & scoring
│   ├── acoustic_extractor.py       # Pitch (Praat/Parselmouth), energy, MFCC & pause features
│   ├── temporal_extractor.py       # Turn-taking, speaking time & interruption dynamics
│   ├── evaluator.py                # Model inference & candidate scoring
│   ├── train.py                    # Model training script
│   ├── models/                     # Trained PyTorch & scikit-learn models
│   └── notebooks/                  # Training notebooks (PyTorch & Multi-Task ElasticNet)
├── Text Module/                    # Diarization, ASR, NLP & LLM rubric evaluation
│   ├── app.py                      # Streamlit dashboard for Text evaluation & ranking
│   ├── version_1.py                # Pyannote speaker diarization + Whisper alignment
│   ├── speaker_wise.py             # Speaker-wise transcript aggregation
│   ├── speaker_names.py            # Speaker labeling utilities
│   ├── text_feature_extraction.py  # Embeddings (all-MiniLM-L6-v2) & lexical richness
│   ├── text_evaluation.py          # Rubric-based LLM evaluation (Ollama)
│   └── pipeline.py                 # End-to-end text pipeline
├── pyproject.toml                  # Project metadata & dependencies (uv)
├── requirements.txt                # Pip requirements
├── uv.lock                         # Locked dependency versions
├── .env.example                    # Environment variable template
└── .gitignore                      # Excludes .env, .venv, raw audio & run records
```

---

## Key Features

- **Speaker Diarization & Transcription:** Uses `pyannote.audio` and `openai-whisper` to separate speakers and align transcripts.
- **Audio & Paralinguistic Analysis:** Extracts pitch, energy, pauses, MFCCs, speaking duration, and interruption dynamics using `librosa` and `praat-parselmouth`, scored via trained PyTorch and ElasticNet models.
- **Text & Rubric Evaluation:** Computes semantic relevance (`sentence-transformers/all-MiniLM-L6-v2`), lexical richness, and weighted rubric scores (`participation`, `communication`, `leadership`, `analytical_skill`, `quantitative_knowledge`, `topic_relevance`) via a local Ollama LLM (`qwen3.5:9b` by default).
- **Interactive Dashboards:** Separate Streamlit UIs in `Audio Module/app.py` and `Text Module/app.py` for analyzing GD sessions and ranking candidates.

---

## Setup & Installation

### 1. Prerequisites
- Python **3.10+**
- [FFmpeg](https://ffmpeg.org/) installed and available on `PATH` (required by Whisper / audio processing)
- [Ollama](https://ollama.com/) running locally with `qwen3.5:9b` pulled (for the Text Module LLM evaluation):
  ```bash
  ollama pull qwen3.5:9b
  ```
- A Hugging Face account & token with access to `pyannote.audio` gated models.

### 2. Install Dependencies

Using **uv** (recommended):
```bash
uv sync
```

Or using **pip**:
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your Hugging Face token:
```bash
cp .env.example .env
```

Edit `.env`:
```env
HF_TOKEN=your_huggingface_token_here
WHISPER_MODEL=large-v3
WHISPER_LANGUAGE=en
```

---

## Running the Dashboards

**Audio Module Dashboard:**
```bash
streamlit run "Audio Module/app.py"
```

**Text Module Dashboard:**
```bash
streamlit run "Text Module/app.py"
```

---

## Note on Audio Datasets

Raw group discussion recordings (`Audio Module/audio/` and `Text Module/audio/`) and per-session output records are excluded via `.gitignore` due to GitHub file-size limits. Place your `.mp3` / `.wav` GD recordings into the respective `audio/` folders locally before running the pipelines.
