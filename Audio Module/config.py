from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioModuleConfig:
    # Directory paths
    BASE_DIR: Path = Path(__file__).parent.resolve()
    AUDIO_ARCHIVE_DIR: Path = BASE_DIR / "audio"
    OUTPUT_DIR: Path = BASE_DIR / "output"
    RECORDS_DIR: Path = OUTPUT_DIR / "records"
    MASTER_CSV_PATH: Path = OUTPUT_DIR / "audio_features.csv"

    # Audio Normalization Settings
    SAMPLE_RATE: int = 16000
    CHANNELS: int = 1  # Mono

    # Praat / Parselmouth Pitch Settings
    PITCH_FLOOR_HZ: float = 75.0
    PITCH_CEILING_HZ: float = 500.0
    PITCH_TIME_STEP: float = 0.01  # 10ms

    # Librosa Energy & Pause Settings
    FRAME_LENGTH: int = 1024
    HOP_LENGTH: int = 256
    SILENCE_THRESHOLD_DB: float = -30.0  # dB relative to turn peak
    MIN_PAUSE_DURATION_SEC: float = 0.25  # 250ms
    LONG_PAUSE_THRESHOLD_SEC: float = 1.5  # 1.5s

    # Spectral & MFCC Settings
    N_FFT: int = 1024
    N_MFCC: int = 13

    # Conversational Dynamics Settings
    MIN_TURN_DURATION_SEC: float = 0.2
    INTERRUPTION_CUTOFF_WINDOW_SEC: float = 1.0  # Previous speaker ceases within 1s of overlap

    # Processing metadata
    PROCESSING_VERSION: str = "1.0.0"


CONFIG = AudioModuleConfig()
