from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TextModuleConfig:
    # Directory paths
    BASE_DIR: Path = Path(__file__).parent.resolve()
    AUDIO_ARCHIVE_DIR: Path = BASE_DIR / "audio"
    OUTPUT_DIR: Path = BASE_DIR / "output"
    RECORDS_DIR: Path = OUTPUT_DIR / "records"
    MASTER_CSV_PATH: Path = OUTPUT_DIR / "text_features.csv"

    # NLP & Embedding Settings
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Ollama LLM Settings
    OLLAMA_URL: str = "http://127.0.0.1:11434/api/chat"
    OLLAMA_MODEL: str = "qwen3.5:9b"

    # Rubric Weights
    RUBRIC_WEIGHTS: dict[str, float] = None

    # Processing metadata
    PROCESSING_VERSION: str = "1.0.0"

    def __post_init__(self):
        if self.RUBRIC_WEIGHTS is None:
            object.__setattr__(
                self,
                "RUBRIC_WEIGHTS",
                {
                    "participation": 0.15,
                    "communication": 0.15,
                    "leadership": 0.15,
                    "analytical_skill": 0.20,
                    "quantitative_knowledge": 0.15,
                    "topic_relevance": 0.20,
                },
            )


CONFIG = TextModuleConfig()
