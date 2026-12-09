from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import CONFIG


# Canonical Master CSV Column Order
CSV_COLUMNS: list[str] = [
    # Metadata & Identifiers
    "gd_id",
    "topic",
    "original_filename",
    "archived_audio_path",
    "speaker_id",
    "participant_id",
    "participant_name",
    "extraction_timestamp",
    "processing_version",
    "quality_warnings",

    # Participation & Speaking Behavior
    "speaking_time_sec",
    "number_of_turns",
    "average_turn_duration_sec",
    "participation_rate",
    "speaking_dominance",
    "speech_contribution_pct",
    "speech_turns_initiated",

    # Pauses & Conversational Interaction
    "pause_count",
    "mean_pause_duration_sec",
    "pause_ratio",
    "long_pauses_per_min",
    "response_latency_sec",
    "overlap_duration_sec",
    "overlap_ratio",
    "interruption_count",
    "mean_turn_transition_gap_sec",
    "median_turn_transition_gap_sec",

    # Speaking Rate & Speech Activity
    "speaking_rate_words_per_sec",
    "articulation_rate_words_per_sec",
    "relative_speech_level",
    "voicing_rate",

    # Pitch Features (Praat / Parselmouth)
    "pitch_min_hz",
    "pitch_mean_hz",
    "pitch_max_hz",
    "pitch_std_hz",
    "pitch_range_hz",
    "pitch_iqr_hz",

    # Voice Quality Features (Praat / Parselmouth)
    "jitter_local",
    "shimmer_local",
    "hnr_db",
    "voiced_frame_ratio",

    # Energy Features (Librosa)
    "energy_mean",
    "energy_std",
    "energy_iqr",
    "energy_variability",

    # Spectral Features (Librosa)
    "spectral_centroid_mean_hz",
    "spectral_centroid_std_hz",
    "spectral_bandwidth_mean_hz",
    "spectral_bandwidth_std_hz",

    # MFCC Features (Librosa - 13 means, 13 stds)
    "mfcc_1_mean", "mfcc_1_std",
    "mfcc_2_mean", "mfcc_2_std",
    "mfcc_3_mean", "mfcc_3_std",
    "mfcc_4_mean", "mfcc_4_std",
    "mfcc_5_mean", "mfcc_5_std",
    "mfcc_6_mean", "mfcc_6_std",
    "mfcc_7_mean", "mfcc_7_std",
    "mfcc_8_mean", "mfcc_8_std",
    "mfcc_9_mean", "mfcc_9_std",
    "mfcc_10_mean", "mfcc_10_std",
    "mfcc_11_mean", "mfcc_11_std",
    "mfcc_12_mean", "mfcc_12_std",
    "mfcc_13_mean", "mfcc_13_std",
]


def ensure_directories() -> None:
    CONFIG.AUDIO_ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG.RECORDS_DIR.mkdir(parents=True, exist_ok=True)


def compute_file_hash(file_bytes: bytes) -> str:
    hasher = hashlib.sha256()
    hasher.update(file_bytes)
    return hasher.hexdigest()


def get_next_gd_id() -> str:
    """Inspects existing records and master CSV to determine the next auto-incremented GD ID."""
    ensure_directories()
    existing_nums: set[int] = set()

    # Check records directories
    if CONFIG.RECORDS_DIR.exists():
        for item in CONFIG.RECORDS_DIR.iterdir():
            if item.is_dir() and item.name.startswith("GD_"):
                try:
                    num = int(item.name.replace("GD_", ""))
                    existing_nums.add(num)
                except ValueError:
                    continue

    # Check audio archive directory
    if CONFIG.AUDIO_ARCHIVE_DIR.exists():
        for item in CONFIG.AUDIO_ARCHIVE_DIR.iterdir():
            if item.is_file() and item.name.startswith("GD_"):
                parts = item.stem.split("_")
                if len(parts) >= 2 and parts[1].isdigit():
                    existing_nums.add(int(parts[1]))

    next_num = max(existing_nums, default=0) + 1
    return f"GD_{next_num:03d}"


def find_duplicate_by_hash(content_hash: str) -> dict[str, Any] | None:
    """Checks all existing record JSONs to see if this audio file hash was already processed."""
    ensure_directories()
    if not CONFIG.RECORDS_DIR.exists():
        return None

    for rec_dir in sorted(CONFIG.RECORDS_DIR.iterdir()):
        if not rec_dir.is_dir():
            continue
        json_file = rec_dir / "audio_features.json"
        if json_file.exists():
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                if data.get("content_hash") == content_hash:
                    return {
                        "gd_id": data.get("gd_id"),
                        "topic": data.get("topic"),
                        "original_filename": data.get("original_filename"),
                        "archived_audio_path": data.get("archived_audio_path"),
                        "json_path": str(json_file),
                    }
            except Exception:
                continue
    return None


def archive_original_audio(
    file_bytes: bytes,
    original_filename: str,
    gd_id: str,
) -> tuple[Path, str]:
    """Permanently stores the uploaded audio file without overwriting any previous audio."""
    ensure_directories()
    content_hash = compute_file_hash(file_bytes)
    suffix = Path(original_filename).suffix or ".audio"
    archive_filename = f"{gd_id}_original{suffix}"
    archive_path = CONFIG.AUDIO_ARCHIVE_DIR / archive_filename

    # If file exists with this exact gd_id, ensure we don't accidentally clobber
    if archive_path.exists():
        counter = 1
        while archive_path.exists():
            archive_path = CONFIG.AUDIO_ARCHIVE_DIR / f"{gd_id}_original_{counter}{suffix}"
            counter += 1

    archive_path.write_bytes(file_bytes)
    return archive_path, content_hash


def save_record_json(record_data: dict[str, Any], gd_id: str) -> Path:
    """Saves isolated recording JSON under output/records/<gd_id>/audio_features.json."""
    ensure_directories()
    record_dir = CONFIG.RECORDS_DIR / gd_id
    record_dir.mkdir(parents=True, exist_ok=True)
    json_path = record_dir / "audio_features.json"

    # Write formatted JSON with null handling
    json_path.write_text(
        json.dumps(record_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return json_path


def append_to_master_csv(participant_rows: list[dict[str, Any]]) -> Path:
    """Safely and atomically appends participant feature rows to the master CSV."""
    ensure_directories()
    csv_path = CONFIG.MASTER_CSV_PATH
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0

    # If file exists, validate that the header matches
    if file_exists:
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.reader(f)
            existing_header = next(reader, None)
            if existing_header != CSV_COLUMNS:
                raise ValueError(
                    f"Master CSV header mismatch at {csv_path}. "
                    "Existing header is incompatible with the canonical schema."
                )

    # Prepare atomic append: copy existing rows to temp file, append new rows, then atomic replace
    temp_fd, temp_file_path = tempfile.mkstemp(suffix=".csv", prefix="audio_features_")
    os.close(temp_fd)
    temp_path = Path(temp_file_path)

    try:
        with open(temp_path, mode="w", newline="", encoding="utf-8") as out_f:
            writer = csv.DictWriter(
                out_f,
                fieldnames=CSV_COLUMNS,
                restval="",
                extrasaction="ignore",
            )
            writer.writeheader()

            # Copy existing records if any
            if file_exists:
                with open(csv_path, mode="r", newline="", encoding="utf-8") as in_f:
                    reader = csv.DictReader(in_f)
                    for row in reader:
                        writer.writerow(row)

            # Append new participant rows (format nulls as empty string "")
            for p_row in participant_rows:
                formatted_row = {}
                for col in CSV_COLUMNS:
                    val = p_row.get(col)
                    if val is None:
                        formatted_row[col] = ""
                    elif isinstance(val, float):
                        formatted_row[col] = f"{val:.4f}" if not val.is_integer() else f"{int(val)}"
                    else:
                        formatted_row[col] = str(val)
                writer.writerow(formatted_row)

        # Atomic replace
        shutil.move(str(temp_path), str(csv_path))
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to append to master CSV: {exc}") from exc

    return csv_path
