from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from config import CONFIG


CSV_COLUMNS: list[str] = [
    "gd_id",
    "topic",
    "original_filename",
    "archived_audio_path",
    "speaker_id",
    "participant_id",
    "participant_name",
    "extraction_timestamp",
    "word_count",
    "sentence_count",
    "average_sentence_length",
    "max_sentence_length",
    "ttr",
    "mtld",
    "topic_similarity",
    "topic_coverage",
    "semantic_similarity",
    "numeric_entity_count",
    "quantity_count",
    "percentage_count",
    "date_count",
    "number_of_quantitative_statements",
    "text_score",
    "overall_tier",
    "rank",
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
    """Inspects existing records and audio archive to determine the next auto-incremented GD ID."""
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
        json_file = rec_dir / "text_features.json"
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


def save_record_json(record_data: dict[str, Any], gd_id: str, filename: str) -> Path:
    """Saves isolated recording JSON under output/records/<gd_id>/<filename>."""
    ensure_directories()
    record_dir = CONFIG.RECORDS_DIR / gd_id
    record_dir.mkdir(parents=True, exist_ok=True)
    json_path = record_dir / filename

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

    temp_fd, temp_file_path = tempfile.mkstemp(suffix=".csv", prefix="text_features_")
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

            # Append new rows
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

        shutil.move(str(temp_path), str(csv_path))
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to append to master CSV: {exc}") from exc

    return csv_path
