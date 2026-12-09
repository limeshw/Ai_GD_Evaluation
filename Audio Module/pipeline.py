from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

# Ensure project root and Text Module are in sys.path so we can import from existing modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXT_MODULE_DIR = PROJECT_ROOT / "Text Module"
if str(TEXT_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(TEXT_MODULE_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Also ensure Audio Module is in sys.path
AUDIO_MODULE_DIR = Path(__file__).resolve().parent
if str(AUDIO_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIO_MODULE_DIR))

from config import CONFIG
import storage
import acoustic_extractor
import temporal_extractor
from evaluator import evaluate_and_rank_participants, WEIGHTS

# Safe reuse of existing project modules
from version_1 import (
    normalize_audio,
    load_diarization_pipeline,
    run_diarization,
    load_whisper_model,
    transcribe_audio,
    align_segments,
    Interval,
)
from speaker_names import attach_speaker_names


def process_gd_audio_record(
    audio_bytes: bytes,
    original_filename: str,
    topic: str = "General Discussion",
    manual_names: list[str] | None = None,
    custom_gd_id: str | None = None,
    allow_reprocess: bool = False,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """Processes a single GD recording end-to-end, producing permanent audio archive,
    recording-specific JSON, and appending participant rows to the master CSV.
    """
    def report_progress(step_name: str, pct: float):
        if progress_callback:
            progress_callback(step_name, pct)

    report_progress("Checking for duplicates and assigning ID...", 0.05)
    content_hash = storage.compute_file_hash(audio_bytes)

    # Duplicate check
    duplicate_info = storage.find_duplicate_by_hash(content_hash)
    if duplicate_info and not allow_reprocess:
        return {
            "status": "duplicate",
            "message": f"This recording has already been processed under ID {duplicate_info['gd_id']}.",
            "duplicate_info": duplicate_info,
            "content_hash": content_hash,
        }

    gd_id = custom_gd_id.strip() if custom_gd_id and custom_gd_id.strip() else storage.get_next_gd_id()

    # Step 1: Archive original audio permanently
    report_progress("Archiving original audio...", 0.10)
    archived_audio_path, _ = storage.archive_original_audio(audio_bytes, original_filename, gd_id)

    # Step 2: Normalize audio via FFmpeg
    report_progress("Normalizing audio (16 kHz mono WAV)...", 0.20)
    normalized_path = normalize_audio(archived_audio_path)

    try:
        # Step 3: Pyannote Diarization
        report_progress("Running speaker diarization (Pyannote)...", 0.35)
        pipeline = load_diarization_pipeline()
        diarized_turns, speakers = run_diarization(pipeline, normalized_path)

        # Step 4: Whisper Transcription & Alignment
        report_progress("Transcribing audio (Whisper)...", 0.55)
        whisper_model, use_cuda = load_whisper_model()
        whisper_segments = transcribe_audio(
            whisper_model,
            normalized_path,
            use_fp16=use_cuda,
        )
        aligned_segments = align_segments(whisper_segments, diarized_turns)

        # Step 5: Name mapping
        report_progress("Mapping participant names...", 0.70)
        speaker_mapping_data = attach_speaker_names({
            "speakers": speakers,
            "segments": aligned_segments,
        })
        detected_names_map = (
            speaker_mapping_data.get("speaker_names")
            or speaker_mapping_data.get("names")
            or {}
        )

        # Strict Intro-Based Mapping (Zero Blind Guessing):
        # 1. Names are strictly mapped if auto-detected from self-introduction speech.
        # 2. If a speaker did not introduce themselves, their identity remains their
        #    objective diarized identifier (e.g., SPEAKER_A, SPEAKER_B) with NO blind guessing.
        final_names_map: dict[str, str] = {}
        for spk in speakers:
            detected = detected_names_map.get(spk)
            if detected and str(detected).strip() and str(detected).strip() != spk:
                final_names_map[spk] = str(detected).strip()
            else:
                final_names_map[spk] = spk

        # Update aligned_segments with the resolved participant names
        for seg in aligned_segments:
            raw_spk = seg.get("speaker_id") or seg.get("speaker", "UNKNOWN")
            seg["speaker_id"] = raw_spk
            seg["speaker"] = final_names_map.get(raw_spk, raw_spk)

        # Step 6: Load audio waveform for acoustic extraction
        report_progress("Extracting acoustic & temporal features...", 0.80)
        y, sr = sf.read(str(normalized_path))
        if y.ndim > 1:
            y = np.mean(y, axis=1)

        total_gd_duration = float(len(y) / sr)

        # Group turns by speaker
        speaker_turns: dict[str, list[tuple[float, float]]] = {}
        for turn in diarized_turns:
            speaker_turns.setdefault(turn.label, []).append((turn.start, turn.end))

        chronological_turns = [
            {"speaker": t.label, "start": t.start, "end": t.end}
            for t in diarized_turns
        ]
        chronological_turns.sort(key=lambda x: x["start"])

        # Global speech metrics for relative level
        all_speech_samples: list[np.ndarray] = []
        for intervals in speaker_turns.values():
            for s, e in intervals:
                start_samp = int(s * sr)
                end_samp = int(e * sr)
                if end_samp > start_samp:
                    all_speech_samples.append(y[start_samp:end_samp])

        global_mean_rms = None
        if all_speech_samples:
            concat_all = np.concatenate(all_speech_samples)
            if len(concat_all) >= CONFIG.FRAME_LENGTH:
                import librosa
                global_rms_frames = librosa.feature.rms(
                    y=concat_all,
                    frame_length=CONFIG.FRAME_LENGTH,
                    hop_length=CONFIG.HOP_LENGTH,
                )[0]
                if len(global_rms_frames) > 0:
                    global_mean_rms = float(np.mean(global_rms_frames))

        all_speakers_total_speaking_time = sum(
            sum(e - s for s, e in ints)
            for ints in speaker_turns.values()
        )

        # Step 7: Compute features per participant
        participant_feature_rows: list[dict[str, Any]] = []
        participant_json_records: dict[str, Any] = {}
        timestamp_str = datetime.now(timezone.utc).isoformat()

        for idx, spk in enumerate(speakers):
            p_name = final_names_map.get(spk, spk)
            participant_id = f"{gd_id}_P{idx + 1:02d}"

            # Acoustics (Praat + Librosa)
            acoustics, ac_warnings = acoustic_extractor.extract_participant_acoustics(
                y, sr, spk, speaker_turns
            )

            # Temporal / Dynamics (Diarization + Whisper)
            temporal, temp_warnings = temporal_extractor.extract_participant_temporal_features(
                y, sr, spk, speaker_turns,
                chronological_turns,
                aligned_segments,
                total_gd_duration,
                all_speakers_total_speaking_time,
                global_mean_rms,
                acoustics.get("energy_mean"),
                acoustics.get("voiced_frame_ratio"),
            )

            all_warnings = ac_warnings + temp_warnings
            warning_str = "; ".join(all_warnings) if all_warnings else ""

            # Unified participant dictionary
            p_data: dict[str, Any] = {
                "gd_id": gd_id,
                "topic": topic,
                "original_filename": original_filename,
                "archived_audio_path": str(archived_audio_path),
                "speaker_id": spk,
                "participant_id": participant_id,
                "participant_name": p_name,
                "extraction_timestamp": timestamp_str,
                "processing_version": CONFIG.PROCESSING_VERSION,
                "quality_warnings": warning_str,
            }
            p_data.update(temporal)
            p_data.update(acoustics)

            participant_feature_rows.append(p_data)
            participant_json_records[spk] = p_data

        # Step 7b: Run Neural Network Scoring & Corporate Recruiting Ranking (Option A)
        report_progress("Evaluating scores & ranking candidates (Corporate Recruiting Option A)...", 0.88)
        try:
            ranked_participant_rows = evaluate_and_rank_participants(participant_feature_rows)
            # Update json records with scores and ranking
            for p_row in ranked_participant_rows:
                spk_id = p_row.get("speaker_id")
                if spk_id in participant_json_records:
                    participant_json_records[spk_id].update({
                        "Participation_Score": p_row.get("Participation_Score"),
                        "Fluency_Score": p_row.get("Fluency_Score"),
                        "Vocal_Delivery_Score": p_row.get("Vocal_Delivery_Score"),
                        "Etiquette_Score": p_row.get("Etiquette_Score"),
                        "Composite_Score": p_row.get("Composite_Score"),
                        "Rank": p_row.get("Rank"),
                        "Rank_Badge": p_row.get("Rank_Badge"),
                        "Overall_Tier": p_row.get("Overall_Tier"),
                        "Evaluator_Feedback": p_row.get("Evaluator_Feedback"),
                    })
        except Exception as eval_err:
            # Fallback if model files are missing or errored
            print(f"[Warning] Model evaluation fallback: {eval_err}")
            ranked_participant_rows = participant_feature_rows

        # Step 8: Save recording JSON and underlying audit files
        report_progress("Saving recording JSON and underlying transcripts...", 0.92)
        record_dir = CONFIG.RECORDS_DIR / gd_id
        record_dir.mkdir(parents=True, exist_ok=True)

        # 8a: Save chronological transcript.json
        transcript_payload = {
            "gd_id": gd_id,
            "topic": topic,
            "segments": aligned_segments,
        }
        transcript_json_path = record_dir / "transcript.json"
        transcript_json_path.write_text(
            json.dumps(transcript_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # 8b: Save speaker_mapping.json
        mapping_payload = {
            "gd_id": gd_id,
            "detected_introductions": detected_names_map,
            "final_mapping": final_names_map,
        }
        mapping_json_path = record_dir / "speaker_mapping.json"
        mapping_json_path.write_text(
            json.dumps(mapping_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # 8c: Save speaker_wise_transcript.json
        speaker_wise_payload: dict[str, Any] = {"gd_id": gd_id, "topic": topic, "speakers": {}}
        for spk in speakers:
            p_name = final_names_map.get(spk, spk)
            spk_segments = [s for s in aligned_segments if s.get("speaker_id") == spk or s.get("speaker") == spk]
            spk_text = " ".join(s.get("text", "").strip() for s in spk_segments)
            speaker_wise_payload["speakers"][p_name] = {
                "speaker_id": spk,
                "participant_name": p_name,
                "total_turns": len(spk_segments),
                "speaking_time_sec": sum(s.get("end", 0) - s.get("start", 0) for s in spk_segments),
                "full_transcript": spk_text,
                "turns": spk_segments,
            }
        speaker_wise_json_path = record_dir / "speaker_wise_transcript.json"
        speaker_wise_json_path.write_text(
            json.dumps(speaker_wise_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # 8d: Save rankings.json
        rankings_payload = {
            "gd_id": gd_id,
            "topic": topic,
            "ranking_strategy": "Option A: Corporate Recruiting",
            "weights": WEIGHTS,
            "rankings": [
                {
                    "rank": p.get("Rank"),
                    "badge": p.get("Rank_Badge"),
                    "participant_name": p.get("participant_name"),
                    "speaker_id": p.get("speaker_id"),
                    "composite_score": p.get("Composite_Score"),
                    "participation_score": p.get("Participation_Score"),
                    "fluency_score": p.get("Fluency_Score"),
                    "vocal_delivery_score": p.get("Vocal_Delivery_Score"),
                    "etiquette_score": p.get("Etiquette_Score"),
                    "tier": p.get("Overall_Tier"),
                    "feedback": p.get("Evaluator_Feedback"),
                }
                for p in ranked_participant_rows
            ],
        }
        rankings_json_path = record_dir / "rankings.json"
        rankings_json_path.write_text(
            json.dumps(rankings_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # 8e: Save audio_features.json
        record_json_payload = {
            "gd_id": gd_id,
            "topic": topic,
            "original_filename": original_filename,
            "archived_audio_path": str(archived_audio_path),
            "content_hash": content_hash,
            "recording_duration_sec": total_gd_duration,
            "participant_count": len(speakers),
            "extraction_timestamp": timestamp_str,
            "processing_version": CONFIG.PROCESSING_VERSION,
            "speaker_mapping": final_names_map,
            "ranking_strategy": "Option A: Corporate Recruiting",
            "config": {
                "sample_rate": CONFIG.SAMPLE_RATE,
                "pitch_floor_hz": CONFIG.PITCH_FLOOR_HZ,
                "pitch_ceiling_hz": CONFIG.PITCH_CEILING_HZ,
                "silence_threshold_db": CONFIG.SILENCE_THRESHOLD_DB,
                "min_pause_duration_sec": CONFIG.MIN_PAUSE_DURATION_SEC,
                "n_mfcc": CONFIG.N_MFCC,
            },
            "participants": participant_json_records,
        }
        json_path = storage.save_record_json(record_json_payload, gd_id)

        # Step 9: Atomically append to master CSV
        report_progress("Appending to master CSV...", 0.98)
        master_csv_path = storage.append_to_master_csv(participant_feature_rows)

        report_progress("Complete!", 1.0)
        return {
            "status": "success",
            "gd_id": gd_id,
            "topic": topic,
            "original_filename": original_filename,
            "archived_audio_path": str(archived_audio_path),
            "json_path": str(json_path),
            "transcript_json_path": str(transcript_json_path),
            "mapping_json_path": str(mapping_json_path),
            "speaker_wise_json_path": str(speaker_wise_json_path),
            "rankings_json_path": str(rankings_json_path),
            "master_csv_path": str(master_csv_path),
            "participant_count": len(speakers),
            "participants": ranked_participant_rows,
            "rankings": ranked_participant_rows,
            "ranking_weights": WEIGHTS,
            "speaker_mapping": final_names_map,
            "detected_names": detected_names_map,
            "segments": aligned_segments,
            "content_hash": content_hash,
        }

    finally:
        # Clean up temporary normalized audio
        normalized_path.unlink(missing_ok=True)
