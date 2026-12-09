from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(MODULE_DIR) in sys.path:
    sys.path.remove(str(MODULE_DIR))
sys.path.insert(0, str(MODULE_DIR))

from config import CONFIG
import storage
from version_1 import (
    normalize_audio,
    load_diarization_pipeline,
    run_diarization,
    load_whisper_model,
    transcribe_audio,
    align_segments,
)
from speaker_names import attach_speaker_names
from speaker_wise import build_speaker_wise_transcript
from text_feature_extraction import extract_text_features
from text_evaluation import evaluate_text_features, PARAMETERS, RUBRIC_WEIGHTS


def get_text_tier(score: float | None) -> str:
    if score is None:
        return "Not Scored"
    if score >= 8.0:
        return "Exemplary (>=8.0)"
    if score >= 6.0:
        return "Proficient (6.0-8.0)"
    return "Developing (<6.0)"


def process_gd_text_record(
    audio_bytes: bytes,
    original_filename: str,
    topic: str = "General Discussion",
    custom_gd_id: str | None = None,
    allow_reprocess: bool = False,
    progress_callback: Any = None,
) -> dict[str, Any]:
    """Processes a single GD recording through the full Text Evaluation pipeline:
    Audio Archive -> Diarization -> Transcription -> Intro Name Detection ->
    NLP Feature Extraction -> Ollama Rubric Evaluation -> Candidate Ranking.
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
        # Step 3: Diarization (Pyannote)
        report_progress("Running speaker diarization (Pyannote)...", 0.35)
        pipeline = load_diarization_pipeline()
        diarized_turns, speakers = run_diarization(pipeline, normalized_path)

        # Step 4: Whisper Transcription & Alignment
        report_progress("Transcribing audio (Whisper)...", 0.50)
        whisper_model, use_cuda = load_whisper_model()
        whisper_segments = transcribe_audio(
            whisper_model,
            normalized_path,
            use_fp16=use_cuda,
        )
        aligned_segments = align_segments(whisper_segments, diarized_turns)

        # Step 5: Name mapping from self-introductions (strict attribution, zero blind guessing)
        report_progress("Detecting participant names from introductions...", 0.60)
        speaker_mapping_data = attach_speaker_names({
            "speakers": speakers,
            "segments": aligned_segments,
        })
        detected_names_map = (
            speaker_mapping_data.get("speaker_names")
            or speaker_mapping_data.get("names")
            or {}
        )

        final_names_map: dict[str, str] = {}
        for spk in speakers:
            detected = detected_names_map.get(spk)
            if detected and str(detected).strip() and str(detected).strip() != spk:
                final_names_map[spk] = str(detected).strip()
            else:
                final_names_map[spk] = spk

        # Update aligned segments with names
        for seg in aligned_segments:
            raw_spk = seg.get("speaker_id") or seg.get("speaker", "UNKNOWN")
            seg["speaker_id"] = raw_spk
            seg["speaker"] = final_names_map.get(raw_spk, raw_spk)

        # Step 6: Build speaker-wise transcript
        report_progress("Organizing speaker-wise transcripts...", 0.70)
        speaker_wise_data = build_speaker_wise_transcript(
            {
                "speakers": [final_names_map.get(s, s) for s in speakers],
                "speaker_names": final_names_map,
                "segments": aligned_segments,
            },
            archived_audio_path,
        )

        # Step 7: Extract text & semantic features
        report_progress("Extracting NLP & semantic features (SpaCy + MiniLM)...", 0.80)
        text_features_data = extract_text_features(speaker_wise_data, topic)

        # Step 8: Run Ollama LLM Evaluation
        report_progress("Evaluating text via Ollama LLM (Qwen 3.5)...", 0.90)
        evaluation_data = evaluate_text_features(text_features_data, progress_callback=report_progress)

        # Step 9: Compute composite rankings and rubric tiers
        report_progress("Calculating candidate rankings and scorecards...", 0.95)
        ranked_participants: list[dict[str, Any]] = []
        master_csv_rows: list[dict[str, Any]] = []
        timestamp_str = datetime.now(timezone.utc).isoformat()

        eval_speakers = evaluation_data.get("speakers", {})
        feat_speakers = text_features_data.get("speakers", {})

        for name, eval_info in eval_speakers.items():
            spk_id = eval_info.get("speaker_id", name)
            t_eval = eval_info.get("text_evaluation") or {}
            t_score = t_eval.get("text_score")
            t_feat = feat_speakers.get(name, {})

            p_entry = {
                "participant_name": name,
                "speaker_id": spk_id,
                "text_score": t_score if t_score is not None else 0.0,
                "overall_tier": get_text_tier(t_score),
                "rubric_coverage": t_eval.get("rubric_coverage", "0/6"),
                "scored_parameter_count": t_eval.get("scored_parameter_count", 0),
                "evaluation": t_eval,
                "features": t_feat,
            }

            # Extract individual parameter scores
            for param in PARAMETERS:
                param_data = t_eval.get(param, {})
                p_entry[f"{param}_score"] = param_data.get("score")
                p_entry[f"{param}_status"] = param_data.get("status", "Not Demonstrated")
                p_entry[f"{param}_justification"] = param_data.get("justification", "")
                p_entry[f"{param}_evidence"] = param_data.get("evidence", "")

            ranked_participants.append(p_entry)

        # Sort descending by text_score
        ranked_participants.sort(key=lambda x: x["text_score"], reverse=True)

        for rank_idx, p in enumerate(ranked_participants, start=1):
            p["rank"] = rank_idx
            if rank_idx == 1:
                p["rank_badge"] = "🥇 1st"
            elif rank_idx == 2:
                p["rank_badge"] = "🥈 2nd"
            elif rank_idx == 3:
                p["rank_badge"] = "🥉 3rd"
            else:
                p["rank_badge"] = f"#{rank_idx}"

            # Prepare CSV row
            f = p.get("features", {})
            csv_row = {
                "gd_id": gd_id,
                "topic": topic,
                "original_filename": original_filename,
                "archived_audio_path": str(archived_audio_path),
                "speaker_id": p["speaker_id"],
                "participant_id": f"{gd_id}_P{rank_idx:02d}",
                "participant_name": p["participant_name"],
                "extraction_timestamp": timestamp_str,
                "word_count": f.get("word_count"),
                "sentence_count": f.get("sentence_count"),
                "average_sentence_length": f.get("average_sentence_length"),
                "max_sentence_length": f.get("max_sentence_length"),
                "ttr": f.get("ttr"),
                "mtld": f.get("mtld"),
                "topic_similarity": f.get("topic_similarity"),
                "topic_coverage": f.get("topic_coverage"),
                "semantic_similarity": f.get("semantic_similarity"),
                "numeric_entity_count": f.get("numeric_entity_count"),
                "quantity_count": f.get("quantity_count"),
                "percentage_count": f.get("percentage_count"),
                "date_count": f.get("date_count"),
                "number_of_quantitative_statements": f.get("number_of_quantitative_statements"),
                "text_score": p["text_score"],
                "overall_tier": p["overall_tier"],
                "rank": rank_idx,
            }
            master_csv_rows.append(csv_row)

        # Step 10: Save all individual audit files
        report_progress("Saving audit records...", 0.98)
        record_dir = CONFIG.RECORDS_DIR / gd_id
        record_dir.mkdir(parents=True, exist_ok=True)

        transcript_path = record_dir / "transcript.json"
        transcript_path.write_text(
            json.dumps({"gd_id": gd_id, "topic": topic, "segments": aligned_segments}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        mapping_path = record_dir / "speaker_mapping.json"
        mapping_path.write_text(
            json.dumps({"gd_id": gd_id, "detected_introductions": detected_names_map, "final_mapping": final_names_map}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        speaker_wise_path = record_dir / "speaker_wise_transcript.json"
        speaker_wise_path.write_text(
            json.dumps(speaker_wise_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        features_path = record_dir / "text_features.json"
        features_path.write_text(
            json.dumps(text_features_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        evaluation_path = record_dir / "text_evaluation.json"
        evaluation_path.write_text(
            json.dumps(evaluation_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        rankings_payload = {
            "gd_id": gd_id,
            "topic": topic,
            "evaluation_model": CONFIG.OLLAMA_MODEL,
            "rubric_weights": CONFIG.RUBRIC_WEIGHTS,
            "rankings": ranked_participants,
        }
        rankings_path = record_dir / "rankings.json"
        rankings_path.write_text(
            json.dumps(rankings_payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        # Append to master CSV
        master_csv_path = storage.append_to_master_csv(master_csv_rows)

        report_progress("Complete!", 1.0)
        return {
            "status": "success",
            "gd_id": gd_id,
            "topic": topic,
            "original_filename": original_filename,
            "archived_audio_path": str(archived_audio_path),
            "record_dir": str(record_dir),
            "transcript_json_path": str(transcript_path),
            "mapping_json_path": str(mapping_path),
            "speaker_wise_json_path": str(speaker_wise_path),
            "features_json_path": str(features_path),
            "evaluation_json_path": str(evaluation_path),
            "rankings_json_path": str(rankings_path),
            "master_csv_path": str(master_csv_path),
            "participant_count": len(ranked_participants),
            "participants": ranked_participants,
            "speaker_mapping": final_names_map,
            "detected_names": detected_names_map,
            "segments": aligned_segments,
            "content_hash": content_hash,
        }

    finally:
        normalized_path.unlink(missing_ok=True)
