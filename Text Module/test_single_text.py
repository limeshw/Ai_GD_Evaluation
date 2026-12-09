"""CLI script to test any new audio recording through the Text Evaluation Pipeline.
Usage:
    python "Text Module/test_single_text.py" --audio "path/to/audio.mp3" --topic "Discussion Topic"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(MODULE_DIR) in sys.path:
    sys.path.remove(str(MODULE_DIR))
sys.path.insert(0, str(MODULE_DIR))

from pipeline import process_gd_text_record


def main():
    parser = argparse.ArgumentParser(description="Test a new audio recording through the GD Text Evaluation Pipeline.")
    parser.add_argument("--audio", "-a", required=True, help="Path to input audio file (mp3, wav, m4a, flac, etc.)")
    parser.add_argument("--topic", "-t", default="General Group Discussion", help="Topic of the GD session")
    parser.add_argument("--reprocess", action="store_true", help="Allow reprocessing if audio is a duplicate")
    args = parser.parse_args()

    audio_path = Path(args.audio).resolve()
    if not audio_path.exists():
        print(f"[Error] Audio file not found: {audio_path}", file=sys.stderr)
        sys.exit(1)

    print("=" * 85)
    print("📝  TESTING GD TEXT EVALUATION PIPELINE (LLM & NLP)")
    print(f"📁 Audio File : {audio_path.name}")
    print(f"📋 GD Topic   : {args.topic}")
    print("=" * 85)

    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    def progress_callback(step_name: str, pct: float):
        bar_len = 30
        filled = int(bar_len * pct)
        bar = "█" * filled + "-" * (bar_len - filled)
        print(f"[{bar}] {pct*100:5.1f}% | {step_name}")

    result = process_gd_text_record(
        audio_bytes=audio_bytes,
        original_filename=audio_path.name,
        topic=args.topic,
        allow_reprocess=args.reprocess,
        progress_callback=progress_callback,
    )

    if result.get("status") == "duplicate":
        dup = result["duplicate_info"]
        print("\n⚠️  [DUPLICATE DETECTED]")
        print(f"This exact recording was already processed under ID '{dup['gd_id']}' with topic '{dup['topic']}'.")
        print("Pass the '--reprocess' flag if you want to force re-evaluation.")
        sys.exit(0)

    print("\n" + "=" * 95)
    print(f"🏆  FINAL TEXT EVALUATION LEADERBOARD (GD ID: {result['gd_id']})")
    print(f"Model: Qwen 3.5 (9B) via Ollama | Evaluated Dimensions: 6 GD Rubrics")
    print("=" * 95)
    print(f"{'Rank':<8} | {'Candidate Name':<18} | {'Text Score':>10} | {'Tier':<20} | {'Part':>5} | {'Comm':>5} | {'Lead':>5} | {'Anal':>5} | {'Relev':>5}")
    print("-" * 95)

    participants = result.get("participants", [])
    for p in participants:
        rank_badge = p.get("rank_badge", f"#{p.get('rank', '-')}")
        name = p.get("participant_name", "Unknown")
        score = p.get("text_score", 0.0)
        tier = p.get("overall_tier", "Proficient")
        part = str(p.get("participation_score", "-"))
        comm = str(p.get("communication_score", "-"))
        lead = str(p.get("leadership_score", "-"))
        anal = str(p.get("analytical_skill_score", "-"))
        relev = str(p.get("topic_relevance_score", "-"))
        print(f"{rank_badge:<8} | {name:<18} | {score:>10.2f} | {tier:<20} | {part:>5} | {comm:>5} | {lead:>5} | {anal:>5} | {relev:>5}")

    print("=" * 95)

    print("\n🏷️  SPEAKER NAME ATTRIBUTIONS:")
    mapping = result.get("speaker_mapping", {})
    detected = result.get("detected_names", {})
    for spk, assigned in mapping.items():
        if spk in detected or assigned != spk:
            source = f"🎙️ Auto-detected from intro ('{assigned}')"
        else:
            source = "🏷️ Diarized ID (No intro detected, zero blind guessing)"
        print(f"  • {spk} -> {assigned} ({source})")

    print("\n💾  SAVED AUDIT RECORDS:")
    rec_dir = Path("Text Module/output/records") / result["gd_id"]
    print(f"  • Record Folder: {rec_dir.resolve()}")
    print(f"  • Master CSV   : {result.get('master_csv_path')}")
    print("\n Pipeline run finished successfully!\n")


if __name__ == "__main__":
    main()
