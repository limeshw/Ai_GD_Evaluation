"""CLI script to test any new audio recording through the Audio Evaluation Pipeline.
Usage:
    python "Audio Module/test_single_audio.py" --audio "path/to/audio.mp3" --topic "Discussion Topic"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure Audio Module and project root are in sys.path
MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import process_gd_audio_record


def main():
    parser = argparse.ArgumentParser(description="Test a new audio recording through the GD Audio Evaluation Pipeline.")
    parser.add_argument("--audio", "-a", required=True, help="Path to input audio file (mp3, wav, m4a, flac, etc.)")
    parser.add_argument("--topic", "-t", default="General Group Discussion", help="Topic of the GD session")
    parser.add_argument("--reprocess", action="store_true", help="Allow reprocessing if audio is a duplicate")
    args = parser.parse_args()

    audio_path = Path(args.audio).resolve()
    if not audio_path.exists():
        print(f"[Error] Audio file not found: {audio_path}", file=sys.stderr)
        sys.exit(1)

    print("=" * 80)
    print(f"🎙️  TESTING AUDIO EVALUATION PIPELINE")
    print(f"📁 Audio File : {audio_path.name}")
    print(f"📋 GD Topic   : {args.topic}")
    print("=" * 80)

    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    def progress_callback(step_name: str, pct: float):
        bar_len = 30
        filled = int(bar_len * pct)
        bar = "█" * filled + "-" * (bar_len - filled)
        print(f"[{bar}] {pct*100:5.1f}% | {step_name}")

    result = process_gd_audio_record(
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

    print("\n" + "=" * 80)
    print(f"🏆  FINAL EVALUATION LEADERBOARD (GD ID: {result['gd_id']})")
    print(f"Strategy: Option A (Corporate Recruiting) | Model: Multi-Task Elastic Net")
    print("=" * 80)
    print(f"{'Rank':<8} | {'Candidate Name':<20} | {'Composite':>10} | {'Tier':<20} | {'P (30%)':>7} | {'F (25%)':>7} | {'V (20%)':>7} | {'E (25%)':>7}")
    print("-" * 105)

    participants = result.get("participants", [])
    for p in participants:
        rank_badge = p.get("Rank_Badge", f"#{p.get('Rank', '-')}")
        name = p.get("participant_name", "Unknown")
        comp = p.get("Composite_Score", 0.0)
        tier = p.get("Overall_Tier", "Proficient")
        part = p.get("Participation_Score", 0.0)
        flue = p.get("Fluency_Score", 0.0)
        vocal = p.get("Vocal_Delivery_Score", 0.0)
        etiq = p.get("Etiquette_Score", 0.0)
        print(f"{rank_badge:<8} | {name:<20} | {comp:>10.2f} | {tier:<20} | {part:>7.2f} | {flue:>7.2f} | {vocal:>7.2f} | {etiq:>7.2f}")

    print("=" * 105)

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
    rec_dir = Path("Audio Module/output/records") / result["gd_id"]
    print(f"  • Record Folder: {rec_dir.resolve()}")
    print(f"  • Master CSV   : {result.get('master_csv_path')}")
    print("\n Pipeline run finished successfully!\n")


if __name__ == "__main__":
    main()
