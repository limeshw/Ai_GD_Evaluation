from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Ensure paths
MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CONFIG
import storage
import acoustic_extractor
import temporal_extractor


class TestAudioModule(unittest.TestCase):
    def setUp(self):
        # Create an isolated temporary output directory for testing storage
        self.test_dir = Path(tempfile.mkdtemp(prefix="test_audio_module_"))
        self.orig_archive = CONFIG.AUDIO_ARCHIVE_DIR
        self.orig_output = CONFIG.OUTPUT_DIR
        self.orig_records = CONFIG.RECORDS_DIR
        self.orig_csv = CONFIG.MASTER_CSV_PATH

        object.__setattr__(CONFIG, "AUDIO_ARCHIVE_DIR", self.test_dir / "audio")
        object.__setattr__(CONFIG, "OUTPUT_DIR", self.test_dir / "output")
        object.__setattr__(CONFIG, "RECORDS_DIR", self.test_dir / "output" / "records")
        object.__setattr__(CONFIG, "MASTER_CSV_PATH", self.test_dir / "output" / "audio_features.csv")

    def tearDown(self):
        # Restore configuration
        object.__setattr__(CONFIG, "AUDIO_ARCHIVE_DIR", self.orig_archive)
        object.__setattr__(CONFIG, "OUTPUT_DIR", self.orig_output)
        object.__setattr__(CONFIG, "RECORDS_DIR", self.orig_records)
        object.__setattr__(CONFIG, "MASTER_CSV_PATH", self.orig_csv)
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_auto_increment_gd_id(self):
        # Initially GD_001
        self.assertEqual(storage.get_next_gd_id(), "GD_001")

        # Simulate GD_001 existing in records
        (CONFIG.RECORDS_DIR / "GD_001").mkdir(parents=True, exist_ok=True)
        self.assertEqual(storage.get_next_gd_id(), "GD_002")

        # Simulate GD_005 existing in records
        (CONFIG.RECORDS_DIR / "GD_005").mkdir(parents=True, exist_ok=True)
        self.assertEqual(storage.get_next_gd_id(), "GD_006")

    def test_audio_archiving_and_deduplication(self):
        dummy_audio = b"RIFF....DUMMY_AUDIO_BYTES_FOR_TESTING"
        archive_path, content_hash = storage.archive_original_audio(
            dummy_audio, "sample_interview.wav", "GD_001"
        )
        self.assertTrue(archive_path.exists())
        self.assertIn("GD_001_original.wav", archive_path.name)

        # Save record json
        record_payload = {
            "gd_id": "GD_001",
            "topic": "AI Ethics",
            "original_filename": "sample_interview.wav",
            "archived_audio_path": str(archive_path),
            "content_hash": content_hash,
            "participants": {},
        }
        storage.save_record_json(record_payload, "GD_001")

        # Deduplication lookup should now find it
        dup = storage.find_duplicate_by_hash(content_hash)
        self.assertIsNotNone(dup)
        self.assertEqual(dup["gd_id"], "GD_001")

    def test_master_csv_atomic_append_and_null_handling(self):
        # Test rows for GD_001
        rows_gd1 = [
            {
                "gd_id": "GD_001",
                "topic": "AI in Higher Education",
                "participant_name": "Rahul",
                "speaker_id": "SPEAKER_A",
                "speaking_time_sec": 45.2,
                "pitch_mean_hz": 142.5,
                "mfcc_1_mean": -250.3,
                "pitch_min_hz": None,  # Should become empty string in CSV
            },
            {
                "gd_id": "GD_001",
                "topic": "AI in Higher Education",
                "participant_name": "Priya",
                "speaker_id": "SPEAKER_B",
                "speaking_time_sec": 38.0,
                "pitch_mean_hz": 210.1,
                "mfcc_1_mean": -210.0,
                "pitch_min_hz": 180.0,
            },
        ]

        csv_file = storage.append_to_master_csv(rows_gd1)
        self.assertTrue(csv_file.exists())

        # Verify rows in CSV
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            self.assertEqual(len(reader), 2)
            self.assertEqual(reader[0]["participant_name"], "Rahul")
            self.assertEqual(reader[0]["pitch_min_hz"], "")  # Verified null -> empty string
            self.assertEqual(reader[1]["participant_name"], "Priya")
            self.assertEqual(reader[1]["pitch_min_hz"], "180")

        # Test append rows for GD_002 without overwriting GD_001
        rows_gd2 = [
            {
                "gd_id": "GD_002",
                "topic": "Remote Work Culture",
                "participant_name": "Amit",
                "speaker_id": "SPEAKER_A",
                "speaking_time_sec": 55.4,
                "pitch_mean_hz": 128.0,
            }
        ]
        storage.append_to_master_csv(rows_gd2)

        with open(csv_file, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            self.assertEqual(len(reader), 3)  # Cumulative: 2 from GD_001 + 1 from GD_002
            self.assertEqual(reader[2]["gd_id"], "GD_002")
            self.assertEqual(reader[2]["participant_name"], "Amit")

    def test_acoustic_extraction_synthetic_signal(self):
        sr = 16000
        duration = 2.0
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        # Synthetic harmonic signal at 150 Hz with overtones
        f0 = 150.0
        y = 0.5 * np.sin(2 * np.pi * f0 * t) + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)

        speaker_turns = {
            "SPEAKER_A": [(0.0, 2.0)],
        }

        features, warnings = acoustic_extractor.extract_participant_acoustics(
            y, sr, "SPEAKER_A", speaker_turns
        )

        # Check pitch estimates
        self.assertIsNotNone(features["pitch_mean_hz"])
        self.assertAlmostEqual(features["pitch_mean_hz"], 150.0, delta=10.0)
        self.assertIsNotNone(features["voiced_frame_ratio"])
        self.assertGreater(features["voiced_frame_ratio"], 0.8)

        # Check energy & spectral
        self.assertIsNotNone(features["energy_mean"])
        self.assertGreater(features["energy_mean"], 0.0)
        self.assertIsNotNone(features["spectral_centroid_mean_hz"])

        # Check exactly 26 MFCC summary features exist
        for i in range(1, 14):
            self.assertIn(f"mfcc_{i}_mean", features)
            self.assertIn(f"mfcc_{i}_std", features)
            self.assertIsNotNone(features[f"mfcc_{i}_mean"])
            self.assertIsNotNone(features[f"mfcc_{i}_std"])

    def test_overlap_masking_logic(self):
        # Speaker A speaks from 0.0 to 10.0
        # Speaker B speaks from 3.0 to 5.0 (overlap)
        speaker_turns = {
            "SPEAKER_A": [(0.0, 10.0)],
            "SPEAKER_B": [(3.0, 5.0)],
        }
        overlaps = acoustic_extractor.find_overlap_regions("SPEAKER_A", speaker_turns)
        self.assertEqual(len(overlaps), 1)
        self.assertEqual(overlaps[0], (3.0, 5.0))

        sr = 1000
        dummy_y = np.ones(10000)
        clean_chunks = acoustic_extractor.extract_clean_speech_segments(
            dummy_y, sr, [(0.0, 10.0)], overlaps
        )
        # Should have 2 unmasked chunks: [0.0..3.0] and [5.0..10.0]
        self.assertEqual(len(clean_chunks), 2)
        self.assertEqual(len(clean_chunks[0]), 3000)
        self.assertEqual(len(clean_chunks[1]), 5000)

    def test_temporal_interaction_metrics(self):
        # Speaker A: 0..4 and 8..12
        # Speaker B: 3.5..8 (cuts in at 3.5, overlaps until 4.0 -> interruption)
        chronological_turns = [
            {"speaker": "SPEAKER_A", "start": 0.0, "end": 4.0},
            {"speaker": "SPEAKER_B", "start": 3.5, "end": 8.0},
            {"speaker": "SPEAKER_A", "start": 8.5, "end": 12.0},
        ]
        speaker_turns = {
            "SPEAKER_A": [(0.0, 4.0), (8.5, 12.0)],
            "SPEAKER_B": [(3.5, 8.0)],
        }

        # Check Speaker B interaction metrics
        metrics_b = temporal_extractor.calculate_interaction_and_turn_metrics(
            "SPEAKER_B", chronological_turns, speaker_turns, target_speaking_time=4.5
        )
        self.assertEqual(metrics_b["interruption_count"], 1)
        self.assertAlmostEqual(metrics_b["overlap_duration_sec"], 0.5)

        # Check Speaker A response latency when returning at 8.5 (Speaker B ended at 8.0 -> 0.5s latency)
        metrics_a = temporal_extractor.calculate_interaction_and_turn_metrics(
            "SPEAKER_A", chronological_turns, speaker_turns, target_speaking_time=7.5
        )
        self.assertAlmostEqual(metrics_a["response_latency_sec"], 0.5)


if __name__ == "__main__":
    unittest.main()
