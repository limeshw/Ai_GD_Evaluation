from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import parselmouth
from parselmouth.praat import call
import soundfile as sf

from config import CONFIG


def find_overlap_regions(
    target_speaker: str,
    speaker_turns: dict[str, list[tuple[float, float]]],
) -> list[tuple[float, float]]:
    """Identifies all time intervals where target_speaker overlaps with ANY other speaker."""
    target_intervals = speaker_turns.get(target_speaker, [])
    other_intervals: list[tuple[float, float]] = []
    for spk, intervals in speaker_turns.items():
        if spk != target_speaker:
            other_intervals.extend(intervals)

    overlaps: list[tuple[float, float]] = []
    for t_start, t_end in target_intervals:
        for o_start, o_end in other_intervals:
            overlap_start = max(t_start, o_start)
            overlap_end = min(t_end, o_end)
            if overlap_end > overlap_start:
                overlaps.append((overlap_start, overlap_end))

    # Merge overlapping intervals
    if not overlaps:
        return []

    overlaps.sort(key=lambda x: x[0])
    merged: list[tuple[float, float]] = [overlaps[0]]
    for current in overlaps[1:]:
        prev_start, prev_end = merged[-1]
        if current[0] <= prev_end:
            merged[-1] = (prev_start, max(prev_end, current[1]))
        else:
            merged.append(current)
    return merged


def extract_clean_speech_segments(
    y: np.ndarray,
    sr: int,
    target_intervals: list[tuple[float, float]],
    overlap_regions: list[tuple[float, float]],
) -> list[np.ndarray]:
    """Extracts speaker audio segments excluding regions where other speakers overlap."""
    clean_audio_chunks: list[np.ndarray] = []

    for t_start, t_end in target_intervals:
        current_cursor = t_start
        # Find overlaps inside this interval
        relevant_overlaps = [
            (max(t_start, o_s), min(t_end, o_e))
            for o_s, o_e in overlap_regions
            if o_s < t_end and o_e > t_start
        ]
        relevant_overlaps.sort(key=lambda x: x[0])

        for o_s, o_e in relevant_overlaps:
            if o_s > current_cursor:
                # Add unmasked chunk
                start_sample = int(current_cursor * sr)
                end_sample = int(o_s * sr)
                if end_sample > start_sample and end_sample <= len(y):
                    clean_audio_chunks.append(y[start_sample:end_sample])
            current_cursor = max(current_cursor, o_e)

        if current_cursor < t_end:
            start_sample = int(current_cursor * sr)
            end_sample = int(t_end * sr)
            if end_sample > start_sample and end_sample <= len(y):
                clean_audio_chunks.append(y[start_sample:end_sample])

    return clean_audio_chunks


def compute_praat_pitch_and_voice_quality(
    clean_chunks: list[np.ndarray],
    sr: int,
) -> tuple[dict[str, float | None], list[str]]:
    """Calculates Pitch (min, mean, max, std, range, IQR) and Voice Quality (Jitter, Shimmer, HNR) using Praat."""
    warnings_list: list[str] = []
    default_results: dict[str, float | None] = {
        "pitch_min_hz": None,
        "pitch_mean_hz": None,
        "pitch_max_hz": None,
        "pitch_std_hz": None,
        "pitch_range_hz": None,
        "pitch_iqr_hz": None,
        "jitter_local": None,
        "shimmer_local": None,
        "hnr_db": None,
        "voiced_frame_ratio": None,
    }

    if not clean_chunks:
        warnings_list.append("Insufficient clean audio for Praat acoustic analysis.")
        return default_results, warnings_list

    # Concatenate clean chunks only for frame-level feature distribution
    concat_audio = np.concatenate(clean_chunks)
    total_clean_duration = len(concat_audio) / sr

    if total_clean_duration < 0.4:
        warnings_list.append(f"Clean audio too short ({total_clean_duration:.2f}s) for reliable pitch extraction.")
        return default_results, warnings_list

    try:
        sound = parselmouth.Sound(concat_audio, sampling_frequency=sr)
        pitch = sound.to_pitch_ac(
            time_step=CONFIG.PITCH_TIME_STEP,
            pitch_floor=CONFIG.PITCH_FLOOR_HZ,
            pitch_ceiling=CONFIG.PITCH_CEILING_HZ,
        )

        pitch_values = pitch.selected_array["frequency"]
        voiced_pitches = pitch_values[pitch_values > 0.0]

        total_frames = len(pitch_values)
        voiced_frames = len(voiced_pitches)

        if total_frames > 0:
            voiced_frame_ratio = float(voiced_frames / total_frames)
        else:
            voiced_frame_ratio = None

        if voiced_frames >= 5:
            p_min = float(np.min(voiced_pitches))
            p_max = float(np.max(voiced_pitches))
            p_mean = float(np.mean(voiced_pitches))
            p_std = float(np.std(voiced_pitches))

            p95 = float(np.percentile(voiced_pitches, 95))
            p05 = float(np.percentile(voiced_pitches, 5))
            p_range = float(p95 - p05)

            q75 = float(np.percentile(voiced_pitches, 75))
            q25 = float(np.percentile(voiced_pitches, 25))
            p_iqr = float(q75 - q25)
        else:
            warnings_list.append("Too few voiced frames to compute pitch statistics.")
            p_min = p_max = p_mean = p_std = p_range = p_iqr = None

        # Voice quality features via Praat PointProcess
        jitter_local = None
        shimmer_local = None
        hnr_db = None

        if voiced_frames >= 10:
            try:
                point_process = call(
                    sound,
                    "To PointProcess (periodic, cc)",
                    CONFIG.PITCH_FLOOR_HZ,
                    CONFIG.PITCH_CEILING_HZ,
                )
                jitter_val = call(
                    point_process,
                    "Get jitter (local)",
                    0, 0, 0.0001, 0.02, 1.3,
                )
                if not np.isnan(jitter_val):
                    jitter_local = float(jitter_val)

                shimmer_val = call(
                    [sound, point_process],
                    "Get shimmer (local)",
                    0, 0, 0.0001, 0.02, 1.3, 1.6,
                )
                if not np.isnan(shimmer_val):
                    shimmer_local = float(shimmer_val)
            except Exception as e:
                warnings_list.append(f"Jitter/Shimmer calculation failed: {e}")

            try:
                harmonicity = sound.to_harmonicity_cc(
                    time_step=CONFIG.PITCH_TIME_STEP,
                    minimum_pitch=CONFIG.PITCH_FLOOR_HZ,
                )
                hnr_val = call(harmonicity, "Get mean", 0, 0)
                if not np.isnan(hnr_val):
                    hnr_db = float(hnr_val)
            except Exception as e:
                warnings_list.append(f"HNR calculation failed: {e}")

        return {
            "pitch_min_hz": p_min,
            "pitch_mean_hz": p_mean,
            "pitch_max_hz": p_max,
            "pitch_std_hz": p_std,
            "pitch_range_hz": p_range,
            "pitch_iqr_hz": p_iqr,
            "jitter_local": jitter_local,
            "shimmer_local": shimmer_local,
            "hnr_db": hnr_db,
            "voiced_frame_ratio": voiced_frame_ratio,
        }, warnings_list

    except Exception as exc:
        warnings_list.append(f"Praat acoustic extraction error: {exc}")
        return default_results, warnings_list


def compute_librosa_energy_and_spectral(
    clean_chunks: list[np.ndarray],
    sr: int,
) -> tuple[dict[str, float | None], list[str]]:
    """Calculates RMS energy, spectral centroid/bandwidth, and exactly 26 MFCC summary features using Librosa."""
    import librosa

    warnings_list: list[str] = []
    results: dict[str, float | None] = {
        "energy_mean": None,
        "energy_std": None,
        "energy_iqr": None,
        "energy_variability": None,
        "spectral_centroid_mean_hz": None,
        "spectral_centroid_std_hz": None,
        "spectral_bandwidth_mean_hz": None,
        "spectral_bandwidth_std_hz": None,
    }

    # Initialize all 26 MFCC fields
    for i in range(1, 14):
        results[f"mfcc_{i}_mean"] = None
        results[f"mfcc_{i}_std"] = None

    if not clean_chunks:
        warnings_list.append("Insufficient clean audio for Librosa spectral analysis.")
        return results, warnings_list

    concat_audio = np.concatenate(clean_chunks)
    if len(concat_audio) < CONFIG.FRAME_LENGTH:
        warnings_list.append("Audio sample count smaller than FFT frame length.")
        return results, warnings_list

    try:
        # RMS Energy
        rms_frames = librosa.feature.rms(
            y=concat_audio,
            frame_length=CONFIG.FRAME_LENGTH,
            hop_length=CONFIG.HOP_LENGTH,
        )[0]

        if len(rms_frames) > 0:
            e_mean = float(np.mean(rms_frames))
            e_std = float(np.std(rms_frames))
            e_q75 = float(np.percentile(rms_frames, 75))
            e_q25 = float(np.percentile(rms_frames, 25))
            e_iqr = float(e_q75 - e_q25)
            e_var = float(e_std / e_mean) if e_mean > 1e-8 else None

            results["energy_mean"] = e_mean
            results["energy_std"] = e_std
            results["energy_iqr"] = e_iqr
            results["energy_variability"] = e_var

        # Spectral Centroid & Bandwidth
        centroid_frames = librosa.feature.spectral_centroid(
            y=concat_audio,
            sr=sr,
            n_fft=CONFIG.N_FFT,
            hop_length=CONFIG.HOP_LENGTH,
        )[0]
        bandwidth_frames = librosa.feature.spectral_bandwidth(
            y=concat_audio,
            sr=sr,
            n_fft=CONFIG.N_FFT,
            hop_length=CONFIG.HOP_LENGTH,
        )[0]

        if len(centroid_frames) > 0:
            results["spectral_centroid_mean_hz"] = float(np.mean(centroid_frames))
            results["spectral_centroid_std_hz"] = float(np.std(centroid_frames))
        if len(bandwidth_frames) > 0:
            results["spectral_bandwidth_mean_hz"] = float(np.mean(bandwidth_frames))
            results["spectral_bandwidth_std_hz"] = float(np.std(bandwidth_frames))

        # 13 MFCCs (means & stds = 26 features)
        mfcc_frames = librosa.feature.mfcc(
            y=concat_audio,
            sr=sr,
            n_mfcc=CONFIG.N_MFCC,
            n_fft=CONFIG.N_FFT,
            hop_length=CONFIG.HOP_LENGTH,
        )

        for idx in range(CONFIG.N_MFCC):
            coeff_num = idx + 1
            row = mfcc_frames[idx]
            results[f"mfcc_{coeff_num}_mean"] = float(np.mean(row))
            results[f"mfcc_{coeff_num}_std"] = float(np.std(row))

    except Exception as exc:
        warnings_list.append(f"Librosa feature extraction error: {exc}")

    return results, warnings_list


def extract_participant_acoustics(
    y: np.ndarray,
    sr: int,
    target_speaker: str,
    speaker_turns: dict[str, list[tuple[float, float]]],
) -> tuple[dict[str, float | None], list[str]]:
    """Extracts all acoustic, pitch, energy, spectral, and MFCC features for a specific speaker."""
    warnings_list: list[str] = []
    target_intervals = speaker_turns.get(target_speaker, [])

    if not target_intervals:
        warnings_list.append(f"No speech intervals found for speaker {target_speaker}.")
        combined: dict[str, float | None] = {}
        praat_res, _ = compute_praat_pitch_and_voice_quality([], sr)
        librosa_res, _ = compute_librosa_energy_and_spectral([], sr)
        combined.update(praat_res)
        combined.update(librosa_res)
        return combined, warnings_list

    overlap_regions = find_overlap_regions(target_speaker, speaker_turns)
    clean_chunks = extract_clean_speech_segments(y, sr, target_intervals, overlap_regions)

    praat_res, praat_warnings = compute_praat_pitch_and_voice_quality(clean_chunks, sr)
    librosa_res, librosa_warnings = compute_librosa_energy_and_spectral(clean_chunks, sr)

    warnings_list.extend(praat_warnings)
    warnings_list.extend(librosa_warnings)

    combined_features: dict[str, float | None] = {}
    combined_features.update(praat_res)
    combined_features.update(librosa_res)
    return combined_features, warnings_list
