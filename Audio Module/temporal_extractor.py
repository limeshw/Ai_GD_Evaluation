from __future__ import annotations

import re
from typing import Any

import numpy as np
import librosa

from config import CONFIG


WORD_REGEX = re.compile(r"\b\w+\b")


def count_words(text: str) -> int:
    return len(WORD_REGEX.findall(text))


def detect_internal_pauses(
    y: np.ndarray,
    sr: int,
    intervals: list[tuple[float, float]],
) -> tuple[int, float, float, int]:
    """Detects internal pauses within a participant's speech turns using Librosa RMS energy.

    Returns:
        (pause_count, total_pause_duration_sec, mean_pause_duration_sec, long_pause_count)
    """
    total_pause_count = 0
    total_pause_duration = 0.0
    long_pause_count = 0

    frame_dur = CONFIG.HOP_LENGTH / sr
    min_frames = int(CONFIG.MIN_PAUSE_DURATION_SEC / frame_dur)
    long_frames = int(CONFIG.LONG_PAUSE_THRESHOLD_SEC / frame_dur)

    for start_t, end_t in intervals:
        start_samp = int(start_t * sr)
        end_samp = int(end_t * sr)
        if end_samp - start_samp < CONFIG.FRAME_LENGTH:
            continue

        turn_y = y[start_samp:end_samp]
        rms_curve = librosa.feature.rms(
            y=turn_y,
            frame_length=CONFIG.FRAME_LENGTH,
            hop_length=CONFIG.HOP_LENGTH,
        )[0]

        if len(rms_curve) == 0:
            continue

        max_rms = float(np.max(rms_curve))
        if max_rms <= 1e-7:
            continue

        # Convert threshold from dB to linear amplitude relative to max_rms
        silence_amp_thresh = max_rms * (10.0 ** (CONFIG.SILENCE_THRESHOLD_DB / 20.0))
        is_silent = rms_curve < silence_amp_thresh

        # Find contiguous silent segments
        cur_silent_len = 0
        for silent in is_silent:
            if silent:
                cur_silent_len += 1
            else:
                if cur_silent_len >= min_frames:
                    p_dur = cur_silent_len * frame_dur
                    total_pause_count += 1
                    total_pause_duration += p_dur
                    if cur_silent_len >= long_frames:
                        long_pause_count += 1
                cur_silent_len = 0

        # Check trailing pause
        if cur_silent_len >= min_frames:
            p_dur = cur_silent_len * frame_dur
            total_pause_count += 1
            total_pause_duration += p_dur
            if cur_silent_len >= long_frames:
                long_pause_count += 1

    mean_pause_dur = (
        (total_pause_duration / total_pause_count)
        if total_pause_count > 0
        else None
    )

    return total_pause_count, total_pause_duration, mean_pause_dur, long_pause_count


def calculate_interaction_and_turn_metrics(
    target_speaker: str,
    all_chronological_turns: list[dict[str, Any]],
    speaker_turns: dict[str, list[tuple[float, float]]],
    target_speaking_time: float,
) -> dict[str, float | int | None]:
    """Calculates conversational interaction metrics: interruptions, overlaps, transition gaps, and response latencies."""
    target_intervals = speaker_turns.get(target_speaker, [])

    # 1. Overlap duration
    other_intervals: list[tuple[float, float]] = []
    for spk, ints in speaker_turns.items():
        if spk != target_speaker:
            other_intervals.extend(ints)

    overlap_dur = 0.0
    for t_s, t_e in target_intervals:
        for o_s, o_e in other_intervals:
            ov = max(0.0, min(t_e, o_e) - max(t_s, o_s))
            overlap_dur += ov

    overlap_ratio = (
        (overlap_dur / target_speaking_time)
        if target_speaking_time > 0
        else None
    )

    # 2. Turn Transitions & Latency
    transition_gaps: list[float] = []
    response_latencies: list[float] = []
    interruption_count = 0
    turns_initiated = 0

    for i in range(len(all_chronological_turns)):
        cur = all_chronological_turns[i]
        if cur["speaker"] != target_speaker:
            continue

        if i == 0:
            turns_initiated += 1
            continue

        prev = all_chronological_turns[i - 1]
        if prev["speaker"] == target_speaker:
            continue

        turns_initiated += 1
        gap = cur["start"] - prev["end"]
        transition_gaps.append(gap)

        # If previous speaker was cut off (cur started before prev ended)
        if cur["start"] < prev["end"]:
            # Interruption: cur began while prev was speaking, and prev ended within window
            if prev["end"] - cur["start"] <= CONFIG.INTERRUPTION_CUTOFF_WINDOW_SEC:
                interruption_count += 1
        else:
            # Positive response latency
            response_latencies.append(gap)

    mean_gap = float(np.mean(transition_gaps)) if transition_gaps else None
    median_gap = float(np.median(transition_gaps)) if transition_gaps else None
    mean_latency = float(np.mean(response_latencies)) if response_latencies else None

    return {
        "overlap_duration_sec": overlap_dur,
        "overlap_ratio": overlap_ratio,
        "interruption_count": interruption_count,
        "mean_turn_transition_gap_sec": mean_gap,
        "median_turn_transition_gap_sec": median_gap,
        "response_latency_sec": mean_latency,
        "speech_turns_initiated": turns_initiated,
    }


def extract_participant_temporal_features(
    y: np.ndarray,
    sr: int,
    target_speaker: str,
    speaker_turns: dict[str, list[tuple[float, float]]],
    all_chronological_turns: list[dict[str, Any]],
    whisper_aligned_segments: list[dict[str, Any]],
    total_gd_duration: float,
    all_speakers_total_speaking_time: float,
    global_mean_rms: float | None,
    participant_mean_rms: float | None,
    voiced_frame_ratio: float | None,
) -> tuple[dict[str, Any], list[str]]:
    """Calculates all participation, conversational dynamics, pause, and speaking rate features for a participant."""
    warnings_list: list[str] = []
    intervals = speaker_turns.get(target_speaker, [])

    turn_count = len(intervals)
    durations = [(end - start) for start, end in intervals if (end - start) >= CONFIG.MIN_TURN_DURATION_SEC]
    speaking_time_sec = float(sum(durations))

    avg_turn_duration_sec = (
        float(speaking_time_sec / turn_count)
        if turn_count > 0
        else None
    )

    participation_rate = (
        float(speaking_time_sec / total_gd_duration)
        if total_gd_duration > 0
        else None
    )

    speaking_dominance = (
        float(speaking_time_sec / all_speakers_total_speaking_time)
        if all_speakers_total_speaking_time > 0
        else None
    )

    speech_contribution_pct = (
        float(speaking_dominance * 100.0)
        if speaking_dominance is not None
        else None
    )

    # Internal Pauses
    pause_count, total_pause_dur, mean_pause_dur, long_pauses = detect_internal_pauses(y, sr, intervals)

    pause_ratio = (
        float(total_pause_dur / speaking_time_sec)
        if speaking_time_sec > 0
        else None
    )

    speaking_min = speaking_time_sec / 60.0
    long_pauses_per_min = (
        float(long_pauses / speaking_min)
        if speaking_min > 0.1
        else None
    )

    # Conversational Dynamics
    interaction_metrics = calculate_interaction_and_turn_metrics(
        target_speaker,
        all_chronological_turns,
        speaker_turns,
        speaking_time_sec,
    )

    # Words & Speaking / Articulation Rate
    speaker_text = " ".join(
        seg.get("text", "")
        for seg in whisper_aligned_segments
        if seg.get("speaker_id") == target_speaker or seg.get("speaker") == target_speaker
    )
    total_words = count_words(speaker_text)

    speaking_rate_wps = (
        float(total_words / speaking_time_sec)
        if speaking_time_sec > 0
        else None
    )

    active_phonation_time = speaking_time_sec - total_pause_dur
    articulation_rate_wps = (
        float(total_words / active_phonation_time)
        if active_phonation_time > 0.5
        else None
    )

    # Relative Speech Level
    if global_mean_rms and participant_mean_rms and global_mean_rms > 1e-7:
        relative_speech_level = float(participant_mean_rms / global_mean_rms)
    else:
        relative_speech_level = None

    results: dict[str, Any] = {
        # Participation & Speaking Behavior
        "speaking_time_sec": speaking_time_sec,
        "number_of_turns": turn_count,
        "average_turn_duration_sec": avg_turn_duration_sec,
        "participation_rate": participation_rate,
        "speaking_dominance": speaking_dominance,
        "speech_contribution_pct": speech_contribution_pct,
        "speech_turns_initiated": interaction_metrics["speech_turns_initiated"],

        # Pauses & Interaction
        "pause_count": pause_count,
        "mean_pause_duration_sec": mean_pause_dur,
        "pause_ratio": pause_ratio,
        "long_pauses_per_min": long_pauses_per_min,
        "response_latency_sec": interaction_metrics["response_latency_sec"],
        "overlap_duration_sec": interaction_metrics["overlap_duration_sec"],
        "overlap_ratio": interaction_metrics["overlap_ratio"],
        "interruption_count": interaction_metrics["interruption_count"],
        "mean_turn_transition_gap_sec": interaction_metrics["mean_turn_transition_gap_sec"],
        "median_turn_transition_gap_sec": interaction_metrics["median_turn_transition_gap_sec"],

        # Speaking Rate & Speech Activity
        "speaking_rate_words_per_sec": speaking_rate_wps,
        "articulation_rate_words_per_sec": articulation_rate_wps,
        "relative_speech_level": relative_speech_level,
        "voicing_rate": voiced_frame_ratio,
    }

    return results, warnings_list
