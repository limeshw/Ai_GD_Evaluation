from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import warnings
import logging

# Mute the noisy deep learning warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*TensorFloat-32.*")
logging.getLogger("torch").setLevel(logging.ERROR)


import sys
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CONFIG
import storage
from pipeline import process_gd_audio_record


st.set_page_config(
    page_title="Audio Feature Extraction Module",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ GD Audio Feature Extraction Module")
st.caption("Microservice for Persistent Acoustic & Conversational Dynamics Extraction")

# Sidebar - Dataset Status & Statistics
with st.sidebar:
    st.header("📊 Dataset Overview")
    storage.ensure_directories()
    
    csv_path = CONFIG.MASTER_CSV_PATH
    if csv_path.exists() and csv_path.stat().st_size > 0:
        try:
            df_master = pd.read_csv(csv_path)
            total_records = len(df_master)
            unique_gds = df_master["gd_id"].nunique() if "gd_id" in df_master.columns else 0
            st.metric("Total GD Recordings", unique_gds)
            st.metric("Total Participant Rows", total_records)
            
            st.download_button(
                "📥 Download Master CSV",
                data=csv_path.read_bytes(),
                file_name="audio_features_master.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error reading master CSV: {e}")
    else:
        st.info("No records in master CSV yet. Process your first GD recording to initialize.")

    st.markdown("---")
    st.markdown("### ⚙️ Engine Parameters")
    st.markdown(f"- **Sample Rate:** {CONFIG.SAMPLE_RATE} Hz")
    st.markdown(f"- **Pitch Range:** {CONFIG.PITCH_FLOOR_HZ} – {CONFIG.PITCH_CEILING_HZ} Hz")
    st.markdown(f"- **Silence Threshold:** {CONFIG.SILENCE_THRESHOLD_DB} dB")
    st.markdown(f"- **Min Pause:** {CONFIG.MIN_PAUSE_DURATION_SEC} s")
    st.markdown(f"- **MFCCs:** {CONFIG.N_MFCC} (26 stats)")


# Main Execution Form
next_id = storage.get_next_gd_id()

col1, col2 = st.columns([2, 1])
with col1:
    topic_input = st.text_input(
        "GD Topic *",
        placeholder="e.g., Role of Artificial Intelligence in Higher Education",
    )
with col2:
    gd_id_input = st.text_input(
        "GD Recording ID (Auto-incremented)",
        value=next_id,
        help="Unique identifier for this GD session.",
    )

st.info(
    "💡 **Participant Identification:** Names are automatically detected from self-introductions in the audio. "
    "If a participant does not introduce themselves, they strictly retain their diarized ID (e.g., `SPEAKER_A`, `SPEAKER_B`) "
    "to ensure zero blind guessing or misattribution."
)

uploaded_file = st.file_uploader(
    "Upload GD Audio Recording *",
    type=["wav", "mp3", "m4a", "flac", "ogg", "webm"],
    help="Upload original audio file. It will be permanently archived in the Audio Module audio/ directory.",
)

reprocess_checkbox = st.checkbox(
    "Allow re-processing if audio content is identical to an existing run",
    value=False,
    help="Check this if you intentionally want to re-run an audio file that was previously processed.",
)

if st.button("🚀 Run Audio Feature Extraction", type="primary", use_container_width=True):
    if not uploaded_file:
        st.error("Please upload an audio file first.")
    elif not topic_input.strip():
        st.error("Please enter a GD Topic.")
    else:
        manual_names = []
        file_bytes = uploaded_file.getvalue()
        orig_name = uploaded_file.name

        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def update_ui(msg: str, pct: float):
            status_text.info(f"⏳ {msg}")
            progress_bar.progress(pct)

        with st.spinner("Processing recording through Audio Feature Extraction pipeline..."):
            try:
                result = process_gd_audio_record(
                    audio_bytes=file_bytes,
                    original_filename=orig_name,
                    topic=topic_input.strip(),
                    manual_names=manual_names,
                    custom_gd_id=gd_id_input.strip(),
                    allow_reprocess=reprocess_checkbox,
                    progress_callback=update_ui,
                )

                if result.get("status") == "duplicate":
                    dup = result["duplicate_info"]
                    st.warning(
                        f"⚠️ **Duplicate Audio Detected!**\n\n"
                        f"This identical recording was already processed under **{dup['gd_id']}** "
                        f"with topic *\"{dup['topic']}\"*.\n\n"
                        f"Check the checkbox above and re-click if you wish to reprocess it."
                    )
                elif result.get("status") == "success":
                    status_text.success(" Feature extraction completed and appended to Master CSV!")
                    progress_bar.progress(1.0)

                    st.success(
                        f"**Success!** Recording **{result['gd_id']}** archived to `{result['archived_audio_path']}` "
                        f"and appended to `{result['master_csv_path']}`."
                    )

                    # Participant DataFrame
                    participants_data = result["participants"]
                    df_current = pd.DataFrame(participants_data)

                    # Tabbed Result View
                    tab_rank, tab_feat, tab_trans, tab_map, tab_down = st.tabs([
                        "🏆 Leaderboard & Rankings",
                        "📊 Participant Features",
                        "📝 Transcript & Alignment",
                        "🏷️ Speaker & Name Mapping",
                        "💾 Download All Audit Files",
                    ])

                    with tab_rank:
                        st.subheader(f"🏆 Executive Leaderboard — {result['topic']}")
                        st.caption(
                            "Model: **Multi-Task Elastic Net (L21 Group Sparsity Regularization)** | "
                            "Strategy: **Option A (Corporate Recruiting)** | "
                            "Weights: **Participation (30%)**, **Fluency (25%)**, **Vocal Delivery (20%)**, **Etiquette (25%)** — *Leadership presence and articulation priority*"
                        )

                        # 1. Top 3 Podium Metric Cards
                        if len(df_current) > 0 and "Rank" in df_current.columns:
                            num_top = min(3, len(df_current))
                            top_cols = st.columns(num_top)
                            for i in range(num_top):
                                row = df_current.iloc[i]
                                with top_cols[i]:
                                    badge = row.get("Rank_Badge", f"#{i+1}")
                                    name = row.get("participant_name", f"Speaker {i+1}")
                                    score = row.get("Composite_Score", 0.0)
                                    tier = str(row.get("Overall_Tier", "Proficient")).split(" ")[0]
                                    st.metric(
                                        label=f"{badge} {name}",
                                        value=f"{score:.2f} / 10.0",
                                        delta=tier,
                                    )
                                    st.caption(
                                        f"P: **{row.get('Participation_Score', 0):.2f}** | "
                                        f"F: **{row.get('Fluency_Score', 0):.2f}** | "
                                        f"V: **{row.get('Vocal_Delivery_Score', 0):.2f}** | "
                                        f"E: **{row.get('Etiquette_Score', 0):.2f}**"
                                    )
                                    feedback = row.get("Evaluator_Feedback", "")
                                    if feedback:
                                        st.info(feedback)

                        st.markdown("---")

                        # 2. Comprehensive Candidate Leaderboard Table
                        st.markdown("#### 📋 Full Candidate Ranking & Score Card")
                        rank_cols = [
                            "Rank_Badge", "participant_name", "speaker_id",
                            "Composite_Score", "Participation_Score", "Fluency_Score",
                            "Vocal_Delivery_Score", "Etiquette_Score", "Overall_Tier",
                            "Evaluator_Feedback"
                        ]
                        display_rank_cols = [c for c in rank_cols if c in df_current.columns]
                        df_rank_display = df_current[display_rank_cols].rename(columns={
                            "Rank_Badge": "Rank",
                            "participant_name": "Candidate Name",
                            "speaker_id": "Speaker ID",
                            "Composite_Score": "Composite (10.0)",
                            "Participation_Score": "Participation (30%)",
                            "Fluency_Score": "Fluency (25%)",
                            "Vocal_Delivery_Score": "Vocal Delivery (20%)",
                            "Etiquette_Score": "Etiquette (25%)",
                            "Overall_Tier": "Rubric Tier",
                            "Evaluator_Feedback": "Evaluator Assessment",
                        })
                        st.dataframe(df_rank_display, use_container_width=True)

                        # 3. Multi-Dimensional Performance Pie Charts
                        st.markdown("#### 🥧 Multi-Dimensional Performance Breakdown")
                        score_dims = ["Participation_Score", "Fluency_Score", "Vocal_Delivery_Score", "Etiquette_Score"]
                        dim_names = ["Participation", "Fluency", "Vocal Delivery", "Etiquette"]
                        dim_colors = ["#4F46E5", "#06B6D4", "#10B981", "#F59E0B"]

                        if all(c in df_current.columns for c in score_dims):
                            pie_tab1, pie_tab2, pie_tab3 = st.tabs([
                                "👥 All Participants (Side-by-Side)",
                                "🎯 Individual Participant Breakdown",
                                "🏆 Group Score Share",
                            ])

                            with pie_tab1:
                                n_parts = len(df_current)
                                if n_parts > 0:
                                    ncols = min(n_parts, 4)
                                    nrows = (n_parts + ncols - 1) // ncols
                                    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.4 * nrows), facecolor="white")
                                    axes_flat = [axes] if n_parts == 1 else list(axes.flat)

                                    for idx, (_, row) in enumerate(df_current.iterrows()):
                                        ax = axes_flat[idx]
                                        ax.set_facecolor("white")
                                        p_name = str(row["participant_name"])
                                        vals = [max(0.0, float(row.get(col, 0.0))) for col in score_dims]
                                        if sum(vals) > 0:
                                            wedges, texts, autotexts = ax.pie(
                                                vals,
                                                autopct="%1.0f%%",
                                                startangle=90,
                                                colors=dim_colors,
                                                pctdistance=0.74,
                                                wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
                                            )
                                            for at in autotexts:
                                                at.set_fontsize(8.5)
                                                at.set_weight("bold")
                                                at.set_color("white")
                                        else:
                                            ax.text(0.5, 0.5, "No Data", ha="center", va="center")
                                        comp = row.get("Composite_Score", row.get("composite_score", None))
                                        if comp is not None and pd.notna(comp):
                                            ax.text(0, 0, f"{float(comp):.1f}", ha="center", va="center", fontsize=11, fontweight="bold", color="#1e293b")
                                        ax.set_title(p_name, fontsize=11, fontweight="bold", color="#1e293b", pad=8)

                                    for j in range(idx + 1, len(axes_flat)):
                                        fig.delaxes(axes_flat[j])

                                    fig.legend(
                                        dim_names,
                                        loc="lower center",
                                        bbox_to_anchor=(0.5, -0.06),
                                        ncol=len(dim_names),
                                        frameon=True,
                                        fontsize=9.5,
                                    )
                                    plt.tight_layout()
                                    st.pyplot(fig, use_container_width=True)
                                    plt.close(fig)

                            with pie_tab2:
                                selected_p = st.selectbox(
                                    "Select Participant to View Dimension Breakdown:",
                                    df_current["participant_name"].tolist(),
                                    key="audio_pie_select_p",
                                )
                                row_p = df_current[df_current["participant_name"] == selected_p].iloc[0]
                                vals = [max(0.0, float(row_p.get(col, 0.0))) for col in score_dims]
                                labels_with_scores = [
                                    f"{name} ({val:.1f}/10)" for name, val in zip(dim_names, vals)
                                ]

                                col_chart, col_stats = st.columns([1.2, 1])
                                with col_chart:
                                    fig, ax = plt.subplots(figsize=(5, 4), facecolor="white")
                                    ax.set_facecolor("white")
                                    if sum(vals) > 0:
                                        wedges, texts, autotexts = ax.pie(
                                            vals,
                                            labels=labels_with_scores,
                                            autopct="%1.1f%%",
                                            startangle=90,
                                            colors=dim_colors,
                                            pctdistance=0.74,
                                            wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
                                            textprops=dict(fontsize=9, color="#1e293b"),
                                        )
                                        for at in autotexts:
                                            at.set_fontsize(8.5)
                                            at.set_weight("bold")
                                            at.set_color("white")
                                    else:
                                        ax.text(0.5, 0.5, "No Data", ha="center", va="center")
                                    comp = row_p.get("Composite_Score", None)
                                    comp_str = f" (Composite: {comp:.2f}/10)" if comp is not None and pd.notna(comp) else ""
                                    ax.set_title(f"{selected_p}{comp_str}", fontsize=12, fontweight="bold", color="#1e293b")
                                    plt.tight_layout()
                                    st.pyplot(fig, use_container_width=True)
                                    plt.close(fig)

                                with col_stats:
                                    st.markdown(f"**Score Breakdown for {selected_p}**")
                                    for name, val in zip(dim_names, vals):
                                        st.progress(min(1.0, max(0.0, val / 10.0)), text=f"{name}: {val:.1f} / 10.0")
                                    if "Evaluator_Feedback" in row_p and pd.notna(row_p["Evaluator_Feedback"]):
                                        st.info(f"💡 **Assessment:** {row_p['Evaluator_Feedback']}")

                            with pie_tab3:
                                fig, ax = plt.subplots(figsize=(6, 4.5), facecolor="white")
                                ax.set_facecolor("white")
                                comp_scores = [max(0.0, float(r)) if pd.notna(r) else 0.0 for r in df_current["Composite_Score"]]
                                cand_names = df_current["participant_name"].tolist()
                                cand_palette = ["#3b82f6", "#10b981", "#8b5cf6", "#f59e0b", "#ec4899", "#06b6d4", "#64748b"][:len(cand_names)]
                                if sum(comp_scores) > 0:
                                    max_score = max(comp_scores)
                                    explode = [0.06 if s == max_score else 0.0 for s in comp_scores]
                                    wedges, texts, autotexts = ax.pie(
                                        comp_scores,
                                        labels=cand_names,
                                        autopct="%1.1f%%",
                                        startangle=140,
                                        colors=cand_palette,
                                        explode=explode,
                                        wedgeprops=dict(edgecolor="white", linewidth=1.5),
                                        textprops=dict(fontsize=9.5, color="#1e293b"),
                                    )
                                    for at in autotexts:
                                        at.set_fontsize(9)
                                        at.set_weight("bold")
                                    ax.set_title("Relative Composite Score Share Across Candidates", fontsize=12, fontweight="bold", color="#1e293b", pad=12)
                                else:
                                    ax.text(0.5, 0.5, "No Score Data", ha="center", va="center")
                                plt.tight_layout()
                                st.pyplot(fig, use_container_width=True)
                                plt.close(fig)

                    with tab_feat:
                        st.subheader(f"👥 Participant Features ({result['participant_count']} speakers)")
                        summary_cols = [
                            "participant_name", "speaker_id", "speaking_time_sec",
                            "speaking_dominance", "number_of_turns", "speech_rate_words_per_sec",
                            "pause_count", "overlap_duration_sec", "interruption_count",
                            "pitch_mean_hz", "energy_mean", "quality_warnings"
                        ]
                        available_summary_cols = [c for c in summary_cols if c in df_current.columns]
                        st.dataframe(df_current[available_summary_cols], use_container_width=True)

                        with st.expander("🔍 Inspect 26 MFCC Summary Features (Means & Stds)"):
                            mfcc_cols = [c for c in df_current.columns if c.startswith("mfcc_")]
                            mfcc_display_cols = ["participant_name"] + mfcc_cols
                            st.dataframe(df_current[mfcc_display_cols], use_container_width=True)

                        with st.expander("📋 View Complete Canonical Feature Row"):
                            st.dataframe(df_current, use_container_width=True)

                    with tab_trans:
                        st.subheader(f"📝 Chronological Transcript ({len(result.get('segments', []))} segments)")
                        segments = result.get("segments", [])
                        if segments:
                            trans_rows = []
                            for seg in segments:
                                start_t = seg.get("start", 0.0)
                                end_t = seg.get("end", 0.0)
                                spk = seg.get("speaker", "UNKNOWN")
                                name = result.get("speaker_mapping", {}).get(spk, spk)
                                trans_rows.append({
                                    "Time": f"{int(start_t // 60):02d}:{start_t % 60:05.2f} – {int(end_t // 60):02d}:{end_t % 60:05.2f}",
                                    "Participant": name,
                                    "Speaker ID": spk,
                                    "Text": seg.get("text", "").strip(),
                                })
                            st.dataframe(pd.DataFrame(trans_rows), use_container_width=True, height=450)
                        else:
                            st.info("No transcript segments available.")

                    with tab_map:
                        st.subheader("🏷️ Speaker ID to Participant Name Mapping")
                        st.caption("Strict Intro-Based Attribution: Names are extracted exclusively from self-introductions in audio. Unnamed speakers retain their diarized IDs (`SPEAKER_A`, `SPEAKER_B`, etc.) with zero blind guessing.")
                        mapping_dict = result.get("speaker_mapping", {})
                        detected_dict = result.get("detected_names", {})
                        map_rows = []
                        for k, v in mapping_dict.items():
                            if k in detected_dict or v != k:
                                source = f"🎙️ Auto-detected from Introduction ('{v}')"
                            else:
                                source = "🏷️ Diarized Speaker ID (No introduction detected)"
                            map_rows.append({
                                "Speaker ID": k,
                                "Assigned Name": v,
                                "Resolution Source": source,
                            })
                        st.dataframe(pd.DataFrame(map_rows), use_container_width=True)

                    with tab_down:
                        st.subheader("💾 Download Generated Audit Files")
                        st.markdown(
                            f"All files for **{result['gd_id']}** are permanently stored on disk under:  \n"
                            f"`Audio Module/output/records/{result['gd_id']}/`"
                        )
                        c1, c2 = st.columns(2)
                        with c1:
                            # Rankings JSON
                            p_rank = Path(result.get("rankings_json_path", ""))
                            if p_rank.exists():
                                st.download_button(
                                    f"📥 Download {result['gd_id']} rankings.json",
                                    data=p_rank.read_bytes(),
                                    file_name=f"{result['gd_id']}_rankings.json",
                                    mime="application/json",
                                    use_container_width=True,
                                )
                            # Features JSON
                            p_json = Path(result["json_path"])
                            if p_json.exists():
                                st.download_button(
                                    f"📥 Download {result['gd_id']} audio_features.json",
                                    data=p_json.read_bytes(),
                                    file_name=f"{result['gd_id']}_audio_features.json",
                                    mime="application/json",
                                    use_container_width=True,
                                )
                            # Transcript JSON
                            p_trans = Path(result["transcript_json_path"])
                            if p_trans.exists():
                                st.download_button(
                                    f"📥 Download {result['gd_id']} transcript.json",
                                    data=p_trans.read_bytes(),
                                    file_name=f"{result['gd_id']}_transcript.json",
                                    mime="application/json",
                                    use_container_width=True,
                                )
                        with c2:
                            # Speaker-Wise Transcript JSON
                            p_spk_wise = Path(result["speaker_wise_json_path"])
                            if p_spk_wise.exists():
                                st.download_button(
                                    f"📥 Download {result['gd_id']} speaker_wise_transcript.json",
                                    data=p_spk_wise.read_bytes(),
                                    file_name=f"{result['gd_id']}_speaker_wise_transcript.json",
                                    mime="application/json",
                                    use_container_width=True,
                                )
                            # Master CSV
                            master_csv = Path(result["master_csv_path"])
                            if master_csv.exists():
                                st.download_button(
                                    "📥 Download Cumulative Master CSV",
                                    data=master_csv.read_bytes(),
                                    file_name="audio_features_master.csv",
                                    mime="text/csv",
                                    use_container_width=True,
                                )


            except Exception as exc:
                status_text.error(f"❌ Error during processing: {exc}")
                st.exception(exc)
