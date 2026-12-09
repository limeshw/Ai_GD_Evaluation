from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("torch").setLevel(logging.ERROR)

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(MODULE_DIR) in sys.path:
    sys.path.remove(str(MODULE_DIR))
sys.path.insert(0, str(MODULE_DIR))

from config import CONFIG
import storage
from pipeline import process_gd_text_record
from text_evaluation import PARAMETERS


st.set_page_config(
    page_title="Text Evaluation Module",
    page_icon="📝",
    layout="wide",
)

st.title("📝 GD Text Evaluation & Candidate Ranking Module")
st.caption("Automated Semantic, NLP & LLM Rubric Evaluation (Qwen 3.5 via Ollama)")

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
                file_name="text_features_master.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error reading master CSV: {e}")
    else:
        st.info("No records in master CSV yet. Process your first GD recording to initialize.")

    st.markdown("---")
    st.markdown("### ⚙️ Engine Parameters")
    st.markdown(f"- **LLM Evaluator:** {CONFIG.OLLAMA_MODEL}")
    st.markdown(f"- **Embedding Model:** {CONFIG.EMBEDDING_MODEL}")
    st.markdown("- **Rubrics & Weights:**")
    st.markdown("  - Analytical Skill (20%)")
    st.markdown("  - Topic Relevance (20%)")
    st.markdown("  - Participation (15%)")
    st.markdown("  - Communication (15%)")
    st.markdown("  - Leadership (15%)")
    st.markdown("  - Quantitative Knowledge (15%)")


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
    help="Upload original audio file. It will be permanently archived in the Text Module audio/ directory.",
)

reprocess_checkbox = st.checkbox(
    "Allow re-processing if audio content is identical to an existing run",
    value=False,
    help="Check this if you intentionally want to re-run an audio file that was previously processed.",
)

if st.button("🚀 Run Text Evaluation Pipeline", type="primary", use_container_width=True):
    if not uploaded_file:
        st.error("Please upload an audio file first.")
    elif not topic_input.strip():
        st.error("Please enter a GD Topic.")
    else:
        file_bytes = uploaded_file.getvalue()
        orig_name = uploaded_file.name

        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def update_ui(msg: str, pct: float):
            status_text.info(f"⏳ {msg}")
            progress_bar.progress(pct)

        with st.spinner("Processing recording through Text Evaluation pipeline..."):
            try:
                result = process_gd_text_record(
                    audio_bytes=file_bytes,
                    original_filename=orig_name,
                    topic=topic_input.strip(),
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
                    status_text.success(" Text evaluation completed and audit records saved!")
                    progress_bar.progress(1.0)

                    st.success(
                        f"**Success!** Recording **{result['gd_id']}** archived to `{result['archived_audio_path']}` "
                        f"and appended to `{result['master_csv_path']}`."
                    )

                    participants = result["participants"]
                    df_current = pd.DataFrame(participants)

                    # Tabbed Result View
                    tab_rank, tab_feat, tab_trans, tab_map, tab_down = st.tabs([
                        "🏆 Leaderboard & Rankings",
                        "📊 Participant Text Features",
                        "📝 Transcript & Alignment",
                        "🏷️ Speaker & Name Mapping",
                        "💾 Download All Audit Files",
                    ])

                    with tab_rank:
                        st.subheader(f"🏆 Executive Text Leaderboard — {result['topic']}")
                        st.caption(
                            f"Model: **{CONFIG.OLLAMA_MODEL} via Ollama** | "
                            "Criteria: **Analytical (20%)**, **Relevance (20%)**, **Participation (15%)**, **Communication (15%)**, **Leadership (15%)**, **Quantitative (15%)**"
                        )

                        # 1. Top 3 Podium Metric Cards
                        if len(df_current) > 0 and "rank" in df_current.columns:
                            num_top = min(3, len(df_current))
                            top_cols = st.columns(num_top)
                            for i in range(num_top):
                                row = df_current.iloc[i]
                                with top_cols[i]:
                                    badge = row.get("rank_badge", f"#{i+1}")
                                    name = row.get("participant_name", f"Speaker {i+1}")
                                    score = row.get("text_score", 0.0)
                                    tier = str(row.get("overall_tier", "Proficient")).split(" ")[0]
                                    st.metric(
                                        label=f"{badge} {name}",
                                        value=f"{score:.2f} / 10.0",
                                        delta=tier,
                                    )
                                    st.caption(
                                        f"Anal: **{row.get('analytical_skill_score', '-')}** | "
                                        f"Relev: **{row.get('topic_relevance_score', '-')}** | "
                                        f"Part: **{row.get('participation_score', '-')}** | "
                                        f"Comm: **{row.get('communication_score', '-')}**"
                                    )

                        st.markdown("---")

                        # 2. Comprehensive Candidate Leaderboard Table
                        st.markdown("#### 📋 Full Candidate Text Score Card")
                        rank_cols = [
                            "rank_badge", "participant_name", "speaker_id",
                            "text_score", "overall_tier", "rubric_coverage",
                            "analytical_skill_score", "topic_relevance_score",
                            "participation_score", "communication_score",
                            "leadership_score", "quantitative_knowledge_score",
                        ]
                        display_rank_cols = [c for c in rank_cols if c in df_current.columns]
                        df_rank_display = df_current[display_rank_cols].rename(columns={
                            "rank_badge": "Rank",
                            "participant_name": "Candidate Name",
                            "speaker_id": "Speaker ID",
                            "text_score": "Composite Score (10.0)",
                            "overall_tier": "Rubric Tier",
                            "rubric_coverage": "Coverage",
                            "analytical_skill_score": "Analytical (20%)",
                            "topic_relevance_score": "Relevance (20%)",
                            "participation_score": "Participation (15%)",
                            "communication_score": "Communication (15%)",
                            "leadership_score": "Leadership (15%)",
                            "quantitative_knowledge_score": "Quantitative (15%)",
                        })
                        st.dataframe(df_rank_display, use_container_width=True)

                        # 3. Multi-Dimensional Performance Pie Charts
                        st.markdown("#### 🥧 Multi-Dimensional Text Performance Breakdown")
                        score_dims = [
                            "analytical_skill_score", "topic_relevance_score",
                            "participation_score", "communication_score", "leadership_score"
                        ]
                        dim_names = ["Analytical", "Topic Relevance", "Participation", "Communication", "Leadership"]
                        dim_colors = ["#4F46E5", "#06B6D4", "#10B981", "#F59E0B", "#EC4899"]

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
                                        vals = [max(0.0, float(row.get(col, 0.0) if pd.notna(row.get(col)) else 0.0)) for col in score_dims]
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
                                        comp = row.get("text_score", row.get("Text_Score", None))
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
                                    key="text_pie_select_p",
                                )
                                row_p = df_current[df_current["participant_name"] == selected_p].iloc[0]
                                vals = [max(0.0, float(row_p.get(col, 0.0) if pd.notna(row_p.get(col)) else 0.0)) for col in score_dims]
                                labels_with_scores = [
                                    f"{name} ({val:.1f}/10)" for name, val in zip(dim_names, vals)
                                ]

                                col_chart, col_stats = st.columns([1.2, 1])
                                with col_chart:
                                    fig, ax = plt.subplots(figsize=(5.2, 4.2), facecolor="white")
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
                                            textprops=dict(fontsize=8.5, color="#1e293b"),
                                        )
                                        for at in autotexts:
                                            at.set_fontsize(8.5)
                                            at.set_weight("bold")
                                            at.set_color("white")
                                    else:
                                        ax.text(0.5, 0.5, "No Data", ha="center", va="center")
                                    comp = row_p.get("text_score", None)
                                    comp_str = f" (Text Score: {comp:.2f}/10)" if comp is not None and pd.notna(comp) else ""
                                    ax.set_title(f"{selected_p}{comp_str}", fontsize=12, fontweight="bold", color="#1e293b")
                                    plt.tight_layout()
                                    st.pyplot(fig, use_container_width=True)
                                    plt.close(fig)

                                with col_stats:
                                    st.markdown(f"**Score Breakdown for {selected_p}**")
                                    for name, val in zip(dim_names, vals):
                                        st.progress(min(1.0, max(0.0, val / 10.0)), text=f"{name}: {val:.1f} / 10.0")
                                    tier = row_p.get("overall_tier", "")
                                    if tier:
                                        st.caption(f"🏅 **Performance Tier:** {tier}")

                            with pie_tab3:
                                fig, ax = plt.subplots(figsize=(6, 4.5), facecolor="white")
                                ax.set_facecolor("white")
                                comp_scores = [max(0.0, float(r)) if pd.notna(r) else 0.0 for r in df_current["text_score"]]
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
                                    ax.set_title("Relative Text Score Share Across Candidates", fontsize=12, fontweight="bold", color="#1e293b", pad=12)
                                else:
                                    ax.text(0.5, 0.5, "No Score Data", ha="center", va="center")
                                plt.tight_layout()
                                st.pyplot(fig, use_container_width=True)
                                plt.close(fig)

                        # 4. Detailed Qualitative LLM Justifications
                        st.markdown("#### 💬 Qualitative Assessment & Transcript Evidence")
                        for p in participants:
                            with st.expander(f"🔍 Evaluator Notes: {p['participant_name']} (Score: {p['text_score']}/10)"):
                                for param in PARAMETERS:
                                    sc = p.get(f"{param}_score")
                                    st.markdown(f"**{param.replace('_', ' ').title()}:** {sc if sc is not None else 'Not Demonstrated'}/10")
                                    ev = p.get(f"{param}_evidence")
                                    if ev:
                                        st.caption(f"*Evidence:* \"{ev}\"")
                                    ju = p.get(f"{param}_justification")
                                    if ju:
                                        st.write(ju)
                                    st.markdown("---")

                    with tab_feat:
                        st.subheader(f"👥 Participant NLP & Lexical Features ({result['participant_count']} speakers)")
                        features_list = []
                        for p in participants:
                            f = dict(p.get("features", {}))
                            f["participant_name"] = p["participant_name"]
                            f["speaker_id"] = p["speaker_id"]
                            features_list.append(f)
                        df_feats = pd.DataFrame(features_list)
                        summary_feat_cols = [
                            "participant_name", "speaker_id", "word_count", "sentence_count",
                            "average_sentence_length", "ttr", "mtld", "topic_similarity",
                            "topic_coverage", "number_of_quantitative_statements"
                        ]
                        avail_feat_cols = [c for c in summary_feat_cols if c in df_feats.columns]
                        st.dataframe(df_feats[avail_feat_cols], use_container_width=True)

                        with st.expander("📋 View Complete Normalized Feature Matrix"):
                            st.dataframe(df_feats, use_container_width=True)

                    with tab_trans:
                        st.subheader(f"📝 Chronological Transcript ({len(result.get('segments', []))} segments)")
                        segments = result.get("segments", [])
                        if segments:
                            trans_rows = []
                            for seg in segments:
                                start_t = seg.get("start", 0.0)
                                end_t = seg.get("end", 0.0)
                                spk = seg.get("speaker_id") or seg.get("speaker", "UNKNOWN")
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
                            f"`Text Module/output/records/{result['gd_id']}/`"
                        )
                        c1, c2 = st.columns(2)
                        with c1:
                            p_rank = Path(result.get("rankings_json_path", ""))
                            if p_rank.exists():
                                st.download_button(
                                    f"📥 Download {result['gd_id']} rankings.json",
                                    data=p_rank.read_bytes(),
                                    file_name=f"{result['gd_id']}_rankings.json",
                                    mime="application/json",
                                    use_container_width=True,
                                )
                            p_eval = Path(result["evaluation_json_path"])
                            if p_eval.exists():
                                st.download_button(
                                    f"📥 Download {result['gd_id']} text_evaluation.json",
                                    data=p_eval.read_bytes(),
                                    file_name=f"{result['gd_id']}_text_evaluation.json",
                                    mime="application/json",
                                    use_container_width=True,
                                )
                            p_feat = Path(result["features_json_path"])
                            if p_feat.exists():
                                st.download_button(
                                    f"📥 Download {result['gd_id']} text_features.json",
                                    data=p_feat.read_bytes(),
                                    file_name=f"{result['gd_id']}_text_features.json",
                                    mime="application/json",
                                    use_container_width=True,
                                )
                        with c2:
                            p_trans = Path(result["transcript_json_path"])
                            if p_trans.exists():
                                st.download_button(
                                    f"📥 Download {result['gd_id']} transcript.json",
                                    data=p_trans.read_bytes(),
                                    file_name=f"{result['gd_id']}_transcript.json",
                                    mime="application/json",
                                    use_container_width=True,
                                )
                            p_spk_wise = Path(result["speaker_wise_json_path"])
                            if p_spk_wise.exists():
                                st.download_button(
                                    f"📥 Download {result['gd_id']} speaker_wise_transcript.json",
                                    data=p_spk_wise.read_bytes(),
                                    file_name=f"{result['gd_id']}_speaker_wise_transcript.json",
                                    mime="application/json",
                                    use_container_width=True,
                                )
                            master_csv = Path(result["master_csv_path"])
                            if master_csv.exists():
                                st.download_button(
                                    "📥 Download Cumulative Master CSV",
                                    data=master_csv.read_bytes(),
                                    file_name="text_features_master.csv",
                                    mime="text/csv",
                                    use_container_width=True,
                                )

            except Exception as exc:
                status_text.error(f"❌ Error during processing: {exc}")
                st.exception(exc)
