import os
import sys
import pandas as pd
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from config import EMBEDDING_TABLE_PATH, FEATURE_COLS, DEFAULT_TOP_K
from data_loader import load_local_features
from recommender import (
    build_similarity_matrices,
    recommend_players,
    recommend_players_embedding,
    get_player_options
)
from evaluation import compare_models

st.set_page_config(
    page_title="Smart Scouting Recommendation System",
    page_icon="⚽",
    layout="wide"
)

st.title("🔍 Similar Player Recommendation")

@st.cache_data
def load_data():
    df = load_local_features()
    embedding_df = pd.read_parquet(EMBEDDING_TABLE_PATH)
    return df, embedding_df

@st.cache_resource
def build_matrices(df):
    feature_cols = FEATURE_COLS
    return build_similarity_matrices(df, feature_cols)

df, embedding_df = load_data()
sim_matrices = build_matrices(df)

player_options = get_player_options(df)
selected_label = st.selectbox("Select a player", player_options["label"].tolist())

selected_row = player_options[player_options["label"] == selected_label].iloc[0]
player_id = str(selected_row["player_key"])
player_name = selected_row["player_name"]
player_position = selected_row["position_group"]

st.write(f"**Selected Player:** {player_name}")
st.write(f"**Position:** {player_position}")

top_k = st.slider("Top K", min_value=3, max_value=10, value=5)
same_position_only = st.checkbox("Same position only", value=True)

if st.button("Run Recommendation", key="run_button"):

    baseline_result = recommend_players(
        df=df,
        sim_matrices=sim_matrices,
        player_id=player_id,
        top_k=top_k,
        method="cosine",
        same_position_only=same_position_only
    )

    embed_result = recommend_players_embedding(
        embedding_df=embedding_df,
        player_id=player_id,
        top_k=top_k,
        same_position_only=same_position_only
    )

    # 格式化分数
    baseline_result = baseline_result.copy()
    embed_result = embed_result.copy()

    baseline_result["similarity_score"] = baseline_result["similarity_score"].round(3)
    embed_result["similarity_score"] = embed_result["similarity_score"].round(3)

    show_cols = ["player_name", "position_group", "similarity_score"]

    col1, col2 = st.columns([1.2, 1.2])

    with col1:
        st.subheader("📊 Baseline (Cosine)")
        st.dataframe(
            baseline_result[show_cols],
            use_container_width=True,
            hide_index=True
        )

    with col2:
        st.subheader("🤖 Autoencoder Embedding (6d)")
        st.dataframe(
            embed_result[show_cols],
            use_container_width=True,
            hide_index=True
        )

    summary = compare_models(
        baseline_df=baseline_result,
        embedding_df=embed_result,
        target_position=player_position
    )

    metric_dict = dict(zip(summary["metric"], summary["value"]))

    st.markdown("---")
    st.subheader("📈 Evaluation Summary")

    m1, m2, m3 = st.columns(3)
    m4, m5 = st.columns(2)

    with m1:
        st.metric("Overlap@K", f"{int(metric_dict['overlap_count'])}/{top_k}")

    with m2:
        st.metric("Baseline Purity", f"{metric_dict['baseline_position_purity']:.3f}")

    with m3:
        st.metric("Embedding Purity", f"{metric_dict['embedding_position_purity']:.3f}")

    with m4:
        st.metric("Baseline Avg Sim", f"{metric_dict['baseline_avg_similarity']:.3f}")

    with m5:
        st.metric("Embedding Avg Sim", f"{metric_dict['embedding_avg_similarity']:.3f}")

    baseline_ids = set(baseline_result["player_key"].astype(str))
    embed_ids = set(embed_result["player_key"].astype(str))
    overlap_ids = baseline_ids & embed_ids

    if overlap_ids:
        overlap_names = embed_result[
            embed_result["player_key"].astype(str).isin(overlap_ids)
        ]["player_name"].tolist()
        st.write("**Common recommended players:**", overlap_names)