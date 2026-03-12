"""Streamlit dashboard for Nightrun.

Provides:
- Session management UI
- Experiment tree visualization
- Metric charts
- Real-time status updates
"""
import streamlit as st
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from typing import Optional

API_URL = "http://localhost:8000"


def main():
    st.set_page_config(page_title="Nightrun", page_icon="🌙", layout="wide")
    st.title("🌙 Nightrun - ML Experiment Platform")

    # Sidebar
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Page", ["Sessions", "New Session", "Results"])

    if page == "New Session":
        render_new_session()
    elif page == "Sessions":
        render_sessions()
    elif page == "Results":
        render_results()


def render_new_session():
    st.header("Create New Session")

    col1, col2 = st.columns(2)

    with col1:
        framework = st.selectbox("Framework", ["trl", "axolotl", "unsloth", "llama_factory"])
        base_model = st.text_input("Base Model", "meta-llama/Llama-3-8B")
        dataset_path = st.text_input("Dataset Path", "/data/train.jsonl")
        metric_name = st.selectbox("Target Metric", ["accuracy", "f1", "loss", "perplexity"])

    with col2:
        max_depth = st.slider("Max Depth", 1, 10, 5)
        dry_run = st.checkbox("Dry Run Mode", value=True)
        seeds = st.text_input("Seeds (comma-separated)", "42,43,44")
        budget = st.number_input("GPU Hour Budget (0 = unlimited)", 0.0, 1000.0, 0.0)

    # Config overrides
    st.subheader("Config Overrides (JSON)")
    config_json = st.text_area("Config", '{"learning_rate": 1e-4}')

    if st.button("Create Session", type="primary"):
        try:
            import json
            seed_list = [int(s.strip()) for s in seeds.split(",")]
            config = json.loads(config_json)

            resp = requests.post(f"{API_URL}/sessions", json={
                "framework": framework,
                "base_model": base_model,
                "dataset_path": dataset_path,
                "metric_name": metric_name,
                "max_depth": max_depth,
                "dry_run": dry_run,
                "seeds": seed_list,
                "budget_gpu_hours": budget if budget > 0 else None,
                "config": config,
            })

            if resp.ok:
                data = resp.json()
                st.success(f"Session created: {data['session_id']}")
                if data.get("warnings"):
                    st.warning(f"Warnings: {data['warnings']}")
            else:
                st.error(f"Error: {resp.json()}")
        except Exception as e:
            st.error(f"Error: {e}")


def render_sessions():
    st.header("Active Sessions")

    session_id = st.text_input("Session ID")

    if session_id:
        try:
            resp = requests.get(f"{API_URL}/sessions/{session_id}")
            if resp.ok:
                session = resp.json()

                col1, col2, col3 = st.columns(3)
                col1.metric("Status", session["status"])
                col2.metric("Best Score", session.get("best_score", "N/A"))
                col3.metric("Experiments", len(session.get("results", [])))

                # Start/Stop buttons
                bcol1, bcol2 = st.columns(2)
                with bcol1:
                    if st.button("Start") and session["status"] == "pending":
                        requests.post(f"{API_URL}/sessions/{session_id}/start")
                        st.rerun()
                with bcol2:
                    if st.button("Stop") and session["status"] == "running":
                        requests.post(f"{API_URL}/sessions/{session_id}/stop")
                        st.rerun()

                # Results table
                results = session.get("results", [])
                if results:
                    df = pd.DataFrame(results)
                    st.dataframe(df)
            else:
                st.error("Session not found")
        except requests.ConnectionError:
            st.error("Cannot connect to API. Is the server running?")


def render_results():
    st.header("Experiment Results")

    session_id = st.text_input("Session ID for Results")

    if session_id:
        try:
            resp = requests.get(f"{API_URL}/sessions/{session_id}")
            if not resp.ok:
                st.error("Session not found")
                return

            session = resp.json()
            results = session.get("results", [])

            if not results:
                st.info("No results yet.")
                return

            # Metric over time
            df = pd.DataFrame(results)
            if "metric_value" in df.columns:
                fig = px.line(df, y="metric_value", title="Metric Over Experiments")
                fig.update_layout(xaxis_title="Experiment #", yaxis_title="Metric Value")
                st.plotly_chart(fig, use_container_width=True)

            # CAEI scores
            if "caei_score" in df.columns:
                fig2 = px.bar(df, y="caei_score", title="CAEI Scores")
                st.plotly_chart(fig2, use_container_width=True)

            # Tree view
            tree_resp = requests.get(f"{API_URL}/sessions/{session_id}/tree")
            if tree_resp.ok:
                tree_data = tree_resp.json()
                st.subheader("Experiment Tree")
                st.json(tree_data["tree"])

        except requests.ConnectionError:
            st.error("Cannot connect to API.")


if __name__ == "__main__":
    main()
