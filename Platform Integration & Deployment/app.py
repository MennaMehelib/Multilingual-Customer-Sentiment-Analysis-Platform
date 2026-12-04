import streamlit as st
import pandas as pd
from pipeline import analyze_feedback, analyze_batch
from utils import extract_youtube_video_id, fetch_youtube_comments

st.set_page_config(
    page_title="Multilingual Sentiment Analysis",
    page_icon="🌍",
    layout="centered"
)
# Custom CSS for a cleaner modern UI
st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, #1e293b 0%, #0b1120 55%, #070b14 100%);
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.16), rgba(16, 185, 129, 0.10));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 16px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.5rem;
        }
        .hero-banner h1 {
            margin: 0;
            font-size: 2rem;
        }
        .hero-banner p {
            margin: 0.4rem 0 0 0;
            color: #cbd5e1;
        }
        div[data-testid="stMetric"] {
            background-color: rgba(30, 41, 59, 0.75);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 12px;
            padding: 0.85rem 1rem;
        }
        .stButton > button[kind="primary"] {
            border-radius: 10px;
            font-weight: 600;
            padding: 0.5rem 1.4rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-banner">
        <h1>🌍 Multilingual Customer Sentiment Analysis</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_batch, tab_yt = st.tabs(["Live Analysis", "Batch Processing", "YouTube Comments"])
# Tab 1: Single Feedback Analysis
with tab_live:
    st.markdown("### Analyze Single Feedback")
    feedback_text = st.text_area(
        "Customer Feedback:",
        height=120,
        placeholder="Type feedback here..."
    )

    if st.button("Analyze Feedback", type="primary"):
        if feedback_text.strip() == "":
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing feedback..."):
                result = analyze_feedback(feedback_text)

                st.markdown("### Analysis Results:")
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.info(f"**Language:** {result['language']}")
                with col2:
                    if result["sentiment"] == "Positive":
                        st.success("**Sentiment:** Positive 😊")
                    elif result["sentiment"] == "Negative":
                        st.error("**Sentiment:** Negative 😡")
                    else:
                        st.warning("**Sentiment:** Neutral 😐")
                with col3:
                    st.metric(
                        label="Confidence Score",
                        value=f"{result['confidence'] * 100:.1f}%"
                    )

                st.progress(result["confidence"])

# Tab 2: Batch CSV Analysis
with tab_batch:
    st.markdown("### Upload CSV for Bulk Analysis")
    uploaded_file = st.file_uploader(
        "Upload a CSV file containing customer feedback",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except UnicodeDecodeError:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding="latin-1")

        if df.empty:
            st.warning("The uploaded CSV file is empty.")
        else:
            st.markdown("#### Data Preview")
            st.dataframe(df.head(5), use_container_width=True)

            # Detect the most likely text column as default
            text_columns = df.columns.tolist()
            default_idx = 0
            for i, col in enumerate(text_columns):
                if col.lower() in {"text", "feedback", "review", "comment", "message"}:
                    default_idx = i
                    break

            selected_col = st.selectbox(
                "Select the column containing customer feedback:",
                options=text_columns,
                index=default_idx
            )

            if st.button("Run Batch Analysis", type="primary"):
                valid_df = df.dropna(subset=[selected_col]).copy()

                if valid_df.empty:
                    st.warning("No valid text entries found in the selected column.")
                else:
                    progress_bar = st.progress(0.0)
                    status_text = st.empty()
                    status_text.text("Running model inference...")

                    def update_progress(value):
                        progress_bar.progress(value)

                    batch_results = analyze_batch(
                        valid_df[selected_col].tolist(),
                        batch_size=16,
                        progress_callback=update_progress
                    )

                    status_text.empty()
                    valid_df["Detected Language"] = [r["language"] for r in batch_results]
                    valid_df["Sentiment"] = [r["sentiment"] for r in batch_results]
                    valid_df["Confidence (%)"] = [round(r["confidence"] * 100, 1) for r in batch_results]

                    st.success(f"Analysis completed for {len(valid_df)} records.")

                    # Summary metrics
                    counts = valid_df["Sentiment"].value_counts()
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Total", len(valid_df))
                    m2.metric("Positive", int(counts.get("Positive", 0)))
                    m3.metric("Negative", int(counts.get("Negative", 0)))
                    m4.metric("Neutral", int(counts.get("Neutral", 0)))

                    st.markdown("#### Sentiment Distribution")
                    st.bar_chart(counts)

                    st.markdown("#### Detailed Results")
                    st.dataframe(valid_df, use_container_width=True)

                    # Export with utf-8-sig so Arabic and Chinese display properly in Excel
                    csv_data = valid_df.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="Download Results as CSV",
                        data=csv_data,
                        file_name="sentiment_analysis_results.csv",
                        mime="text/csv"
                    )


# Tab 3: YouTube Comments Analysis
with tab_yt:
    st.markdown("### Analyze YouTube Video Comments")

    yt_api_key = st.text_input(
        "YouTube Data API v3 Key:",
        type="password",
        placeholder="Paste your API key (AIza...)"
    )

    video_input = st.text_input(
        "YouTube Video URL or Video ID:",
        placeholder="https://www.youtube.com/watch?v=... or 11-char Video ID"
    )

    max_comments = st.slider(
        "Maximum comments to fetch:",
        min_value=10,
        max_value=200,
        value=50,
        step=10
    )

    if st.button("Fetch & Analyze Comments", type="primary", key="yt_analyze_btn"):
        video_id = extract_youtube_video_id(video_input)

        if not yt_api_key.strip():
            st.warning("Please enter your YouTube Data API v3 key.")
        elif not video_id:
            st.warning("Please enter a valid YouTube URL or 11-character Video ID.")
        else:
            try:
                with st.spinner("Fetching comments from YouTube..."):
                    raw_comments = fetch_youtube_comments(
                        video_id=video_id,
                        api_key=yt_api_key,
                        max_comments=max_comments
                    )

                if not raw_comments:
                    st.info("No comments found or comments are disabled on this video.")
                else:
                    df_yt = pd.DataFrame(raw_comments)

                    progress_bar = st.progress(0.0)
                    status_text = st.empty()
                    status_text.text("Running model inference on YouTube comments...")

                    def update_yt_progress(value):
                        progress_bar.progress(value)

                    yt_results = analyze_batch(
                        df_yt["text"].tolist(),
                        batch_size=16,
                        progress_callback=update_yt_progress
                    )

                    status_text.empty()
                    df_yt["Detected Language"] = [r["language"] for r in yt_results]
                    df_yt["Sentiment"] = [r["sentiment"] for r in yt_results]
                    df_yt["Confidence (%)"] = [round(r["confidence"] * 100, 1) for r in yt_results]

                    st.success(f"Analysis completed for {len(df_yt)} comments (Video ID: {video_id}).")

                    counts = df_yt["Sentiment"].value_counts()
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Total", len(df_yt))
                    m2.metric("Positive", int(counts.get("Positive", 0)))
                    m3.metric("Negative", int(counts.get("Negative", 0)))
                    m4.metric("Neutral", int(counts.get("Neutral", 0)))

                    st.markdown("#### Sentiment Distribution")
                    st.bar_chart(counts)

                    st.markdown("#### Detailed Results")
                    st.dataframe(df_yt, use_container_width=True)

                    csv_yt = df_yt.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        label="Download YouTube Results as CSV",
                        data=csv_yt,
                        file_name=f"youtube_{video_id}_sentiment.csv",
                        mime="text/csv",
                        key="download_yt_csv"
                    )
            except Exception as exc:
                st.error(f"Error fetching comments: {exc}")                    