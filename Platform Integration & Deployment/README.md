# Platform Integration & Deployment — Multilingual Sentiment Analysis

Interactive Streamlit dashboard for real-time and batch multilingual customer sentiment analysis powered by a fine-tuned **XLM-RoBERTa** model (Arabic, English, and Chinese).

## Features
- **Live Feedback Analysis:** Real-time language detection, sentiment classification (`Positive`, `Negative`, `Neutral`), and confidence score visualization.
- **Batch CSV Processing:** Upload CSV files for bulk inference, view summary metrics and charts, and export UTF-8 results ready for Excel.
- **YouTube Comments Analysis:** Fetch and analyze real-time comments from any YouTube video (via URL or Video ID) using the YouTube Data API v3, complete with summary metrics, charts, and CSV export.

## Setup & Local Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download model weights:**
   Download the fine-tuned XLM-RoBERTa weights (~803 MB zip) from [Google Drive](https://drive.google.com/file/d/1YNEesY9qzzsh1jQUOsAhaWS9zy3SvvZk/view?usp=sharing) and extract the files into:
   ```text
   models/saved_model/
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```