import os
import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from utils import detect_language

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "saved_model")
MAX_LEN = 64


@st.cache_resource
def load_model():
    """Load the fine-tuned XLM-RoBERTa model and tokenizer once into memory."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device).eval()
    return tokenizer, model, device


def analyze_feedback(text):
    """Run sentiment inference on a single feedback text."""
    tokenizer, model, device = load_model()
    lang = detect_language(text)

    enc = tokenizer(
        [text],
        truncation=True,
        max_length=MAX_LEN,
        padding=True,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        probs = model(**enc).logits.softmax(-1).cpu()

    pred_idx = int(probs.argmax(1)[0])
    confidence = float(probs.max(1).values[0])
    label = str(model.config.id2label[pred_idx]).strip().capitalize()

    return {
        "text": text,
        "language": lang.upper(),
        "sentiment": label,
        "confidence": min(max(round(confidence, 4), 0.0), 1.0)
    }


def analyze_batch(texts, batch_size=16, progress_callback=None):
    """Run sentiment inference on a list of texts in mini-batches."""
    tokenizer, model, device = load_model()
    results = []
    cleaned_texts = [str(t).strip() if t is not None else "" for t in texts]
    total = len(cleaned_texts)

    for start in range(0, total, batch_size):
        batch = cleaned_texts[start:start + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            max_length=MAX_LEN,
            padding=True,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            probs = model(**enc).logits.softmax(-1).cpu()

        pred_indices = probs.argmax(1).tolist()
        confidences = probs.max(1).values.tolist()

        for text, pred_idx, conf in zip(batch, pred_indices, confidences):
            label = str(model.config.id2label[int(pred_idx)]).strip().capitalize()
            results.append({
                "language": detect_language(text).upper(),
                "sentiment": label,
                "confidence": min(max(round(float(conf), 4), 0.0), 1.0)
            })

        if progress_callback:
            progress_callback(min((start + len(batch)) / total, 1.0))

    return results