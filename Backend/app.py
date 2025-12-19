from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(title="Veritas Intel – Fake News Analysis API")

# CORS (safe for demo / portfolio)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_PATH = "./fake_news_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

class NewsRequest(BaseModel):
    text: str


@app.post("/predict")
def predict(req: NewsRequest):
    inputs = tokenizer(
        req.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1).squeeze()

    prob_real = probs[0].item()
    prob_fake = probs[1].item()

    # 🔍 Threshold-based decision (Path 3)
    if prob_fake >= 0.85:
        verdict = "FAKE"
        note = "High confidence fake-like linguistic patterns detected"
    elif prob_real >= 0.85:
        verdict = "REAL"
        note = "High confidence credible-news linguistic patterns detected"
    else:
        verdict = "UNCERTAIN"
        note = "Mixed signals — manual fact-checking recommended"

    return {
        "verdict": verdict,
        "confidence": round(max(prob_real, prob_fake) * 100, 2),
        "prob_real": round(prob_real, 4),
        "prob_fake": round(prob_fake, 4),
        "note": note
    }
