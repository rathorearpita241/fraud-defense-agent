from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from model import FraudModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = FraudModel()


class Message(BaseModel):
    text: str


@app.get("/")
def home():
    return {"message": "AI Fraud Defense Agent Running"}


@app.post("/analyze")
def analyze_message(msg: Message):
    prob = model.predict(msg.text)

    if prob > 0.7:
        risk = "High"
        action = "Alert User & Flag Message"
    elif prob > 0.4:
        risk = "Medium"
        action = "Monitor"
    else:
        risk = "Low"
        action = "No Action"

    return {
        "fraud_probability": float(prob),
        "risk_level": risk,
        "recommended_action": action
    }
