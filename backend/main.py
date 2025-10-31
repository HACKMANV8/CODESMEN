# backend/main.py
from fastapi import FastAPI, Form, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
from .database import init_db, save_plan, save_feedback, get_dashboard_stats
from .ocr_processor import extract_from_image
from .ai_planner import get_ai_plan
from .feedback_handler import analyze_sentiment

init_db()

app = FastAPI(
    title="MVp - Medication Victory Plan",
    description="OCR + AI + Kaggle DrugBank + Sentiment",
    version="5.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PlanRequest(BaseModel):
    name: str
    dose: str
    frequency: str
    source: Optional[str] = "manual"

class FeedbackRequest(BaseModel):
    med: str
    feedback: str
    source: Optional[str] = "web"

@app.post("/api/ocr")
async def ocr_upload(file: UploadFile = File(...)):
    allowed = ["image/png", "image/jpeg", "image/jpg", "application/pdf"]
    if file.content_type not in allowed:
        raise HTTPException(400, "Only PNG, JPG, PDF allowed")

    content = await file.read()
    result = extract_from_image(content, file.content_type)

    return {
        "parsed": {
            "name": result["name"],
            "dose": result["dose"]
        },
        "confidence": result.get("confidence", 0)
    }

@app.post("/api/plan")
async def get_plan(request: PlanRequest):
    med_key = f"{request.name.lower().strip()} {request.dose.lower().strip()}"
    advice = get_ai_plan(request.name, request.dose, request.frequency)
    save_plan(request.name, request.dose, request.frequency, advice, request.source)
    return {"med": med_key, "advice": advice, "source": request.source}

@app.post("/api/feedback")
async def submit_feedback(request: FeedbackRequest):
    sentiment = analyze_sentiment(request.feedback)
    save_feedback(request.med.lower(), request.feedback, sentiment, request.source)
    return {"sentiment": sentiment}

@app.get("/api/dashboard")
async def dashboard():
    return get_dashboard_stats()

@app.post("/v1/medication/plan")
async def v1_plan(name: str = Form(...), dose: str = Form(...), frequency: str = Form(...), source: str = Form("api")):
    request = PlanRequest(name=name, dose=dose, frequency=frequency, source=source)
    return await get_plan(request)

@app.post("/v1/medication/feedback")
async def v1_feedback(med: str = Form(...), feedback: str = Form(...), source: str = Form("api")):
    request = FeedbackRequest(med=med, feedback=feedback, source=source)
    return await submit_feedback(request)

@app.get("/v1/dashboard")
async def v1_dashboard():
    return await dashboard()
