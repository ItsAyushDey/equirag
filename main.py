from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import csv
import io
import os
from dotenv import load_dotenv
import google.generativeai as genai

# 1. Load environment variables safely
load_dotenv()

# Read by env var name
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY is not set in the environment.")

genai.configure(api_key=api_key)


def _generate_models():
    models = []
    for m in genai.list_models():
        methods = getattr(m, "supported_generation_methods", None) or getattr(m, "supportedGenerationMethods", [])
        if "generateContent" in methods:
            models.append(m.name.replace("models/", ""))
    return models


def _pick_model():
    available = _generate_models()
    if not available:
        raise RuntimeError("No Gemini models with generateContent are available for this API key/project.")

    requested = (os.getenv("GEMINI_MODEL") or "").strip()
    if requested:
        req_norm = requested.replace("models/", "")
        if req_norm in available:
            return req_norm, available
        raise RuntimeError(
            f"GEMINI_MODEL '{requested}' is not available for generateContent. "
            f"Available: {', '.join(available)}"
        )

    # Default preference order
    for candidate in ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"]:
        if candidate in available:
            return candidate, available

    return available[0], available


model_name, available_models = _pick_model()
model = genai.GenerativeModel(model_name)

app = FastAPI()

# For web apps, don't combine '*' + credentials=True
# If you need credentials, set explicit origins in CORS_ORIGINS env.
origins_env = os.getenv("CORS_ORIGINS", "*")
allow_origins = [o.strip() for o in origins_env.split(",") if o.strip()]
allow_credentials = False if allow_origins == ["*"] else True

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    content = await file.read()
    try:
        csv_data = io.StringIO(content.decode("utf-8"))
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="Uploaded file must be UTF-8 encoded CSV")

    reader = csv.DictReader(csv_data)

    if not reader.fieldnames or "Gender" not in reader.fieldnames or "Prediction" not in reader.fieldnames:
        raise HTTPException(status_code=400, detail="CSV must contain 'Gender' and 'Prediction' columns")

    male = []
    female = []

    for row in reader:
        gender = (row.get("Gender") or "").strip().lower()
        prediction_raw = (row.get("Prediction") or "").strip()
        try:
            prediction = int(prediction_raw)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid Prediction value: {prediction_raw}")

        if gender == "male":
            male.append(prediction)
        elif gender == "female":
            female.append(prediction)

    male_rate = sum(male) / len(male) if male else 0
    female_rate = sum(female) / len(female) if female else 0
    bias_detected = abs(male_rate - female_rate) > 0.2

    prompt = f"""
You are an AI fairness auditor. We tested a dataset.
Male approval rate: {male_rate}
Female approval rate: {female_rate}

The threshold for unacceptable bias is a 0.2 difference.
Write a short, plain-language executive summary explaining if there is bias, what it means for the company, and one immediate step to fix it.
"""

    try:
        response = model.generate_content(prompt)
        report = response.text or ""
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Model generation failed: {str(e)}")

    return {
        "male_rate": male_rate,
        "female_rate": female_rate,
        "bias_detected": bias_detected,
        "report": report,
        "model": model_name
    }

@app.get("/models")
def models():
    return {"active_model": model_name, "available_models": available_models}