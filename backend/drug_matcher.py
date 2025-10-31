# backend/drug_matcher.py
import json
from typing import Optional, Dict
from rapidfuzz import fuzz
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "drug_food_interactions.json"

with open(DATA_PATH, "r", encoding="utf-8") as f:
    DRUG_REFERENCE = json.load(f)

def match_drug(ocr_text: str, min_score: int = 70) -> Optional[Dict]:
    if not ocr_text or not ocr_text.strip():
        return None

    ocr_lower = ocr_text.lower().strip()
    best_match = None
    best_score = 0

    for drug in DRUG_REFERENCE:
        drug_name = drug["name"]
        drug_lower = drug_name.lower()

        if drug_lower in ocr_lower:
            score = 100
        else:
            score = fuzz.partial_ratio(ocr_lower, drug_lower)

        if score > best_score and score >= min_score:
            best_score = score
            best_match = {
                "name": drug_name,
                "confidence": round(score / 100.0, 2)
            }

    return best_match
