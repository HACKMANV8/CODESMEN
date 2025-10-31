import json
from typing import Optional, Dict
from rapidfuzz import fuzz

with open("backend/data/drug_list.json", "r", encoding="utf-8") as f:
    DRUG_REFERENCE = json.load(f)

def match_drug(ocr_text: str, min_score: int = 70) -> Optional[Dict]:
    if not ocr_text.strip():
        return None

    ocr_lower = ocr_text.lower()
    best_match = None
    best_score = 0

    for drug in DRUG_REFERENCE:
        drug_name_lower = drug["name"].lower()

        if drug_name_lower in ocr_lower:
            score = 100
        else:
            score = fuzz.partial_ratio(ocr_lower, drug_name_lower)

        if score > best_score and score >= min_score:
            best_score = score
            best_match = {
                "name": drug["name"],  # Return original case
                "dose": drug["dose"],
                "confidence": round(score / 100.0, 2)
            }

    return best_match
