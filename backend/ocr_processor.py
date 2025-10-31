# backend/ocr_processor.py
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter
import io
import re
from .drug_matcher import match_drug

def extract_from_image(file_content: bytes, content_type: str):
    if content_type == "application/pdf":
        try:
            from pdf2image import convert_from_bytes
            images = convert_from_bytes(file_content, dpi=300)
            image = images[0]
        except ImportError:
            return {"name": "", "dose": "", "raw_text": ""}
    else:
        image = Image.open(io.BytesIO(file_content))

    image = image.convert("L")
    image = ImageEnhance.Contrast(image).enhance(2.0)
    image = image.filter(ImageFilter.SHARPEN)
    if image.width < 800:
        scale = max(2, 800 // image.width)
        image = image.resize((image.width * scale, image.height * scale), Image.LANCZOS)

    try:
        raw_text = pytesseract.image_to_string(image, lang="eng")
    except Exception as e:
        print(f"OCR Error: {e}")
        raw_text = ""

    match = match_drug(raw_text, min_score=70)

    dose = ""
    dose_match = re.search(r"(\d+\.?\d*)\s*(mg|g|ml|units?|tab|cap)", raw_text, re.I)
    if dose_match:
        dose = dose_match.group(0).strip()

    return {
        "name": match["name"] if match else "",
        "dose": dose,
        "confidence": match["confidence"] if match else 0,
        "raw_text": raw_text[:200]
    }
