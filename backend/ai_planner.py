# backend/ai_planner.py
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
import json
from pathlib import Path

load_dotenv()

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
)

DATA_PATH = Path(__file__).parent / "data" / "drug_food_interactions.json"
with open(DATA_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

INTERACTIONS = {d["name"].lower(): d["food_interactions"] for d in data}

def get_interactions(drug_name: str):
    return INTERACTIONS.get(drug_name.lower(), ["No known food interactions."])

prompt = PromptTemplate(
    input_variables=["drug", "dose", "frequency", "interactions"],
    template="""You are MVp, a medication food coach.

Drug: {drug} {dose}, {frequency}
Avoid: {interactions}

Generate 3-5 bullet points:
1. Safe time gaps before/after avoided foods
2. Nutritionally similar SAFE replacements
3. Simple, clear language
4. End with: "Stay safe. MVp has your back."

Respond only with bullet points.
"""
)

chain = prompt | llm | StrOutputParser()

def get_ai_plan(drug: str, dose: str, frequency: str) -> str:
    interactions = get_interactions(drug)
    interactions_str = "\n".join(interactions)
    result = chain.invoke({
        "drug": drug,
        "dose": dose,
        "frequency": frequency,
        "interactions": interactions_str
    })
    return result.strip()
