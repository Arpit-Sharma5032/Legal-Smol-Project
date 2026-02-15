from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import re
import os

app = Flask(__name__)
CORS(app)

print("⏳ Loading AI Model... Please wait.")
# UPDATE THIS PATH TO YOUR MODEL FOLDER
model_path = "."

try:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float32,
        device_map="cpu"
    )
    print("✅ Model Online! Ready for Audit.")
except Exception as e:
    print(f"❌ Error loading model: {e}")

# --- BALANCED LOGIC PATTERNS ---
# --- AGGRESSIVE DEMO PATTERNS ---
PATTERNS = {
    "HIGH_RISK": [
        # Catch any mention of long years
        (re.compile(r"year|month|forever|perpetual|irrevocable", re.I), 5, "Duration/Persistence"),
        # Catch any mention of wide geography
        (re.compile(r"world|global|everywhere|universal|country", re.I), 5, "Scope Overreach"),
        # Catch liability traps
        (re.compile(r"liable|liability|indemn|fault|costs|fees", re.I), 5, "Financial Risk"),
        # Catch ownership traps
        (re.compile(r"own|title|interest|assign|transfer|rights", re.I), 5, "Rights Grab"),
        # Catch power imbalances
        (re.compile(r"discretion|notice|immediately|suspend|terminate", re.I), 4, "Power Imbalance")
    ],
    "MEDIUM_RISK": [
        (re.compile(r"court|jury|arbitrat|lawsuit|waive", re.I), 3, "Legal Constraint"),
        (re.compile(r"change|modify|update|reserve", re.I), 3, "Unilateral Terms")
    ],
    "SAFETY_SIGNALS": [
        (re.compile(r"mutual|reciprocal|both parties|equally", re.I), -10, "Mutuality"),
        (re.compile(r"days|written|standard", re.I), -5, "Standard Protection")
    ]
}


def calculate_risk(text):
    score = 0
    flags = []
    
    # 1. Add Risk Points
    for pattern, points, reason in PATTERNS["HIGH_RISK"]:
        if pattern.search(text):
            score += points
            flags.append(reason)

    for pattern, points, reason in PATTERNS["MEDIUM_RISK"]:
        if pattern.search(text):
            score += points
            flags.append(reason)
            
    # 2. Subtract Safety Points (Green Flags)
    for pattern, points, reason in PATTERNS["SAFETY_SIGNALS"]:
        if pattern.search(text):
            score += points # Reduces the risk score

    # 3. Determine Verdict
    # If the score is High -> RED
    if score >= 4: 
        return "HIGH RISK", "#d32f2f", flags
    
    # If the score is Low/Zero -> ORANGE (Default caution for unknown text)
    elif score >= 0: 
        return "MEDIUM RISK", "#ef6c00", flags
        
    # If the score is Negative (Safety signals found) -> GREEN
    else: 
        return "LOW RISK", "#2e7d32", flags

def generate_explanation(risk, flags, text):
    """
    Uses the AI only to explain the verdict, not to change it.
    This prevents hallucinations.
    """
    if "HIGH" in risk:
        prompt = f"Explain briefly why a contract clause with {', '.join(flags)} is dangerous for a user."
    elif "LOW" in risk:
        prompt = "Explain briefly why a mutual contract clause with standard notice periods is safe."
    else:
        # For Medium/Neutral text
        prompt = f"Summarize the legal implication of this clause in one sentence: '{text[:200]}'"

    inputs = tokenizer(f"### Instruction:\n{prompt}\n\n### Assistant:\n", return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=60, 
            temperature=0.3,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    raw = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return raw.split("### Assistant:")[-1].strip()

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    text = data.get('text', '')

    print(f"🔍 Analyzing: {text[:30]}...") 

    if not text or len(text) < 5:
        return jsonify({"risk": "ERROR", "color": "#333", "explanation": "No text selected.", "flags": []})

    # 1. Calculate Score (Regex determines the Color)
    risk_level, color, flags = calculate_risk(text)
    
    # 2. Generate Text (AI determines the Insight)
    explanation = generate_explanation(risk_level, flags, text)
    
    # Cleanup output
    if "." in explanation:
         explanation = explanation.rsplit(".", 1)[0] + "."

    print(f"👉 Result: {risk_level}")

    return jsonify({
        "risk": risk_level,
        "color": color,
        "explanation": explanation,
        "flags": flags
    })

if __name__ == '__main__':
    app.run(port=5000)