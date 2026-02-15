import streamlit as st
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import os
import PyPDF2
import re

# --- 1. CONFIGURATION ---
st.set_page_config(page_title="Legal-Smol: Audit", layout="wide", page_icon="⚖️")

# --- 2. CSS ---
st.markdown("""
    <style>
    .stApp { background-color: #ffffff; font-family: 'Segoe UI', sans-serif; }
    h1, h2, h3, h4, h5, h6, p, div, span, label, li, a, button { color: #000000 !important; }
    .risk-card {
        padding: 20px;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        background-color: #f9f9f9;
        margin-bottom: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
    }
    .status-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 16px;
        font-size: 14px;
        font-weight: 700;
        color: #ffffff !important;
        margin-bottom: 10px;
        text-transform: uppercase;
    }
    </style>
""", unsafe_allow_html=True)

# --- 3. PATTERNS (The Heuristic Filter) ---
PATTERNS = {
    "CRITICAL": [
        (re.compile(r"5 years|five years|10 years|ten years", re.I), 5, "Long Duration"),
        (re.compile(r"worldwide|global|anywhere in the world", re.I), 5, "Global Restriction"),
        (re.compile(r"regardless of fault|solely liable", re.I), 5, "One-Sided Liability"),
        (re.compile(r"irrevocable|perpetual|ownership of all", re.I), 5, "Rights Grab"),
        (re.compile(r"non-refundable", re.I), 4, "Financial Forfeiture")
    ],
    "SOFT": [
        (re.compile(r"sole discretion", re.I), 2, "Unilateral Decision Power"),
        (re.compile(r"arbitration|waive.*jury|class action", re.I), 2, "Legal Rights Waiver"),
        (re.compile(r"modify.*any time|revise.*terms", re.I), 2, "Unilateral Modification"),
        (re.compile(r"assumes full responsibility|all costs", re.I), 2, "Hidden Liability"),
        (re.compile(r"train.*models|utiliz.*inputs", re.I), 2, "AI Data Usage"),
        (re.compile(r"without notice|immediately", re.I), 2, "Sudden Termination"),
        (re.compile(r"indemnify|hold harmless", re.I), 2, "Indemnification Obligation")
    ],
    "SAFETY": [
        (re.compile(r"mutual|reciprocal", re.I), -5, "Mutuality"),
        (re.compile(r"gross negligence", re.I), -2, "Fault-Based Standard"),
        (re.compile(r"30 days notice", re.I), -3, "Standard Notice Period")
    ]
}

# --- 4. ENGINE FUNCTIONS ---

@st.cache_resource
def load_engine():
    # UPDATE THIS PATH TO YOUR ACTUAL MODEL FOLDER
    model_path = "."
    
    if not os.path.exists(model_path):
        st.error(f"❌ CRITICAL: Model folder not found at {model_path}")
        return None, None
        
    with st.spinner("⏳ Loading Neural Engine (This may take 10s)..."):
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, 
                torch_dtype=torch.float32, 
                device_map="cpu",
                low_cpu_mem_usage=True # Optimization for laptop CPUs
            )
            return tokenizer, model
        except Exception as e:
            st.error(f"❌ Model Load Failure: {e}")
            return None, None

def calculate_risk_score(text):
    score = 0
    safety_score = 0
    flags = []

    for pattern, points, reason in PATTERNS["CRITICAL"]:
        if pattern.search(text):
            score += points
            flags.append(f"🚩 {reason}")

    for pattern, points, reason in PATTERNS["SOFT"]:
        if pattern.search(text):
            score += points
            flags.append(f"⚠️ {reason}")

    for pattern, points, reason in PATTERNS["SAFETY"]:
        if pattern.search(text):
            score += points
            safety_score += abs(points)

    if score >= 4:
        return "HIGH RISK", "#d32f2f", score, safety_score, flags
    elif score >= 1:
        return "MEDIUM RISK", "#ef6c00", score, safety_score, flags
    else:
        return "LOW RISK", "#2e7d32", score, safety_score, flags

def ai_sentinel_check(model, tokenizer, text):
    """
    Asks the AI for a second opinion on ambiguous clauses.
    Settings: Low Temp (0.1) for strict True/False logic.
    """
    prompt = f"""### Instruction:
You are a senior lawyer. Does this clause contain UNUSUAL or HIDDEN risks? 
Ignore standard terms.
Answer with exactly one word: DANGEROUS or SAFE.
Clause: "{text[:400]}"

### Assistant:
This clause is"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=5, 
            temperature=0.1, # Strict logic
            do_sample=False, 
            pad_token_id=tokenizer.eos_token_id
        )
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return "DANGEROUS" in result.upper()

def generate_insight(model, tokenizer, risk_level, text, flags):
    """
    Generates a human-readable explanation.
    Settings: Temp 0.4 + Top_P 0.9 for natural but grounded text.
    """
    # Strategy 1: Rewrite Flags (Most Reliable)
    if flags:
        clean_flags = [f.replace("🚩 ", "").replace("⚠️ ", "") for f in flags]
        joined_flags = ", ".join(clean_flags)
        prompt = f"""### Instruction:
Explain simply why a contract clause with {joined_flags} is risky for a user.
Answer in one sentence.

### Assistant:
This creates risk because"""

    # Strategy 2: Explain Safety
    elif "LOW" in risk_level:
        prompt = f"""### Instruction:
Explain why a mutual contract clause with standard notice periods is safe.
Answer in one sentence.

### Assistant:
This is standard because"""
        
    # Strategy 3: Neutral Summary (Prevents Hallucination)
    else:
        prompt = f"""### Instruction:
Summarize the legal obligation in this clause in one simple sentence.
Clause: "{text[:300]}"

### Assistant:
This clause states that"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=60,       
            temperature=0.4,         # Slightly creative but safe
            top_p=0.9,               # Nucleus sampling (Prevents weird words)
            repetition_penalty=1.2,  # Prevents loops
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    raw_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    explanation = raw_text.split("### Assistant:")[-1].strip()
    
    # Text Cleanup
    if "This clause states that" in explanation:
         # Keep the prefix if it helps flow, or remove if repetitive
         pass 
    
    if "." in explanation:
         explanation = explanation.rsplit(".", 1)[0] + "."
    else:
         explanation += "."
         
    return explanation

# --- 5. MAIN APP ---
def main():
    tokenizer, model = load_engine()
    if not model: return

    # SIDEBAR
    st.sidebar.markdown("## 🎛️ Legal-Smol")
    mode = st.sidebar.radio("Select Mode:", ["Quick Audit", "Deep Scan (PDF)"])
    st.sidebar.markdown("---")
    st.sidebar.info("System Status: **Online (CPU Mode)** 🟢")

    # MAIN TITLE
    st.markdown("<h1>⚖️ Legal-Smol Audit Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 18px; color: #666;'>Sovereign Contract Intelligence (1.1B Parameter)</p>", unsafe_allow_html=True)

    if mode == "Quick Audit":
        input_text = st.text_area("Paste Contract Clause:", height=200)
        
        if st.button("Run Audit", type="primary") and input_text:
            risk, badge_color, score, safety_score, flags = calculate_risk_score(input_text)
            
            # AI SENTINEL CHECK
            # If Regex is unsure (Score < 4) and no safety signals, ask the AI
            if score < 4 and safety_score == 0:
                is_dangerous = ai_sentinel_check(model, tokenizer, input_text)
                if is_dangerous:
                    risk = "HIGH RISK (AI Detected)"
                    badge_color = "#d32f2f"
                    flags.append("Hidden Trap Detected")

            insight = generate_insight(model, tokenizer, risk, input_text, flags)
            
            # RESULT CARD
            st.markdown(f"""
            <div class="risk-card" style="border-left: 6px solid {badge_color};">
                <span class="status-badge" style="background-color: {badge_color};">{risk}</span>
                <p style="font-size: 18px; margin-top: 15px; color: #000;"><b>Analysis:</b> {insight}</p>
                <hr style="border-top: 1px solid #ddd;">
                <p style="font-size: 14px; color: #555;"><b>Signals:</b> {', '.join(flags) if flags else 'Standard Commercial Terms'}</p>
            </div>
            """, unsafe_allow_html=True)

    elif mode == "Deep Scan (PDF)":
        uploaded_file = st.sidebar.file_uploader("Upload PDF", type="pdf")
        
        if uploaded_file and st.button("Start Deep Scan"):
            reader = PyPDF2.PdfReader(uploaded_file)
            progress = st.progress(0)
            
            st.subheader("📄 Risk Timeline")
            
            for i, page in enumerate(reader.pages):
                txt = page.extract_text()
                if txt and len(txt) > 50:
                    risk, badge_color, score, safety_score, flags = calculate_risk_score(txt)
                    
                    if score < 4 and safety_score == 0:
                        if ai_sentinel_check(model, tokenizer, txt):
                             risk = "HIGH RISK (AI Detected)"
                             badge_color = "#d32f2f"
                             flags.append("Hidden Trap Detected")

                    insight = generate_insight(model, tokenizer, risk, txt, flags)
                    
                    with st.expander(f"Page {i+1}: {risk}"):
                        st.markdown(f"""
                        <div style="padding: 10px; border-left: 4px solid {badge_color};">
                            <span class="status-badge" style="background-color: {badge_color};">{risk}</span>
                            <p style="margin-top: 10px; font-weight: bold; color: #000;">Insight: {insight}</p>
                            <p style="color: #444; font-size: 0.9em;">Signals: {', '.join(flags) if flags else 'Safe'}</p>
                        </div>
                        """, unsafe_allow_html=True)
                progress.progress((i + 1) / len(reader.pages))
            st.success("Audit Complete.")

if __name__ == "__main__":
    main()