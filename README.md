# ⚖️ Legal-Smol: Private AI Contract Auditor
### 🏆 Requestly Hackathon Submission

> **Powered by [Smolify.ai](https://smolify.ai)** | **Intelligence, Distilled.**

**Legal-Smol** is a Sovereign AI browser companion that audits legal contracts in real-time. It runs entirely on the user's CPU using a specialized 270M parameter model, ensuring complete privacy and zero data leakage.

---

## 🚀 Key Features
* **Universal Browser Injection:** Uses **Requestly** to inject a Neural Audit Sidebar into any website (Wikipedia, DocuSign, etc.).
* **Ultra-Low Latency:** Powered by a **Smolify-distilled DSLM** (Domain Specific Language Model) that runs faster than human reading speed.
* **Deep Scan Dashboard:** A Streamlit interface for full PDF contract analysis.
* **Mock-First Development:** We leveraged Requestly's API Mocking to build the UI before the backend was ready.

## 🛠️ Technology Stack
* **Model Training:** [Smolify Foundry](https://smolify.ai) (Distilled High-Efficiency Architecture)
* **Model Engine:** Gemma-3 (Optimized for CPU/NPU)
* **Frontend:** Requestly (Script Injection) + HTML/JS
* **Backend:** Flask (Local API Server)
* **Dashboard:** Streamlit (Python)

## 📂 Repository Structure
* `app.py` - Streamlit Dashboard for PDF analysis.
* `server.py` - Flask server that connects the Browser Sidebar to the AI model.
* `requestly_rules.json` - **IMPORT THIS** into Requestly to enable the browser extension.
* `requirements.txt` - Python dependencies.

## 🏃‍♂️ How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt

### 2. Setup the Sovereign Model

https://huggingface.co/drago-2435/smolified-legal-smol-sovereign-contract-analysis/tree/main

### 3. Start the Backend (For Browser Extension)
python server.py
# Server will start on http://localhost:5000

### 4. 4. Start the Dashboard (For PDFs)
streamlit run app.py

🛡️ License & Acknowledgements
Training & Distillation: Smolify.ai

Base Architecture: Google Gemma 3

Hackathon Tooling: Requestly