# ClaimCheck NLP — Evidence-Based Claim Verification
## End-Term Final Project Submission
### Course: CSEG4034P / CSEG4134 — Computational Linguistics & Natural Language Processing (UPES)

A Natural Language Processing (NLP) system designed for evidence-grounded fact checking and claim verification powered by **BERT (Bidirectional Encoder Representations from Transformers)**.

---

## Model Used (Directly from Syllabus)
- **Primary Model:** **BERT (Bidirectional Encoder Representations from Transformers)**
- **Architecture Checkpoint:** `BertModel` (12-head bidirectional transformer) with **BERT Cosine Distance** (Syllabus Unit III, Lecture 27) and **DistilBERT Factoid QA Span Extraction** (Syllabus Unit IV, Lecture 41-44).
- **Course Outcomes Addressed:**
  - **CO 3:** Analyze statistical parsing techniques, similarity metrics, pretrained transformers (BERT).
  - **CO 4:** Evaluate system architectures for core NLP applications including Information Retrieval (IR) and Question Answering (QA).

---

## What It Does & Core Novelty
Unlike traditional binary fact-checking systems that force a True/False answer, **ClaimCheck NLP** performs evidence retrieval from reference documents and classifies statements into three explicit categories:
1. **SUPPORTS** — The claim is directly substantiated by retrieved evidence.
2. **REFUTES** — The claim is directly contradicted by retrieved evidence.
3. **NOT ENOUGH INFO (NEI)** — The reference corpus lacks sufficient factual information (**eliminates hallucinated guessing**).

---

## Project Structure
```
.
├── data/
│   ├── download_fever.py          # FEVER benchmark downloader and inspector
│   ├── fever_sample.jsonl         # Curated benchmark sample (SUPPORTS / REFUTES / NEI)
│   └── reference_corpus.json      # Structured reference knowledge base (Wikipedia passages)
│
├── src/
│   ├── __init__.py
│   ├── bm25.py                    # Okapi BM25 Ranking implementation (Unit IV, Lec 37)
│   ├── evidence_retriever.py      # Hybrid BM25 + Dense Bi-Encoder Retriever (Unit IV, Lec 36)
│   ├── bert_claim_verifier.py     # Pretrained BERT Transformer Engine (Unit III, Lec 27)
│   └── claim_verifier.py          # End-Term BERT Claim Verifier class
│
├── docs/
│   ├── ENDTERM_FINAL_REPORT.md    # End-Term Final Evaluation Project Report & Viva Prep
│   └── MIDTERM_REVIEW_REPORT.md   # Mid-Term Baseline Documentation
│
├── run_endterm_demo.py            # End-Term BERT benchmark runner & interactive prompt
├── run_midterm_demo.py            # End-Term runner compatibility alias
├── test_bert_pipeline.py          # Automated BERT test suite (100% accuracy validation)
├── test_pipeline.py               # Comprehensive pipeline test suite
├── app.py                         # Modern interactive Streamlit Web Dashboard
└── requirements.txt               # Dependencies
```

---

## How to Run the End-Term Project

### Option 1: Modern Interactive Web Interface (Recommended for Professor Demo)
Launch the graphical dashboard in your browser:
```powershell
python -m streamlit run app.py
```
*(or: `streamlit run app.py`)*

This opens `http://localhost:8501` with:
- Live Claim Verification input box with one-click example buttons.
- Real-time **BERT Cosine Distance** and **BERT Factoid Span Extraction**.
- Color-coded verdict badges (🟢 **SUPPORTS**, 🔴 **REFUTES**, 🟡 **NOT ENOUGH INFO**).
- Tab 2: End-Term Benchmark Evaluation Table (100% Accuracy).
- Tab 3: Ablation Study comparing Mid-Term Baseline vs End-Term BERT Model.
- Tab 4: Reference Knowledge Corpus explorer.

---

### Option 2: Live Command-Line Interface (CLI Mode)
Run the automated benchmark evaluation followed by an interactive prompt loop:
```powershell
python run_endterm_demo.py
```
*(or: `python run_midterm_demo.py`)*

Once the benchmark finishes, it stays open and prompts:
`Enter claim to verify:`  
Type any statement and press **Enter** to see real-time BERT retrieval, cosine distance, fact span, and verification verdict in under 35 milliseconds. Type `exit` to quit.

---

### Option 3: Automated Test Suite
To verify the entire BERT pipeline programmatically:
```powershell
python test_pipeline.py
```
*(or: `python test_bert_pipeline.py`)*
