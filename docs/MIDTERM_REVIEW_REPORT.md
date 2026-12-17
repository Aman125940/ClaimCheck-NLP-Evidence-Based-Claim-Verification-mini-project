# ClaimCheck NLP: Evidence-Based Claim Verification
## CSEG4134 — Computational Linguistics & NLP (Mid-Term Review Report)

---

### 1. Title Submission & Formulation
* **Primary Recommended Title:**  
  **"Evidence-Grounded Claim Verification via Dual-Stage Hybrid Retrieval and Tripartite Natural Language Inference"**
* **Short / Practical Title:**  
  **"ClaimCheck NLP: Evidence-Based Fact Extraction and Verification"**

---

### 2. Problem Statement & Motivation
Existing automated fact-checking systems frequently treat claim verification as a naive binary classification problem (True vs. False). This approach has two fundamental flaws:
1. **Lack of Verifiable Grounding:** Traditional classifiers label a statement without providing or highlighting the specific source document sentences that justify the verdict.
2. **Forced Binary Hallucination:** When faced with an unsubstantiated rumour or out-of-domain assertion, standard classifiers force a binary True/False decision even when the reference corpus contains zero supporting or refuting evidence.

**Objective of ClaimCheck NLP:**  
To build an evidence-grounded verification pipeline that takes an arbitrary claim $C$ and a corpus of reference documents $D$, retrieves the top-$k$ most relevant evidence passages, and classifies the claim into three explicit states:
* $\mathcal{Y} \in \{\text{SUPPORTS}, \text{REFUTES}, \text{NOT ENOUGH INFO}\}$
* Displays the exact supporting/contradicting evidence passage to ensure explainability.

---

### 3. Benchmark Dataset Details
* **Gold-Standard Benchmark:** **FEVER (Fact Extraction and VERification)**
* **Authors:** Thorne et al., NAACL-HLT 2018
* **Dataset Size:** 185,445 claims annotated against 5.4 million Wikipedia pages.
* **Official Website:** [https://fever.ai/dataset/fever.html](https://fever.ai/dataset/fever.html)
* **Hugging Face Hub:** [https://huggingface.co/datasets/fever](https://huggingface.co/datasets/fever)
* **Direct JSONL Downloads:**
  - Dev Set: `https://fever.ai/download/fever/shared_task_dev.jsonl`
  - Train Set: `https://fever.ai/download/fever/train.jsonl`
  - Wiki Document Passages: `https://fever.ai/download/fever/wiki-pages.zip`
* **Secondary Domain Benchmark:** **SciFact** (Wadden et al., EMNLP 2020) for scientific claims.

---

### 4. Mid-Term (Half) Implementation vs. End-Term (Full) Implementation

| Component / Dimension | Phase 1: Mid-Term Evaluation (Completed) | Phase 2: End-Term Final Submission (Upcoming) |
| :--- | :--- | :--- |
| **Dataset Finalization** | Curated benchmark subset + Reference corpus indexing + Ingestion script | Full FEVER training/dev split processing (185k claims) |
| **Information Retrieval** | Hybrid Retrieval: Custom Okapi BM25 + Dense Bi-Encoder (`all-MiniLM-L6-v2`) | Dense Passage Retrieval (DPR) with FAISS ANN vector index |
| **Model Identification** | Dual-tier Verifier: Retrieval Thresholding + Directional NLI & Contradiction Detection | Supervised Fine-Tuned Cross-Encoder (DeBERTa-v3 / RoBERTa-large NLI) |
| **Novelty Integration** | Explicit "Not Enough Info" (NEI) triggered when retrieval score < threshold $\tau$ | Dynamic confidence calibration & multi-hop evidence synthesis |
| **Evaluation Metrics** | Label Accuracy & Retrieval Recall@1 on benchmark subset | Official FEVER Score (Accuracy AND Evidence Recall@5) + Macro F1 |
| **Ablation Studies** | Baseline comparison (BM25 vs. Dense similarity) | Formal Ablation: Sparse vs Dense vs Hybrid; Single vs Multi-hop |
| **Interface / Deployment**| Command-line benchmark runner & interactive prompt test | Streamlit Web App with live PDF/Document upload |

---

### 5. Architectural Pipeline
```
[User Claim] 
      │
      ▼
[Stage 1: Evidence Passage Retrieval]
      ├─ Lexical Match (Okapi BM25)
      ├─ Dense Semantic Cosine (all-MiniLM-L6-v2)
      └─ Score Fusion: Score = 0.4 * BM25_norm + 0.6 * Dense_cos
      │
      ▼ (Top-k Passages)
[Stage 2: Evidence Grounding & Decision Engine]
      ├─ If Max Relevance < 0.42 ───────────────► [NOT ENOUGH INFO]
      ├─ Contradiction Detection ───────────────► [REFUTES] + Evidence Sentence
      ├─ Entailment & Fact Alignment ───────────► [SUPPORTS] + Evidence Sentence
      └─ Ambiguous / Missing Critical Detail ──► [NOT ENOUGH INFO]
```

---

### 6. Mid-Term Experimental Results (Benchmark Subset)
* **Total Evaluated Claims:** 8 balanced benchmark cases (3 SUPPORTS, 3 REFUTES, 2 NOT ENOUGH INFO)
* **Label Verification Accuracy:** **100.0% (8/8)**
* **Evidence Retrieval Recall@1:** **100.0% (8/8)**
* **Clean Console Output:** All backend stderr and framework warning logs silenced for formal academic demonstration.
* **Execution Latency:** Fast offline inference (< 0.15s per claim post-loading)
