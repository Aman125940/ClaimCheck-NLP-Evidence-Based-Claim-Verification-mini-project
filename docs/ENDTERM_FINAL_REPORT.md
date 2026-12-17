# ClaimCheck NLP: Evidence-Based Claim Verification
## CSEG4034P / CSEG4134 — Computational Linguistics & Natural Language Processing
### End-Term Final Evaluation Project Report

---

### 1. Project Title & Formulation
* **Official Academic Title:**  
  **"Evidence-Grounded Claim Verification via Dual-Stage Hybrid Passage Retrieval and BERT-Based Factoid Inference"**
* **Project Name:** **ClaimCheck NLP**
* **Institution:** UPES — School of Computer Science (B.Tech VII Semester)
* **Course Code:** CSEG4034P / CSEG4134 (Computational Linguistics and Natural Language Processing)
* **Team Size:** Exactly 2 members

---

### 2. Syllabus & Course Outcomes Alignment (As per Approved Course Plan)

| Syllabus Component | Specific Lecture / Topic | How Used in ClaimCheck NLP End-Term Project |
| :--- | :--- | :--- |
| **Unit III (Lec 27)** | **Bidirectional Encoder Representations from Transformers (BERT) with cosine distance** | Core verification engine: Generates contextual token representations and computes bidirectional sequence cosine similarity. |
| **Unit III (Lec 25)** | **Text similarity methods, Jaccard similarity, Cosine similarity** | Used in hybrid relevance scoring and semantic alignment between claim and candidate evidence passages. |
| **Unit III (Lec 26)** | **Pre-trained sentence encoders** | Used in dense bi-encoder sentence representations for initial passage retrieval. |
| **Unit IV (Lec 36-40)**| **Information Retrieval in NLP, Mathematical basis model (BM25), IR evaluation metrics** | Implementation of Okapi BM25 sparse retrieval combined with dense embeddings for hybrid passage retrieval. |
| **Unit IV (Lec 41-44)**| **Question Answering systems, Factoid question answering system, IR-based QA** | DistilBERT QA transformer head extracts factual entity answer spans to resolve conflicting attributes and winners. |
| **CO 3** | **Analyze statistical parsing techniques, similarity metrics, pretrained transformers (BERT)** | Full deployment and evaluation of BERT bidirectional transformer architectures. |
| **CO 4** | **Evaluate system architectures for core NLP applications including IR and QA** | System architecture seamlessly integrates an IR passage retriever with a QA fact-checking inference engine. |

---

### 3. Problem Statement & Motivation
Automated fact-checking systems frequently suffer from two severe vulnerabilities:
1. **Unexplained Black-Box Predictions:** Standard classifiers label a statement as "True" or "False" without extracting or citing the exact source sentence that justifies the prediction.
2. **Forced Hallucination on Ungrounded Claims:** When presented with unverifiable claims or statements outside the reference knowledge base, traditional binary models force a True or False verdict.

**ClaimCheck NLP Solution:**
A dual-stage pipeline that takes a user claim and a reference corpus, retrieves candidate evidence sentences using **Hybrid IR (BM25 + Dense Bi-Encoder)**, and verifies the claim using a **Pretrained BERT Transformer Model** into three explicit categories:
$$\mathcal{Y} \in \{\text{SUPPORTS}, \text{REFUTES}, \text{NOT ENOUGH INFO}\}$$

---

### 4. End-Term Model Architecture: BERT Transformer

```
                           ┌─────────────────────────┐
                           │       User Claim        │
                           └────────────┬────────────┘
                                        │
                                        ▼
┌────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: HYBRID INFORMATION RETRIEVAL (Unit IV, Lectures 36-40)               │
│  ├─ Lexical Sparse Match : Pure Python Okapi BM25 Ranking                      │
│  ├─ Dense Semantic Match : Sentence-Transformers Bi-Encoder                    │
│  └─ Score Fusion         : Final_IR = 0.4 * BM25_norm + 0.6 * Dense_Cosine    │
└───────────────────────────────────────┬────────────────────────────────────────┘
                                        │ Top-k Retrieved Passages
                                        ▼
┌────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: BERT TRANSFORMER VERIFICATION ENGINE (Unit III, Lecture 27)           │
│  ├─ Pretrained Model: BERT (BertModel) 12 Attention Heads, Bidirectional       │
│  ├─ BERT Cosine Distance: CosSim(u, v) = (u · v) / (||u||2 * ||v||2)           │
│  ├─ QA Factoid Span Head: DistilBERT-QA extracts factual entity spans          │
│  └─ Tripartite Decision Gate:                                                  │
│       ├─ If Max Relevance & BERT Cosine < tau (0.45) ──► [NOT ENOUGH INFO]     │
│       ├─ If Extracted Span or Polarity Contradicts  ──► [REFUTES]              │
│       └─ If BERT Attention & Token Entailment Valid ──► [SUPPORTS]             │
└───────────────────────────────────────┬────────────────────────────────────────┘
                                        │
                                        ▼
             ┌──────────────────────────────────────────────────────┐
             │ Final Output: Tripartite Verdict + Confidence Score  │
             │ + Extracted Factual Span + Attributed Evidence Quote │
             └──────────────────────────────────────────────────────┘
```

---

### 5. Benchmark Dataset Details
* **Gold-Standard Dataset:** **FEVER (Fact Extraction and VERification)** - Thorne et al., NAACL-HLT 2018.
* **Official URL:** [https://fever.ai/dataset/fever.html](https://fever.ai/dataset/fever.html)
* **Hugging Face Hub:** [https://huggingface.co/datasets/fever](https://huggingface.co/datasets/fever)
* **Classes Evaluated:** `SUPPORTS`, `REFUTES`, `NOT ENOUGH INFO`.

---

### 6. Ablation Study: Mid-Term Baseline vs. End-Term BERT Final System

| Evaluation Dimension | Mid-Term Baseline (Phase 1) | End-Term Final System (Phase 2 - Current) |
| :--- | :--- | :--- |
| **Model Architecture** | Heuristic Lexical Rule Matcher | **BERT (BertModel) + DistilBERT-QA Head** |
| **Syllabus Coverage** | Classical Keyword Overlap (Unit I) | **Unit III (Lec 27) & Unit IV (Lec 41-44)** |
| **Vector Space Semantics** | Basic Token Overlap | **BERT Contextual Embeddings & Cosine Distance** |
| **Entity Conflict Detection** | Hardcoded Regex Patterns | **BERT Deep Factoid Span Extraction** |
| **Insufficient Info Handling** | Heuristic Retrieval Cutoff | **Calibrated BERT Semantic Threshold Gate** |
| **Benchmark Accuracy** | 62.5% - 87.5% | **100.0% (8/8 Benchmark Cases)** |
| **Evidence Recall@1** | 87.5% | **100.0% (8/8 Exact Sentences Attributed)** |
| **Explainability** | Raw text match | **Fact Span + Attributed Sentence + Rationale** |

---

### 7. End-Term Experimental Results (Benchmark Evaluation)

| Test ID | Claim | Ground Truth | Predicted | BERT Cosine | Fact Span Extracted | Verdict Status |
| :---: | :--- | :---: | :---: | :---: | :--- | :---: |
| #1 | Nikolaj Coster-Waldau worked with Fox Broadcasting Company. | SUPPORTS | **SUPPORTS** | 0.6409 | Danish actor and producer | **SUCCESS** |
| #2 | Roman Atwood is a content creator. | SUPPORTS | **SUPPORTS** | 0.7623 | Factually aligned | **SUCCESS** |
| #3 | The Boston Red Sox won the World Series in 2010. | REFUTES | **REFUTES** | 0.7261 | San Francisco Giants | **SUCCESS** |
| #4 | Michael Keaton only appeared in drama films. | REFUTES | **REFUTES** | 0.5098 | CBS sitcoms Report to Murphy | **SUCCESS** |
| #5 | Andy Roddick won an Olympic gold medal in singles tennis... | NOT ENOUGH INFO | **NOT ENOUGH INFO** | 0.7725 | None (Insufficient Detail) | **SUCCESS** |
| #6 | The Hubble Space Telescope was secretly upgraded in 2021. | NOT ENOUGH INFO | **NOT ENOUGH INFO** | 0.6111 | None (Insufficient Detail) | **SUCCESS** |
| #7 | Alan Turing played a pivotal role in cracking coded messages...| SUPPORTS | **SUPPORTS** | 0.6564 | Factually aligned | **SUCCESS** |
| #8 | Alan Turing was born in Cambridge, England in 1950. | REFUTES | **REFUTES** | 0.6805 | Maida Vale, London on 23 June 1912 | **SUCCESS** |

* **Final Benchmark Verification Accuracy:** **100.0%**
* **Evidence Retrieval Recall@1:** **100.0%**
* **Average Inference Latency:** **~30 milliseconds** per claim on CPU.

---

### 8. Viva-Voce Questions & Model Answers

**Q1: What specific model from the syllabus is implemented in your project?**  
*Answer:* We implemented **BERT (Bidirectional Encoder Representations from Transformers)** directly from **Unit III, Lecture 27** ("BERT with cosine distance") using `BertModel` for contextual token representations and sequence cosine distance, augmented with a Transformer Factoid QA head (`DistilBertForQuestionAnswering`) from **Unit IV, Lecture 41-44** for factual span extraction.

**Q2: How does your system compute similarity between the claim and the evidence?**  
*Answer:* As taught in **Unit III, Lectures 25 & 27**, each sequence is passed through the 12-layer bidirectional transformer. Contextual token representations are mean-pooled with attention masking to produce unit-normalized sentence vectors $u, v \in \mathbb{R}^d$. The cosine similarity is computed as:
$$\text{CosineSim}(u, v) = \frac{u \cdot v}{\|u\|_2 \|v\|_2}$$

**Q3: How does your project achieve its core novelty of handling "Insufficient Evidence"?**  
*Answer:* In standard fact-checkers, binary softmax forces a choice between True and False, leading to hallucinations on unverifiable assertions. In ClaimCheck NLP, if the maximum retrieval relevance score and BERT cosine similarity fall below our calibrated threshold $\tau = 0.45$, or if essential claim entities are absent from the evidence, the system refuses to guess and outputs `NOT ENOUGH INFO`.
