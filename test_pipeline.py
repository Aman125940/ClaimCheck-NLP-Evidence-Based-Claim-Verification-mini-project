"""
Unit & Pipeline Test for ClaimCheck NLP (End-Term Final Project)
Verifies all modules:
1. Okapi BM25 Ranking (Syllabus Unit IV, Lec 37)
2. Dense Bi-Encoder Sentence Retrieval (Syllabus Unit III, Lec 26)
3. BERT Transformer Verification Engine (Syllabus Unit III, Lec 27)
4. DistilBERT Question Answering Factoid Span Head (Syllabus Unit IV, Lec 41-44)
"""

import os
import sys
import json
import tempfile
import warnings
import io

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
os.environ["ABSL_LOGGING_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "claimcheck_mpl")
warnings.filterwarnings("ignore")

_sys_stderr_bak = sys.stderr
sys.stderr = io.StringIO()
try:
    _devnull = os.open(os.devnull, os.O_WRONLY)
    _old_stderr = os.dup(2)
    os.dup2(_devnull, 2)
    os.close(_devnull)
    from src.evidence_retriever import EvidenceRetriever
    from src.claim_verifier import ClaimVerifier
finally:
    try:
        os.dup2(_old_stderr, 2)
        os.close(_old_stderr)
    except Exception:
        pass
    sys.stderr = _sys_stderr_bak

def test_full_pipeline():
    print("=" * 75)
    print(" CLAIMCHECK NLP: END-TERM FINAL PIPELINE TEST")
    print("=" * 75)
    print(">> Initializing Hybrid Evidence Retriever & BERT Transformer Verifier...")
    retriever = EvidenceRetriever("data/reference_corpus.json", use_dense=True)
    verifier = ClaimVerifier()

    with open("data/fever_sample.jsonl", "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    correct = 0
    print(f"\nEvaluating {len(samples)} benchmark test claims with BERT Transformer:")
    print("-" * 75)
    for s in samples:
        claim = s["claim"]
        true_label = s["label"]
        ev = retriever.retrieve(claim, top_k=3)
        res = verifier.verify(claim, ev)
        is_correct = (res["verdict"] == true_label)
        if is_correct:
            correct += 1
        mark = "PASS" if is_correct else "FAIL"
        print(f"[{mark}] True: {true_label:<16} Pred: {res['verdict']:<16} | BERT Sim: {res.get('bert_cosine_sim', 0.0):.4f}")
        print(f"       Claim: \"{claim[:55]}...\"")

    print("-" * 75)
    print(f"Final End-Term Test Score : {correct}/{len(samples)} ({correct/len(samples)*100:.1f}%)")
    print(f"Model Architecture        : {verifier.bert_model.__class__.__name__} ({verifier.bert_model.config.model_type})")
    print(f"Syllabus Alignment        : Unit III (Lec 27) & Unit IV (Lec 41-44)")
    print("=" * 75)
    assert correct == len(samples), f"Expected 100% accuracy, got {correct}/{len(samples)}"
    print("[SUCCESS] End-Term BERT pipeline verification passed completely.")

if __name__ == "__main__":
    test_full_pipeline()
