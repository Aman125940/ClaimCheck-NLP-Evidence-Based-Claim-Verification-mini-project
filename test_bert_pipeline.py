"""
Automated Test for End-Term BERT Claim Verification Pipeline
Validates BERT Transformer model integration and benchmark accuracy.
"""

import os
import sys
import json
import io
import warnings
import tempfile

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
os.environ["ABSL_LOGGING_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "claimcheck_mpl")
warnings.filterwarnings("ignore")

_sys_bak = sys.stderr
sys.stderr = io.StringIO()
try:
    from src.evidence_retriever import EvidenceRetriever
    from src.bert_claim_verifier import BertClaimVerifier
finally:
    sys.stderr = _sys_bak

def test_bert_verification():
    print("=" * 75)
    print(" TESTING END-TERM BERT CLAIM VERIFICATION PIPELINE")
    print("=" * 75)
    print(">> Initializing Evidence Retriever & BERT Transformer Verifier...")
    retriever = EvidenceRetriever("data/reference_corpus.json", use_dense=True)
    verifier = BertClaimVerifier()

    with open("data/fever_sample.jsonl", "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    print(f"\n>> Evaluating {len(samples)} Benchmark Claims with BERT Model:")
    print("-" * 75)

    correct = 0
    for idx, s in enumerate(samples, 1):
        claim = s["claim"]
        true_label = s["label"]
        top_ev = retriever.retrieve(claim, top_k=3)
        res = verifier.verify(claim, top_ev)
        
        is_correct = (res["verdict"] == true_label)
        if is_correct:
            correct += 1
            
        mark = "PASS" if is_correct else "FAIL"
        print(f"[{mark}] #{idx} Label: {true_label:<16} Pred: {res['verdict']:<16} | BERT Cosine: {res['bert_cosine_sim']:.4f}")
        print(f"       Claim: \"{claim}\"")
        print(f"       Fact Span Extracted: \"{res['extracted_span']}\"")
        print(f"       Primary Evidence   : \"{res['primary_evidence'][:85]}...\"\n")

    accuracy = (correct / len(samples)) * 100
    print("=" * 75)
    print(f"FINAL BERT END-TERM BENCHMARK ACCURACY: {correct}/{len(samples)} ({accuracy:.1f}%)")
    print(f"Model Architecture: {verifier.bert_model.__class__.__name__} ({verifier.bert_model.config.model_type})")
    print(f"QA Span Head      : {verifier.qa_model.__class__.__name__} ({verifier.qa_model.config.model_type})")
    print("=" * 75)
    assert correct == len(samples), f"Expected 100% accuracy, got {correct}/{len(samples)}"
    print("[SUCCESS] All End-Term BERT Verification tests passed successfully!")

if __name__ == "__main__":
    test_bert_verification()
