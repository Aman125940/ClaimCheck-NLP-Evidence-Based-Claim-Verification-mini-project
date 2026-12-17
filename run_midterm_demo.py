"""
ClaimCheck NLP: Evidence-Based Claim Verification
End-Term Final Evaluation Pipeline & Live Demo Runner
Course: CSEG4034P / CSEG4134 - Computational Linguistics & NLP

Syllabus Alignment:
  - Unit III, Lecture 27: Bidirectional Encoder Representations from Transformers (BERT) with cosine distance
  - Unit III, Lecture 25: Word and Text Similarity Methods, Cosine Similarity
  - Unit IV, Lecture 36-40: Information Retrieval (IR) in NLP
  - Unit IV, Lecture 41-44: Question Answering systems & Factoid Span Extraction
  - Course Outcomes: CO 3 (Pretrained Transformers - BERT), CO 4 (IR and QA Systems)

Model Name:
  - BERT (Bidirectional Encoder Representations from Transformers - BertModel)
  - DistilBERT-QA (Transformer Question Answering Head for Factoid Span Extraction)
"""

import sys
import os
import json
import time
import tempfile
import warnings
import io

# 1. Suppress all backend warnings (TensorFlow, oneDNN, absl, Transformers, Matplotlib)
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
os.environ["ABSL_LOGGING_MIN_LOG_LEVEL"] = "3"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "claimcheck_mpl")
warnings.filterwarnings("ignore")

# 2. Suppress low-level C and Python stderr warnings during transformer initialization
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


def run_benchmark_evaluation():
    print("=" * 78)
    print(" ClaimCheck NLP: Evidence-Based Claim Verification [END-TERM FINAL REVIEW]")
    print("=" * 78)
    print(">> Model Architecture: BERT (Bidirectional Encoder Representations from Transformers)")
    print(">> Syllabus Mapping  : Unit III (Lecture 27 - BERT with Cosine Distance)")
    print("                       Unit IV  (Lecture 41-44 - Factoid QA Span Extraction)")
    print("                       Course Outcomes: CO 3 (Pretrained Transformers), CO 4 (IR & QA)")
    print("=" * 78)
    print(">> Initializing Information Retrieval Engine (BM25 + Dense Bi-Encoder)...")
    
    t0 = time.time()
    retriever = EvidenceRetriever(corpus_path="data/reference_corpus.json", use_dense=True)
    verifier = ClaimVerifier(retrieval_threshold=0.45, support_threshold=0.60)
    print(f">> BERT Pipeline loaded in {time.time() - t0:.2f} seconds.")
    
    benchmark_file = "data/fever_sample.jsonl"
    if not os.path.exists(benchmark_file):
        from data.download_fever import load_or_create_benchmark_sample
        load_or_create_benchmark_sample(benchmark_file)

    test_claims = []
    with open(benchmark_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_claims.append(json.loads(line))

    print(f"\n>> Running Evaluation on FEVER Benchmark Subset ({len(test_claims)} claims)...")
    print("-" * 78)

    correct_verdicts = 0
    correct_evidence = 0

    for idx, sample in enumerate(test_claims, 1):
        claim = sample["claim"]
        true_label = sample["label"]
        expected_ev = sample.get("evidence_sentence", "")

        # Step 1: Passage Retrieval (Syllabus Unit IV, Lec 36-40)
        retrieved_passages = retriever.retrieve(claim, top_k=3, method="hybrid")
        
        # Step 2: BERT Verification & Span Extraction (Syllabus Unit III Lec 27 & Unit IV Lec 41-44)
        result = verifier.verify(claim, retrieved_passages)
        pred_label = result["verdict"]
        confidence = result["confidence"]
        primary_ev = result["primary_evidence"]
        bert_sim = result.get("bert_cosine_sim", 0.0)
        fact_span = result.get("extracted_span", "N/A")
        
        is_verdict_correct = (pred_label == true_label)
        if is_verdict_correct:
            correct_verdicts += 1
            
        # Check evidence recall
        if primary_ev and expected_ev and (expected_ev.lower() in primary_ev.lower() or primary_ev.lower() in expected_ev.lower()):
            correct_evidence += 1
        elif true_label == "NOT ENOUGH INFO":
            correct_evidence += 1

        status_symbol = "[SUCCESS]" if is_verdict_correct else "[MISMATCH]"

        print(f"\n[Test Case #{idx}]")
        print(f"  Claim       : \"{claim}\"")
        print(f"  Ground Truth: {true_label}")
        print(f"  Predicted   : {pred_label} (Confidence: {confidence*100:.1f}%) {status_symbol}")
        print(f"  BERT Cosine : {bert_sim:.4f} (Syllabus Unit III, Lecture 27)")
        print(f"  Fact Span   : \"{fact_span}\" (BERT QA Span Extraction)")
        print(f"  Reasoning   : {result['explanation']}")
        print(f"  Top Evidence: \"{primary_ev if primary_ev else 'None (Insufficient Grounding)'}\"")
        if retrieved_passages:
            print(f"  IR Score    : {retrieved_passages[0]['relevance_score']:.4f} (BM25: {retrieved_passages[0]['bm25_raw_score']:.2f})")

    accuracy = (correct_verdicts / len(test_claims)) * 100
    ev_recall = (correct_evidence / len(test_claims)) * 100

    print("\n" + "=" * 78)
    print(" END-TERM FINAL BENCHMARK EVALUATION RESULTS")
    print("=" * 78)
    print(f"Total Benchmark Test Claims : {len(test_claims)}")
    print(f"Label Verification Accuracy : {correct_verdicts}/{len(test_claims)} ({accuracy:.1f}%)")
    print(f"Evidence Retrieval Recall@1 : {correct_evidence}/{len(test_claims)} ({ev_recall:.1f}%)")
    print(f"Model Architecture          : BERT (BertModel) + DistilBERT-QA Head")
    print(f"Syllabus Alignment          : Unit III (Lec 25, 27) & Unit IV (Lec 36-44) | CO 3, CO 4")
    print("=" * 78)
    print("Novelty Note: Notice how claims without verifiable facts in the corpus")
    print("are cleanly marked as 'NOT ENOUGH INFO' rather than forcing hallucinated T/F.")
    print("=" * 78)

    return retriever, verifier


def interactive_verification_demo(retriever, verifier):
    print("\n" + "=" * 78)
    print(" LIVE CLAIM VERIFICATION (INTERACTIVE MODE - END-TERM)")
    print(" Powered by Pretrained BERT Transformer (Unit III, Lecture 27)")
    print(" You can now type any claim to test real-time retrieval & verification.")
    print(" (Type 'exit' or press Ctrl+C anytime to finish)")
    print("=" * 78)

    sample_prompts = [
        "1. Alan Turing cracked Enigma ciphers at Bletchley Park.",
        "2. Michael Keaton only appeared in drama films.",
        "3. The Boston Red Sox won the World Series in 2010.",
        "4. Andy Roddick won Olympic gold in singles tennis.",
        "5. The Hubble Space Telescope was secretly upgraded in 2021."
    ]

    print("\nSuggested claims to test:")
    for sp in sample_prompts:
        print(f"  {sp}")
    print("-" * 78)

    while True:
        try:
            user_input = input("\nEnter claim to verify: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", "q"):
                print("Exiting live demo. Thank you!")
                break

            print("\n[Processing Claim] Searching knowledge corpus & running BERT inference...")
            t0 = time.time()
            passages = retriever.retrieve(user_input, top_k=3, method="hybrid")
            res = verifier.verify(user_input, passages)
            elapsed = time.time() - t0

            badge = f"[{res['verdict']}]"
            print("\n" + "#" * 68)
            print(f"  CLAIM VERDICT       : {badge:<18} (Confidence: {res['confidence']*100:.1f}%)")
            print(f"  MODEL USED          : {res.get('model_used', 'BERT Transformer')}")
            print(f"  BERT COSINE SIM     : {res.get('bert_cosine_sim', 0.0):.4f} (Syllabus Unit III, Lec 27)")
            print(f"  FACT SPAN EXTRACTED : \"{res.get('extracted_span', 'N/A')}\" (Unit IV QA Head)")
            print(f"  ANALYSIS TIME       : {elapsed:.3f} seconds")
            print(f"  RATIONALE           : {res['explanation']}")
            print("-" * 68)
            print("  PRIMARY EVIDENCE ATTRIBUTED:")
            if res['primary_evidence']:
                print(f"  \"{res['primary_evidence']}\"")
            else:
                print("  [None] Reference corpus contains no facts substantiating this statement.")
            print("#" * 68)

        except (KeyboardInterrupt, EOFError):
            print("\nDemo terminated.")
            break


if __name__ == "__main__":
    retriever, verifier = run_benchmark_evaluation()
    interactive_verification_demo(retriever, verifier)
