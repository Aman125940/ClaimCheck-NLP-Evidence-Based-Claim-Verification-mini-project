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

from run_midterm_demo import run_benchmark_evaluation, interactive_verification_demo

if __name__ == "__main__":
    retriever, verifier = run_benchmark_evaluation()
    interactive_verification_demo(retriever, verifier)
