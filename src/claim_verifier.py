"""
Claim Verification Module (End-Term Final Implementation)
Powered by Pretrained BERT Transformer Architecture
Course: CSEG4034P / CSEG4134 - Computational Linguistics & Natural Language Processing

Syllabus Alignment:
  - Unit III, Lecture 27: Bidirectional Encoder Representations from Transformers (BERT) with cosine distance
  - Unit III, Lecture 25: Text similarity methods and Cosine Similarity
  - Unit IV, Lecture 41-44: Question Answering systems, Factoid QA system, Information Retrieval based QA
  - Course Outcomes: CO 3 (Pretrained Transformers - BERT), CO 4 (IR and QA Systems)

Model Name:
  - BERT (Bidirectional Encoder Representations from Transformers - BertModel)
  - DistilBERT-QA (Transformer Question Answering Head for Factoid Span Extraction)
"""

from src.bert_claim_verifier import BertClaimVerifier

class ClaimVerifier(BertClaimVerifier):
    """
    End-Term BERT Claim Verifier inheriting full bidirectional transformer
    cross-attention, BERT cosine distance, and factoid span extraction.
    """
    def __init__(self, 
                 bert_model_name="sentence-transformers/all-MiniLM-L6-v2",
                 qa_model_name="distilbert-base-cased-distilled-squad",
                 retrieval_threshold=0.45,
                 support_threshold=0.62):
        super().__init__(
            bert_model_name=bert_model_name,
            qa_model_name=qa_model_name,
            retrieval_threshold=retrieval_threshold,
            support_threshold=support_threshold
        )
