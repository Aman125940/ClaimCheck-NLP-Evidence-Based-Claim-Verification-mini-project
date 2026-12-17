"""
Evidence Passage Retriever
Implements both Sparse Lexical (BM25) and Dense Semantic (Bi-Encoder) Retrieval,
as well as a Hybrid fusion strategy for optimal factual passage retrieval.
"""

import os
import json
import numpy as np
from src.bm25 import BM25Okapi

# Set offline environment variables to prevent hanging when offline
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

class EvidenceRetriever:
    def __init__(self, corpus_path="data/reference_corpus.json", use_dense=True):
        """
        Loads document corpus and prepares sparse and dense retrieval indices.
        """
        self.corpus_path = corpus_path
        self.use_dense = use_dense
        self.passages = []
        self.metadata = [] # stores doc_id, passage_id, title
        
        self._load_corpus()
        
        self.dense_model = None
        self.dense_embeddings = None
        
        if self.use_dense:
            self._init_dense_model()

    def _load_corpus(self):
        """Loads and indexes passages from reference documents."""
        if not os.path.exists(self.corpus_path):
            raise FileNotFoundError(f"Corpus file not found: {self.corpus_path}")
            
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        passage_id = 0
        indexed_texts = []
        for doc in data.get("documents", []):
            doc_id = doc["doc_id"]
            title = doc.get("title", doc_id)
            for p_idx, text in enumerate(doc["passages"]):
                # Contextualize passage with document title for coreference resolution (standard in FEVER IR)
                contextualized_text = f"{title}: {text}"
                self.passages.append({
                    "id": passage_id,
                    "doc_id": doc_id,
                    "title": title,
                    "passage_idx": p_idx,
                    "text": text,
                    "search_text": contextualized_text
                })
                indexed_texts.append(contextualized_text)
                passage_id += 1
                
        self.bm25 = BM25Okapi(indexed_texts)
        print(f"[EvidenceRetriever] Indexed {len(self.passages)} passages across {len(data.get('documents', []))} documents.")

    def _init_dense_model(self):
        """Initializes dense sentence transformer model cleanly."""
        try:
            import io, sys
            _sys_bak = sys.stderr
            sys.stderr = io.StringIO()
            try:
                from sentence_transformers import SentenceTransformer
            finally:
                sys.stderr = _sys_bak

            print("[EvidenceRetriever] Loading dense bi-encoder: sentence-transformers/all-MiniLM-L6-v2...")
            self.dense_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            corpus_texts = [p["search_text"] for p in self.passages]
            self.dense_embeddings = self.dense_model.encode(corpus_texts, convert_to_numpy=True, normalize_embeddings=True)
            print("[EvidenceRetriever] Dense embeddings generated successfully.")
        except Exception as e:
            print(f"[Warning] Failed to initialize dense bi-encoder ({e}). Falling back to BM25-only retrieval.")
            self.use_dense = False

    def retrieve(self, claim, top_k=3, method="hybrid"):
        """
        Retrieves top_k relevant evidence passages for the given claim.
        methods: 'bm25', 'dense', or 'hybrid'
        """
        bm25_scores = np.array(self.bm25.get_scores(claim))
        # Normalize BM25 scores to [0, 1]
        max_bm25 = np.max(bm25_scores) if len(bm25_scores) > 0 and np.max(bm25_scores) > 0 else 1.0
        norm_bm25 = bm25_scores / max_bm25
        
        if self.use_dense and method in ("dense", "hybrid") and self.dense_model is not None:
            claim_embedding = self.dense_model.encode([claim], convert_to_numpy=True, normalize_embeddings=True)[0]
            # Cosine similarity (since embeddings are L2 normalized, dot product = cosine sim)
            dense_scores = np.dot(self.dense_embeddings, claim_embedding)
            # Clip negative similarities to 0
            dense_scores = np.clip(dense_scores, 0, 1.0)
            
            if method == "dense":
                final_scores = dense_scores
            else: # hybrid: 50% BM25 lexical + 50% Dense semantic
                final_scores = 0.4 * norm_bm25 + 0.6 * dense_scores
        else:
            final_scores = norm_bm25

        ranked_indices = np.argsort(final_scores)[::-1][:top_k]
        
        results = []
        for idx in ranked_indices:
            results.append({
                "passage_id": self.passages[idx]["id"],
                "doc_id": self.passages[idx]["doc_id"],
                "title": self.passages[idx]["title"],
                "text": self.passages[idx]["text"],
                "relevance_score": float(final_scores[idx]),
                "bm25_raw_score": float(bm25_scores[idx])
            })
            
        return results
