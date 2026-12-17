"""
Pure Python Implementation of Okapi BM25 Ranking Function
Formula:
  Score(D, Q) = sum_{w in Q} IDF(w) * (f(w, D) * (k1 + 1)) / (f(w, D) + k1 * (1 - b + b * (|D| / avgdl)))
"""

import math
import re
from collections import Counter

def tokenize(text):
    """Simple alphanumeric tokenizer with lowercasing."""
    return re.findall(r'\b\w+\b', text.lower())

class BM25Okapi:
    def __init__(self, corpus, k1=1.5, b=0.75):
        """
        corpus: List of strings (passages/documents)
        k1: Term frequency saturation parameter (default: 1.5)
        b: Document length normalization parameter (default: 0.75)
        """
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.doc_count = len(corpus)
        
        # Tokenize corpus
        self.tokenized_corpus = [tokenize(doc) for doc in corpus]
        self.doc_lens = [len(doc) for doc in self.tokenized_corpus]
        self.avg_doc_len = sum(self.doc_lens) / max(self.doc_count, 1)
        
        # Document frequencies for all unique words
        self.df = Counter()
        self.doc_freqs = []
        for doc in self.tokenized_corpus:
            counts = Counter(doc)
            self.doc_freqs.append(counts)
            for word in counts:
                self.df[word] += 1
                
        # Precompute IDF values
        self.idf = {}
        for word, freq in self.df.items():
            # Standard Lucene/BM25 IDF with smoothing
            self.idf[word] = math.log((self.doc_count - freq + 0.5) / (freq + 0.5) + 1.0)
            
    def get_scores(self, query):
        """Calculates BM25 score of query across all documents."""
        query_tokens = tokenize(query)
        scores = [0.0] * self.doc_count
        
        for q in query_tokens:
            if q not in self.idf:
                continue
            idf_val = self.idf[q]
            for idx, counts in enumerate(self.doc_freqs):
                freq = counts.get(q, 0)
                if freq == 0:
                    continue
                doc_len = self.doc_lens[idx]
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * (doc_len / self.avg_doc_len))
                scores[idx] += idf_val * (numerator / denominator)
        return scores
        
    def get_top_n(self, query, n=5):
        """Returns top n documents with highest scores."""
        scores = self.get_scores(query)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(idx, self.corpus[idx], score) for idx, score in ranked[:n] if score > 0]
