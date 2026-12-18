import re
from collections import defaultdict

from rank_bm25 import BM25Okapi
from modules.embedder import get_vectorstore

_MIN_VECTOR_RELEVANCE = 0.25

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "the",
    "to", "was", "were", "what", "when", "where", "which", "who", "why",
    "with", "would", "have", "has", "had", "many",
}


def _tokens(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    tokens = []
    for word in words:
        if word in _STOP_WORDS:
            continue
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("s") and len(word) > 3 and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word)
    return tokens


class HybridRetriever:
    def __init__(self, documents, candidate_k=12, vectorstore=None):
        self.documents = documents
        self.candidate_k = candidate_k
        self.vectorstore = vectorstore or get_vectorstore()
        self.bm25 = BM25Okapi([_tokens(doc.page_content) or [""] for doc in documents]) if documents else None

    def retrieve(self, query):
        search_query = query
        scores = defaultdict(float)
        docs_by_id = {}
        vector_hits = self.vectorstore.similarity_search_with_relevance_scores(search_query, k=self.candidate_k)
        for rank, (doc, relevance) in enumerate(vector_hits, 1):
            # Treat weak vector matches as a miss so the app can try LLM expansion.
            if relevance < _MIN_VECTOR_RELEVANCE:
                continue
            key = _chunk_id(doc)
            docs_by_id[key] = doc
            scores[key] += 1 / (60 + rank)

        if self.bm25 and self.documents:
            bm25_scores = self.bm25.get_scores(_tokens(search_query))
            ranked_indexes = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:self.candidate_k]
            for rank, index in enumerate(ranked_indexes, 1):
                if bm25_scores[index] <= 0:
                    continue
                doc = self.documents[index]
                key = _chunk_id(doc)
                docs_by_id[key] = doc
                scores[key] += 1 / (60 + rank)

        ranked = sorted(docs_by_id, key=lambda key: scores[key], reverse=True)
        return [docs_by_id[key] for key in ranked]


def _chunk_id(doc):
    return (doc.metadata.get("source", ""), doc.metadata.get("page", ""),
            doc.metadata.get("start_index", doc.metadata.get("chunk", 0)))
