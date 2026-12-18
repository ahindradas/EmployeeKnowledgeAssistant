class CrossEncoderReranker:
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", max_chars=1200):
        import logging
        from transformers.utils import logging as transformers_logging

        # Hide routine Hugging Face notices and model-weight progress from the terminal.
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
        transformers_logging.set_verbosity_error()
        transformers_logging.disable_progress_bar()
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
        self.max_chars = max_chars

    def rerank(self, query, documents, top_k=6):
        if not documents:
            return []
        pairs = [(query, doc.page_content[:self.max_chars]) for doc in documents]
        scores = self.model.predict(pairs, show_progress_bar=False)
        ranked = sorted(zip(documents, scores), key=lambda item: float(item[1]), reverse=True)
        return [doc for doc, _score in ranked[:top_k]]
