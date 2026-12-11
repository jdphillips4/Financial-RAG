"""Optional cross-encoder reranking of a candidate pool.

A bi-encoder (MiniLM) embeds query and chunk separately; a cross-encoder reads them together and is usually much
better at ordering a SHORT candidate list, but too slow to run over the whole corpus. So: retrieve ~30-50
candidates cheaply, rerank them, keep the top k. The model downloads on first use (~90 MB) and runs on CPU.
`scorer` can be injected for tests so no model is needed.
"""

from src import config


class CrossEncoderReranker:
    def __init__(self, model_name=None, scorer=None):
        if scorer is None:
            from sentence_transformers import CrossEncoder  # heavy import, keep lazy

            model = CrossEncoder(model_name or config.RERANKER_MODEL, max_length=512)
            scorer = lambda pairs: model.predict(pairs, show_progress_bar=False)  # noqa: E731
        self.scorer = scorer

    def rerank(self, query, chunks, top_k):
        if not chunks:
            return []
        scores = self.scorer([(query, c.get("search_text") or c["text"]) for c in chunks])
        ranked = sorted(zip(scores, range(len(chunks))), key=lambda t: (-float(t[0]), t[1]))
        out = []
        for score, i in ranked[:top_k]:
            c = chunks[i].copy()
            c["rerank_score"] = float(score)
            out.append(c)
        return out
