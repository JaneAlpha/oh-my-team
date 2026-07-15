import math
from typing import Any, Dict, List, Optional, Tuple

import jieba
import zhconv


def _tokenize(text: str) -> List[str]:
    text = zhconv.convert(text, "zh-cn")
    return list(jieba.cut(text))


def bm25_search(
    doc_index: Any,
    query: str,
    top_k: int = 3,
    k1: float = 1.5,
    b: float = 0.75,
) -> Dict[str, Any]:
    if not query.strip():
        return {"ok": False, "error": "empty query"}

    q_terms = _tokenize(query)
    if not q_terms:
        return {"ok": False, "error": "empty query"}

    scores: List[Tuple[float, Dict[str, Any]]] = []
    for doc in doc_index.par_docs:
        score = 0.0
        doc_len = doc["len"]
        term_counts: Dict[str, int] = {}
        for term in doc["tokens"]:
            term_counts[term] = term_counts.get(term, 0) + 1
        for term in q_terms:
            if term not in term_counts:
                continue
            idf_val = doc_index.idf.get(term, 0.0)
            tf = term_counts[term]
            denom = tf + k1 * (1 - b + b * doc_len / doc_index.avgdl)
            score += idf_val * (tf * (k1 + 1)) / (denom + 1e-9)
        if score > 0:
            scores.append((score, doc))

    scores.sort(key=lambda x: x[0], reverse=True)

    hits = []
    for raw_score, doc in scores[:max(1, top_k)]:
        hits.append({
            "score": round(raw_score, 2),
            "node_id": doc["node_id"],
            "paragraph_index": doc["p_idx"],
            "text": doc["text"],
            "title": doc.get("title", ""),
        })

    return {"ok": True, "query": query, "results": hits}
