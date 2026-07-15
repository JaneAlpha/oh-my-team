import re
from typing import Any, Dict


def regex_search(
    doc_index: Any,
    pattern: str,
    top_k: int = 3,
) -> Dict[str, Any]:
    if not pattern.strip():
        return {"ok": False, "error": "empty pattern"}

    try:
        regex = re.compile(pattern, re.IGNORECASE | re.MULTILINE)
    except re.error as exc:
        return {"ok": False, "error": f"invalid regex: {exc}"}

    matches = []
    for doc in doc_index.par_docs:
        found = regex.findall(doc["text"])
        if found:
            matches.append((len(found), doc))

    matches.sort(key=lambda x: x[0], reverse=True)

    hits = []
    for count, doc in matches[:max(1, top_k)]:
        hits.append({
            "score": float(count),
            "node_id": doc["node_id"],
            "paragraph_index": doc["p_idx"],
            "text": doc["text"],
            "title": doc.get("title", ""),
        })

    return {"ok": True, "pattern": pattern, "results": hits}
