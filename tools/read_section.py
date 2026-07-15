from typing import Any, Dict, Optional


def read_section(
    doc_index: Any,
    node_id: str,
    start_paragraph: int,
    end_paragraph: int,
) -> Dict[str, Any]:
    node = doc_index.nodes.get(node_id)
    if not node:
        return {
            "ok": False,
            "error": f"node '{node_id}' not found",
            "paragraphs": [],
        }

    paragraphs = node.get("paragraphs", [])
    n = len(paragraphs)
    if n == 0:
        return {"ok": True, "node_id": node_id, "title": node.get("title", ""), "paragraphs": []}

    start_paragraph = max(0, min(start_paragraph, n))
    if end_paragraph == -1:
        end_paragraph = n
    end_paragraph = max(start_paragraph, min(end_paragraph, n))

    out = []
    for i in range(start_paragraph, end_paragraph):
        out.append({"index": i, "text": paragraphs[i]})

    return {
        "ok": True,
        "node_id": node_id,
        "title": node.get("title", ""),
        "paragraphs": out,
    }
