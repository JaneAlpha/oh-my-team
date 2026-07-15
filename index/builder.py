import re, json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _is_heading(line: str) -> Optional[Dict[str, Any]]:
    m = re.match(r"^\s*(#{1,6})\s+(.*)$", line)
    if m:
        return {"level": len(m.group(1)), "title": m.group(2).strip()}
    return None


def parse_markdown(md_path: str) -> Dict[str, Any]:
    content = Path(md_path).read_text(encoding="utf-8")
    lines = content.splitlines()

    # 找最小标题层级用于归一化
    heading_levels = []
    for ln in lines:
        info = _is_heading(ln)
        if info:
            heading_levels.append(info["level"])
    min_level = min(heading_levels) if heading_levels else 1
    level_offset = min_level - 1

    nodes: List[Dict[str, Any]] = []
    node_map: Dict[str, Dict[str, Any]] = {}
    stack: List[Dict[str, Any]] = []
    next_id = 0

    def _alloc_id() -> str:
        nonlocal next_id
        next_id += 1
        return str(next_id)

    def _new_node(level: int, title: str) -> Dict[str, Any]:
        nonlocal stack
        if level == 1 or not stack:
            node_id = _alloc_id()
            node = {"id": node_id, "title": title.strip(), "paragraphs": [], "children": []}
            nodes.append(node)
            node_map[node_id] = node
            stack = [{"id": node_id, "level": 1}]
            return node
        while stack and stack[-1]["level"] >= level:
            stack.pop()
        parent = stack[-1]
        node_id = _alloc_id()
        node = {"id": node_id, "title": title.strip(), "paragraphs": [], "children": []}
        nodes.append(node)
        node_map[node_id] = node
        node_map[parent["id"]]["children"].append(node_id)
        stack.append({"id": node_id, "level": level})
        return node

    current_node: Optional[Dict[str, Any]] = None
    front_matter_id: Optional[str] = None

    def _ensure_front_matter(para: Any):
        nonlocal front_matter_id
        if front_matter_id is None:
            front_matter_id = _alloc_id()
            fm = {"id": front_matter_id, "title": "前言", "paragraphs": [], "children": []}
            nodes.append(fm)
            node_map[front_matter_id] = fm
            stack = [{"id": front_matter_id, "level": 1}]
        node_map[front_matter_id]["paragraphs"].append(para)

    i = 0
    while i < len(lines):
        line = lines[i]
        heading = _is_heading(line)
        if heading:
            normalized = max(1, heading["level"] - level_offset)
            if stack:
                parent_level = stack[-1]["level"]
                level = min(normalized, parent_level + 1) if normalized > parent_level + 1 else normalized
            else:
                level = normalized
            current_node = _new_node(level, heading["title"])
            i += 1
            continue

        if line.strip() == "":
            i += 1
            continue

        buf = [line]
        i += 1
        while i < len(lines):
            peek = lines[i]
            if peek.strip() == "" or _is_heading(peek):
                break
            buf.append(peek)
            i += 1

        para_text = "\n".join(buf)
        if current_node is None:
            _ensure_front_matter(para_text)
        else:
            current_node["paragraphs"].append(para_text)

    return {"nodes": nodes}


def build_index(md_path: str, output_dir: str) -> str:
    corpus = parse_markdown(md_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "corpus.json"
    corpus_path.write_text(json.dumps(corpus, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"索引构建完成: {corpus_path}  ({len(corpus['nodes'])} 个节点)")
    return str(corpus_path)
