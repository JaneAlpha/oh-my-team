import json, math, os, re
from pathlib import Path
from typing import Any, Dict, List

import jieba
import zhconv

from .bm25_search import bm25_search
from .regex_search import regex_search
from .read_section import read_section

# 加载金融词典（THUOCL）
_dict_dir = Path(__file__).parent.parent / "index"
_finance_dict = _dict_dir / "THUOCL_caijing.txt"
if _finance_dict.exists():
    jieba.load_userdict(str(_finance_dict))
    # 为每个简体金融词添加繁体版本
    _traditional_terms = []
    for _line in open(_finance_dict, encoding="utf-8"):
        _line = _line.strip()
        if not _line:
            continue
        _word = _line.split("\t")[0].strip()
        _trad = zhconv.convert(_word, "zh-hant")
        if _trad != _word:
            jieba.add_word(_trad)
    print(f"[tokenizer] THUOCL 金融词典已加载 ({_finance_dict.name})")


def _simple_tokenize(text: str) -> List[str]:
    """分词：繁转简 → jieba 切词"""
    text = zhconv.convert(text, "zh-cn")
    return list(jieba.cut(text))


class DocIndex:
    def __init__(self, corpus_path: str):
        data = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        nodes = data.get("nodes", [])

        self.nodes: Dict[str, Dict[str, Any]] = {}
        for node in nodes:
            nid = str(node["id"])
            node.setdefault("paragraphs", [])
            self.nodes[nid] = node

        # 构建段落级索引
        self.par_docs: List[Dict[str, Any]] = []
        for nid, node in self.nodes.items():
            for p_idx, para in enumerate(node["paragraphs"]):
                if isinstance(para, str) and para.strip():
                    tokens = _simple_tokenize(para)
                    self.par_docs.append({
                        "node_id": nid,
                        "p_idx": p_idx,
                        "text": para,
                        "tokens": tokens,
                        "len": len(tokens),
                        "title": node.get("title", ""),
                    })

        self.N = max(len(self.par_docs), 1)
        self.avgdl = sum(d["len"] for d in self.par_docs) / self.N if self.par_docs else 1.0

        df: Dict[str, int] = {}
        for doc in self.par_docs:
            for term in set(doc["tokens"]):
                df[term] = df.get(term, 0) + 1
        self.df = df
        self.idf = {term: math.log(1 + (self.N - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def overview(self) -> str:
        lines = []
        for nid, node in self.nodes.items():
            lines.append(f"[{nid}] {node.get('title','')}  paragraphs={len(node['paragraphs'])}  children={node.get('children',[])}")
        return "\n".join(lines)


def register_tool_providers(doc_index: DocIndex):
    from openjiuwen.agent_teams.schema.deep_agent_spec import register_tool_provider
    from openjiuwen.core.foundation.tool import tool

    # ── bm25_search ──
    @tool(
        name="bm25_search",
        description="BM25 关键词检索。输入查询词，返回匹配的段落(node_id, paragraph_index, text)。",
        input_params={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "top_k": {"type": "integer", "description": "返回前几条结果", "default": 3},
            },
            "required": ["query"],
        },
    )
    def _bm25_search(query: str, top_k: int = 3) -> str:
        result = bm25_search(doc_index, query, top_k=top_k)
        return json.dumps(result, ensure_ascii=False)

    # ── regex_search ──
    @tool(
        name="regex_search",
        description="正则表达式搜索。输入正则模式，返回匹配的段落(node_id, paragraph_index, text)。",
        input_params={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "正则表达式"},
                "top_k": {"type": "integer", "description": "返回前几条结果", "default": 3},
            },
            "required": ["pattern"],
        },
    )
    def _regex_search(pattern: str, top_k: int = 3) -> str:
        result = regex_search(doc_index, pattern, top_k=top_k)
        return json.dumps(result, ensure_ascii=False)

    # ── read_section ──
    @tool(
        name="read_section",
        description="读取指定节点的某个段落区间。start_paragraph 起始段落号(含), end_paragraph 结束段落号(不含), 传 -1 读到节点末尾。",
        input_params={
            "type": "object",
            "properties": {
                "node_id": {"type": "string", "description": "节点 ID"},
                "start_paragraph": {"type": "integer", "description": "起始段落号(含)", "minimum": 0},
                "end_paragraph": {"type": "integer", "description": "结束段落号(不含)，-1表示到末尾"},
            },
            "required": ["node_id", "start_paragraph", "end_paragraph"],
        },
    )
    def _read_section(node_id: str, start_paragraph: int, end_paragraph: int = -1) -> str:
        result = read_section(doc_index, node_id, start_paragraph, end_paragraph)
        return json.dumps(result, ensure_ascii=False)

    # 注册为 BuiltinToolSpec 可引用的 provider
    def _bm25_factory(params: dict, context=None):
        return _bm25_search

    def _regex_factory(params: dict, context=None):
        return _regex_search

    def _read_section_factory(params: dict, context=None):
        return _read_section

    register_tool_provider("doc_bm25_search", _bm25_factory)
    register_tool_provider("doc_regex_search", _regex_factory)
    register_tool_provider("doc_read_section", _read_section_factory)
