import json, re
from pathlib import Path
from .builder import parse_markdown


def verify_content_integrity(md_path: str):
    """验证: 排除JSON结构/ID/前言后, 解析出来的字符应等于原文字符"""
    original = Path(md_path).read_text(encoding="utf-8")
    corpus = parse_markdown(md_path)

    # 收集所有原文内容（title + paragraphs）
    parsed_parts = []
    for n in corpus["nodes"]:
        title = n.get("title", "").strip()
        if title and title != "前言":
            parsed_parts.append(title)
        for p in n.get("paragraphs", []):
            if isinstance(p, str) and p.strip():
                parsed_parts.append(p)

    # 用换行拼接，模拟原始文档的物理行结构
    parsed_text = "\n".join(parsed_parts)

    # 原始文档：去掉空行 + 去掉标题的 # 前缀
    orig_normalized = []
    for line in original.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        # 去掉标题标记
        m = re.match(r"^#{1,6}\s+(.*)$", stripped)
        if m:
            orig_normalized.append(m.group(1).strip())
        else:
            orig_normalized.append(stripped)
    orig_normalized_text = "\n".join(orig_normalized)

    # 比对
    if parsed_text == orig_normalized_text:
        print(f"✓ 内容完整: {len(parsed_text)} 字符完全匹配")
        return True
    else:
        # 找差异点
        for i, (a, b) in enumerate(zip(parsed_text, orig_normalized_text)):
            if a != b:
                print(f"✗ 差异位置 {i}: 解析={repr(a)} 原始={repr(b)}")
                print(f"  解析上下文: {repr(parsed_text[max(0,i-30):i+30])}")
                print(f"  原始上下文: {repr(orig_normalized_text[max(0,i-30):i+30])}")
                break
        else:
            if len(parsed_text) != len(orig_normalized_text):
                print(f"✗ 长度不匹配: 解析={len(parsed_text)} 原始={len(orig_normalized_text)}")
                if len(parsed_text) < len(orig_normalized_text):
                    print(f"  原始多出的尾部: {repr(orig_normalized_text[len(parsed_text):][:200])}")
                else:
                    print(f"  解析多出的尾部: {repr(parsed_text[len(orig_normalized_text):][:200])}")
        return False


if __name__ == "__main__":
    verify_content_integrity("input/meterial.md")
