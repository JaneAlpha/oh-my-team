import asyncio
import json
import re
import yaml
import os
from pathlib import Path
from dotenv import load_dotenv

# ── Monkey-patches ──
import openjiuwen.core.foundation.tool.base as _tb
_orig_init = _tb.ToolCard.__init__
def _patched_init(self, **kwargs):
    if "input_params" not in kwargs or not kwargs.get("input_params"):
        kwargs["input_params"] = {"type": "object", "properties": {}}
    _orig_init(self, **kwargs)
_tb.ToolCard.__init__ = _patched_init

import openjiuwen.harness.deep_agent as _da
async def _no_image_probe(llm):
    return False
_da.probe_image_support = _no_image_probe
# ─────────────────────

from openjiuwen.agent_teams import TeamAgentSpec
from openjiuwen.core.runner import Runner
from jiuwenswarm.agents.harness.team.config_loader import load_team_spec_dict
from jiuwenswarm.agents.harness.team.bootstrap import configure_agent_teams_home

load_dotenv()
# 确保 Agent 工作区落在项目目录内
project_root = Path(__file__).parent.resolve()
if os.getenv("JIUWENSWARM_DATA_DIR"):
    os.environ["JIUWENSWARM_DATA_DIR"] = str(project_root / os.environ["JIUWENSWARM_DATA_DIR"])
configure_agent_teams_home()


def _resolve_env_vars(text: str) -> str:
    def _replace(m):
        val = os.getenv(m.group(1))
        if val is None:
            raise ValueError(f"环境变量 {m.group(1)} 未设置")
        return val
    return re.sub(r'\$\{(\w+)\}', _replace, text)


async def main():
    # 构建文档索引
    from index import build_index
    from tools import DocIndex, register_tool_providers

    corpus_path = build_index("input/meterial.md", "index/data")
    doc_index = DocIndex(corpus_path)
    register_tool_providers(doc_index)

    # 加载配置
    # 加载配置
    raw = _resolve_env_vars(Path("config.yaml").read_text(encoding="utf-8"))
    spec = TeamAgentSpec.model_validate(load_team_spec_dict(yaml.safe_load(raw)))

    doc_path = Path("input/meterial.md")
    query = (
        f"请分析以下招股书文档，输出结构化风险分析报告。\n"
        f"文档路径: {doc_path.resolve()}\n\n"
        f"用 read_section 工具读取关键章节，理解内容后分派给各专家分析。"
    ) if doc_path.exists() else "请分析以下文档内容，输出结构化风险分析报告。\n\n【在此粘贴文档内容】"

    output_path = Path("output/risk_analysis_report.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 收集轨迹
    tracer_path = Path("output/trajectories.jsonl")
    tracer_path.parent.mkdir(parents=True, exist_ok=True)

    await Runner.start()
    try:
        print("=" * 50)
        print("开始分析...")
        print("=" * 50)

        tracer_records = []
        async for chunk in Runner.run_agent_team_streaming(
            agent_team=spec,
            inputs={"query": query},
            session="doc_analysis",
        ):
            ct = getattr(chunk, 'type', '')
            if ct in ('llm_output', 'controller_output', 'text'):
                payload = getattr(chunk, 'payload', chunk)
                content = getattr(payload, 'content', None) or (payload if isinstance(payload, str) else None)
                if content:
                    print(str(content), end="", flush=True)
            elif ct == 'tracer_agent':
                # 轨迹数据：记录谁调了什么工具、参数、结果、耗时
                tracer_records.append(getattr(chunk, 'payload', str(chunk)))
            elif ct == 'llm_usage':
                # 记录 token 消耗
                tracer_records.append({
                    "type": "llm_usage",
                    "payload": getattr(chunk, 'payload', str(chunk))
                })

        print("\n" + "=" * 50)
        print(f"分析完成，报告文件: output/risk_analysis_report.md")
        print("=" * 50)

    finally:
        await Runner.stop()

    # 存轨迹
    if tracer_records:
        with open(tracer_path, "w", encoding="utf-8") as f:
            for rec in tracer_records:
                f.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
        print(f"轨迹数据已保存至: {tracer_path} ({len(tracer_records)} 条记录)")

    # 输出报告内容，供后续可视化使用
    if output_path.exists():
        report = output_path.read_text(encoding="utf-8")
        print("\n报告已生成至 output/risk_analysis_report.md")


if __name__ == "__main__":
    asyncio.run(main())
