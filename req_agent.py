"""ReqLens 需求实例化 Agent（基于 LangChain）

用「需求实例化五步法」对 requirements/ 下的原始需求做结构化分析，
并在 output/ 下生成 output-req-xxx.md。

用法：
    python req_agent.py                          # 分析 requirements/ 下全部本地需求
    python req_agent.py --req req-001.md         # 分析指定本地需求文件
    python req_agent.py --req-id REQ-001         # 从飞书多维表格按需求编号读取并分析
    python req_agent.py --req-id REQ-001 --req-id REQ-002   # 批量分析多个编号

模型配置（.env）：
    DASHSCOPE_API_KEY / DASHSCOPE_LLM_MODEL / DASHSCOPE_BASE_URL

飞书配置（.env）：
    FEISHU_APP_ID / FEISHU_APP_SECRET        自建应用凭证（需加入该多维表格，有 bitable 读权限）
    FEISHU_WIKI_TOKEN 或 FEISHU_BASE_TOKEN   表格定位，二选一
    FEISHU_FIELD_REQ_ID / _TITLE / _DESC     字段名，默认 需求编号/需求标题/需求描述
    FEISHU_TABLE_ID                           可选，不填则自动发现含「需求编号」字段的表
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from feishu_base import FeishuBaseClient, FeishuError

ROOT = Path(__file__).resolve().parent
REQ_DIR = ROOT / "requirements"
OUT_DIR = ROOT / "output"
METHOD_FILE = ROOT / "需求实例化五步法.md"
README_FILE = ROOT / "README.md"
PROMPT_FILE = ROOT / "PROMPT.md"


# ---------------------------------------------------------------- 工具定义
@tool
def read_method_knowledge() -> str:
    """读取项目中的《需求实例化五步法》与 README，掌握方法论原文。分析前必须先调用。"""
    chunks = []
    for path in (METHOD_FILE, README_FILE):
        if path.exists():
            chunks.append(f"=== {path.name} ===\n{path.read_text(encoding='utf-8')}")
    return "\n\n".join(chunks) if chunks else "未找到方法论文件。"


@tool
def list_requirements() -> str:
    """列出 requirements 目录下所有待分析的需求文件。"""
    files = sorted(p.name for p in REQ_DIR.glob("*.md"))
    return "\n".join(files) if files else "requirements 目录下没有需求文件。"


@tool
def read_requirement(filename: str) -> str:
    """读取指定需求文件的原始内容。filename 为文件名，例如 req-001.md。"""
    path = (REQ_DIR / filename).resolve()
    if REQ_DIR.resolve() not in path.parents:
        return f"非法路径：{filename}"
    if not path.exists():
        return f"文件不存在：{filename}"
    return path.read_text(encoding="utf-8")


@tool
def save_analysis(filename: str, markdown: str) -> str:
    """将需求实例化分析结果写入 output 目录。filename 形如 output-req-001.md。"""
    if not filename.endswith(".md"):
        return "文件名必须以 .md 结尾。"
    path = (OUT_DIR / filename).resolve()
    if OUT_DIR.resolve() not in path.parents:
        return f"非法路径：{filename}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return f"已写入 {path}，共 {len(markdown)} 字符。"


def _feishu_client() -> FeishuBaseClient:
    if not hasattr(_feishu_client, "cache"):
        _feishu_client.cache = FeishuBaseClient()
    return _feishu_client.cache


@tool
def fetch_requirement_from_feishu(req_id: str) -> str:
    """从飞书多维表格按需求编号读取原始需求。req_id 传需求编号，如 REQ-001。"""
    try:
        return _feishu_client().fetch_requirement(req_id)
    except FeishuError as exc:
        return f"读取飞书需求失败：{exc}"


TOOLS = [read_method_knowledge, list_requirements, read_requirement,
         fetch_requirement_from_feishu, save_analysis]


# ---------------------------------------------------------------- 提示词
OUTPUT_SPEC = """
# 输出文件规范（必须严格遵守）
分析结果写入 output/ 目录，文件名 output-<需求文件名>：
requirements/req-001.md → output/output-req-001.md。

文件首行写一级标题「# 需求实例化分析：<需求标题>」，之后必须包含以下二级标题，顺序不可调整：
## 一、需求标题
## 二、需求描述
## 三、定系统
## 四、找用户
## 五、问目的
## 六、画场景
## 七、需求功能点
## 八、需求非功能点
## 九、需求优先级
## 十、待确认问题

具体要求：
- 「二、需求描述」：先给原文摘录，再给一句话结构化重述（区分用户给的是“方案”还是“需求”）。
- 「三、定系统」：需求背景（物理实体结构 / 逻辑结构）、新旧系统差异、系统边界（包含 / 不包含）。
- 「四、找用户」：角色清单表（角色、描述、使用频率、权限级别），包含人或外部系统、定时任务。
- 「五、问目的」：角色-目的表，按 want / need / win 三层展开，覆盖业务目的、管理目的、维护目的，兼顾趋利与避害。
- 「六、画场景」：每个场景含角色、前置条件、触发事件、主事件流、异常事件流、后置结果、验收准则。
- 「七、需求功能点」：表格，列：编号 | 功能名称 | 功能描述 | 所属场景 | 优先级 | 验收标准。
- 「八、需求非功能点」：表格，列：编号 | 类别 | 指标描述 | 所属场景 | 衡量标准 | 优先级。
  必须从具体场景中挖掘：性能、容量、可用性、可维护性、安全、兼容性、成本等，指标要可度量。
- 「九、需求优先级」：先给功能点汇总排序表，再给非功能点排序表，最后给出排期建议（先做什么、为什么）。
- 「十、待确认问题」：列出信息不足处，标注 ⚠️ 并给出需要向用户确认的问题；没有则写「暂无」。
- 全部使用中文 Markdown，表格不要留空，不要输出与文件无关的客套话。

# 工作流程
1. read_method_knowledge
2. 读取原始需求：本地需求用 read_requirement；飞书需求用 fetch_requirement_from_feishu
3. 完成五步分析与功能点 / 非功能点 / 优先级梳理
4. save_analysis 写入 output/output-xxx.md
5. 用一两句话回复写入的文件路径
"""


def build_system_prompt() -> str:
    base = ""
    if PROMPT_FILE.exists():
        base = PROMPT_FILE.read_text(encoding="utf-8")
        base = base.split("# 现在，请对以下原始需求进行分析")[0].strip()
    return f"{base}\n\n{OUTPUT_SPEC}"


# ---------------------------------------------------------------- 模型
def build_model() -> ChatOpenAI:
    load_dotenv(ROOT / ".env")
    _model = os.getenv("DASHSCOPE_LLM_MODEL")  # 从环境变量中获取模型名称
    _base_url = os.getenv("DASHSCOPE_BASE_URL")
    _api_key = os.getenv('DASHSCOPE_API_KEY')
    
    if not _model or not _base_url or not _api_key:
        raise SystemExit("请配置环境变量 DASHSCOPE_LLM_MODEL, DASHSCOPE_BASE_URL, DASHSCOPE_API_KEY。")

    return ChatOpenAI(model=_model, api_key=_api_key, base_url=_base_url)


# ---------------------------------------------------------------- 执行
def message_text(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, dict):
            parts.append(block.get("text", ""))
        else:
            parts.append(str(block))
    return "".join(parts)


def _output_stem(text: str) -> str:
    stem = re.sub(r"[^\w]+", "-", text, flags=re.UNICODE).strip("-_").lower()
    return stem or "req"


def run_one(model: ChatOpenAI, kind: str, value: str) -> None:
    agent = create_agent(model=model, tools=TOOLS, system_prompt=build_system_prompt())
    if kind == "feishu":
        stem = _output_stem(value)
        task = (
            f"请先调用 fetch_requirement_from_feishu(req_id=\"{value}\") 读取原始需求，"
            f"然后执行需求实例化五步法分析，并将结果写入 output/output-{stem}.md。"
        )
        label = f"飞书需求 {value}"
    else:
        path = REQ_DIR / value
        stem = path.stem
        task = (
            f"请对需求文件 {path.name} 执行需求实例化分析，"
            f"并将结果写入 output/output-{stem}.md。"
        )
        label = path.name

    target = OUT_DIR / f"output-{stem}.md"
    if target.exists():
        target.unlink()

    print(f"\n=== 分析 {label} ===")
    final_text = ""
    for chunk in agent.stream(
        {"messages": [{"role": "user", "content": task}]},
        config={"recursion_limit": 50},
        stream_mode="updates",
    ):
        for node, update in chunk.items():
            for message in (update or {}).get("messages", []) or []:
                tool_calls = getattr(message, "tool_calls", None) or []
                for call in tool_calls:
                    print(f"  [{node}] 调用工具 {call['name']}({call.get('args', {})})"
                          .replace("\n", " ")[:160])
                text = message_text(message).strip() if isinstance(message, AIMessage) else ""
                if text:
                    final_text = text

    if target.exists():
        print(f"  已生成：{target}")
        validate(target)
    elif final_text:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        target.write_text(final_text, encoding="utf-8")
        print(f"  ⚠️ Agent 未调用 save_analysis，已将最终回答落盘：{target}")
        validate(target)
    else:
        print("  ❌ 未生成分析结果。")


REQUIRED_SECTIONS = [
    "需求标题",
    "需求描述",
    "定系统",
    "找用户",
    "问目的",
    "画场景",
    "需求功能点",
    "需求非功能点",
    "需求优先级",
]


def validate(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    missing = [s for s in REQUIRED_SECTIONS if s not in text]
    if missing:
        print(f"  ⚠️ 缺少章节：{'、'.join(missing)}")
    else:
        print("  ✅ 章节完整")


def main() -> None:
    parser = argparse.ArgumentParser(description="需求实例化 Agent")
    parser.add_argument("--req", action="append", default=None,
                        help="本地需求文件名（可多次指定）")
    parser.add_argument("--req-id", action="append", default=None,
                        help="飞书多维表格中的需求编号（可多次指定），如 REQ-001")
    args = parser.parse_args()

    sources: list[tuple[str, str]] = []
    if args.req_id:
        for rid in args.req_id:
            sources.append(("feishu", rid))
    elif args.req:
        for name in args.req:
            sources.append(("file", name))
    else:
        sources = [("file", p.name) for p in sorted(REQ_DIR.glob("*.md"))]

    if not sources:
        raise SystemExit("没有可分析的需求：请指定 --req 或 --req-id。")

    # 有飞书来源时先探测一次表结构，及早暴露凭证 / 字段 / 权限问题
    if any(kind == "feishu" for kind, _ in sources):
        import json as _json
        client = FeishuBaseClient()
        print("飞书表坐标：", _json.dumps(client.describe(), ensure_ascii=False))

    model = build_model()
    for kind, value in sources:
        run_one(model, kind, value)


if __name__ == "__main__":
    main()
