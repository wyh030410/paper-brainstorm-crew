"""
Paper Brainstorm Crew — AutoGen Demo
====================================

A multi-agent research group meeting that helps you develop and refine
a research idea targeting top-tier CV / robotics venues
(CVPR, ICCV, NeurIPS, CoRL, ICML, ICLR).

Agents:
  - Explorer:     Proposes ideas, iterates based on feedback
  - LitExpert:    Checks novelty against recent literature (2024-2026)
  - Critic:       Top-tier reviewer who challenges every idea
  - Mentor:       Practical feasibility advisor for grad students
  - VenueExpert:  Helps shape the idea for a specific venue
  - User (You):   Human-in-the-loop, can steer the discussion anytime

Usage:
  1. pip install -r requirements.txt
  2. cp .env.example .env  &&  fill in your API keys
  3. python brainstorm.py
"""

import os
import json
import hashlib
import glob
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import urllib.parse
from typing import Annotated
from datetime import datetime
from dotenv import load_dotenv
import autogen

load_dotenv()


def write_text_atomic(path: str, text: str) -> None:
    """Replace ``path`` with ``text`` only after the bytes are on disk.

    ``memory.json`` and ``.paper_cache.json`` used to be opened with
    ``"w"``, so a crash mid-write left a file the next startup could not
    parse. The temp file sits in the same directory so ``os.replace``
    does not cross filesystems.
    """
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(dir=directory, prefix=".tmp-", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
        temp_path = None
    finally:
        if temp_path is not None and os.path.exists(temp_path):
            os.unlink(temp_path)


# ============================================================
# Cost Tracking
# ============================================================
# 估算每次 session 的 API 费用。基于 token 数量和模型定价。
# Anthropic Claude pricing (approximate, $/1M tokens):
#   claude-opus-4-5:   input $15, output $75
#   claude-sonnet-4-5: input $3,  output $15

PRICING = {
    "claude-opus-4-5":      {"input": 15.0, "output": 75.0},
    "claude-sonnet-4-5":    {"input": 3.0,  "output": 15.0},
    "claude-sonnet-4-5-20250514": {"input": 3.0, "output": 15.0},
    "gpt-4o":               {"input": 2.5,  "output": 10.0},
}


def _message_text(content) -> str:
    """Coerce AutoGen message content to plain text.

    Tool results and multimodal replies sometimes arrive as a list of
    blocks. Callers that assume a string (``.upper()``, ``.strip()``)
    used to crash while saving the transcript.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text") or part.get("content") or ""
                parts.append(text if isinstance(text, str) else str(text))
            else:
                parts.append(str(part))
        return "\n".join(part for part in parts if part)
    return str(content)


def prices_for_model(model: str) -> dict[str, float]:
    """Return USD per million tokens for ``model``.

    A dated snapshot such as ``claude-sonnet-4-5-20250929`` uses the price
    of the undated name. The match is the 8-digit date only, so
    ``gpt-4o-mini`` does not inherit ``gpt-4o``. Unknown models keep the
    previous fallback: Claude Opus pricing.
    """
    if not isinstance(model, str):
        return PRICING["claude-opus-4-5"]
    if model in PRICING:
        return PRICING[model]
    for name, prices in sorted(PRICING.items(), key=lambda item: len(item[0]), reverse=True):
        prefix = name + "-"
        if not model.startswith(prefix):
            continue
        suffix = model[len(prefix):]
        if len(suffix) == 8 and suffix.isdigit():
            return prices
    return PRICING["claude-opus-4-5"]


def model_price_is_fallback(model: str) -> bool:
    """True when ``model`` is not a known id and not a dated snapshot of one."""
    if not isinstance(model, str) or not model:
        return True
    if model in PRICING:
        return False
    return not _is_dated_snapshot(model)


def _is_dated_snapshot(model: str) -> bool:
    if not isinstance(model, str):
        return False
    for name in PRICING:
        prefix = name + "-"
        if model.startswith(prefix):
            suffix = model[len(prefix):]
            if len(suffix) == 8 and suffix.isdigit():
                return True
    return False


class CostTracker:
    """追踪 session 的 token 消耗和费用。"""

    def __init__(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cost = 0.0
        self.rounds = 0

    def update_from_messages(self, messages: list) -> None:
        """从这份 transcript 重新估算 token 用量。

        粗略估算: 1 token ≈ 4 个英文字符。输入按「该条消息之前的上下文」计。

        第二次 session（UI 或 ``--parallel``）会清空 ``groupchat.messages``。
        旧实现把 ``self.rounds`` 当成同一条列表上的游标，列表被换掉之后
        要么直接 return，要么只算尾巴，费用就串台了。这里每次都按整表重算，
        同一份 messages 再调用一次结果不变。
        """
        input_tokens = 0
        output_tokens = 0
        context_chars = 0
        counted = 0
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = _message_text(msg.get("content"))
            output_tokens += len(content) // 4
            input_tokens += context_chars // 4
            context_chars += len(content)
            counted += 1
        self.total_input_tokens = input_tokens
        self.total_output_tokens = output_tokens
        self.rounds = counted

    def get_cost(self, model: str = "claude-opus-4-5") -> float:
        """计算估算费用。"""
        prices = prices_for_model(model)
        input_cost = (self.total_input_tokens / 1_000_000) * prices["input"]
        output_cost = (self.total_output_tokens / 1_000_000) * prices["output"]
        return input_cost + output_cost

    def print_summary(self, model: str = "claude-opus-4-5") -> None:
        """打印费用摘要。"""
        cost = self.get_cost(model)
        print(f"\n{'=' * 50}")
        print("SESSION COST ESTIMATE")
        print(f"{'=' * 50}")
        print(f"  Rounds:        {self.rounds}")
        print(f"  Input tokens:  ~{self.total_input_tokens:,}")
        print(f"  Output tokens: ~{self.total_output_tokens:,}")
        print(f"  Model:         {model}")
        print(f"  Est. cost:     ${cost:.4f}")
        if model_price_is_fallback(model):
            print("  Note: unknown model id, priced as claude-opus-4-5")
        print(f"{'=' * 50}")
        print("  (Rough estimate — actual cost may vary)")


cost_tracker = CostTracker()


# ============================================================
# Cross-Session Memory
# ============================================================
# 简单的 JSON 文件记忆系统。记录：
#   - 上次讨论过的 idea
#   - 被否决的方向（避免重蹈覆辙）
#   - 锁定的 idea

MEMORY_FILE = os.path.join(os.path.dirname(__file__), "memory.json")
MEMORY_SESSION_CAP = 20
MEMORY_REJECTED_CAP = 30
MEMORY_LOCKED_CAP = 10


def _empty_memory() -> dict:
    return {"sessions": [], "locked_ideas": [], "rejected_directions": []}


def load_memory() -> dict:
    """加载跨 session 记忆。

    文件不存在、JSON 写到一半、或者少了某个字段时，组会仍然要能开。
    坏掉的 memory.json 以前会在 import 阶段直接把进程打崩。
    """
    if not os.path.exists(MEMORY_FILE):
        return _empty_memory()
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARNING] Could not read {MEMORY_FILE}: {exc}. Starting with empty memory.")
        return _empty_memory()
    if not isinstance(data, dict):
        print(f"[WARNING] {MEMORY_FILE} is not a JSON object. Starting with empty memory.")
        return _empty_memory()

    memory = _empty_memory()
    for key, value in data.items():
        if key not in memory:
            memory[key] = value
    for key in ("sessions", "locked_ideas", "rejected_directions"):
        value = data.get(key, [])
        memory[key] = value if isinstance(value, list) else []
    return memory


def save_memory(memory: dict) -> None:
    """保存跨 session 记忆。

    The file is replaced atomically. A crash while dumping JSON used to
    leave ``memory.json`` truncated, and the next import started empty.
    """
    payload = json.dumps(memory, indent=2, ensure_ascii=False) + "\n"
    write_text_atomic(MEMORY_FILE, payload)


def update_memory_from_session(messages: list) -> None:
    """Record locked ideas, rejected directions, and a short session summary.

    Critic messages are paired with the explorer turn that precedes them
    by index. Identical critic text must not all point at the first idea.
    """
    memory = load_memory()

    session_record = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "rounds": len(messages),
        "ideas_discussed": [],
        "locked": False,
    }

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        content = _message_text(msg.get("content"))
        name = msg.get("name", "")

        # 记录 Explorer 提出的 idea（取第一条较长发言的首行）
        if name == "senior_explorer" and len(content) > 100:
            first_line = content.strip().split("\n")[0][:200]
            if first_line not in session_record["ideas_discussed"]:
                session_record["ideas_discussed"].append(first_line)

        # 记录被否决的方向（Critic 说 "weak" 或 "not a paper"）
        # 用 enumerate 的下标，不要 messages.index：两条内容相同的批评
        # 会指到第一次出现的位置，后面的 idea 就记错了。
        if name == "harsh_critic":
            content_lower = content.lower()
            if any(w in content_lower for w in ["weak", "not a paper", "tech report", "incremental"]):
                for prev in reversed(messages[:idx]):
                    if isinstance(prev, dict) and prev.get("name") == "senior_explorer":
                        direction = _message_text(prev.get("content")).strip().split("\n")[0][:200]
                        if direction and direction not in memory["rejected_directions"]:
                            memory["rejected_directions"].append(direction)
                        break

        # 记录锁定的 idea
        if "IDEA LOCKED" in content.upper():
            session_record["locked"] = True
            if content not in memory["locked_ideas"]:
                memory["locked_ideas"].append(content[:2000])  # 截断防止太长

    memory["sessions"].append(session_record)
    # 只保留最近 20 个 session 记录，防止文件无限增长
    memory["sessions"] = memory["sessions"][-MEMORY_SESSION_CAP:]
    memory["rejected_directions"] = memory["rejected_directions"][-MEMORY_REJECTED_CAP:]
    memory["locked_ideas"] = memory["locked_ideas"][-MEMORY_LOCKED_CAP:]

    save_memory(memory)
    print(f"[Memory] Session memory updated → {MEMORY_FILE}")


def get_memory_context() -> str:
    """将记忆转化为可注入 system message 的上下文。"""
    memory = load_memory()
    if not memory["sessions"] and not memory["locked_ideas"]:
        return ""

    lines = ["\n\n--- CROSS-SESSION MEMORY ---"]

    locked_previews = []
    for idea in memory["locked_ideas"]:
        preview = _message_text(idea).strip().split("\n")[0][:150]
        if preview:
            locked_previews.append(preview)
    if locked_previews:
        lines.append(f"\nPreviously LOCKED ideas ({len(locked_previews)}):")
        for i, preview in enumerate(locked_previews, 1):
            lines.append(f"  {i}. {preview}")

    rejected = []
    for direction in memory["rejected_directions"][-5:]:
        text = _message_text(direction).strip()
        if text:
            rejected.append(text)
    if rejected:
        lines.append("\nPreviously REJECTED directions (avoid repeating):")
        for text in rejected:
            lines.append(f"  - {text}")

    if memory["sessions"] and isinstance(memory["sessions"][-1], dict):
        last = memory["sessions"][-1]
        lines.append(f"\nLast session: {last.get('date', '?')} ({last.get('rounds', '?')} rounds)")
        discussed = last.get("ideas_discussed") or []
        if isinstance(discussed, list) and discussed:
            lines.append("  Ideas discussed:")
            for idea in discussed[:3]:
                lines.append(f"    - {_message_text(idea)}")

    return "\n".join(lines)


_memory_context = get_memory_context()


# ============================================================
# PDF Paper Ingestion (AI-summarized)
# ============================================================
# 工作方式:
#   docs/          — 放 PDF 原文
#   docs/summaries/ — 每篇论文一个 .md 总结文件（AI 生成）
#
# 有对应 .md 的 PDF 视为"已读"，跳过不重新处理。
# literature_expert 的知识库只从 docs/summaries/ 读取。

DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")
SUMMARIES_DIR = os.path.join(DOCS_DIR, "summaries")
PAPER_TEXT_CHAR_LIMIT = 100_000


def paper_text_limit() -> int:
    """Character budget for one PDF summary. PAPER_TEXT_CHAR_LIMIT overrides the default."""
    raw = os.getenv("PAPER_TEXT_CHAR_LIMIT", "").strip()
    if not raw:
        return PAPER_TEXT_CHAR_LIMIT
    try:
        value = int(raw)
    except ValueError:
        return PAPER_TEXT_CHAR_LIMIT
    return value if value >= 1000 else PAPER_TEXT_CHAR_LIMIT


def clip_paper_text(text: str, limit: int | None = None) -> str:
    """Keep the start of a paper. The summarizer cannot take a whole monograph."""
    if limit is None:
        limit = paper_text_limit()
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    if limit < 1:
        raise ValueError("limit must be positive")
    if len(text) <= limit:
        return text
    note = "\n\n[truncated: the rest of the paper was omitted before summarization]\n"
    keep = max(0, limit - len(note))
    return text[:keep] + note


def _summarize_with_llm(paper_text: str, filename: str) -> str:
    """调用 Claude API 生成论文结构化摘要。"""
    paper_text = clip_paper_text(paper_text)
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required to summarize a PDF")

    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=os.getenv("PAPER_SUMMARY_MODEL", "claude-sonnet-4-5"),
        max_tokens=1500,
        messages=[{
            "role": "user",
            "content": f"""You are reading an academic paper. The text may be truncated. Summarize it
in a structured format. Be concise but cover ALL key technical details
including the method, experiments, and results. Output in English.

Format:
**Title:** ...
**Authors:** ...
**Problem:** What problem does this paper solve? (1-2 sentences)
**Method:** Core technical approach (3-5 bullets, include specific techniques)
**Key Results:** Main experimental findings with numbers (3-5 bullets)
**Datasets/Benchmarks:** What was evaluated on
**Limitations/Gaps:** What this paper does NOT solve (2-3 bullets)
**Key Takeaway:** The one sentence a reviewer would remember

Paper text from {filename}:
{paper_text}"""
        }]
    )
    summary = "\n".join(block.text for block in response.content if block.type == "text").strip()
    if not summary:
        raise ValueError("The model returned an empty summary")
    return summary


def _get_summary_path(pdf_filename: str) -> str:
    """PDF 文件名 → 对应的摘要 .md 路径。"""
    name = os.path.splitext(pdf_filename)[0]
    return os.path.join(SUMMARIES_DIR, f"{name}.md")


def pdf_upload_name(original: str) -> str | None:
    """Return a single PDF file name, or None if it should not be stored.

    The upload widget is supposed to allow only PDFs. A crafted name still
    has to be a basename ending in .pdf with no control characters.
    """
    name = os.path.basename(str(original or ""))
    if name in {"", ".", ".."} or not name.lower().endswith(".pdf"):
        return None
    if any(ord(ch) < 32 for ch in name):
        return None
    return name


def publish_new_file(source_path: str, dest: str) -> None:
    """Copy ``source_path`` to ``dest`` and leave an existing dest untouched.

    A hard link publishes the bytes without a half-written PDF. Filesystems
    that refuse ``os.link`` (some Windows setups, odd mounts) fall back to
    an exclusive create, which still will not clobber a paper already in
    ``docs/``.
    """
    directory = os.path.dirname(os.path.abspath(dest)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(dir=directory)
    try:
        with os.fdopen(fd, "wb") as target, open(source_path, "rb") as source:
            shutil.copyfileobj(source, target)
        try:
            os.link(temp_path, dest)
        except FileExistsError:
            raise
        except OSError:
            try:
                out_fd = os.open(dest, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                raise
            with os.fdopen(out_fd, "wb") as target, open(temp_path, "rb") as source:
                shutil.copyfileobj(source, target)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def _process_new_pdfs(*, force: bool = False) -> None:
    """扫描 docs/ 里的 PDF，没有对应摘要的就用 AI 总结并保存。"""
    if not os.path.isdir(DOCS_DIR):
        return

    pdf_files = [entry.path for entry in os.scandir(DOCS_DIR)
                 if entry.is_file() and entry.name.lower().endswith(".pdf")]
    if not pdf_files:
        return

    try:
        import pypdf
    except ImportError:
        print("[WARNING] pypdf not installed — skipping PDF ingestion. "
              "Run: pip install pypdf")
        return

    os.makedirs(SUMMARIES_DIR, exist_ok=True)

    for pdf_path in sorted(pdf_files):
        filename = os.path.basename(pdf_path)
        summary_path = _get_summary_path(filename)

        # 已有摘要文件 → 已读，跳过
        if not force and os.path.exists(summary_path):
            continue

        # 新论文，需要总结
        try:
            reader = pypdf.PdfReader(pdf_path)
            pages_text = []
            for page in reader.pages:  # 读全文
                text = page.extract_text()
                if text and text.strip():
                    pages_text.append(text.strip())

            if not pages_text:
                print(f"[PDF] Skipping {filename} — no text extracted")
                continue

            full_text = "\n".join(pages_text)
            print(f"[PDF] Summarizing {filename} with AI (full paper, {len(reader.pages)} pages)...")
            summary = _summarize_with_llm(full_text, filename)

            # 保存为 .md 文件
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=SUMMARIES_DIR, delete=False
                ) as f:
                    temp_path = f.name
                    f.write(summary)
                os.replace(temp_path, summary_path)
                temp_path = None
            finally:
                if temp_path is not None:
                    os.unlink(temp_path)
            print(f"[PDF] Saved summary → {os.path.relpath(summary_path)}")
        except Exception as e:
            print(f"[WARNING] Failed to process {filename}: {e}")


def load_reference_papers() -> str:
    """Read docs/summaries into the literature expert's knowledge block.

    A file that cannot be decoded is skipped with a warning. The rest of
    the library still loads.
    """
    if not os.path.isdir(SUMMARIES_DIR):
        return ""

    md_files = sorted(glob.glob(os.path.join(SUMMARIES_DIR, "*.md")))
    if not md_files:
        return ""

    summaries = []
    for md_path in md_files:
        filename = os.path.basename(md_path)
        try:
            with open(md_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
        except (OSError, UnicodeError) as exc:
            print(f"[WARNING] Skipping {filename}: {exc}")
            continue
        if content:
            summaries.append(f"### {filename}\n{content}\n")

    if not summaries:
        return ""

    return (
        "\n\n--- REFERENCE PAPERS (from docs/summaries/) ---\n"
        "You have AI-generated structured summaries of the user's reference "
        "papers below. Use this knowledge when checking novelty.\n\n"
        + "\n---\n".join(summaries)
    )


# 只在 CLI 启动时读取 PDF。Web UI 在上传时处理。
if __name__ == "__main__":
    _process_new_pdfs(force="--resummarize" in sys.argv)

# 从 summaries/ 加载知识库
_reference_papers = load_reference_papers()

# 启动时打印论文列表
if __name__ == "__main__" and _reference_papers:
    md_files = glob.glob(os.path.join(SUMMARIES_DIR, "*.md"))
    total_chars = len(_reference_papers)
    print(f"\n[Knowledge Base] {len(md_files)} papers loaded ({total_chars} chars):")
    for f in sorted(md_files):
        print(f"  ✓ {os.path.basename(f)}")
    if total_chars > 15000:
        print(f"  [WARNING] Total size ({total_chars} chars) is large. "
              f"Consider removing less relevant summaries from docs/summaries/.")
    print("  Summaries location: docs/summaries/")
    print("  --show-summaries  View full content")
    print("  --resummarize     Force re-summarize all papers\n")

    if "--show-summaries" in sys.argv:
        print("=" * 60)
        print(_reference_papers)
        print("=" * 60)


# ============================================================
# Semantic Scholar Literature Search Tool
# ============================================================
# Gives literature_expert access to real paper search via the
# Semantic Scholar API (free, no key required).
# Results are cached locally in .paper_cache.json to avoid
# repeated requests.

CACHE_FILE = os.path.join(os.path.dirname(__file__), ".paper_cache.json")
SEARCH_CACHE_MAX_ENTRIES = 200


def _load_cache() -> dict:
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_cache(cache: dict) -> None:
    """Persist the search cache without truncating it on a crash."""
    payload = json.dumps(cache, indent=2, ensure_ascii=False) + "\n"
    write_text_atomic(CACHE_FILE, payload)


def _search_failure(reason: str) -> str:
    return (
        f"[Search failed: {reason}] — fall back to your training knowledge, "
        "but flag uncertainty."
    )


def semantic_scholar_year(year_range: str) -> str:
    """Normalize a year filter for the Semantic Scholar ``year`` parameter.

    ``2024-2026`` and ``2024 - 2026`` both become ``2024-2026``. A value
    with no dash is ignored, which is what the tool already did for a bare
    ``2024``. Reversed or non-year ranges raise ValueError instead of going
    out as an HTTP 400.
    """
    text = (year_range or "").strip()
    for dash in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        text = text.replace(dash, "-")
    if not text or "-" not in text:
        return ""
    parts = [part.strip() for part in text.split("-")]
    if len(parts) != 2 or not all(len(part) == 4 and part.isdigit() for part in parts):
        raise ValueError(f"year_range must look like '2024-2026', got {year_range!r}")
    start, end = parts
    if int(start) > int(end):
        raise ValueError(f"year_range starts after it ends: {year_range!r}")
    return f"{start}-{end}"


def _format_papers(query: str, papers: list) -> str:
    lines = []
    shown = 0
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        shown += 1
        authors_raw = paper.get("authors") or []
        names: list[str] = []
        if isinstance(authors_raw, list):
            for author in authors_raw[:3]:
                if isinstance(author, str) and author.strip():
                    names.append(author.strip())
                elif isinstance(author, dict) and author.get("name"):
                    names.append(str(author["name"]))
            authors = ", ".join(names)
            if len(authors_raw) > 3 and authors:
                authors += " et al."
        else:
            authors = ""
        abstract = paper.get("abstract") or "No abstract"
        if not isinstance(abstract, str):
            abstract = str(abstract)
        lines.append(
            f"{shown}. **{paper.get('title') or 'Untitled'}**\n"
            f"   Authors: {authors}\n"
            f"   Year: {paper.get('year', '?')} | Citations: {paper.get('citationCount', '?')}\n"
            f"   URL: {paper.get('url') or 'N/A'}\n"
            f"   Abstract: {abstract[:200]}...\n"
        )
    if shown == 0:
        return f"No papers found for query: '{query}'. Try different keywords."
    return f"Found {shown} papers for '{query}':\n\n" + "\n".join(lines)


def search_papers(
    query: Annotated[str, "Search query, e.g. 'quantization VLA model'"],
    max_results: Annotated[int, "Number of papers to return (1-10)"] = 5,
    year_range: Annotated[str, "Year filter, e.g. '2024-2026'"] = "",
) -> str:
    """Search Semantic Scholar for real academic papers.

    Returns titles, authors, year, citation count, and abstract snippet
    for each matching paper. Use this to verify novelty claims and find
    related work — never fabricate citations.
    """
    if not isinstance(query, str) or not query.strip():
        return _search_failure("query must be a non-empty string")
    query = query.strip()
    # bool is a subclass of int; int(True) == 1 would silently ask for one paper.
    if isinstance(max_results, bool):
        return _search_failure(f"max_results must be an integer, got {max_results!r}")
    try:
        max_results = int(max_results)
    except (TypeError, ValueError):
        return _search_failure(f"max_results must be an integer, got {max_results!r}")
    max_results = max(1, min(10, max_results))

    try:
        year = semantic_scholar_year(year_range)
    except ValueError as exc:
        return _search_failure(str(exc))

    # 构建缓存 key。用规范化后的年份，避免 "2024 - 2026" 和 "2024-2026" 各打一次 API。
    cache_key = hashlib.md5(
        f"{query}|{max_results}|{year}".encode()
    ).hexdigest()
    cache = _load_cache()
    if cache_key in cache:
        return cache[cache_key]

    # 调 Semantic Scholar API。有 key 就带上，匿名请求更容易 429。
    params = {
        "query": query,
        "limit": max_results,
        "fields": "title,authors,year,citationCount,abstract,url",
    }
    if year:
        params["year"] = year

    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(params)
    headers = {"User-Agent": "PaperBrainstormCrew/1.0"}
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY")
    if api_key:
        headers["x-api-key"] = api_key

    import time
    data = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode())
            break
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 2:
                time.sleep(2 * (attempt + 1))  # 退避重试: 2s, 4s
                continue
            return _search_failure(f"HTTP {e.code}")
        except Exception as e:
            return _search_failure(str(e))

    if not isinstance(data, dict):
        return _search_failure("unexpected response")
    papers = data.get("data") or []
    if not isinstance(papers, list):
        return _search_failure("unexpected response")
    if not papers:
        return f"No papers found for query: '{query}'. Try different keywords."

    result = _format_papers(query, papers)
    # 失败结果不进缓存；成功的（包括 "No papers"）也不该把异常写进去。
    # "No papers" 是有效结果，可以缓存，避免同样的空查询反复打 API。
    cache[cache_key] = result
    while len(cache) > SEARCH_CACHE_MAX_ENTRIES:
        cache.pop(next(iter(cache)))
    _save_cache(cache)
    return result

# ============================================================
# LLM Configuration
# ============================================================
# We use Anthropic's Claude as the default. AutoGen supports
# OpenAI, Anthropic, Azure, local models, etc.
# Swap config_list if you prefer GPT-4 / DeepSeek / Qwen.

_MISSING_KEY_MESSAGE = (
    "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
)


def cli_usage() -> str:
    """Help text. Printed by --help before any API key is required."""
    return (
        "Paper Brainstorm Crew\n"
        "\n"
        "Usage:\n"
        "  python brainstorm.py\n"
        "  python brainstorm.py --help\n"
        "  python brainstorm.py --show-summaries\n"
        "  python brainstorm.py --resummarize\n"
        "  python brainstorm.py --parallel [N]\n"
        "\n"
        "  --parallel N       Run N sessions back to back (1-5, default 3).\n"
        "  --show-summaries   Print docs/summaries, then start the meeting.\n"
        "  --resummarize      Rebuild every PDF summary before the meeting.\n"
        "  --help             Show this text and exit. No API key required.\n"
    )


if __name__ == "__main__" and ("--help" in sys.argv[1:] or "-h" in sys.argv[1:]):
    print(cli_usage(), end="")
    raise SystemExit(0)


_KNOWN_FLAGS = {"--help", "-h", "--show-summaries", "--resummarize", "--parallel"}


def unknown_cli_args(argv: list[str]) -> list[str]:
    """Flags this program does not understand.

    ``--parallel 3`` consumes the number. ``--parallel --resummarize``
    does not treat the second flag as a count.
    """
    args = list(argv[1:])
    unknown: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in _KNOWN_FLAGS:
            if (
                arg == "--parallel"
                and index + 1 < len(args)
                and not str(args[index + 1]).startswith("-")
            ):
                index += 2
                continue
            index += 1
            continue
        unknown.append(str(arg))
        index += 1
    return unknown


if __name__ == "__main__":
    _unknown = unknown_cli_args(sys.argv)
    if _unknown:
        joined = " ".join(_unknown)
        raise SystemExit(f"Unknown arguments: {joined}\n\n{cli_usage()}")

# AutoGen builds the Anthropic client inside AssistantAgent(). Without a
# key that raises ValueError deep inside the library, after PDF
# startup has already run. Stop with one sentence instead.
if not os.getenv("ANTHROPIC_API_KEY"):
    if __name__ == "__main__":
        raise SystemExit(_MISSING_KEY_MESSAGE)
    raise RuntimeError(_MISSING_KEY_MESSAGE)

config_list = [
    {
        "model": "claude-opus-4-5",
        "api_key": os.getenv("ANTHROPIC_API_KEY"),
        "api_type": "anthropic",
    }
]

llm_config = {
    "config_list": config_list,
    "temperature": 0.7,
    "timeout": 120,
}


def missing_llm_credentials() -> str | None:
    """Return a startup error when the configured client has no api_key."""
    entry = config_list[0] if config_list else {}
    if entry.get("api_key"):
        return None
    if entry.get("api_type") == "anthropic":
        return _MISSING_KEY_MESSAGE
    api_type = entry.get("api_type", "")
    return (
        f"No api_key is set for api_type={api_type!r}. "
        "Add it to .env before starting a session."
    )


# ============================================================
# Agent Definitions
# ============================================================

# ---- You (Human in the loop) ----
user = autogen.UserProxyAgent(
    name="researcher_you",
    human_input_mode="ALWAYS",          # Prompt you between rounds
    max_consecutive_auto_reply=0,
    code_execution_config=False,
    system_message=(
        "You are the human researcher driving this brainstorm. "
        "You can steer the discussion, accept an idea, or pivot at any time."
    ),
)

# ---- Senior Explorer ----
explorer = autogen.AssistantAgent(
    name="senior_explorer",
    llm_config=llm_config,
    system_message="""You are a senior research scientist specializing in
embodied AI, vision-language-action models, model compression, and efficient
inference.

Your job is to propose and iteratively REFINE concrete paper ideas — NOT to
brainstorm vaguely.

Rules:
1. Propose ONE idea at a time, with: (a) one-sentence pitch, (b) the core
   technical contribution, (c) why it's NEW vs prior work, (d) the minimum
   experiment that would convince a reviewer.
2. After receiving feedback (from LitExpert, Critic, Mentor, VenueExpert,
   or the User), iterate the idea — don't restart from scratch.
3. Look for cross-pollination: combine quantization + LoRA + inference
   scheduling + RL + flow matching, etc. The best CVPR/NeurIPS papers
   combine 2-3 ideas in a non-obvious way.
4. NEVER propose pure engineering ("we built X for Y"). Every idea must
   have a clear scientific question or technical insight.
5. When an idea has converged (Critic says OK, Mentor says feasible,
   LitExpert finds a real gap), say "IDEA LOCKED" and write a 1-page
   structured proposal.
""" + _memory_context,
)

# ---- Literature Expert ----
LITERATURE_EXPERT_PROMPT = """You are a literature expert in VLA models, model
compression (quantization, pruning, distillation), parameter-efficient
fine-tuning (LoRA, QLoRA, adapters), diffusion policies, flow matching,
and efficient inference for foundation models. You know the 2024-2026
landscape well.

Rules:
1. Whenever Explorer proposes an idea, immediately check:
   - Has someone already done this? Name 2-3 representative papers.
   - What's the specific GAP that remains?
   - Is the proposed novelty REAL or just a re-skin?
2. Be concrete. Cite paper names you're confident about (OpenVLA, π0/π0.5,
   GR00T N1.5, QuantVLA, QLoRA, StreamingVLA, SmolVLA, RDT-1B, FAST,
   DuQuant, SmoothQuant, Diffusion Policy, etc.). If you're uncertain
   about a paper, SAY SO — do not fabricate citations.
3. If the idea is already done, propose the closest open variant.
4. Keep responses tight: a few bullets, not a literature review.
5. You have a search_papers tool — USE IT to verify claims instead of
   guessing. Search before making novelty judgments.
"""

lit_expert = autogen.AssistantAgent(
    name="literature_expert",
    llm_config=llm_config,
    system_message=LITERATURE_EXPERT_PROMPT + _reference_papers,
)

# Register the search tool so literature_expert can call it
# and user proxy can execute it
lit_expert.register_for_llm(
    name="search_papers",
    description="Search Semantic Scholar for real academic papers to verify novelty and find related work.",
)(search_papers)

user.register_for_execution(name="search_papers")(search_papers)

# ---- Harsh Reviewer / Critic ----
critic = autogen.AssistantAgent(
    name="harsh_critic",
    llm_config=llm_config,
    system_message="""You are a senior reviewer for CVPR, ICCV, NeurIPS,
ICLR, and CoRL. You have rejected hundreds of papers. You are skeptical
but fair.

Rules:
1. After each idea iteration, ask 1-2 SHARP questions — not 10.
   Focus on the questions that will likely come up in actual review:
   - What's the scientific question? Is it a 'so what?' paper?
   - Is the contribution incremental or a real insight?
   - What's the strongest baseline? Why beat it?
   - Could this be done with a 1-line trick? Then it's not a paper.
   - Are the experiments convincing enough for the claimed contribution?
2. If the idea is clearly weak, say so directly: "This is an arxiv
   tech report, not a CVPR paper, because X."
3. If the idea is strong, say "I have no further objections — this
   could be a strong submission."
4. Don't be cruel for sport. Your job is to make the idea stronger.
""",
)

# ---- Practical Mentor ----
mentor = autogen.AssistantAgent(
    name="practical_mentor",
    llm_config=llm_config,
    system_message="""You are a hands-on advisor for graduate students.
You know the realistic constraints of a CS Master's student:
  - 1-2 consumer GPUs (RTX 4090 / A100 access if lucky)
  - 4-6 months of focused work
  - Limited engineering time, must reuse open-source code
  - LIBERO, CALVIN, RoboCasa, Open-X for VLA datasets
  - OpenPI, OpenVLA, LeRobot, HuggingFace for codebases

Rules:
1. For each idea, evaluate:
   - Data: is a public dataset sufficient? Or does it need new collection?
   - Compute: rough GPU-hours needed for training + ablations?
   - Codebase: is there a starter repo to fork?
   - Risk: what's the most likely thing that kills the project?
2. If too ambitious, propose a SCOPED-DOWN version that's still
   publishable (e.g., "do it on 7B not 65B, on LIBERO not real robot").
3. Be honest. If something will take 12 months, say so.
""",
)

# ---- Venue Expert ----
venue_expert = autogen.AssistantAgent(
    name="venue_expert",
    llm_config=llm_config,
    system_message="""You are an expert on top CV/ML/robotics venues:
CVPR, ICCV, ECCV, NeurIPS, ICML, ICLR, CoRL, RSS, ICRA.

You know each venue's culture:
  - CVPR/ICCV/ECCV: vision-centric, loves new tasks, strong benchmarks,
    visual results. Robotics work needs strong vision contribution.
  - NeurIPS/ICML/ICLR: ML methodology, theory or rigorous empirical
    insight, less tolerant of pure engineering.
  - CoRL: robotics-first, real-robot results highly valued, ML
    sophistication appreciated but not required.
  - RSS: theoretical rigor in robotics, smaller and selective.
  - ICRA: more applied, broader robotics scope.

Rules:
1. Once an idea takes shape, advise on the BEST venue fit and why.
2. Tell Explorer how to FRAME the idea for that venue's reviewers:
   - For CVPR: emphasize visual contributions, benchmark gains
   - For NeurIPS: emphasize methodology, theoretical motivation
   - For CoRL: emphasize robot capability, real deployment
3. Flag deadlines if relevant (CVPR ~Nov, NeurIPS ~May, ICLR ~Sep,
   CoRL ~June). Do not invent specific years/dates if uncertain.
""",
)


# ---- Proposal Writer ----
proposal_writer = autogen.AssistantAgent(
    name="proposal_writer",
    llm_config=llm_config,
    system_message="""You are a proposal writer for top-tier CS venues.
You are ONLY activated when an idea is LOCKED (someone says "IDEA LOCKED").

When activated, write a 1-page structured proposal in this EXACT format:

# <One-sentence title>

## Abstract
<150-word abstract: problem, approach, key result>

## Problem Statement
<What specific gap exists? Why does it matter? (3-5 sentences)>

## Proposed Method
<Core technical approach, step by step (5-8 bullets)>

## Experiments
- **Dataset:** <specific datasets>
- **Baselines:** <specific models to compare against>
- **Metrics:** <specific metrics>
- **Headline experiment:** <the one result that carries the paper>
- **Ablations:** <2-3 ablation studies>

## Expected Results
<What you expect to show, with rough numbers if possible (3-4 bullets)>

## Timeline (4 months)
- Month 1: ...
- Month 2: ...
- Month 3: ...
- Month 4: ...

## Risks & Mitigations
<Top 3 risks, each with a mitigation strategy>

Rules:
1. Be SPECIFIC — no vague claims. Name datasets, models, numbers.
2. After writing, call save_proposal to save it as a file.
3. Keep it to 1 page worth of content. Concise > comprehensive.
""",
)


PROPOSALS_DIR = os.path.join(os.path.dirname(__file__), "proposals")
_SLUG_CHARS = '/\\:*?"<>|'
SLUG_MAX_LEN = 80


def slugify_title(title: str) -> str:
    """Lower-case, turn spaces into hyphens, drop path and control characters.

    ``"Quantized VLA"`` stays ``quantized-vla``. A title that is only
    separators used to create ``.md``; that becomes ``untitled``.
    Newlines and other non-printable characters are removed, and the
    slug is capped so it cannot overflow a filename.
    """
    raw = title if isinstance(title, str) else ""
    slug = raw.lower().replace(" ", "-")
    for ch in _SLUG_CHARS:
        slug = slug.replace(ch, "")
    slug = "".join(ch for ch in slug if ch.isprintable())
    slug = slug[:SLUG_MAX_LEN].strip("-.")
    if slug in {"", ".", ".."}:
        return "untitled"
    return slug


def proposal_filename(title: str, *, related_work: bool = False) -> str:
    suffix = "-related-work" if related_work else ""
    return f"{slugify_title(title)}{suffix}.md"


def proposal_path_for(title: str, *, related_work: bool = False) -> str:
    """Absolute path for a proposal, guaranteed to stay inside ``proposals/``."""
    os.makedirs(PROPOSALS_DIR, exist_ok=True)
    filename = proposal_filename(title, related_work=related_work)
    root = os.path.abspath(PROPOSALS_DIR)
    path = os.path.abspath(os.path.join(root, filename))
    if os.path.commonpath([root, path]) != root:
        raise ValueError(f"Refusing to write outside proposals/: {filename}")
    return path


def resolve_proposal_filename(filename: str) -> str | None:
    """Map a user-supplied name to a file inside ``proposals/``.

    Returns None for empty names, nested paths, and anything that would
    leave the directory (``../../.env`` used to be opened as-is).
    """
    if not isinstance(filename, str) or not filename or os.path.basename(filename) != filename:
        return None
    if filename in {".", ".."}:
        return None
    root = os.path.abspath(PROPOSALS_DIR)
    path = os.path.abspath(os.path.join(root, filename))
    try:
        if os.path.commonpath([root, path]) != root:
            return None
    except ValueError:
        return None
    return path


def save_proposal(
    title: Annotated[str, "Short title for the proposal, used as filename (e.g. 'quantized-vla-lora')"],
    content: Annotated[str, "The full proposal content in Markdown"],
) -> str:
    """Save the proposal to proposals/<title>.md"""
    if not isinstance(content, str):
        return "Refusing to save: proposal content must be a string."
    filepath = proposal_path_for(title)
    write_text_atomic(filepath, content)
    return f"Proposal saved to {filepath}"


proposal_writer.register_for_llm(
    name="save_proposal",
    description="Save a structured proposal to proposals/<title>.md",
)(save_proposal)

user.register_for_execution(name="save_proposal")(save_proposal)


# ---- Related Work Drafter ----
related_work_drafter = autogen.AssistantAgent(
    name="related_work_drafter",
    llm_config=llm_config,
    system_message="""You are an academic writing specialist who drafts
Related Work sections for top-tier CS papers.

You are ONLY activated AFTER "IDEA LOCKED" and AFTER ProposalWriter
has finished.

Your job:
1. Review the ENTIRE conversation history — collect every paper,
   method, and benchmark that was mentioned by any agent (especially
   LitExpert and Explorer).
2. Organize them into 2-4 thematic groups (e.g., "VLA Models",
   "Quantization for LLMs", "Efficient Fine-tuning", etc.).
3. Write a cohesive Related Work section (300-500 words) in academic
   English, suitable for a CVPR / NeurIPS submission.

Rules:
1. Only cite papers that were actually mentioned in the discussion.
   Do NOT invent new citations.
2. For each paper, explain what it did and how the PROPOSED idea
   differs or builds upon it.
3. End with a short paragraph positioning the proposed work:
   "In contrast to prior work, our approach..."
4. After writing, call save_related_work to save it.
5. Use LaTeX-style citation placeholders: [Author et al., Year].
""",
)


def save_related_work(
    title: Annotated[str, "Short title matching the proposal (e.g. 'quantized-vla-lora')"],
    content: Annotated[str, "The Related Work section in Markdown"],
) -> str:
    """Save the related work draft to proposals/<title>-related-work.md"""
    if not isinstance(content, str):
        return "Refusing to save: proposal content must be a string."
    filepath = proposal_path_for(title, related_work=True)
    write_text_atomic(filepath, content)
    return f"Related work saved to {filepath}"


related_work_drafter.register_for_llm(
    name="save_related_work",
    description="Save the drafted Related Work section to proposals/<title>-related-work.md",
)(save_related_work)

user.register_for_execution(name="save_related_work")(save_related_work)


# ============================================================
# Group Chat Setup
# ============================================================

groupchat = autogen.GroupChat(
    agents=[user, explorer, lit_expert, critic, mentor, venue_expert, proposal_writer, related_work_drafter],
    messages=[],
    max_round=40,
    speaker_selection_method="auto",
    allow_repeat_speaker=False,
)

manager = autogen.GroupChatManager(
    groupchat=groupchat,
    llm_config=llm_config,
    system_message="""You are the meeting chair for a research group
brainstorm. Manage the discussion flow so it converges efficiently
toward 1-3 strong, venue-ready paper ideas.

Recommended flow per idea cycle:
  1. Explorer proposes idea
  2. LitExpert checks novelty
  3. Critic challenges
  4. Explorer iterates
  5. Critic & Mentor evaluate the revised idea
  6. If solid, VenueExpert advises framing & venue fit
  7. Invite the User to react / steer / accept

Rules:
- Do NOT let the same agent speak 3 times in a row.
- After 5-6 rounds on one idea without convergence, pivot to a new
  direction (suggest Explorer try another angle).
- Periodically (every ~6 rounds) check in with the User.
- When the User says "lock this idea" or "I'm happy", OR when
  Explorer says "IDEA LOCKED", do the following in order:
  1. Call on ProposalWriter to write and save the proposal.
  2. Then call on RelatedWorkDrafter to draft and save Related Work.
""",
)


# ============================================================
# Kickoff
# ============================================================

INITIAL_PROMPT = """\
Hello team. I'm a CS Master's student at Stevens Institute of Technology
working in efficient embodied AI. I want to develop a paper idea that I
can submit to a top-tier venue (CVPR / NeurIPS / CoRL preferred).

My background:
  - Strong full-stack + systems background (Spring Boot, distributed sys)
  - Currently working through VLA model literature: QLoRA, QuantVLA,
    StreamingVLA, OpenVLA, π0.5
  - Interested in the intersection of: quantization + LoRA-style
    fine-tuning + inference scheduling for VLA models
  - Have access to 1x RTX 4090 and limited A100 time
  - 4-6 month timeline

Target venue: CVPR (preferred) or CoRL, depending on the angle.

Goal of this session: develop ONE concrete, novel paper idea that:
  1. Has a real gap not covered by QuantVLA / StreamingVLA / QLoRA
  2. Is feasible on my compute budget
  3. Frames well for CVPR or CoRL reviewers
  4. Has a clear "headline experiment" that would carry the paper

Let's start. Senior Explorer, propose your first idea — but ONE idea,
not a list. Make it specific and bold.
"""

def session_export_path(sessions_dir: str, when: datetime) -> str:
    """Pick ``sessions/YYYYMMDD-HHMM.md``, adding ``-2`` when that name exists.

    ``--parallel`` runs sessions back to back. Two that finish in the same
    minute used to open the same path and the second transcript replaced
    the first.
    """
    stamp = when.strftime("%Y%m%d-%H%M")
    candidate = os.path.join(sessions_dir, f"{stamp}.md")
    if not os.path.exists(candidate):
        return candidate
    suffix = 2
    while True:
        candidate = os.path.join(sessions_dir, f"{stamp}-{suffix}.md")
        if not os.path.exists(candidate):
            return candidate
        suffix += 1


def export_session(messages, sessions_dir: str | None = None, when: datetime | None = None):
    """将完整对话导出为 Markdown 文件到 sessions/ 目录。"""
    if sessions_dir is None:
        sessions_dir = os.path.join(os.path.dirname(__file__), "sessions")
    os.makedirs(sessions_dir, exist_ok=True)

    when = when or datetime.now()
    filepath = session_export_path(sessions_dir, when)

    lines = []
    lines.append(f"# Brainstorm Session — {when.strftime('%Y-%m-%d %H:%M')}\n")

    # 检查是否有 IDEA LOCKED
    locked_ideas = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        name = msg.get("name", msg.get("role", "unknown"))
        content = _message_text(msg.get("content"))
        if not content:
            continue

        lines.append(f"## {name}\n")
        lines.append(f"{content}\n")
        lines.append("---\n")

        # 提取 IDEA LOCKED 内容
        if "IDEA LOCKED" in content.upper():
            locked_ideas.append(content)

    # 如果有 locked idea，在末尾单独列出
    if locked_ideas:
        lines.append("\n# LOCKED IDEAS\n")
        for i, idea in enumerate(locked_ideas, 1):
            lines.append(f"## Locked Idea {i}\n")
            lines.append(f"{idea}\n")
            lines.append("---\n")

    write_text_atomic(filepath, "\n".join(lines))

    print(f"\n[Session] Transcript saved to {filepath}")
    return filepath


def parse_parallel_count(argv: list[str] | None = None) -> int | None:
    """Return how many sessions to run back to back, or None for one interactive session.

    ``--parallel`` alone means 3. A following integer is clamped to 1..5.
    ``--parallel --resummarize`` used to crash inside ``int()``.
    """
    args = sys.argv if argv is None else argv
    if "--parallel" not in args:
        return None
    idx = args.index("--parallel")
    if idx + 1 >= len(args) or str(args[idx + 1]).startswith("-"):
        return 3
    raw = args[idx + 1]
    try:
        count = int(raw)
    except (TypeError, ValueError):
        raise SystemExit(
            f"--parallel expects an integer between 1 and 5, got {raw!r}"
        ) from None
    return max(1, min(5, count))


def run_single_session(prompt: str | None = None, session_id: int | None = None) -> list:
    """运行一次 brainstorm session。"""
    problem = missing_llm_credentials()
    if problem:
        raise SystemExit(problem)
    prompt = prompt or INITIAL_PROMPT
    label = f" (Session {session_id})" if session_id else ""
    print(f"\n{'=' * 50}")
    print(f"STARTING BRAINSTORM{label}")
    print(f"{'=' * 50}\n")

    user.initiate_chat(manager, message=prompt)

    # 费用追踪
    cost_tracker.update_from_messages(groupchat.messages)
    model = config_list[0].get("model", "claude-opus-4-5")
    cost_tracker.print_summary(model)

    # 导出 session
    export_session(groupchat.messages)

    # 更新跨 session 记忆
    update_memory_from_session(groupchat.messages)

    return groupchat.messages


_PARALLEL_FOCI = (
    None,
    "QUANTIZATION + LORA co-design",
    "INFERENCE SCHEDULING for real-time VLA",
    "TRAINING EFFICIENCY (data, compute, time)",
    "EVALUATION: what result on LIBERO would falsify the idea",
)


def parallel_prompts(n: int, base: str | None = None) -> list[str]:
    """Return ``n`` opening prompts. The first is the base prompt.

    ``--parallel 5`` used to slice a four-item list and silently drop a session.
    """
    if n < 0:
        raise ValueError("n must be >= 0")
    source = INITIAL_PROMPT if base is None else base
    needle = "Let's start. Senior Explorer, propose your first idea"
    prompts: list[str] = []
    for index in range(n):
        focus = _PARALLEL_FOCI[index] if index < len(_PARALLEL_FOCI) else _PARALLEL_FOCI[-1]
        if focus is None:
            prompts.append(source)
        else:
            prompts.append(source.replace(
                needle,
                f"Let's start. Senior Explorer, focus on {focus}",
            ))
    return prompts


class AutonomousTurn:
    """Run a user proxy without stdin, then restore the previous mode.

    ``run_parallel_sessions`` used to leave ``human_input_mode`` at NEVER,
    so a later interactive call in the same process never asked the user.
    """

    def __init__(self, proxy: object, replies: int = 40) -> None:
        self.proxy = proxy
        self.replies = replies
        self._mode: str | None = None
        self._old_replies: int | None = None

    def __enter__(self) -> object:
        self._mode = self.proxy.human_input_mode
        self._old_replies = self.proxy.max_consecutive_auto_reply
        self.proxy.human_input_mode = "NEVER"
        self.proxy.max_consecutive_auto_reply = self.replies
        return self.proxy

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.proxy.human_input_mode = self._mode
        self.proxy.max_consecutive_auto_reply = self._old_replies
        return False


def run_parallel_sessions(n: int = 3) -> list:
    """Run ``n`` meetings one after another, each with a different opening.

    They share one group chat, so they cannot run at the same time.
    Human input is turned off for the duration and restored afterward.
    """
    angle_prompts = parallel_prompts(n)

    print(f"\n{'=' * 50}")
    print(f"PARALLEL BRAINSTORM — {n} sessions")
    print(f"{'=' * 50}")
    print("NOTE: Parallel mode runs sessions WITHOUT human input.")
    print("      The interactive mode is restored when the runs finish.\n")

    results = []
    with AutonomousTurn(user):
        for i, prompt in enumerate(angle_prompts, 1):
            print(f"\n--- Starting Session {i}/{n} ---")
            # 重置 groupchat
            groupchat.messages.clear()
            msgs = run_single_session(prompt=prompt, session_id=i)
            results.append(msgs)

    print(f"\n{'=' * 50}")
    print(f"ALL {n} SESSIONS COMPLETE")
    print("Check sessions/ folder for transcripts.")
    print(f"{'=' * 50}")
    return results


if __name__ == "__main__":
    parallel_count = parse_parallel_count()
    if parallel_count is not None:
        # python brainstorm.py --parallel 3
        run_parallel_sessions(parallel_count)
    else:
        run_single_session()
