#!/usr/bin/env python3
"""
LexCatala API Server
====================
FastAPI 后端：启动时一次性加载 Extractor + Formalizer 两个模型，
每次请求串行推理（Extractor → Formalizer → normalize_dialect）。

启动命令：
    uvicorn api_server:app --host 0.0.0.0 --port 8000

路径按需修改（下方 CONFIG 区）。
"""

import asyncio
import json
import logging
import re
import sys
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── 日志 ─────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("lexcatala")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG — 按实际路径修改
# ═══════════════════════════════════════════════════════════════════════════════
EXT_MODEL_DIR  = "/root/autodl-tmp/models/Qwen/Qwen2.5-7B-Instruct"
EXT_SFT_DIR    = "/root/autodl-tmp/output/extractor_sft"
EXT_DPO_DIR    = "/root/autodl-tmp/output/extractor_dpo_v4"

FORM_MODEL_DIR = "/root/autodl-tmp/models/Qwen/Qwen2.5-Coder-7B-Instruct"
FORM_SFT_DIR   = "/root/autodl-tmp/output/runs/formalizer_sft"
FORM_DPO_DIR   = "/root/autodl-tmp/output/runs/formalizer_dpo_metric_relaxed"

EXT_MAX_TOKENS  = 1024
FORM_MAX_TOKENS = 1536
# ═══════════════════════════════════════════════════════════════════════════════

# ── System prompts（与训练时完全一致）────────────────────────────────────────
EXT_SYSTEM = (
    "你是精通中国法律逻辑和 Catala 语言的法律形式化专家。"
    "请将用户提供的中文法条原文转化为结构化的 Extractor JSON 格式。"
    "输出必须是合法的 JSON，包含 meta、inputs、outputs、rules 四个顶层字段；"
    "每条 rule 须包含 condition 与 results，且须以 DEFAULT 规则兜底。"
)

FORM_SYSTEM = (
    "你是精通 Catala 编程语言和中国法律逻辑的代码生成专家。"
    "请将用户提供的法律逻辑 JSON（Extractor 格式）转化为可执行的 Catala 代码。"
    "输出须严格遵循 Catala 语法：使用 > 逐段引用原始法条，"
    "包含完整的 declaration scope 声明与 scope 实现，"
    "money 类型须带 ¥ 符号，每个条件规则须补充反向兜底规则。"
)


# ── 方言规范化（与 eval_pipeline.py 一致）────────────────────────────────────

def _fix_block_assign(text: str) -> str:
    """将模型生成的伪代码块赋值转换为合法的 Catala definition 语句。

    处理三种模式：

    ① 条件块：
        under condition EXPR then
          VAR1 := VAL1
          VAR2 := VAL2
      →
        definition VAR1
          under condition EXPR
          consequence equals VAL1
        definition VAR2
          under condition EXPR
          consequence equals VAL2

    ② else 块（否则分支）：
        otherwise [then]
          VAR1 := VAL1
      →
        definition VAR1
          under condition not (EXPR)   ← 对上一个 condition 取反
          consequence equals VAL1

    ③ 裸赋值：
        VAR := VAL  →  definition VAR equals VAL
    """
    lines = text.splitlines()
    out: list[str] = []
    last_condition: str | None = None   # 记住上一个 under condition，供 otherwise 取反

    def collect_assignments(start: int, base_indent: str) -> tuple[int, list[tuple[str, str]]]:
        j = start
        asgns: list[tuple[str, str]] = []
        while j < len(lines):
            aline = lines[j]
            if not aline.strip():       # 空行跳过
                j += 1
                continue
            am = re.match(r'^(\s+)(\S+)\s*:=\s*(.+?)\s*$', aline)
            if am and len(am.group(1)) > len(base_indent):
                asgns.append((am.group(2), am.group(3)))
                j += 1
            else:
                break
        return j, asgns

    def emit_definitions(base_indent: str, condition: str, assignments: list[tuple[str, str]]) -> None:
        for var, val in assignments:
            out.append(f"{base_indent}definition {var}")
            out.append(f"{base_indent}  under condition {condition}")
            out.append(f"{base_indent}  consequence equals {val}")

    i = 0
    while i < len(lines):
        line = lines[i]

        # ① "under condition EXPR then" （条件块头）
        m = re.match(r'^(\s*)under\s+condition\s+(.+?)\s+then\s*$', line)
        if m:
            base_indent = m.group(1)
            condition   = m.group(2).strip()
            last_condition = condition
            j, asgns = collect_assignments(i + 1, base_indent)
            if asgns:
                emit_definitions(base_indent, condition, asgns)
                i = j
                continue

        # ② "otherwise [then]" （else 块）
        m2 = re.match(r'^(\s*)otherwise(?:\s+then)?\s*$', line)
        if m2:
            base_indent = m2.group(1)
            neg = f"not ({last_condition})" if last_condition else "true"
            j, asgns = collect_assignments(i + 1, base_indent)
            if asgns:
                emit_definitions(base_indent, neg, asgns)
                i = j
                continue

        # ③ 裸赋值：  VAR := VAL（无条件）
        bm = re.match(r'^(\s+)(\S+)\s*:=\s*(.+?)\s*$', line)
        if bm:
            indent, var, val = bm.groups()
            out.append(f"{indent}definition {var} equals {val}")
            i += 1
            continue

        # 遇到顶层声明时重置 last_condition
        if re.match(r'^\s*(?:declaration|scope)\b', line):
            last_condition = None

        out.append(line)
        i += 1

    return "\n".join(out)


def normalize_dialect(text: str) -> str:
    text = re.sub(r'(\S+)\s+:\s+boolean\b',  r'\1 content boolean',  text)
    text = re.sub(r'(\S+)\s+:\s+money\b',    r'\1 content money',    text)
    text = re.sub(r'(\S+)\s+:\s+integer\b',  r'\1 content integer',  text)
    text = re.sub(r'(\S+)\s+:\s+decimal\b',  r'\1 content decimal',  text)
    text = re.sub(r'(\S+)\s+:\s+date\b',     r'\1 content date',     text)
    text = re.sub(r'(\S+)\s+:\s+duration\b', r'\1 content duration', text)
    text = re.sub(r'(\S+)\s+:\s+string\b',   r'\1 content string',   text)
    text = re.sub(r'\bwhen\b', 'under condition', text)
    text = re.sub(r'(scope\s+\S+)\s+implementation\b', r'\1:', text)
    # 确保 declaration scope X 始终带尾部冒号（模型有时会遗漏）
    text = re.sub(r'\bdeclaration\s+scope\s+([^\s:]+):?', r'declaration scope \1:', text)
    text = re.sub(r'^\s*local\s+',
                  lambda m: m.group(0).replace('local', 'internal'),
                  text, flags=re.MULTILINE)
    # 将伪代码块赋值转换为合法 Catala definition 语法（需在 when→under condition 之后）
    text = _fix_block_assign(text)
    return text


def strip_code_block(text: str) -> str:
    text = text.strip()
    m = re.search(r'```(?:catala)?\s*\n(.*?)(?:```.*)?$', text, re.DOTALL)
    return m.group(1).strip() if m else text


# ── 模型工具 ─────────────────────────────────────────────────────────────────
def _load_model(model_dir: str, sft_dir: str | None, dpo_dir: str):
    log.info("  tokenizer ← %s", model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    log.info("  base model ← %s", model_dir)
    base = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True,
    )

    if sft_dir:
        log.info("  merge SFT ← %s", sft_dir)
        base = PeftModel.from_pretrained(base, sft_dir)
        base = base.merge_and_unload()

    log.info("  merge DPO ← %s", dpo_dir)
    model = PeftModel.from_pretrained(base, dpo_dir)
    model = model.merge_and_unload()
    model.eval()
    return model, tok


def _generate_one(model, tok, system: str, user: str, max_new_tokens: int) -> str:
    msgs = [{"role": "system", "content": system},
            {"role": "user",   "content": user}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt",
                 truncation=True, max_length=3072).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


# ── 全局状态 ─────────────────────────────────────────────────────────────────
class AppState:
    ext_model  = None
    ext_tok    = None
    form_model = None
    form_tok   = None

state = AppState()


# ── lifespan：启动时加载两个模型 ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_event_loop()

    log.info("=== 加载 Extractor 模型 ===")
    state.ext_model, state.ext_tok = await loop.run_in_executor(
        None, _load_model, EXT_MODEL_DIR, EXT_SFT_DIR, EXT_DPO_DIR
    )
    log.info("Extractor 加载完成，显存使用：%s",
             _vram_str())

    log.info("=== 加载 Formalizer 模型 ===")
    state.form_model, state.form_tok = await loop.run_in_executor(
        None, _load_model, FORM_MODEL_DIR, FORM_SFT_DIR, FORM_DPO_DIR
    )
    log.info("Formalizer 加载完成，显存使用：%s", _vram_str())
    log.info("两个模型就绪，API 可以接收请求。")

    yield  # ── 服务运行期间 ──

    log.info("服务关闭，清理显存...")
    del state.ext_model, state.form_model
    torch.cuda.empty_cache()


def _vram_str() -> str:
    if not torch.cuda.is_available():
        return "N/A"
    used  = torch.cuda.memory_allocated() / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    return f"{used:.1f}/{total:.0f} GB"


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="LexCatala API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 请求体 ────────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    text: str

class CompileRequest(BaseModel):
    code: str


# ── / 前端页面 ────────────────────────────────────────────────────────────────
@app.get("/")
async def serve_frontend():
    """Serve the single-page frontend from static/index.html."""
    p = Path(__file__).parent / "static" / "index.html"
    if not p.exists():
        raise HTTPException(404, "Frontend not found. Upload static/index.html to the server.")
    return FileResponse(p, media_type="text/html")


# ── /health ───────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    ready = state.ext_model is not None and state.form_model is not None
    return {
        "status": "ok" if ready else "loading",
        "vram":   _vram_str(),
    }


# ── /predict ──────────────────────────────────────────────────────────────────
@app.post("/predict")
async def predict(req: PredictRequest):
    if state.ext_model is None or state.form_model is None:
        raise HTTPException(503, "模型尚未加载完成，请稍候")

    text = req.text.strip()
    if not text:
        raise HTTPException(400, "text 不能为空")

    loop = asyncio.get_event_loop()

    # Step 1: Extractor
    log.info("Extractor 推理中（%d 字）...", len(text))
    ext_fn = partial(
        _generate_one,
        state.ext_model, state.ext_tok,
        EXT_SYSTEM,
        f"请将以下法条转化为 Extractor JSON 格式：\n\n{text}",
        EXT_MAX_TOKENS,
    )
    ext_raw = await loop.run_in_executor(None, ext_fn)

    # 解析 JSON
    json_result = {}
    try:
        json_str = ext_raw.strip()
        # 去掉可能的 ```json ... ``` 包装
        m = re.search(r'```(?:json)?\s*\n(.*?)```', json_str, re.DOTALL)
        if m:
            json_str = m.group(1).strip()
        json_result = json.loads(json_str)
    except Exception:
        pass  # json_result 留空，仍继续 formalizer

    log.info("Extractor 完成，json_result keys: %s", list(json_result.keys()))

    # Step 2: Formalizer
    log.info("Formalizer 推理中...")
    form_fn = partial(
        _generate_one,
        state.form_model, state.form_tok,
        FORM_SYSTEM,
        f"请将以下法律逻辑 JSON 转化为 Catala 代码：\n\n{ext_raw}",
        FORM_MAX_TOKENS,
    )
    catala_raw = await loop.run_in_executor(None, form_fn)

    # Step 3: 后处理
    catala_stripped    = strip_code_block(catala_raw)
    catala_normalized  = normalize_dialect(catala_stripped)

    log.info("推理完成。")
    return {
        "json_result":       json_result,
        "ext_raw":           ext_raw,
        "catala_raw":        catala_raw,
        "catala_normalized": catala_normalized,
    }


# ── /compile ──────────────────────────────────────────────────────────────────
@app.post("/compile")
async def compile_catala(req: CompileRequest):
    import shutil

    code = req.code.strip()
    if not code:
        raise HTTPException(400, "code 不能为空")

    # catala 未安装时返回友好提示，不报 500
    if not shutil.which("catala"):
        return {
            "success":    False,
            "output":     "",
            "errors":     "Catala 编译器尚未安装（正在通过 opam 安装中，完成后重启服务即可）。\n"
                          "当前可正常使用代码生成功能。",
            "returncode": -1,
        }

    try:
        from runner import CatalaSandbox
    except ImportError:
        raise HTTPException(500, "runner.py 未找到，请确认与 api_server.py 在同一目录")

    loop = asyncio.get_event_loop()
    sandbox = CatalaSandbox(mode="local", timeout_s=20)

    def _compile():
        return sandbox.compile(code)

    log.info("Catala 编译中...")
    result = await loop.run_in_executor(None, _compile)
    log.info("编译结果: ok=%s", result.ok)

    return {
        "success":    result.ok,
        "output":     result.stdout,
        "errors":     result.stderr,
        "returncode": result.returncode,
    }


# ── 入口 ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=False)
