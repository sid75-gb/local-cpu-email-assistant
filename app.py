from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import threading
import time
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse, StreamingResponse
from llama_cpp import Llama
import psutil
from pydantic import BaseModel, Field

from email_utils import clean_email

# Hardware-constrained defaults (overridable via environment variables)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(BASE_DIR / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    )
)
N_THREADS = int(os.getenv("N_THREADS", "2"))
N_CTX = int(os.getenv("N_CTX", "2048"))
N_BATCH = int(os.getenv("N_BATCH", "256"))

PROCESS = psutil.Process(os.getpid())
MODEL_LOCK = threading.Lock()
LLM: Optional[Llama] = None
COLD_LOAD_SECONDS: float = 0.0

SUMMARY_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "action_items": {"type": "array", "items": {"type": "string"}},
        "urgency": {"type": "string", "enum": ["low", "medium", "high"]},
        "key_dates": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "action_items", "urgency", "key_dates"],
}

TONE_GUIDANCE = {
    "formal": "professional, polished, and respectful",
    "concise": "brief, direct, and under 80 words",
    "friendly": "warm, approachable, and clear",
}


def get_ram_rss_mb() -> float:
    return round(PROCESS.memory_info().rss / (1024 * 1024), 1)


@asynccontextmanager
async def lifespan(_: FastAPI):
    global LLM, COLD_LOAD_SECONDS
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run `python download_model.py` first."
        )

    t0 = time.perf_counter()
    LLM = Llama(
        model_path=str(MODEL_PATH),
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        n_threads_batch=N_THREADS,
        n_batch=N_BATCH,
        use_mmap=True,
        verbose=False,
    )
    COLD_LOAD_SECONDS = round(time.perf_counter() - t0, 2)
    print(
        f"[READY] Loaded {MODEL_PATH.name} in {COLD_LOAD_SECONDS}s | "
        f"threads={N_THREADS}, ctx={N_CTX}, batch={N_BATCH} | RAM={get_ram_rss_mb()} MB"
    )
    yield
    LLM = None


app = FastAPI(
    title="Local CPU Email Assistant",
    description="Ultra-lightweight offline email summarizer & reply drafter optimized for 2-core / 8 GB CPU machines.",
    version="1.0.0",
    lifespan=lifespan,
)


class SummarizeRequest(BaseModel):
    subject: str = Field(default="", description="Optional email subject line.")
    raw_email: str = Field(..., min_length=1, description="Raw plain-text or HTML email body.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "subject": "Re: Fwd: Vendor invoice #INV-4092 discrepancy",
                "raw_email": (
                    "<html><body><p>Hi Sid,</p><p>Accounts confirmed they billed us for "
                    "<b>12 seats instead of 8</b> on invoice #INV-4092 ($2,400 instead of $1,600). "
                    "Could you approve holding payment until they issue a revised credit note? "
                    "Need your confirmation by 4 PM today.</p><p>Thanks,<br>Karan</p>"
                    "<div>On Mon, Dec 21, 2026 at 4:15 PM Finance Desk wrote:<br>&gt; Attached invoice.</div>"
                    "<div>CONFIDENTIALITY NOTICE: This email is confidential.</div></body></html>"
                ),
            }
        }
    }


class DraftRequest(BaseModel):
    subject: str = Field(default="", description="Optional original email subject.")
    raw_email: str = Field(..., min_length=1, description="Incoming email being replied to.")
    intent: str = Field(
        ...,
        min_length=1,
        description="Short bullet points or instructions for what the reply should say.",
    )
    tone: Literal["formal", "concise", "friendly"] = Field(
        default="concise",
        description="Desired reply tone.",
    )
    sender_name: str = Field(default="", description="Optional sign-off name.")

    model_config = {
        "json_schema_extra": {
            "example": {
                "subject": "Re: Vendor invoice #INV-4092 discrepancy",
                "raw_email": (
                    "Hi Sid, Accounts confirmed they billed us for 12 seats instead of 8 on invoice #INV-4092 "
                    "($2,400 instead of $1,600). Could you approve holding payment until they issue a revised "
                    "credit note? Need your confirmation by 4 PM today. Thanks, Karan"
                ),
                "intent": "Approve holding payment, ask Karan to request the revised invoice for 8 seats ($1,600) and cc me once received",
                "tone": "formal",
                "sender_name": "Sid",
            }
        }
    }


def _require_model() -> Llama:
    if LLM is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return LLM


def _build_draft_messages(req: DraftRequest, cleaned_body: str) -> list[dict]:
    tone_desc = TONE_GUIDANCE[req.tone]
    sign_off = f"Sign off as {req.sender_name}." if req.sender_name.strip() else "Use a clean sign-off."
    subject_line = f"Subject: {req.subject}\n" if req.subject.strip() else ""

    return [
        {
            "role": "system",
            "content": (
                f"You are a local email writing assistant. Write a {tone_desc} email reply. "
                "Output ONLY the email reply body—no commentary, no subject line unless needed, "
                f"no markdown fences. {sign_off}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Incoming email:\n{subject_line}{cleaned_body}\n\n"
                f"Key points to include in the reply:\n{req.intent}"
            ),
        },
    ]

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health():
    return {
        "status": "ok" if LLM is not None else "loading",
        "model": MODEL_PATH.name,
        "config": {
            "n_threads": N_THREADS,
            "n_ctx": N_CTX,
            "n_batch": N_BATCH,
        },
        "cold_load_seconds": COLD_LOAD_SECONDS,
        "ram_rss_mb": get_ram_rss_mb(),
    }


@app.post("/summarize")
def summarize_email(req: SummarizeRequest):
    llm = _require_model()
    cleaned = clean_email(req.raw_email)
    if not cleaned.cleaned_text:
        raise HTTPException(status_code=400, detail="Email body is empty after cleaning.")

    subject_line = f"Subject: {req.subject}\n" if req.subject.strip() else ""
    messages = [
        {
            "role": "system",
            "content": (
                "You are an ultra-concise email triage assistant. Extract structured facts from the email "
                "and respond ONLY with valid JSON matching the requested schema. "
                "Keep summary to 1-2 sentences. List concrete action_items and key_dates (or empty lists if none)."
            ),
        },
        {
            "role": "user",
            "content": f"{subject_line}{cleaned.cleaned_text}",
        },
    ]

    t0 = time.perf_counter()
    with MODEL_LOCK:
        result = llm.create_chat_completion(
            messages=messages,
            temperature=0.1,
            max_tokens=220,
            response_format={
                "type": "json_object",
                "schema": SUMMARY_JSON_SCHEMA,
            },
        )
    elapsed = max(time.perf_counter() - t0, 1e-6)

    raw_content = result["choices"][0]["message"]["content"].strip()
    try:
        structured = json.loads(raw_content)
    except json.JSONDecodeError:
        structured = {"raw_output": raw_content}

    usage = result.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)

    return {
        "result": structured,
        "preprocessing": {
            "original_chars": cleaned.original_chars,
            "cleaned_chars": cleaned.cleaned_chars,
            "reduction_pct": cleaned.reduction_pct,
            "was_truncated": cleaned.was_truncated,
        },
        "metrics": {
            "latency_seconds": round(elapsed, 2),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": completion_tokens,
            "end_to_end_tok_per_sec": round(completion_tokens / elapsed, 1),
            "ram_rss_mb": get_ram_rss_mb(),
        },
    }


@app.post("/draft")
def draft_reply(req: DraftRequest):
    llm = _require_model()
    cleaned = clean_email(req.raw_email)
    if not cleaned.cleaned_text:
        raise HTTPException(status_code=400, detail="Incoming email body is empty after cleaning.")

    messages = _build_draft_messages(req, cleaned.cleaned_text)

    t0 = time.perf_counter()
    with MODEL_LOCK:
        result = llm.create_chat_completion(
            messages=messages,
            temperature=0.4,
            max_tokens=220,
        )
    elapsed = max(time.perf_counter() - t0, 1e-6)

    reply_text = result["choices"][0]["message"]["content"].strip()
    usage = result.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0)

    return {
        "draft_reply": reply_text,
        "tone": req.tone,
        "preprocessing": {
            "original_chars": cleaned.original_chars,
            "cleaned_chars": cleaned.cleaned_chars,
            "reduction_pct": cleaned.reduction_pct,
            "was_truncated": cleaned.was_truncated,
        },
        "metrics": {
            "latency_seconds": round(elapsed, 2),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": completion_tokens,
            "end_to_end_tok_per_sec": round(completion_tokens / elapsed, 1),
            "ram_rss_mb": get_ram_rss_mb(),
        },
    }


@app.post("/draft/stream")
def draft_reply_stream(req: DraftRequest):
    llm = _require_model()
    cleaned = clean_email(req.raw_email)
    if not cleaned.cleaned_text:
        raise HTTPException(status_code=400, detail="Incoming email body is empty after cleaning.")

    messages = _build_draft_messages(req, cleaned.cleaned_text)

    def token_generator():
        with MODEL_LOCK:
            stream = llm.create_chat_completion(
                messages=messages,
                temperature=0.4,
                max_tokens=220,
                stream=True,
            )
            for chunk in stream:
                delta = chunk["choices"][0].get("delta", {})
                token = delta.get("content")
                if token:
                    yield token

    return StreamingResponse(token_generator(), media_type="text/plain; charset=utf-8")