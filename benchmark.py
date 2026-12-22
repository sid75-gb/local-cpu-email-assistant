import gc
import json
import os
from pathlib import Path
import platform
import time

import llama_cpp
from llama_cpp import Llama
import psutil

from app import MODEL_PATH, N_BATCH, N_CTX, SUMMARY_JSON_SCHEMA, TONE_GUIDANCE
from email_utils import clean_email

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_PATH = BASE_DIR / "test_samples.json"
REPORT_PATH = BASE_DIR / "benchmark_results.md"

PROCESS = psutil.Process(os.getpid())


def ram_mb() -> float:
    return round(PROCESS.memory_info().rss / (1024 * 1024), 1)


def get_simd_info() -> str:
    try:
        fn = getattr(llama_cpp, "llama_print_system_info", None) or (
            llama_cpp.llama_cpp.llama_print_system_info
        )
        out = fn()
        text = out.decode("utf-8", errors="ignore") if isinstance(out, bytes) else str(out)
        for line in text.splitlines():
            if "CPU" in line and "AVX" in line:
                return line.strip()
        return text.strip().splitlines()[0]
    except Exception as exc:
        return f"Unavailable ({exc})"


def load_model(n_threads: int) -> tuple[Llama, float]:
    t0 = time.perf_counter()
    llm = Llama(
        model_path=str(MODEL_PATH),
        n_ctx=N_CTX,
        n_threads=n_threads,
        n_threads_batch=n_threads,
        n_batch=N_BATCH,
        use_mmap=True,
        verbose=False,
    )
    return llm, round(time.perf_counter() - t0, 2)


def unload_model(llm: Llama) -> None:
    if hasattr(llm, "close"):
        llm.close()
    del llm
    gc.collect()


def estimate_prompt_tokens(llm: Llama, messages: list[dict]) -> int:
    joined = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
    # Small ChatML framing overhead (~6 tokens per message)
    return len(llm.tokenize(joined.encode("utf-8"), add_bos=True)) + (6 * len(messages))


def run_streamed_inference(
    llm: Llama,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
    response_format: dict | None = None,
) -> dict:
    prompt_tokens = estimate_prompt_tokens(llm, messages)
    peak_rss = ram_mb()
    chunks: list[str] = []

    kwargs = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    if response_format is not None:
        kwargs["response_format"] = response_format

    t0 = time.perf_counter()
    ttft: float | None = None
    stream = llm.create_chat_completion(**kwargs)

    for idx, chunk in enumerate(stream):
        delta = chunk["choices"][0].get("delta", {})
        token_text = delta.get("content")
        if token_text:
            if ttft is None:
                ttft = time.perf_counter() - t0
            chunks.append(token_text)
        if idx % 10 == 0:
            peak_rss = max(peak_rss, ram_mb())

    total_s = max(time.perf_counter() - t0, 1e-6)
    peak_rss = max(peak_rss, ram_mb())
    output_text = "".join(chunks).strip()
    completion_tokens = max(
        1, len(llm.tokenize(output_text.encode("utf-8"), add_bos=False))
    )

    ttft = ttft if ttft is not None else total_s
    decode_s = max(total_s - ttft, 1e-6)
    prefill_tps = round(prompt_tokens / max(ttft, 1e-6), 1)
    decode_tps = (
        round((completion_tokens - 1) / decode_s, 1)
        if completion_tokens > 1
        else round(completion_tokens / total_s, 1)
    )

    return {
        "output": output_text,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft, 2),
        "total_s": round(total_s, 2),
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "peak_rss_mb": peak_rss,
    }


def build_summarize_messages(subject: str, cleaned_body: str) -> list[dict]:
    subject_line = f"Subject: {subject}\n" if subject.strip() else ""
    return [
        {
            "role": "system",
            "content": (
                "You are an ultra-concise email triage assistant. Extract structured facts from the email "
                "and respond ONLY with valid JSON matching the requested schema. "
                "Keep summary to 1-2 sentences. List concrete action_items and key_dates (or empty lists if none)."
            ),
        },
        {"role": "user", "content": f"{subject_line}{cleaned_body}"},
    ]


def build_draft_messages(subject: str, cleaned_body: str, intent: str, tone: str) -> list[dict]:
    tone_desc = TONE_GUIDANCE[tone]
    subject_line = f"Subject: {subject}\n" if subject.strip() else ""
    return [
        {
            "role": "system",
            "content": (
                f"You are a local email writing assistant. Write a {tone_desc} email reply. "
                "Output ONLY the email reply body—no commentary, no subject line unless needed, "
                "no markdown fences. Sign off as Sid."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Incoming email:\n{subject_line}{cleaned_body}\n\n"
                f"Key points to include in the reply:\n{intent}"
            ),
        },
    ]


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `python download_model.py` first."
        )

    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    ram_baseline = ram_mb()
    simd_info = get_simd_info()
    total_sys_ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    phys_cores = psutil.cpu_count(logical=False)
    log_cores = psutil.cpu_count(logical=True)

    print("Loading model (n_threads=2, n_threads_batch=2)...")
    llm, cold_load_s = load_model(n_threads=2)
    ram_loaded = ram_mb()
    overall_peak_rss = ram_loaded

    # Warm-up pass (1 tiny call so first real test doesn't skew cold page faults)
    print("Running warm-up pass...")
    run_streamed_inference(
        llm,
        messages=[{"role": "user", "content": "Say OK."}],
        temperature=0.0,
        max_tokens=5,
    )

    summarize_rows = []
    draft_rows = []

    for sample in samples:
        cleaned = clean_email(sample["raw_email"])
        print(f"Benchmarking [{sample['id']}]...")

        # 1. Summarize (strict JSON)
        s_msgs = build_summarize_messages(sample["subject"], cleaned.cleaned_text)
        s_res = run_streamed_inference(
            llm,
            messages=s_msgs,
            temperature=0.1,
            max_tokens=220,
            response_format={"type": "json_object", "schema": SUMMARY_JSON_SCHEMA},
        )
        try:
            json.loads(s_res["output"])
            json_ok = "Yes"
        except json.JSONDecodeError:
            json_ok = "No"

        overall_peak_rss = max(overall_peak_rss, s_res["peak_rss_mb"])
        summarize_rows.append(
            {
                "id": sample["id"],
                "reduction_pct": cleaned.reduction_pct,
                "prompt_tok": s_res["prompt_tokens"],
                "out_tok": s_res["completion_tokens"],
                "ttft_s": s_res["ttft_s"],
                "prefill_tps": s_res["prefill_tps"],
                "decode_tps": s_res["decode_tps"],
                "total_s": s_res["total_s"],
                "json_ok": json_ok,
                "rss_mb": s_res["peak_rss_mb"],
            }
        )

        # 2. Draft reply
        d_msgs = build_draft_messages(
            sample["subject"], cleaned.cleaned_text, sample["draft_intent"], sample["tone"]
        )
        d_res = run_streamed_inference(
            llm,
            messages=d_msgs,
            temperature=0.4,
            max_tokens=220,
        )
        overall_peak_rss = max(overall_peak_rss, d_res["peak_rss_mb"])
        draft_rows.append(
            {
                "id": sample["id"],
                "tone": sample["tone"],
                "prompt_tok": d_res["prompt_tokens"],
                "out_tok": d_res["completion_tokens"],
                "ttft_s": d_res["ttft_s"],
                "prefill_tps": d_res["prefill_tps"],
                "decode_tps": d_res["decode_tps"],
                "total_s": d_res["total_s"],
                "rss_mb": d_res["peak_rss_mb"],
            }
        )

    # Thread scaling comparison on medium_project_update (n_threads=2 already measured)
    target_sample = next(s for s in samples if s["id"] == "medium_project_update")
    cleaned_target = clean_email(target_sample["raw_email"])
    t2_draft = next(r for r in draft_rows if r["id"] == "medium_project_update")
    t2_summ = next(r for r in summarize_rows if r["id"] == "medium_project_update")

    unload_model(llm)

    print("Running thread-scaling check (n_threads=4, n_threads_batch=4)...")
    llm4, _ = load_model(n_threads=4)
    run_streamed_inference(
        llm4, messages=[{"role": "user", "content": "Say OK."}], temperature=0.0, max_tokens=5
    )
    t4_summ = run_streamed_inference(
        llm4,
        messages=build_summarize_messages(target_sample["subject"], cleaned_target.cleaned_text),
        temperature=0.1,
        max_tokens=220,
        response_format={"type": "json_object", "schema": SUMMARY_JSON_SCHEMA},
    )
    t4_draft = run_streamed_inference(
        llm4,
        messages=build_draft_messages(
            target_sample["subject"],
            cleaned_target.cleaned_text,
            target_sample["draft_intent"],
            target_sample["tone"],
        ),
        temperature=0.4,
        max_tokens=220,
    )
    unload_model(llm4)

    avg_s_decode = round(sum(r["decode_tps"] for r in summarize_rows) / len(summarize_rows), 1)
    avg_d_decode = round(sum(r["decode_tps"] for r in draft_rows) / len(draft_rows), 1)
    avg_s_lat = round(sum(r["total_s"] for r in summarize_rows) / len(summarize_rows), 2)
    avg_d_lat = round(sum(r["total_s"] for r in draft_rows) / len(draft_rows), 2)

    lines = [
        "# Benchmark Results",
        "",
        "## Test Environment & Resource Footprint",
        f"- **Model:** `{MODEL_PATH.name}` (`n_threads=2`, `n_threads_batch=2`, `n_ctx={N_CTX}`, `n_batch={N_BATCH}`)",
        f"- **Host Machine:** {platform.system()} {platform.release()} | {phys_cores} physical / {log_cores} logical cores | {total_sys_ram_gb} GB RAM",
        f"- **Engine:** `llama-cpp-python {llama_cpp.__version__}`",
        f"- **SIMD Flags:** `{simd_info}`",
        f"- **Cold Load Time:** `{cold_load_s} s`",
        f"- **Process RAM (RSS):** Baseline `{ram_baseline} MB` -> Loaded `{ram_loaded} MB` -> Peak `{overall_peak_rss} MB` (~{overall_peak_rss / 1024:.2f} GB)",
        "",
        "## 1. `/summarize` Benchmark (Strict JSON Schema, `n_threads=2`)",
        "| Sample | Cleaned | Prompt Tok | Out Tok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Total (s) | Valid JSON | Peak RAM (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summarize_rows:
        lines.append(
            f"| `{r['id']}` | -{r['reduction_pct']}% | {r['prompt_tok']} | {r['out_tok']} | "
            f"{r['ttft_s']} | {r['prefill_tps']} | {r['decode_tps']} | {r['total_s']} | "
            f"{r['json_ok']} | {r['rss_mb']} |"
        )
    lines.append(
        f"| **Average** | — | — | — | — | — | **{avg_s_decode}** | **{avg_s_lat}** | — | **{overall_peak_rss}** |"
    )

    lines += [
        "",
        "## 2. `/draft` Benchmark (Streamed Reply, `n_threads=2`)",
        "| Sample | Tone | Prompt Tok | Out Tok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Total (s) | Peak RAM (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in draft_rows:
        lines.append(
            f"| `{r['id']}` | {r['tone']} | {r['prompt_tok']} | {r['out_tok']} | "
            f"{r['ttft_s']} | {r['prefill_tps']} | {r['decode_tps']} | {r['total_s']} | {r['rss_mb']} |"
        )
    lines.append(
        f"| **Average** | — | — | — | — | — | **{avg_d_decode}** | **{avg_d_lat}** | **{overall_peak_rss}** |"
    )

    lines += [
        "",
        "## 3. Thread Scaling Comparison (`medium_project_update`)",
        "| Task | Threads | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Total (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| Summarize | 2 | {t2_summ['ttft_s']} | {t2_summ['prefill_tps']} | {t2_summ['decode_tps']} | {t2_summ['total_s']} |",
        f"| Summarize | 4 | {t4_summ['ttft_s']} | {t4_summ['prefill_tps']} | {t4_summ['decode_tps']} | {t4_summ['total_s']} |",
        f"| Draft | 2 | {t2_draft['ttft_s']} | {t2_draft['prefill_tps']} | {t2_draft['decode_tps']} | {t2_draft['total_s']} |",
        f"| Draft | 4 | {t4_draft['ttft_s']} | {t4_draft['prefill_tps']} | {t4_draft['decode_tps']} | {t4_draft['total_s']} |",
    ]

    report = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(report, encoding="utf-8")
    print("\n" + "=" * 70)
    print(report)
    print(f"Saved report to: {REPORT_PATH}")


if __name__ == "__main__":
    main()