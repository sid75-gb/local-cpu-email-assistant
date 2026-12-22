# Local CPU Email Assistant

An ultra-lightweight, 100% offline text-to-text email assistant (email triage/summarization + reply drafting) engineered to run strictly on low-end CPU hardware (**2 cores / 4 threads, 8 GB total system RAM, no GPU**).

## Key Design Decisions

| Layer | Choice | Why |
| :--- | :--- | :--- |
| **Model** | `Qwen2.5-1.5B-Instruct` (`Q4_K_M` GGUF, ~1.12 GB) | Memory-bandwidth friendly on DDR3/CPU; zero hidden reasoning-token latency; reliable instruction following for short business emails. |
| **Inference Engine** | `llama-cpp-python` (`llama.cpp` C++ backend) | Uses SIMD (`AVX2`, `FMA`, `F16C`) with minimal runtime overhead—no PyTorch or Transformers bloat. |
| **Resource Caps** | `n_threads=2`, `n_threads_batch=2`, `n_ctx=2048`, `n_batch=256`, `use_mmap=True` | Prevents hyper-thread contention on 2-core CPUs and keeps KV cache + model RSS flat under **1.8 GB**. |
| **Preprocessing & Context Guard** | Deterministic cleaner + 60/40 head-tail trim (`email_utils.py`) | Strips HTML/CSS, signatures, disclaimers, and nested quoted threads (up to **80.3%** input reduction) and safely trims oversized bodies above 4,200 chars so `n_ctx=2048` never overflows. |
| **API & Safety** | FastAPI + Swagger UI (`/docs`) + `threading.Lock()` | Single-process REST server with thread-safe C++ inference, strict GBNF JSON schema enforcement on `/summarize`, token streaming on `/draft/stream`, and live RSS monitoring on `/health`. |

---

## Project Structure

```text
local-cpu-email-assistant/
├── app.py               # FastAPI server (/health, /summarize, /draft, /draft/stream)
├── email_utils.py       # Deterministic HTML/signature/thread cleaner + 60/40 head-tail guard
├── download_model.py    # One-time Hugging Face GGUF downloader into models/
├── benchmark.py         # Automated psutil RAM, TTFT, prefill/decode & thread-scaling benchmark
├── test_samples.json    # Repeatable short, medium, urgent & noisy HTML email fixtures
├── requirements.txt     # Lightweight CPU-only dependencies
└── README.md            # Setup guide & benchmark report
```

---

## Quick Start (Windows / Cross-Platform)

### 1. Create a virtual environment and install dependencies
```powershell
python -m venv .venv
.venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt --only-binary=llama-cpp-python
```
*(Linux/macOS activation: `source .venv/bin/activate`)*

### 2. Download the quantized model (~1.12 GB, one-time)
```powershell
python download_model.py
```
Once downloaded to `models/qwen2.5-1.5b-instruct-q4_k_m.gguf`, the application runs completely offline.

### 3. Run the local API server
```powershell
uvicorn app:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** (redirects automatically to **`/docs`** Swagger UI) to test all endpoints interactively in your browser.

### 4. Run the automated benchmark suite
Stop `uvicorn` first so two model instances do not share RAM, then run:
```powershell
python benchmark.py
```

---

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns model status, active thread/context config, cold-load time, and live process RSS RAM (MB). |
| `POST` | `/summarize` | Cleans raw plain-text or HTML email and returns strict JSON (`summary`, `action_items`, `urgency`, `key_dates`) + latency/RAM metrics. |
| `POST` | `/draft` | Generates a reply from the incoming email, short intent bullets, and tone preset (`formal`, `concise`, `friendly`). |
| `POST` | `/draft/stream` | Streams reply tokens incrementally (`text/plain`) to minimize perceived wait time on slow CPUs. |

Optional runtime overrides via environment variables: `MODEL_PATH`, `N_THREADS` (default `2`), `N_CTX` (default `2048`), `N_BATCH` (default `256`).

---

## Sample Output (`noisy_html_thread`)

<details>
<summary>Click to view real <code>/summarize</code> JSON and <code>/draft</code> reply</summary>

### `/summarize` Response (Raw HTML + Quoted Thread + Disclaimer)
```{
  "result": {
    "summary": "Karan is requesting approval to hold payment on invoice #INV-4092 until a revised credit note is issued.",
    "action_items": [
      "Approve payment hold"
    ],
    "urgency": "high",
    "key_dates": [
      "4 PM today"
    ]
  },
  "preprocessing": {
    "original_chars": 447,
    "cleaned_chars": 243,
    "reduction_pct": 45.6,
    "was_truncated": false
  },
  "metrics": {
    "latency_seconds": 7.38,
    "prompt_tokens": 151,
    "completion_tokens": 55,
    "end_to_end_tok_per_sec": 7.5,
    "ram_rss_mb": 1738.6
  }
}
```

### `/draft` Response (Formal Tone)
>"draft_reply": "Subject: Re: Vendor invoice #INV-4092 discrepancy\n\nHi Karan,\n\nI have reviewed the invoice and confirm that it was billed for 12 seats instead of 8. To resolve this discrepancy, I would like to hold the payment until the vendor issues a revised credit note for 8 seats, which would amount to $1,600. Please request the revised invoice and cc me once it is received.\n\nThanks,\nSid"

</details>

---

## Benchmark Report

### Test Environment & Resource Footprint
* **Model:** `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`n_threads=2`, `n_threads_batch=2`, `n_ctx=2048`, `n_batch=256`)
* **Dev Host:** Windows 11 | 4 physical / 8 logical cores | 15.7 GB RAM
* **Engine:** `llama-cpp-python 0.3.38`
* **Detected SIMD:** `SSE3, SSSE3, AVX, AVX2, F16C, FMA, AVX512, LLAMAFILE, OPENMP, REPACK`
* **Cold Load Time:** `1.08 s`
* **Process RAM (RSS):** Baseline `59.2 MB` -> Loaded `1365.0 MB` -> **Peak `1755.7 MB` (~1.71 GB)**

### 1. `/summarize` (Strict JSON Schema, `n_threads=2`)
| Sample | Cleaned | Prompt Tok | Out Tok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Total (s) | Valid JSON | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short_scheduling` | -0.0% | 116 | 54 | 1.09 | 106.1 | 10.8 | 6.01 | Yes | 1727.2 |
| `medium_project_update` | -6.2% | 184 | 28 | 1.82 | 101.3 | 10.1 | 4.50 | Yes | 1739.1 |
| `noisy_html_thread` | -80.3% | 154 | 55 | 1.70 | 90.6 | 10.4 | 6.89 | Yes | 1747.6 |
| `urgent_incident_alert` | -5.4% | 160 | 40 | 1.68 | 95.1 | 10.3 | 5.46 | Yes | 1755.7 |
| **Average** | — | — | — | — | — | **10.4** | **5.71** | **4/4** | **1755.7** |

### 2. `/draft` (Streamed Reply, `n_threads=2`)
| Sample | Tone | Prompt Tok | Out Tok | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Total (s) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short_scheduling` | concise | 139 | 16 | 1.38 | 100.5 | 16.2 | 2.31 | 1732.1 |
| `medium_project_update` | formal | 217 | 38 | 2.22 | 97.6 | 15.8 | 4.56 | 1744.7 |
| `noisy_html_thread` | formal | 187 | 71 | 1.90 | 98.4 | 17.4 | 5.92 | 1749.6 |
| `urgent_incident_alert` | friendly | 194 | 32 | 2.18 | 89.0 | 17.3 | 3.97 | 1754.7 |
| **Average** | — | — | — | — | — | **16.7** | **4.19** | **1755.7** |

### 3. Thread Scaling Comparison (`medium_project_update`)
| Task | Threads | TTFT (s) | Prefill (tok/s) | Decode (tok/s) | Total (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Summarize | 2 | 1.82 | 101.3 | 10.1 | 4.50 |
| Summarize | 4 | 1.21 | 152.1 | 10.7 | 3.73 |
| Draft | 2 | 2.22 | 97.6 | 15.8 | 4.56 |
| Draft | 4 | 1.78 | 122.2 | 19.8 | 4.05 |

### Engineering Notes & Target Hardware Projection (4th-Gen Intel Haswell / 8 GB DDR3)
* **RAM Ceiling:** Peak RSS (~1.71 GB) is hardware-independent, leaving over 6 GB for the OS on an 8 GB target machine with zero swap pressure.
* **Grammar Trade-off:** `/summarize` decodes slower than `/draft` (10.4 vs. 16.7 tok/s) due to GBNF JSON grammar masking across the vocabulary at each token step—trading ~38% decode speed for 100% deterministic JSON reliability.
* **Dev Host vs. Target Haswell Speed:** Thread pinning (`n_threads=2`, `n_threads_batch=2`) restricts core utilization accurately, but the dev laptop runs modern RAM bandwidth and `AVX-512` (`AVX512 = 1`), whereas a 4th-gen Intel Haswell CPU supports `AVX2 + FMA` (no `AVX-512`) over DDR3 (~12–25 GB/s). Expect roughly **1.8×–2.5× slower decode** on actual Haswell hardware (~6–10 tok/s on `/draft`, ~4–7 tok/s on `/summarize`), keeping interactive replies practical—especially with `/draft/stream`.

### Known Limitations & Future Improvements
* **Long-document ceiling:** Cleaned emails exceeding 4,200 characters (~700 words) trigger a 60% head / 40% tail trim and return `"was_truncated": true`. While this keeps the service crash-proof and preserves the opening context and closing ask, details buried strictly in the middle of multi-page legal or technical documents will be omitted.
* **Future upgrades:** Add deterministic middle-signal extraction (rescuing dates, currency figures, and questions from trimmed text), optional asynchronous map-reduce summarization for multi-page threads, and containerized deployment once validated on a Linux/Docker host.