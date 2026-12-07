```bash
# 1. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 2. Start Ollama in the background (required in Codespaces/containers)
nohup ollama serve > ollama.log 2>&1 &

# 3. Verify the server is listening
curl -s http://localhost:11434/api/tags

# 4. Pull 4-bit and 8-bit quantizations of the same 3B model
ollama pull qwen2.5:3b-instruct-q4_K_M   # ~1.9 GB
ollama pull qwen2.5:3b-instruct-q8_0     # ~3.3 GB

# 5. Install the OpenAI Python SDK (same SDK works for vLLM/SGLang later)
pip install openai
```

### Stats
| Mode (`qwen2.5:3b-instruct-q4_K_M`) | RAM (`ollama ps`) | Avg TTFT | Decode Speed (per user) | Avg ITL (TPOT) | System Throughput |
| --- | --- | --- | --- | --- | --- |
| Concurrency = 1 (`NUM_PARALLEL=1`) | 2.2 GB | 0.982 s | 10.95 tok/s | 91.3 ms/tok | 10.19 tok/s |
| Concurrency = 2 (`NUM_PARALLEL=1`, queued) | 2.2 GB | 6.725 s | 11.52 tok/s | 86.8 ms/tok | 11.11 tok/s |
| Concurrency = 2 (`NUM_PARALLEL=2`, batched) | **2.4 GB** | **1.876 s** | **6.55 tok/s** | **152.8 ms/tok** | **11.86 tok/s** |

* **Queuing eliminated, prefill doubled:** Avg TTFT dropped by **72%** (`6.725 s` to `1.876 s`) because Request 2 no longer waited for Request 1 to finish. Notice `1.876 s` is almost exactly `2 × 0.982 s`—prefill is compute-bound, so your 4 vCPUs had to process both prompts before streaming began.
* **Classic latency vs. throughput trade-off:** Combined decode speed hit `~13.1 tok/s` (`6.55 × 2`) and end-to-end system throughput rose to **11.86 tok/s**, but each individual user saw ITL degrade from `91.3 ms/tok` to `152.8 ms/tok`.
* **Why CPU batching hits a wall fast:** On a GPU with thousands of compute cores, batching 2 sequences yields nearly 2x system throughput with minimal ITL penalty because the GPU is severely under-utilized at batch size 1. On 4 CPU cores, compute saturates almost immediately, capping your throughput gain at ~7% over sequential execution (`11.11` to `11.86 tok/s`). You will see a night-and-day difference when you run concurrency sweeps on a T4 GPU on Day 3.
* **Static KV-cache memory tax:** Adding one parallel slot immediately jumped RAM by **+200 MB** (`2.2 GB` to `2.4 GB`). Ollama reserved a full second `4096`-token KV-cache slot upfront even though each request used fewer than 200 tokens. At 32 concurrent users on a 7B model, static slot reservation burns gigabytes of unused VRAM—which is the exact problem **vLLM's PagedAttention** solves by allocating KV blocks dynamically.

## Jargaon
1. TTFT(Time To First Token)
2. ITL(Inter Token Latency)
3. TPOT(Time Per Output Token)

Reference Article:-
https://gradientupdate.substack.com/p/llm-inference-metrics-reference