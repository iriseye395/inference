## Based on the model parameters possibilities of deploying models based on the GPU's VRAM
```bash
@iriseye395 ➜ /workspaces/inference (main) $ python vram_calc.py --preset qwen2.5-3b --quant int4 --max-model-len 4096
================================================================
Model:                 Qwen/Qwen2.5-3B-Instruct (3.09B)
Precision:             Weights=INT4 | KV Cache=FP16
Hardware:              1x 15.0 GiB GPU (util=90%)
----------------------------------------------------------------
Est. Model Weights:    2.03 GiB total (2.03 GiB / GPU)
CUDA/Act Overhead:     1.20 GiB / GPU
KV Cache per Token:    36.0 KiB
KV Cache per 4096 tok: 144.0 MiB
----------------------------------------------------------------
Available KV Pool:     10.27 GiB total (10.27 GiB / GPU)
Total KV Capacity:     299,168 tokens across all active requests
Max Concurrency (4096 tok static/worst):  73 requests
Max Concurrency (1024 tok PagedAttn):    292 requests
================================================================
@iriseye395 ➜ /workspaces/inference (main) $ python vram_calc.py --preset qwen2.5-7b --quant int4 --gpu-vram 15.0
================================================================
Model:                 Qwen/Qwen2.5-7B-Instruct (7.61B)
Precision:             Weights=INT4 | KV Cache=FP16
Hardware:              1x 15.0 GiB GPU (util=90%)
----------------------------------------------------------------
Est. Model Weights:    5.43 GiB total (5.43 GiB / GPU)
CUDA/Act Overhead:     1.20 GiB / GPU
KV Cache per Token:    56.0 KiB
KV Cache per 4096 tok: 224.0 MiB
----------------------------------------------------------------
Available KV Pool:     6.87 GiB total (6.87 GiB / GPU)
Total KV Capacity:     128,624 tokens across all active requests
Max Concurrency (4096 tok static/worst):  31 requests
Max Concurrency (1024 tok PagedAttn):    125 requests
================================================================
@iriseye395 ➜ /workspaces/inference (main) $ python vram_calc.py --preset qwen2.5-7b --quant fp16 --gpu-vram 15.0 --tp 1
================================================================
Model:                 Qwen/Qwen2.5-7B-Instruct (7.61B)
Precision:             Weights=FP16 | KV Cache=FP16
Hardware:              1x 15.0 GiB GPU (util=90%)
----------------------------------------------------------------
Est. Model Weights:    14.17 GiB total (14.17 GiB / GPU)
CUDA/Act Overhead:     1.20 GiB / GPU
KV Cache per Token:    56.0 KiB
KV Cache per 4096 tok: 224.0 MiB
----------------------------------------------------------------
RESULT: OOM! Short by 1.87 GiB/GPU. Try int4 or --tp 2.
================================================================
@iriseye395 ➜ /workspaces/inference (main) $ python vram_calc.py --preset qwen2.5-7b --quant fp16 --gpu-vram 15.0 --tp 2
================================================================
Model:                 Qwen/Qwen2.5-7B-Instruct (7.61B)
Precision:             Weights=FP16 | KV Cache=FP16
Hardware:              2x 15.0 GiB GPU (util=90%)
----------------------------------------------------------------
Est. Model Weights:    14.17 GiB total (7.09 GiB / GPU)
CUDA/Act Overhead:     1.20 GiB / GPU
KV Cache per Token:    56.0 KiB
KV Cache per 4096 tok: 224.0 MiB
----------------------------------------------------------------
Available KV Pool:     10.43 GiB total (5.21 GiB / GPU)
Total KV Capacity:     195,208 tokens across all active requests
Max Concurrency (4096 tok static/worst):  47 requests
Max Concurrency (1024 tok PagedAttn):    190 requests
================================================================
@iriseye395 ➜ /workspaces/inference (main) $ 
```

VRAM capacity: Does the model + active users fit in the GPU's memory?

Memory bandwidth: How fast the GPU can stream model weights out of memory to produce each word.

KV cache: The temporary "conversation memory" stored per active user so the model does not re-read the whole chat on every word.

Batching: Serving several users at once so one memory read does work for everyone.


## Quantization:-
- It is the process of taking numerical information and storing it at a lower precision in order to save space or computation.
- Quantizing models(model compression)
- Most models store in FP16 or BF16
  for example take a 70B model with fp16 it would be 140GB
- so we need to shrink how much space each parameter takes up. But shouldn't loose accuracy(model performance)
- FP16 -> 2Bytes(for 70B 140GB)
- FP8, INT8 -> 1Byte(for 70B 70GB)
- INT4 -> 0.5Bytes(for 70B 35GB)
- As we reduce the precision of the weights,we reduce the memory footprint,but also the level of detail of information stored.
- for INT8 most models don't loose accuracy but for INT4 it will loose
- PTQ(Post Training Quantization)
- QAT(Quantization Aware Training)


## KV Cache and Paged Attention
Two phases in inference
- Prefill phase(compute bound)
- Decode phase(memory bound and uses kv cache)
- Q(Query), V(Value), K(key)
- In autoregressive generation generation works like this one token at a time so to generate 1000th token we need 999th key values and so onnn... instead of recomputing everytime we store them those are kv cache so that it will be compute only the latest one.
- Tradational systems store each request KV cache as a giant contiguous block(Internal and external fragmentations)
- Now paged attention does this instead of one contiguous block, it breaks KV cache into small fixed page sizes by default, 16 tokens each which can live any where inside GPU memory

## Tuning vLLM deployments
1. --gpu-memory-utilization(default 0.90)
2. --enable-prefix-caching
3. --enable-chunked-prefill

TODO:- have to look at the speclative-model(--speclative-model,--sepclative-model-ngram)