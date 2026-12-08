import argparse
import json
import urllib.request
from dataclasses import dataclass

GIB = 1024 ** 3
MIB = 1024 ** 2
KIB = 1024


@dataclass
class ModelArch:
    name: str
    params_b: float
    num_layers: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    hidden_size: int
    tie_embeddings: bool = False


PRESETS: dict[str, ModelArch] = {
    "qwen2.5-3b": ModelArch(
        name="Qwen/Qwen2.5-3B-Instruct",
        params_b=3.09,
        num_layers=36,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=151936,
        hidden_size=2048,
        tie_embeddings=True,
    ),
    "qwen2.5-7b": ModelArch(
        name="Qwen/Qwen2.5-7B-Instruct",
        params_b=7.61,
        num_layers=28,
        num_kv_heads=4,
        head_dim=128,
        vocab_size=152064,
        hidden_size=3584,
        tie_embeddings=False,
    ),
    "llama3.1-8b": ModelArch(
        name="meta-llama/Llama-3.1-8B-Instruct",
        params_b=8.03,
        num_layers=32,
        num_kv_heads=8,
        head_dim=128,
        vocab_size=128256,
        hidden_size=4096,
        tie_embeddings=False,
    ),
}

WEIGHT_BYTES_PER_PARAM = {
    "fp16": 2.0,
    "int8": 1.05,  # 1.0 byte + scale overhead
    "int4": 0.56,  # 0.5 byte + AWQ/GPTQ group scales & zero-points
}

KV_BYTES_PER_ELEM = {
    "fp16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
}


def load_from_hf(repo_id: str, params_b: float) -> ModelArch:
    url = f"https://huggingface.co/{repo_id}/resolve/main/config.json"
    req = urllib.request.Request(url, headers={"User-Agent": "vram-calc/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        cfg = json.loads(resp.read().decode("utf-8"))

    num_heads = cfg["num_attention_heads"]
    head_dim = cfg.get("head_dim") or (cfg["hidden_size"] // num_heads)
    return ModelArch(
        name=repo_id,
        params_b=params_b,
        num_layers=cfg["num_hidden_layers"],
        num_kv_heads=cfg.get("num_key_value_heads", num_heads),
        head_dim=head_dim,
        vocab_size=cfg["vocab_size"],
        hidden_size=cfg["hidden_size"],
        tie_embeddings=cfg.get("tie_word_embeddings", False),
    )


def estimate_weights_gib(model: ModelArch, quant: str) -> float:
    total_params = model.params_b * 1e9
    if quant == "fp16":
        return (total_params * WEIGHT_BYTES_PER_PARAM["fp16"]) / GIB

    # AWQ/GPTQ keep input embeddings and lm_head in FP16
    emb_tables = 1 if model.tie_embeddings else 2
    fp16_emb_params = emb_tables * model.vocab_size * model.hidden_size
    quant_params = max(total_params - fp16_emb_params, 0.0)

    total_bytes = (fp16_emb_params * 2.0) + (quant_params * WEIGHT_BYTES_PER_PARAM[quant])
    return total_bytes / GIB


def kv_bytes_per_token(model: ModelArch, kv_dtype: str) -> float:
    # 2 tensors (K and V) * layers * kv_heads * head_dim * bytes_per_element
    return 2 * model.num_layers * model.num_kv_heads * model.head_dim * KV_BYTES_PER_ELEM[kv_dtype]


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU VRAM & KV Cache Concurrency Calculator")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="qwen2.5-7b")
    parser.add_argument("--hf-repo", help="Optional Hugging Face repo ID to fetch config.json live")
    parser.add_argument("--params-b", type=float, help="Total parameters in billions (required with --hf-repo)")
    parser.add_argument("--quant", choices=list(WEIGHT_BYTES_PER_PARAM.keys()), default="int4")
    parser.add_argument("--kv-dtype", choices=list(KV_BYTES_PER_ELEM.keys()), default="fp16")
    parser.add_argument("--gpu-vram", type=float, default=15.0, help="Usable VRAM per GPU in GiB (T4 = 15.0)")
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel GPU count (Kaggle T4 x2 = 2)")
    parser.add_argument("--gpu-util", type=float, default=0.90, help="vLLM --gpu-memory-utilization")
    parser.add_argument("--overhead", type=float, default=1.2, help="Per-GPU CUDA/activation overhead in GiB")
    parser.add_argument("--max-model-len", type=int, default=4096, help="Configured max context window")
    parser.add_argument("--avg-seq-len", type=int, default=1024, help="Expected average prompt+output tokens")
    args = parser.parse_args()

    if args.hf_repo:
        if not args.params_b:
            parser.error("--params-b is required when using --hf-repo")
        model = load_from_hf(args.hf_repo, args.params_b)
    else:
        model = PRESETS[args.preset]

    total_weights_gib = estimate_weights_gib(model, args.quant)
    weights_per_gpu = total_weights_gib / args.tp
    budget_per_gpu = args.gpu_vram * args.gpu_util
    kv_pool_per_gpu = budget_per_gpu - weights_per_gpu - args.overhead
    total_kv_pool_gib = kv_pool_per_gpu * args.tp

    kv_per_tok_bytes = kv_bytes_per_token(model, args.kv_dtype)
    kv_per_max_seq_mib = (kv_per_tok_bytes * args.max_model_len) / MIB

    print("=" * 64)
    print(f"Model:                 {model.name} ({model.params_b}B)")
    print(f"Precision:             Weights={args.quant.upper()} | KV Cache={args.kv_dtype.upper()}")
    print(f"Hardware:              {args.tp}x {args.gpu_vram:.1f} GiB GPU (util={args.gpu_util:.0%})")
    print("-" * 64)
    print(f"Est. Model Weights:    {total_weights_gib:.2f} GiB total ({weights_per_gpu:.2f} GiB / GPU)")
    print(f"CUDA/Act Overhead:     {args.overhead:.2f} GiB / GPU")
    print(f"KV Cache per Token:    {kv_per_tok_bytes / KIB:.1f} KiB")
    print(f"KV Cache per {args.max_model_len} tok: {kv_per_max_seq_mib:.1f} MiB")

    if kv_pool_per_gpu <= 0:
        print("-" * 64)
        print(f"RESULT: OOM! Short by {abs(kv_pool_per_gpu):.2f} GiB/GPU. Try int4 or --tp 2.")
        print("=" * 64)
        return

    total_kv_tokens = int((total_kv_pool_gib * GIB) // kv_per_tok_bytes)
    max_conc_worst = total_kv_tokens // args.max_model_len
    max_conc_paged = total_kv_tokens // args.avg_seq_len

    print("-" * 64)
    print(f"Available KV Pool:     {total_kv_pool_gib:.2f} GiB total ({kv_pool_per_gpu:.2f} GiB / GPU)")
    print(f"Total KV Capacity:     {total_kv_tokens:,} tokens across all active requests")
    print(f"Max Concurrency ({args.max_model_len} tok static/worst):  {max_conc_worst} requests")
    print(f"Max Concurrency ({args.avg_seq_len} tok PagedAttn):    {max_conc_paged} requests")
    print("=" * 64)


if __name__ == "__main__":
    main()