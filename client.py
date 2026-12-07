import argparse
import asyncio
import time
from dataclasses import dataclass
from openai import AsyncOpenAI


@dataclass
class RunMetrics:
    ttft_s: float
    total_s: float
    decode_tps: float
    itl_ms: float
    prompt_tokens: int
    completion_tokens: int


async def stream_once(
    client: AsyncOpenAI,
    model: str,
    prompt: str,
    max_tokens: int,
    print_output: bool = False,
) -> RunMetrics:
    start = time.perf_counter()
    first_token_at: float | None = None
    chunks_seen = 0
    prompt_tokens = 0
    completion_tokens = 0

    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
        stream=True,
        stream_options={"include_usage": True},
    )

    async for chunk in stream:
        if chunk.choices:
            delta = chunk.choices[0].delta.content
            if delta:
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                chunks_seen += 1
                if print_output:
                    print(delta, end="", flush=True)

        # Check usage independently; Ollama's final chunk may keep choices non-empty
        if getattr(chunk, "usage", None):
            prompt_tokens = chunk.usage.prompt_tokens or 0
            completion_tokens = chunk.usage.completion_tokens or 0

    end = time.perf_counter()
    if print_output:
        print("\n")

    if completion_tokens == 0:
        completion_tokens = chunks_seen

    ttft = (first_token_at - start) if first_token_at else (end - start)
    total = end - start
    decode_window = max(end - (first_token_at or start), 1e-6)
    gen_steps = max(completion_tokens - 1, 1)

    decode_tps = gen_steps / decode_window if completion_tokens > 1 else completion_tokens / decode_window
    itl_ms = (decode_window / gen_steps) * 1000

    return RunMetrics(
        ttft_s=ttft,
        total_s=total,
        decode_tps=decode_tps,
        itl_ms=itl_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )


async def benchmark(args: argparse.Namespace) -> None:
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key)

    # Warm-up run: loads model weights into RAM before timing
    print(f"Warming up {args.model}...")
    await stream_once(client, args.model, "Say ok.", max_tokens=8, print_output=False)

    print(f"Running {args.concurrency} concurrent request(s)...")
    wall_start = time.perf_counter()
    tasks = [
        stream_once(
            client,
            args.model,
            args.prompt,
            args.max_tokens,
            print_output=(args.concurrency == 1),
        )
        for _ in range(args.concurrency)
    ]
    results = await asyncio.gather(*tasks)
    wall_total = time.perf_counter() - wall_start

    avg_ttft = sum(r.ttft_s for r in results) / len(results)
    avg_decode_tps = sum(r.decode_tps for r in results) / len(results)
    avg_itl_ms = sum(r.itl_ms for r in results) / len(results)
    total_out_tokens = sum(r.completion_tokens for r in results)
    system_tps = total_out_tokens / wall_total

    print("-" * 56)
    print(f"Model:             {args.model}")
    print(f"Concurrency:       {args.concurrency}")
    print(f"Avg TTFT:          {avg_ttft:.3f} s")
    print(f"Avg Decode Speed:  {avg_decode_tps:.2f} tok/s per user")
    print(f"Avg ITL (TPOT):    {avg_itl_ms:.1f} ms/tok")
    print(f"System Throughput: {system_tps:.2f} tok/s ({total_out_tokens} tokens in {wall_total:.2f} s)")
    print("-" * 56)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="ollama")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--prompt",
        default="Explain how HTTP keep-alive connections reduce latency in 150 words.",
    )
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=1)
    asyncio.run(benchmark(parser.parse_args()))