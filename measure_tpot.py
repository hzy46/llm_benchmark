#!/usr/bin/env python3
import argparse
import statistics
import time

from openai import OpenAI

from measure_ttft import (
    DEFAULT_TARGETS,
    build_random_prompt_approx,
    build_random_prompt_with_tokenizer,
    build_safe_token_pool,
    load_tokenizer,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure TPOT for long generations against an OpenAI-compatible API."
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--api-key",
        default="EMPTY",
        help="API key passed to the OpenAI client.",
    )
    parser.add_argument(
        "--model",
        default="qwen3.5-122B",
        help="Model name sent to the API.",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer name or path. Defaults to --model.",
    )
    parser.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=DEFAULT_TARGETS,
        help="Target total prompt token counts.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of measured runs per target.",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Warmup runs per target, excluded from summary stats.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=7200,
        help="Request timeout in seconds.",
    )
    parser.add_argument(
        "--system-prompt",
        default="You are a helpful assistant.",
        help="System prompt used in each request.",
    )
    parser.add_argument(
        "--user-prefix",
        default="Read the following random context, then follow the generation instruction exactly: ",
        help="Prefix prepended before the long random prompt body.",
    )
    parser.add_argument(
        "--generation-instruction",
        default=(
            "\n\nNow output a very long answer consisting only of the token 'A' separated by single spaces. "
            "Keep going until you reach the token limit. Do not stop early."
        ),
        help="Instruction appended after the random prompt body.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4608,
        help="Maximum generated tokens. Use a value above 4096.",
    )
    parser.add_argument(
        "--approx-chars-per-token",
        type=float,
        default=4.0,
        help="Fallback estimate when tokenizer loading is unavailable.",
    )
    return parser.parse_args()


def build_case(args: argparse.Namespace, tokenizer, safe_token_pool, target: int):
    if tokenizer is not None:
        case = build_random_prompt_with_tokenizer(
            tokenizer=tokenizer,
            safe_token_pool=safe_token_pool,
            target_tokens=target,
            system_prompt=args.system_prompt,
            user_prefix=args.user_prefix,
        )
    else:
        case = build_random_prompt_approx(
            target_tokens=target,
            system_prompt=args.system_prompt,
            user_prefix=args.user_prefix,
            approx_chars_per_token=args.approx_chars_per_token,
        )
    case.user_text = case.user_text + args.generation_instruction
    return case


def measure_tpot_ms(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_text: str,
    max_tokens: int,
) -> tuple[float, int, str]:
    stream = client.chat.completions.create(
        model=model,
        stream=True,
        temperature=0,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": user_text}]},
        ],
        extra_body={"return_token_ids": True},
    )

    first_token_time = None
    end_time = None
    generated_tokens = 0
    finish_reason = None

    start = time.perf_counter()
    for chunk in stream:
        choice = chunk.choices[0] if chunk.choices else None
        if choice is None:
            continue
        token_ids = getattr(choice, "token_ids", None) or []
        if token_ids:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            generated_tokens += len(token_ids)
        if choice.finish_reason is not None:
            finish_reason = choice.finish_reason
            end_time = time.perf_counter()

    if first_token_time is None or end_time is None:
        raise RuntimeError("Failed to observe streamed token_ids for this request.")
    if generated_tokens < 2:
        raise RuntimeError(
            f"Need at least 2 generated tokens to compute TPOT, got {generated_tokens}."
        )

    decode_ms = (end_time - first_token_time) * 1000
    tpot_ms = decode_ms / (generated_tokens - 1)
    return tpot_ms, generated_tokens, finish_reason or "unknown"


def main() -> None:
    args = parse_args()
    tokenizer_name = args.tokenizer or args.model
    tokenizer = None
    safe_token_pool = None

    try:
        tokenizer = load_tokenizer(tokenizer_name)
        safe_token_pool = build_safe_token_pool(tokenizer)
    except Exception as exc:
        print(f"[warn] failed to load tokenizer '{tokenizer_name}': {exc}")
        print("[warn] falling back to approximate prompt sizing by character count")

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)
    results = []
    for target in args.targets:
        tpot_values = []
        actual_tokens = []
        generated_counts = []

        for warmup_idx in range(args.warmup_runs):
            case = build_case(args, tokenizer, safe_token_pool, target)
            tpot_ms, generated_tokens, finish_reason = measure_tpot_ms(
                client=client,
                model=args.model,
                system_prompt=case.system_prompt,
                user_text=case.user_text,
                max_tokens=args.max_tokens,
            )
            print(
                f"target={target:>6} actual={case.actual_tokens:>7} warmup={warmup_idx + 1:>2}/{args.warmup_runs} "
                f"generated={generated_tokens:>5} finish={finish_reason} tpot_ms={tpot_ms:.4f}"
            )

        for run_idx in range(args.repeats):
            case = build_case(args, tokenizer, safe_token_pool, target)
            tpot_ms, generated_tokens, finish_reason = measure_tpot_ms(
                client=client,
                model=args.model,
                system_prompt=case.system_prompt,
                user_text=case.user_text,
                max_tokens=args.max_tokens,
            )
            tpot_values.append(tpot_ms)
            actual_tokens.append(case.actual_tokens)
            generated_counts.append(generated_tokens)
            print(
                f"target={target:>6} actual={case.actual_tokens:>7} run={run_idx + 1:>2}/{args.repeats} "
                f"generated={generated_tokens:>5} finish={finish_reason} tpot_ms={tpot_ms:.4f}"
            )

        results.append(
            {
                "target_tokens": target,
                "mean_actual_tokens": statistics.mean(actual_tokens)
                if actual_tokens
                else -1,
                "mean_generated_tokens": statistics.mean(generated_counts)
                if generated_counts
                else -1,
                "mean_tpot_ms": statistics.mean(tpot_values),
            }
        )

    print("\nSummary")
    print("target_tokens\tmean_actual_tokens\tmean_generated_tokens\tmean_tpot_ms")
    for item in results:
        print(
            f"{item['target_tokens']}\t{item['mean_actual_tokens']:.0f}\t"
            f"{item['mean_generated_tokens']:.0f}\t{item['mean_tpot_ms']:.4f}"
        )


if __name__ == "__main__":
    main()
