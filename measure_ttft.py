#!/usr/bin/env python3
import argparse
import json
import random
import re
import statistics
import time
from dataclasses import dataclass
from typing import Iterable

import requests

try:
    from transformers import AutoTokenizer
except ImportError:  # pragma: no cover
    AutoTokenizer = None


DEFAULT_TARGETS = [16 * 1024, 32 * 1024, 64 * 1024, 128 * 1024]
APPROX_CHUNK_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"


@dataclass
class PromptCase:
    target_tokens: int
    actual_tokens: int
    system_prompt: str
    user_text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure TTFT for long-prefill requests against an OpenAI-compatible API."
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000/v1/chat/completions",
        help="Chat completions endpoint URL.",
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
        help="Number of runs per target.",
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
        default=1800,
        help="HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--system-prompt",
        default="You are a helpful assistant.",
        help="System prompt used in each request.",
    )
    parser.add_argument(
        "--user-prefix",
        default="Repeat the following context exactly in your head and then answer with one short token: ",
        help="Prefix prepended before the long filler text.",
    )
    parser.add_argument(
        "--approx-chars-per-token",
        type=float,
        default=4.0,
        help="Fallback estimate when tokenizer loading is unavailable.",
    )
    return parser.parse_args()


def load_tokenizer(tokenizer_name: str):
    if AutoTokenizer is None:
        return None
    return AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)


def apply_chat_template(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def build_safe_token_pool(tokenizer) -> list[int]:
    special_ids = set(tokenizer.all_special_ids)
    safe_ids = []
    for token_id in range(tokenizer.vocab_size):
        if token_id in special_ids:
            continue
        piece = tokenizer.decode([token_id], skip_special_tokens=True)
        if not piece or not piece.strip():
            continue
        if not piece.isascii() or not piece.isprintable():
            continue
        if re.search(r"[A-Za-z0-9]", piece) is None:
            continue
        safe_ids.append(token_id)
    if not safe_ids:
        raise ValueError("Failed to build a safe random token pool from the tokenizer.")
    return safe_ids


def build_random_prompt_with_tokenizer(
    tokenizer,
    safe_token_pool: list[int],
    target_tokens: int,
    system_prompt: str,
    user_prefix: str,
) -> PromptCase:
    base_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prefix},
    ]
    overhead_tokens = count_tokens(
        tokenizer, apply_chat_template(tokenizer, base_messages)
    )
    if overhead_tokens >= target_tokens:
        raise ValueError(
            f"Target {target_tokens} is too small; chat template overhead is already {overhead_tokens}."
        )

    content_target = target_tokens - overhead_tokens
    current_ids = random.choices(safe_token_pool, k=content_target)

    # Decode/re-tokenize can drift slightly, so adjust around the target.
    for _ in range(24):
        filler_text = tokenizer.decode(current_ids, skip_special_tokens=True)
        final_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prefix + filler_text},
        ]
        prompt_text = apply_chat_template(tokenizer, final_messages)
        actual_tokens = count_tokens(tokenizer, prompt_text)
        delta = target_tokens - actual_tokens
        if delta == 0:
            return PromptCase(
                target_tokens=target_tokens,
                actual_tokens=actual_tokens,
                system_prompt=system_prompt,
                user_text=user_prefix + filler_text,
            )
        if delta > 0:
            current_ids.extend(random.choices(safe_token_pool, k=delta))
        else:
            current_ids = current_ids[:delta]

    filler_text = tokenizer.decode(current_ids, skip_special_tokens=True)
    final_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prefix + filler_text},
    ]
    prompt_text = apply_chat_template(tokenizer, final_messages)
    actual_tokens = count_tokens(tokenizer, prompt_text)
    return PromptCase(
        target_tokens=target_tokens,
        actual_tokens=actual_tokens,
        system_prompt=system_prompt,
        user_text=user_prefix + filler_text,
    )


def build_random_prompt_approx(
    target_tokens: int,
    system_prompt: str,
    user_prefix: str,
    approx_chars_per_token: float,
) -> PromptCase:
    approx_chars = max(1, int(target_tokens * approx_chars_per_token))
    chunks = []
    remaining = approx_chars
    while remaining > 0:
        chunk_len = min(32, remaining)
        chunks.append("".join(random.choices(APPROX_CHUNK_ALPHABET, k=chunk_len)))
        remaining -= chunk_len
    body = " ".join(chunks)
    return PromptCase(
        target_tokens=target_tokens,
        actual_tokens=-1,
        system_prompt=system_prompt,
        user_text=user_prefix + body,
    )


def extract_stream_text(delta: object) -> str:
    if isinstance(delta, str):
        return delta
    if isinstance(delta, list):
        parts = []
        for item in delta:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return ""


def iter_sse_payloads(response: requests.Response) -> Iterable[dict]:
    for raw_line in response.iter_lines(decode_unicode=True):
        if not raw_line or not raw_line.startswith("data:"):
            continue
        data = raw_line[5:].strip()
        if data == "[DONE]":
            break
        yield json.loads(data)


def measure_ttft_ms(
    url: str,
    model: str,
    system_prompt: str,
    user_text: str,
    timeout: int,
) -> float:
    payload = {
        "model": model,
        "stream": True,
        "max_tokens": 1,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": user_text}],
            },
        ],
    }

    start = time.perf_counter()
    with requests.post(url, json=payload, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        for item in iter_sse_payloads(response):
            choices = item.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if extract_stream_text(delta.get("content")) or extract_stream_text(
                delta.get("reasoning")
            ):
                return (time.perf_counter() - start) * 1000
            if choices[0].get("finish_reason") is not None:
                return (time.perf_counter() - start) * 1000
    raise RuntimeError("Stream ended before any token arrived.")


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

    results = []
    for target in args.targets:
        ttft_values = []
        actual_tokens = []
        for warmup_idx in range(args.warmup_runs):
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
            warmup_ttft_ms = measure_ttft_ms(
                url=args.url,
                model=args.model,
                system_prompt=case.system_prompt,
                user_text=case.user_text,
                timeout=args.timeout,
            )
            print(
                f"target={case.target_tokens:>6} actual={case.actual_tokens:>7} "
                f"warmup={warmup_idx + 1:>2}/{args.warmup_runs} ttft_ms={warmup_ttft_ms:.2f}"
            )

        for run_idx in range(args.repeats):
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
            ttft_ms = measure_ttft_ms(
                url=args.url,
                model=args.model,
                system_prompt=case.system_prompt,
                user_text=case.user_text,
                timeout=args.timeout,
            )
            ttft_values.append(ttft_ms)
            actual_tokens.append(case.actual_tokens)
            print(
                f"target={case.target_tokens:>6} actual={case.actual_tokens:>7} "
                f"run={run_idx + 1:>2}/{args.repeats} ttft_ms={ttft_ms:.2f}"
            )

        results.append(
            {
                "target_tokens": target,
                "mean_actual_tokens": statistics.mean(actual_tokens)
                if actual_tokens
                else -1,
                "runs_ms": ttft_values,
                "mean_ms": statistics.mean(ttft_values),
            }
        )

    print("\nSummary")
    print("target_tokens\tmean_actual_tokens\tmean_ttft_ms")
    for item in results:
        print(
            f"{item['target_tokens']}\t{item['mean_actual_tokens']:.0f}\t{item['mean_ms']:.2f}"
        )


if __name__ == "__main__":
    main()
