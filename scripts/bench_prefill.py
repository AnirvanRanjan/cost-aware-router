#!/usr/bin/env python3
"""Measure Qwen's prompt-processing (prefill) speed on this Mac, for cost model M2. Mac only.

    python3 scripts/bench_prefill.py            # 60 real test prompts, ~2 minutes

Uses the real benchmark prompts with the same chat template as serving (thinking off), generates
1 token per prompt, and reads mlx-lm's own prompt tokens/sec. Prints the median, plus the median
total seconds per prompt. Writes notes/prefill_<machine>.json. Run on the M2 for the paper's number
(configs/models.yaml: hardware prefill_tokens_per_sec); an M1 number is still useful as a check.
"""
from __future__ import annotations

import json, platform, statistics, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
from router.generate import GenParams, build_prompt, load_client  # noqa: E402


def chip() -> str:
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return platform.machine()


def main() -> None:
    from mlx_lm import stream_generate

    corpus = pd.read_parquet("artifacts/trackb/corpus.parquet")
    test = corpus[corpus.split == "test"]
    # 15 per source, fixed seed, so every machine times the same prompts
    sample = test.loc[[i for _, g in test.groupby("source")
                       for i in g.sample(15, random_state=0).index]]
    client = load_client("qwen3.5-4b")
    model, tok = client._load()
    params = GenParams(max_tokens=1, temperature=0.0)
    # warm-up (first call compiles kernels)
    for _ in stream_generate(model, tok, client.format("Hello", params), max_tokens=1):
        pass
    rows = []
    for i, r in enumerate(sample.itertuples(), 1):
        text = client.format(build_prompt(r.source, r.prompt), params)
        t0 = time.perf_counter(); last = None
        for last in stream_generate(model, tok, text, max_tokens=1):
            pass
        rows.append({"source": r.source, "prompt_tokens": int(last.prompt_tokens),
                     "prompt_tps": float(last.prompt_tps), "seconds": time.perf_counter() - t0})
        print(f"  {i}/{len(sample)}  {r.source:14s} {last.prompt_tokens:4d} tok  {last.prompt_tps:7.1f} tok/s", flush=True)
    med = statistics.median(x["prompt_tps"] for x in rows)
    out = {"chip": chip(), "n": len(rows), "median_prompt_tps": med,
           "median_prompt_tokens": statistics.median(x["prompt_tokens"] for x in rows),
           "median_seconds_per_prompt": statistics.median(x["seconds"] for x in rows), "rows": rows}
    Path("notes").mkdir(exist_ok=True)
    name = "m2" if "M2" in out["chip"] else ("m1" if "M1" in out["chip"] else platform.node())
    path = Path(f"notes/prefill_{name}.json"); path.write_text(json.dumps(out, indent=1))
    print(f"\n{out['chip']}: median prefill {med:.0f} tokens/s over {len(rows)} prompts "
          f"(median {out['median_prompt_tokens']:.0f} prompt tokens) -> {path}")


if __name__ == "__main__":
    main()
