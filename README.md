<p align="center"><a href="https://argonautlabs.ai/"><img src="docs/branding/argonaut-labs.svg" width="112" alt="Argonaut Labs"></a></p>

> [!IMPORTANT]
> **New, 19 November 2026: Kimi K3.1 Pro at 5.52 tok/s on two RTX PRO 6000 (2 × 96 GB) with the Qwen drafter, 2.97 without.**  
> Get the engine: **[argonautlabsai/argodrive-ds4-kimi-k3.1](https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1)** · [two-card results](https://argonautlabs.ai/research/kimi-k31-single-gpu.html#two-cards) · [Mac results](https://argonautlabs.ai/research/kimi-k31-single-gpu.html#apple-silicon)
>
> One RTX PRO 6000 runs the same tests at 3.87 tok/s with the drafter and 2.04 without; a MacBook Pro M5 Max (128 GB)
> reaches 2.49 with the drafter, against this repository's 1.00. The drafter keeps the same tokens as plain decoding.
> This repository stays as the record of the September Kimi K3 work on deltafin.

# ARGODRIVE Deltafin

**TL;DR** — Kimi K3 (2.8T-parameter MoE, 1.45 TB of expert weights) running on one M5 Max MacBook Pro with 128 GB, experts streamed from four SSDs.
- **1.00 tok/s** steady decode over a 512-token answer; 1.13 over 128; 0.96 inclusive tok/s on the public 17-token prompt.
- **The honest limit:** a 512-token prompt takes ~6.3 minutes to its first token. Cause found (prefill re-reads each layer's experts 8×), fix planned, not built.
- **Useful findings:** one drive gives ≈52% of four-drive speed, two ≈73%, three ≈90% — the slowest of each layer's 16 reads sets the pace, not total bandwidth.
- Headline figures summarize repeat runs on fixed prompts. Per-run logs and placement manifests are in [`k3-public-bench/`](k3-public-bench/).
- Fork of [gavamedia/deltafin](https://github.com/gavamedia/deltafin) (MIT), who built the engine — see [`CREDITS.md`](CREDITS.md). Instruments: [ARGODRIVE](https://github.com/argonautlabsai/argodrive).

## Try ARGODRIVE and share your results

Help us find out how these results transfer to other machines. We are looking
for the first **five independent successful installations** and **three
reproduced benchmark comparisons**. These are goals, not counts of completed reports.

1. **Install this fork:** follow [New Installation](#1-new-installation) below.
   Check the [requirements](docs/REQUIREMENTS.md) before downloading model weights.
2. **Measure your setup:** use the [benchmark guide](k3-public-bench/README.md).
   Its four-drive configuration is a reference recipe; adapt the model paths
   and placement to your hardware before running it. Installing the fork alone
   does not recreate that layout.
3. **Share what happened:** copy the [hardware and results template](docs/COMMUNITY_RESULTS.md)
   into a new [Discussion](https://github.com/argonautlabsai/deltafin/discussions).
   Successful installs, slower results and setup failures are all useful.

The [ARGODRIVE dashboard and measurement tools](https://github.com/argonautlabsai/argodrive)
help inspect drive activity and saved runs. They currently require local setup;
a packaged Mac app is not available yet. Keep diagnostic runs separate from
timed comparisons and record whether monitoring was enabled.

---

## ARGODRIVE Deltafin benchmarks — M5 Max, 128 GB, experts streamed from four SSDs

Measured 2026-09-08 with this fork's configuration of record
([`k3-public-bench/env.sh`](k3-public-bench/env.sh)). Standard-length values are
medians of two runs per setting. The public 17-token prompt was measured on
2026-09-06 over three runs. Per-run logs are in
[`k3-public-bench/results/`](k3-public-bench/results/).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/argonautlabsai/deltafin/main/k3-public-bench/results/charts/hero-dark.svg">
  <img src="https://raw.githubusercontent.com/argonautlabsai/deltafin/main/k3-public-bench/results/charts/hero.svg" alt="1.00 tok/s steady over 512 tokens; 1.13 over 128; 0.96 on the public prompt; 6.3 min to first token on a 512-token prompt">
</picture>

| | drafter off | drafter on |
|---|---:|---:|
| **Steady decode**, 512-token answer (tok/s) | 0.92 | **1.00** |
| **Steady decode**, 128-token answer (tok/s) | 0.93 | **1.13** |
| **Public 17-token prompt** ([upstream #15](https://github.com/gavamedia/deltafin/issues/15)), median inclusive tok/s | — | **0.96** |
| **Time to first token**, 512-token prompt | 6.3 min | 6.3 min |

Steady decode starts after the first token. Inclusive throughput uses the
engine clock from run start. The standard-length rates and four-decimal values are in
[`results/RESULTS-2026-09-08-standard-lengths.md`](k3-public-bench/results/RESULTS-2026-09-08-standard-lengths.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/argonautlabsai/deltafin/main/k3-public-bench/results/charts/drive-ladder-dark.svg">
  <img src="https://raw.githubusercontent.com/argonautlabsai/deltafin/main/k3-public-bench/results/charts/drive-ladder.svg" alt="Decode speed by number of drives: one drive about 52%, two about 73%, three about 90% of four-drive speed">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/argonautlabsai/deltafin/main/k3-public-bench/results/charts/drives-live-dark.svg">
  <img src="https://raw.githubusercontent.com/argonautlabsai/deltafin/main/k3-public-bench/results/charts/drives-live.svg" alt="Animated replay of the four drives' read throughput during the 200-token record arm">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/argonautlabsai/deltafin/main/k3-public-bench/results/charts/drive-draw-dark.svg">
  <img src="https://raw.githubusercontent.com/argonautlabsai/deltafin/main/k3-public-bench/results/charts/drive-draw.svg" alt="Per-drive draw under the engine vs standalone ceiling">
</picture>

Drive-count ladder on the same prompts: one drive ≈52% of the four-drive
speed, two full mirrors ≈73%, three ≈90% ([`results/SCALING.md`](k3-public-bench/results/SCALING.md)).
Why prefill is slow and what fixes it: [`results/PREFILL.md`](k3-public-bench/results/PREFILL.md).
Definitions, identity scope and precision statement: [`k3-public-bench/README.md`](k3-public-bench/README.md).

---

<div align="center">

```
	____       _ _         __ _
	|  _ \  ___| | |_ __ _ / _(_)_ __
	| | | |/ _ \ | __/ _` | |_| | '_ \
	| |_| |  __/ | || (_| |  _| | | | |
	|____/ \___|_|\__\__,_|_| |_|_| |_|
```

## Run the *full, never-pruned*, 2.8-trillion-parameter [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3) on consumer hardware, as "fast" as possible

</div>

Deltafin is a single native binary that runs full Kimi K3. Nothing pruned. Nothing skipped. K3 decides every token.

All 16 experts, every single token. No shortcuts, no "close enough." It's exactly what Moonshot shipped.

The quality rule is simple: **K3 itself decides every token**, and nobody else. Small draft models are allowed to guess ahead (that's where much of the speed comes from), but K3 checks every guess, and nothing reaches you without its official sign-off.

<details>
<summary><b>Upstream's own benchmarks on an M1 Max laptop</b> (gavamedia/deltafin, unchanged — not this fork's numbers; the fork's results are at the top of this page)</summary>

* 0.2901 token/s (3.447 s/token) — 1.9% higher throughput than last update

Upstream's historical M1 benchmarks:

* 0.2847 token/s (August 2, 2026) — 7.0% higher throughput
* 0.2660 token/s (July 30, 2026) — 102.9% higher throughput
* 0.1311 token/s (July 28, 2026) — 829.8% higher throughput
* 0.0141 token/s (July 27, 2026)

</details>

<div align="center">

![model](https://img.shields.io/badge/model-Kimi_K3_·_2.8T_MoE-blueviolet)
![platforms](https://img.shields.io/badge/platforms-macOS_arm64_·_Linux_x86--64%2Faarch64-informational)
![accelerators](https://img.shields.io/badge/accelerators-MPS%2FMetal_·_CUDA_·_CPU-9cf)
![experts](https://img.shields.io/badge/routing-all_16_experts-teal)
![runtime](https://img.shields.io/badge/runtime-one_compiled_binary-brightgreen)
![license](https://img.shields.io/badge/license-MIT-blue)

</div>

---

## Mission Statement

**Pure raw uncut K3 quality, as fast as possible.** Speed must *never come from reducing model quality*. Deltafin keeps all 16 routed experts and the full K3 target as the sole authority for every single token.

Our goal is to squeeze out every last drop of efficiency possible when running a huge model like K3, with all options on the table... *except for reducing quality*.

---

## But Why?!?
Deltafin is not a product pitch. It is an experiment in how far consumer hardware can be pushed, and what we can learn by attempting something so challenging.

Kimi K3 targets infrastructure on the scale of 16 nodes and roughly 4.8 TB of aggregate VRAM. That means the full 2.8T parameters and the 1M-token context window, with the expert bank never pruned. On any home setup, this is an extreme constraint. Every 1% improvement is very hard-won. But each gain can teach something.

**Research and exploration is the point.** *That* is our mission. Not everything has to be a "minimum viable product" to impress venture capitalists. If Deltafin helps make frontier models usable on a $15,000 home setup, instead of a [$2,000,000 infrastructure](https://www.thundercompute.com/blog/nvidia-h200-pricing) like Kimi recommends, we believe that is worthwhile progress on our self-hosted AI journey. Plus everything learned along the way could even benefit other projects in unexpected ways.

> “We choose to run the full 2.8-trillion-parameter model locally, and do the other things, not because they are easy, but because they are hard.”
> — John F. Kennedy probably

Other projects appear to run full K3, somehow faster. But look closer: they've re-encoded K3's expert bank down to ~3 bits. Clever engineering toward a different goal: the smallest K3 that fits and is "close enough." Those weights are no longer the ones Moonshot released, and nobody, including them, has measured what those compromises cost.

Deltafin is the other experiment: every expert byte exactly as Moonshot shipped it, made as fast as physics allows.

---

## 1. New Installation

The commands below install **the ARGODRIVE fork** containing the storage work
and benchmark package described above. The original engine is maintained at
[gavamedia/deltafin](https://github.com/gavamedia/deltafin); see
[credits](CREDITS.md) for attribution.

Deltafin installs almost everything it needs. See [Requirements](docs/REQUIREMENTS.md) if you're missing anything.

```bash
# 1. Get it
git clone https://github.com/argonautlabsai/deltafin.git
cd deltafin

# 2. Build it
cargo build --locked --release

# 3. Download the FULL 1.7 TB K3 model to disk (optional, but fastest)
./target/release/deltafin setup --full
```

Or, if you don't have enough disk space:
```bash
# 3. Stream K3 as you use it (slower, but 215 GB to start) 
./target/release/deltafin setup --stream
```

`setup --stream` installs the resident model and fetches exact experts on-demand only, initially running far more slowly when routes have no local cache yet. As you build up your cache over time, this can be a way to save space, storing only the parts of the model you use, running entirely off cache on disk.

#### Default DSpark (and optional Qwen)

The normal setup includes [Inferact's Kimi-K3-DSpark](https://huggingface.co/Inferact/Kimi-K3-DSpark). It takes **6.635 GiB on disk** and approximately **4.49 GiB** when admitted at runtime. Deltafin avoids materializing DSpark's redundant copy of K3's embedding. Chat and server requests use DSpark automatically when beneficial; any failures, insufficient headroom, or bad live economics simply leaves full K3 running by itself.

Qwen is a separate add-on for faster raw text continuation:

```bash
# 4. Optionally install qwen later
./target/release/deltafin setup-qwen
```

Qwen speeds up raw completion only: the small models guess what comes next, K3 checks the guess, and you get identical output in less time. That helps code autocomplete and other `/v1/completions` traffic, plus `deltafin run --prompt ...` — one measured 17-token completion ran **2.7× faster** with the same output IDs.

This adds **4.337 GiB** on disk, and because Qwen will *not* improve chat speed, we make it an optional add-on. You can add it to a fresh install with `deltafin setup --full --include-qwen`, or add it later with the command above.

## 2. Upgrading

From the Deltafin folder:

```bash
./target/release/deltafin upgrade
```

`upgrade` gets what you need, and rebuilds the binary. Models, converted weights, and caches are left alone. It never re-runs setup or re-downloads K3.

---
#### NOTE: Upgrading from our old python version? Inspect it first: 

```bash
git status --short

# ⬆️ Continue only when that returns nothing

git pull --ff-only
cargo build --locked --release
./target/release/deltafin upgrade
```

Continue only when `git status --short` is empty. If it lists files, preserve or commit that work yourself, rather than allowing an upgrade procedure to guess. Existing model data remains in the same repository-root directories.

---

`upgrade` needs a clean, non-diverged branch, and it remembers how the binary was built, so an NVIDIA/CUDA build stays a CUDA build rather than quietly falling back to CPU. Anything unexpected safely stops the upgrade.

`upgrade` ignores build environment variables — it reuses whatever the binary was already built with. So to switch configuration (CPU to CUDA, say, or a moved LibTorch tree), run `cargo build --locked --release` yourself once with the new variables set; see [Requirements](docs/REQUIREMENTS.md). That becomes the recorded setup, and later upgrades keep it.

## 3. Use from the command line

```bash
# Chat: apply K3's audited chat template and stop at the model's end marker.
./target/release/deltafin run --chat \
  --prompt "What are the three largest moons of Saturn?"

# Raw continuation: cap output because raw text has no chat end boundary.
./target/release/deltafin run \
  --prompt "The capital of France is" --max-new 17

# Add cumulative throughput and native transaction statistics.
./target/release/deltafin run \
  --prompt "The largest planet in our solar system is" --max-new 17 --stats
```

Without `--stats`, generated text streams normally instead of printing one diagnostic line per token. `--max-new N` limits new tokens; it does not alter the prompt or context. Chat output stops at K3's control boundary, while raw completion should normally use a bound.

Long conversations are far slower than short completions — prefill and cache grow with history, and startup prints the actual usable context bound.

## 4. Use through an OpenAI-compatible server

```bash
./target/release/deltafin serve --host 127.0.0.1 --port 8000
```

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deltafin-kimi-k3","stream":true,"messages":[{"role":"user","content":"Hello!"}]}'
```

The native server implements `/v1/chat/completions`, `/v1/completions` and `/v1/models`, including server-sent-event streaming. Point an OpenAI-compatible client at `http://127.0.0.1:8000/v1` and use any non-empty local API key expected by that client.

The server implements a deliberately small, strictly-checked subset of the OpenAI API — text-only, one generation at a time, always greedy and reproducible — and refuses anything it cannot honor exactly with a normal OpenAI-shaped error instead of silently ignoring it. Growing chats automatically benefit from exact conversation-state reuse, draft-verified DSpark speedups and an exact-response memo; every accepted field, refusal rule and caching detail is in [the server reference](docs/SERVER.md).

The default server response ceiling is one million tokens. Lower it with `--max-tokens N` when integrating clients, and raise client timeouts because full K3 responses are slow. Request JSON is bounded by `--max-request-bytes` (128 MiB by default). Keep the server on loopback unless you add your own authentication and network boundary.

---

## Documentation

- [How the native runtime works](docs/NATIVE-RUNTIME.md) — the one-binary in-process design: Rust core, C-ABI providers, router tracing, expert prefetch and native tokenization.
- [OpenAI-compatible server reference](docs/SERVER.md) — exactly which API fields are accepted or refused, the automatic chat speedups, and the exact-response memo.
- [Health checks](docs/HEALTH-CHECKS.md) — read-only, network-free auditors that verify the runtime and each installed component after an install, upgrade or problem.
- [Native storage preparation](docs/STORAGE.md) — the default row-int8 resident spine that setup prepares for you, selecting the original BF16 explicitly, packing either into contiguous DFSP files, and lossless scale4 expert sidecars.
- [Performance reference](docs/PERFORMANCE.md) — how to reproduce measurements with the benchmark harness, and the established M1 Max reference results.
- [Configuration](docs/CONFIGURATION.md) — the few flags and environment variables that matter, and the quality guard behind them.
- [Supported platforms](docs/PLATFORMS.md) — what each host class runs (MPS/Metal, CUDA, native CPU) and the evidence status per platform.
- [Development reference material](docs/DEVELOPMENT-REFERENCE.md) — why historical `tools/*.py` files remain in the tree as frozen reference material the native runtime never executes.

## Credits

Deltafin exists because other people published amazing work:

- [Moonshot AI](https://huggingface.co/moonshotai/Kimi-K3) released K3's weights, architecture and readable model semantics.
- [Inferact](https://huggingface.co/Inferact/Kimi-K3-DSpark) released the unchanged K3-specific DSpark checkpoint; [TorchSpec](https://github.com/lightseekorg/TorchSpec) documents its training framework, and the [vLLM team](https://vllm.ai/blog/2026-07-27-k3) published K3 integration and recurrent/attention cache research. Deltafin's native runtime, verifier, scheduling and state transactions are its own.
- [GigaToken](https://github.com/marcelroed/gigatoken), by [Marcel Rød](https://github.com/marcelroed), inspired Deltafin's automatic stable-order parallel tokenization path for large server histories.
- [Maurice Brown (`trumb`)](https://github.com/trumb) contributed Linux, aarch64, x86 SIMD and NVIDIA findings plus DGX Spark measurements in [pull request #2](https://github.com/gavamedia/deltafin/pull/2). Deltafin retained those findings behind reviewed capability and ABI gates.
- [colibri](https://github.com/JustVugg/colibri) demonstrated aggressive MoE streaming and router-lookahead ideas. [ds4 / DwarfStar](https://github.com/antirez/ds4) provided especially clear prior art for exact expert streaming, cache ownership and correctness-first measurement.
- [Qwen](https://huggingface.co/Qwen/Qwen3-1.7B-Base) supplies the optional 0.6B/1.7B proposal-only raw-completion models.
- [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), [PyTorch](https://github.com/pytorch/pytorch), [llama.cpp/ggml](https://github.com/ggml-org/llama.cpp), [tiktoken](https://github.com/openai/tiktoken) and the broader local-model community supplied essential semantics and prior art.

Exact provenance and distribution boundaries are recorded in [Third-party provenance and notices](docs/THIRD_PARTY_NOTICES.md).

## License

Deltafin's tracked project code is [MIT](LICENSE). Kimi K3 weights, the DSpark checkpoint, optional Qwen checkpoints and all other third-party material retain their upstream terms. Deltafin is an independent project with no affiliation to Moonshot AI.


## Related research: Kimi 3.1 on one GPU

For Kimi K3.1 Pro on Linux and NVIDIA CUDA, see the separate [Argodrive DS4 Kimi K3.1 engine](https://github.com/argonautlabsai/argodrive-ds4-kimi-k3.1) and its [single-GPU setup and benchmark guide](https://argonautlabs.ai/research/kimi-k31-single-gpu.html). It was tested on one 96 GB RTX PRO 6000 Blackwell with experts streamed from NVMe. Its hardware, model version and benchmark conditions differ from the results in this repository.
