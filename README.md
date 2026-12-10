# Flare on V100 (SM70)

## What We Cannot Say

- `certifies_zero_unknowns: false`. Nothing in this repository certifies absence of silent numerical bugs, unmeasured regressions, or unknown failure modes.
- **Fork boundary and upstream work:** `Atlas3DSS/flare-local-inference` (default branch `atlas/sm70-public`, HEAD `ca9ef61ba6`, 2026-10-25) is an Apache-2.0 fork of `NVIDIA/hyperflare-inference` (formerly `NVIDIA/flare-local-inference`), diverged by 104 commits ahead and 953 behind `NVIDIA/hyperflare-inference:main` from squashed base `e7b8c01` (2026-10-20). Upstream runtime code, `LICENSE`, `NOTICE`, and [README-UPSTREAM.md](README-UPSTREAM.md) are NVIDIA Corporation and Flare community work, not Atlas original work. Atlas did **not** audit or reproduce upstream SM120/SM121 benchmarks, other model recipes, FP8 KV caches, multi-host serving, or Windows builds; Atlas forked and patched only the SM70 (Tesla V100 32 GB) path, opt-in scheduling/restore flags, single-V100 reference-gate skip plumbing, and experimental steering/activation capture. Shared edits to `qwen38_dense` and the Helios scheduler were never validated on SM120/SM121, and upstream `helios/tests/deepseek_requests.rs` is inherited broken under `--features runtime-package,server`.
- **HEAD vs. benchmarked artifacts:** All throughput, latency, KL, and multi-card measurements below bind to 2026-10-24 package `f21b9abb` (`4acbecf0`) and server binary `48b69ed4` (`4528c220`), not HEAD `ca9ef61ba6`. The three 2026-10-25 steering/activation-capture commits (`0b041f28a4`, `c49a503472`, `ca9ef61ba6`) modify `helios/src/`, `ignition/`, `tools/prepare_replay.py`, and `tools/validate_candidate.py`; neither full export gates nor native serving benchmarks were re-run at HEAD.
- **Quickstart vs. benchmarked flags:** Quickstart step 7 passes `--mtp-draft-tokens 3`, `--prefix-cache-memory 16G`, and leaves `--kv-cache-limit` at default `memory`, whereas all benchmark tables used `--mtp-draft-tokens 4`, `--prefix-cache-memory 8G`, and `--kv-cache-limit concurrency`. Those Quickstart settings, `--scheduler-policy agent`, `--mtp-pipeline`, and the host disk prefix tier were not measured ([docs/sm70/LIMITATIONS.md](docs/sm70/LIMITATIONS.md)).
- **Scope, hardware, and runtime limits:** Only `nvidia/Qwen3.8-27B-NVFP4` (`482ca0f3832238542f8f5295dde86b5f22711d80`) at TP1, `<= 4` concurrent requests, and `<= 32,768` tokens/request was run on Linux Tesla V100 PCIe 32 GB (R580 driver, CUDA 12.9). Export gates test retained CUDA graphs rather than native Rust serving; real coding-agent traces were not measured on `f21b9abb`/`48b69ed4`; package `f21b9abb` was not kernel-profiled; node-level `nsys --cuda-graph-trace=node` failed 3/3 times on the prior package with CUDA error 719 (`unspecified launch failure`) from an unestablished cause. Four simultaneous 32,768-token contexts exceed the 124,928-token KV pool and were not measured; KV-pressure preemption is not output-exact (greedy continuations diverged 5–31 tokens after resume); packages built with `--skip-reference-gates` have unmeasured FP32 KL/top-1 agreement.
- **Steering and review coverage:** Experimental request steering ([STEERING.md](STEERING.md)) has CPU tests, six-card component/calibration checks, and a retained-graph smoke check only; it does not carry production export qualification, native serving/cache ownership verification, speculative-execution validation, steering overhead measurements, or behavioral persona validation. `git log` does not show independent review trailers for every fork commit (12 of 104 commits ahead of upstream carry neither `Reviewed-By:` nor `Design-Signed-Off-By:`).

## What We Can Falsify

- **Export-gate and cross-GPU rebuild identity (`4acbecf0` / `f21b9abb`):** Package `f21b9abb` (512-token prefill chunks) passed 47/47 strict graph-replay checks, long-sequence, commit-capacity, consumer, component, accuracy, and tau gates and matched prior-package goldens across two independent V100 builds ([gate-summary.json](docs/sm70/receipts/g128/gate-summary.json)).
  - **Kill condition:** Running `tools/prepare_replay.sh` at `4acbecf0` with SHA-256-verified FP32 references (`tools/fetch_references.sh`, dataset revision `87891393`) fails any of the 47 strict checks or changes `accuracy.safetensors` / `tau.json` identity.
  - **Status:** `not yet falsified` (for `4acbecf0`; `untested` at HEAD `ca9ef61ba6`).
- **Single-V100 serving speed and FP32 KL (`f21b9abb` / `48b69ed4`):** Under `--memory-limit 31G --kv-cache-limit concurrency --max-concurrency 4 --mtp-draft-tokens 4 --no-mtp-adaptive-verification --prefix-cache-memory 8G`, receipts in `docs/sm70/receipts/g128/` and `docs/sm70/receipts/engines/` record 83.2 tok/s (1 agent) and 64.9 tok/s/agent (4 agents) short-prompt decode, 35.46 s 1-request TTFT at 30,720 tokens (866 tok/s), and 0.0011 mean FP32 KL (previous-tree capture; 0.0012 export accuracy gate).
  - **Kill condition:** Re-running `tools/benchmark_prefill.py`, `tools/native.py`, and `tools/accuracy.py` on `f21b9abb` / `48b69ed4` with identical flags and public prompts fails `--verify-weights` or materially violates the recorded throughput, TTFT, or KL receipts.
  - **Status:** `not yet falsified` (for `f21b9abb` / `48b69ed4` under benchmarked flags; `untested` under Quickstart step 7 flags and `untested` at HEAD `ca9ef61ba6`).
- **Multi-card independent-server scaling (`N = 2..6` V100s):** Running 2–6 independent single-card `flare run` servers (4 agents/card, short prompts, `f21b9abb` / `48b69ed4`) recorded 284.2, 430.0, 571.1, 726.6, and 867.5 aggregate end-to-end tok/s and 61.7–63.9 tok/s/agent ([docs/sm70/receipts/multicard/](docs/sm70/receipts/multicard/)).
  - **Kill condition:** Repeating the `N = 2..6` short-prompt benchmark on isolated V100 processes fails near-linear aggregate scaling (~143 tok/s per added card) or drops per-agent decode materially below the recorded band.
  - **Status:** `not yet falsified`.
- **Prior universal independent-review claim (`git log` at `ca9ef61ba6`):** The previous live README claimed *"Every change in this fork was reviewed by someone other than its author; see `git log`."*
  - **Kill condition:** Any commit on `atlas/sm70-public` ahead of `NVIDIA/hyperflare-inference:main` lacks an independent review record in `git log`.
  - **Status:** `falsified` — across 104 commits ahead of upstream at `ca9ef61ba6`, 88 carry `Design-Signed-Off-By:`, 4 carry `Reviewed-By:`, and 12 carry neither (`88a888aa49`..`8fdc604bf5` plus `0b041f28a4`, `c49a503472`, `ca9ef61ba6`). Corrected in `## Reviews` below.
- **Native serving qualification of HEAD steering and activation capture (`ca9ef61ba6`):** Request-owned neuron steering (`--steering-max-sites 64`) and selected-neuron capture pass full export gates and preserve unsteered throughput, cache isolation, and MTP behavior in native serving.
  - **Kill condition:** Full export-gate preparation (`tools/prepare_replay.sh --steering-max-sites 64`), neutral-vs-baseline logit checks, or native MTP serving benchmarks fail or regress throughput beyond documented unsteered bounds.
  - **Status:** `untested`.
- **SM120/SM121 compatibility of shared fork edits:** Fork modifications to `qwen38_dense` and the Helios scheduler preserve upstream SM120/SM121 build, tests, and serving behavior.
  - **Kill condition:** Running upstream SM120/SM121 build, test, and serving suites on `atlas/sm70-public` shows any regression relative to base `e7b8c01`.
  - **Status:** `untested`.

## What We Cannot Falsify

The following are chosen human engineering, scope, and governance commitments; they carry zero evidential weight inside any formal check, export gate, or empirical benchmark verdict:

- **Licensing and attribution layout:** Distributing the fork under Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)), preserving upstream NVIDIA documentation verbatim in [README-UPSTREAM.md](README-UPSTREAM.md), and using `README.md` as the V100 landing page.
- **No-added-quantization policy:** Declining post-checkpoint weight or KV quantization (keeping NVFP4 weights and BF16 KV instead of FP8 KV or lower-bit formats) and prioritizing FP32 logit proximity over higher concurrency or larger context capacity.
- **Fork-only SM70 scope:** Scoping this branch to one TP1 checkpoint (`qwen3.8-27b`, `<= 4` concurrent requests, `<= 32,768` tokens) outside upstream rather than adding cross-architecture portability layers (`docs/design-review.md`, principle 4) or submitting upstream pull requests.
- **Default-off opt-in knobs and explicit non-qualification:** Keeping `--prefill-srpt`, its refinement flags, `--prefix-cache-restore-wait`, and steering disabled by default because each trades one latency/throughput failure mode for another, and stamping `--skip-reference-gates` builds as explicitly unqualified.
- **Fork governance policy:** Replacing upstream's ban on Claude-authored GPU kernels (`docs/design-review.md`, principle 14) with a fork-local review rule (`fd5109b`) and removing upstream `SECURITY.md` (`84e1ed23ec`) in favor of fork-scoped issue reporting.

---

This lets you run the Qwen3.8-27B model on one 32 GB Tesla V100: about
83 tokens per second for one user, or about 65 per user for four users at
once, with contexts of up to 32,768 tokens. It is meant for people who have
V100 cards and want a current 27B coding model running locally. It is an
Apache-2.0 fork of [NVIDIA Flare](https://github.com/NVIDIA/flare-local-inference)
that adds a V100 path and native request steering with offline activation observations. The upstream README is kept as
[README-UPSTREAM.md](README-UPSTREAM.md).

An experimental [native steering and activation-capture interface](STEERING.md)
is also available for this checkpoint. It supports signed edits at the actual
MLP neuron input, output-column comparisons, and residual directions, with
request-local buffers and cache isolation. [Character Creation](https://github.com/Atlas3DSS/Character-Creation)
provides the persona explorer, calibration, Big Five experiments and sweep tools.
These controls are opt-in and require a newly prepared package; the performance
measurements below describe the original unsteered release.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/sm70/img/comparison-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/sm70/img/comparison-light.svg">
  <img alt="Same model, same card: Qwen3.8-27B on one Tesla V100 PCIe 32 GB. Decode speed per user: with one user, this port with MTP speculation 83.2 tokens per second, llama.cpp Q4_K_M with the checkpoint's MTP head 64.6, this port without speculation 30.9, llama.cpp without speculation 33.2; with four users at once, 64.9, 31.8, 28.3 and 20.5 per user. First token for a 30,720-token prompt: this port 35.5 s, llama.cpp 49.3 s. Four such prompts at once: llama.cpp first tokens at 60, 108, 157 and 200 s; this port all four at 140 to 142 s by default, or 36, 72, 108 and 145 s with --prefill-srpt. Mean KL from a full-precision run of the same checkpoint: this port 0.0011, llama.cpp Q8_0 0.0013, llama.cpp Q4_K_M 0.0088. vLLM family, greedy, no speculation: the 1Cat-vLLM fork with the same NVFP4 file 29.3 and 27.9 tokens per second and a 32.9 s first token; official vLLM 0.18.0 with a GPTQ-Int4 checkpoint 39.9 and 30.7, a 191.2 s first token and mean KL 0.0383. Official vLLM 0.32.0 and SGLang 0.5.22 cannot serve this checkpoint on a V100. Several cards, independent single-card servers with four agents each, aggregate output tokens per second end to end on short prompts: 2 cards 284.2, 3 cards 430.0, 4 cards 571.1, 5 cards 726.6, 6 cards 867.5, with 61.7 to 63.9 tokens per second per agent against 64.9 on one card; 1Cat-vLLM with tensor parallelism over four PCIe cards and four users: 203.4." src="docs/sm70/img/comparison-light.svg">
</picture>

The same checkpoint on the same card against llama.cpp and the vLLM family, with and without
speculation; official vLLM 0.32.0 and SGLang 0.5.22 cannot serve it on a V100 today. Methods,
dates and caveats are in [WHY-NOT-LOW-BIT.md](docs/sm70/WHY-NOT-LOW-BIT.md#same-model-on-llamacpp).
The last panel covers two to six cards: independent single-card servers add about 143 tokens per
second each end to end ([BENCHMARKS-SM70.md](BENCHMARKS-SM70.md#several-cards-independent-servers-2-to-6-v100s)),
set beside 1Cat-vLLM's tensor-parallel four-card run, which is a different design.

## Before you start

- One Tesla V100 32 GB card.
- An NVIDIA driver that still supports Volta (the R580 branch is the last
  one) and CUDA 12.9. CUDA 13 cannot build for the V100
  ([BUILD.md](docs/sm70/BUILD.md)).
- About 22 GB of disk for the model checkpoint and about 20 GB for the
  prepared package.
- Rust, `uv` and the build packages listed in [BUILD.md](docs/sm70/BUILD.md).
- A one-time preparation step checks the V100 output against full-precision
  (FP32) reference outputs. Making those references yourself needs a 96 GB GPU
  (an RTX PRO 6000) for one step. With only one V100, download the references
  the fork used instead (about 426 MB, from
  [Atlas3D/flare-sm70-references](https://huggingface.co/datasets/Atlas3D/flare-sm70-references)),
  as step 5 shows. The package is only written if every check passes
  ([EXPORT.md](docs/sm70/EXPORT.md#one-v100-only)).

Two values appear in the commands below. Set `THREADS` to the number of CPU
threads you want to use (leave one core free), and `V100_GPU_UUID` to your
card's ID from `nvidia-smi -L`. The `/data/...` paths are examples; change
them if you cannot write there.

## Quickstart

1. Get the code and build the server.

   ```sh
   git clone -b atlas/sm70-public https://github.com/Atlas3DSS/flare-local-inference.git && \
     cd flare-local-inference
   cargo build --release --locked --manifest-path flare/Cargo.toml
   ```

2. Set up the Python environment for preparation, point it at CUDA 12.9 and fetch CUTLASS
   (header files the V100 kernels need).

   ```sh
   uv sync --locked --extra prepare --extra test
   uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu126 \
     --reinstall-package torch --reinstall-package torchvision \
     torch==2.14.1+cu126 torchvision==0.29.1+cu126
   export CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:$PATH
   git clone --depth 1 --branch v4.8.1 https://github.com/NVIDIA/cutlass.git /data/src/cutlass
   ```

3. Download the model checkpoint (about 22 GB).

   ```sh
   .venv/bin/hf download nvidia/Qwen3.8-27B-NVFP4 \
     --revision 482ca0f3832238542f8f5295dde86b5f22711d80 \
     --local-dir /data/models/Qwen3.8-27B-NVFP4
   ```

4. Create the work folders and the test prompts.

   ```sh
   mkdir -p /data/flare-run /data/flare-refs /data/flare-keys /data/flare-cache
   .venv/bin/python tools/generate_prompts.py --output /data/flare-run/prompts.jsonl
   .venv/bin/python tools/generate_prompts.py --output /data/flare-refs/prompts.jsonl \
     --checkpoint /data/models/Qwen3.8-27B-NVFP4 --target-tokens 4096
   ```

5. Get the FP32 references. With one V100, download them; the script checks every
   file's SHA-256:

   ```sh
   bash tools/fetch_references.sh /data/flare-refs
   ```

   Or make them yourself, once, on a 96 GB GPU (`REFERENCE_GPU_UUID` is that card's ID):

   ```sh
   CUDA_VISIBLE_DEVICES="$REFERENCE_GPU_UUID" .venv/bin/python tools/reference_model.py \
     --root /data/flare-refs --checkpoint /data/models/Qwen3.8-27B-NVFP4 \
     --device cuda:0 --threads "$THREADS"
   CUDA_VISIBLE_DEVICES="$REFERENCE_GPU_UUID" .venv/bin/python tools/gpu_reference.py long \
     --root /data/flare-refs --out /data/flare-refs --calib-out /data/flare-refs \
     --checkpoint /data/models/Qwen3.8-27B-NVFP4 --prompts /data/flare-refs/prompts.jsonl \
     --threads "$THREADS" --count 6 --new-tokens 32 --positions 48
   ```

6. Prepare the V100 package. This runs every correctness check and writes the package only if
   all pass; it took about 36 minutes on one V100.

   ```sh
   CUDA_VISIBLE_DEVICES="$V100_GPU_UUID" bash tools/prepare_replay.sh .venv/bin/python \
     --root /data/flare-run --checkpoint /data/models/Qwen3.8-27B-NVFP4 \
     --prompts /data/flare-run/prompts.jsonl --compile-workers "$THREADS" \
     --cutlass-include /data/src/cutlass/include --kernel-cache /data/flare-cache \
     --signing-dir /data/flare-keys --short-reference /data/flare-refs/reference.safetensors \
     --long-reference /data/flare-refs/long-code-reference.safetensors \
     --measure /data/flare-run/tau.json --output /data/flare-run/model.safetensors \
     --report /data/flare-run/prepare.json
   ```

   If you cannot get the references at all, `--skip-reference-gates` (without the two
   `--...-reference` options) runs every other check and writes a package marked as unqualified.
   Its accuracy against the FP32 model is then unmeasured
   ([EXPORT.md](docs/sm70/EXPORT.md#one-v100-only)).

7. Start the server. Loading takes several minutes (about 8 minutes from a spinning disk in the
   fork's runs, [EXPORT.md](docs/sm70/EXPORT.md#loading-several-packages-at-once)).

   ```sh
   ./flare/target/release/flare run /data/flare-run/model.safetensors \
     --publisher-keys /data/flare-keys/development-publisher.json \
     --trust-store /data/flare-keys/trust.toml \
     --verify-weights --gpus 0 --memory-limit 31G --max-concurrency 4 --mtp-draft-tokens 3 \
     --no-mtp-adaptive-verification --prefix-cache-memory 16G --host 127.0.0.1 --port 8300
   ```

8. The first time, Flare asks you to trust the key that signed your package: type
   `local-development`. Later starts do not ask.
9. Wait until `curl http://127.0.0.1:8300/health` returns `{"status":"ok"}`.

## Try it

The server speaks the OpenAI API at `http://127.0.0.1:8300/v1`, so OpenAI-compatible
clients and coding agents can use it. A first request:

```sh
curl -sN http://127.0.0.1:8300/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "Qwen3.8-27B", "messages": [{"role": "user", "content": "Write a Python function that reverses a linked list."}], "max_tokens": 64, "stream": true, "return_token_ids": true, "return_token_timestamps": true, "stream_options": {"include_usage": true, "continuous_usage_stats": true}}'
```

## Options for several users at once

Before answering, the server reads the whole prompt (prefill; about 35 seconds for a
30,720-token prompt). Each active request's context lives in the KV pool, the part of GPU
memory that holds conversations. All three options are off by default; add them to
`flare run`.

- `--prefill-srpt` reads several long prompts one after another instead of taking turns,
  so the first users get answers much sooner; the cost is that users who already have an
  answer get it more slowly while the other prompts are read.
- `--prefill-srpt-short-tokens 2048 --prefill-srpt-decode-priority-tokens 4096` (together
  with `--prefill-srpt`) lets short prompts go in between and lets users who are getting
  an answer go first; the cost is that later users wait longer for their first word, and
  under heavy load the longest prompts can wait longer than without it
  ([details](BENCHMARKS-SM70.md#refined-prefill-ordering-opt-in-not-in-the-release-binaries)).
- `--prefix-cache-restore-wait`: when the KV pool runs out and a request has to pause, it
  waits for its saved context instead of reading its whole prompt again; that request waits,
  but at most as long as rereading would take.

## What to expect

Measured on one V100 (package `f21b9abb`, server binary `48b69ed4`;
[BENCHMARKS-SM70.md](BENCHMARKS-SM70.md)):

| Measurement | Value |
| --- | ---: |
| Prefill, 1 request, 2,048 / 30,720 tokens | 994 / 866 tok/s |
| Short prompts, decode per agent, 1 / 4 agents | 83.2 / 64.9 tok/s |
| Four cold 28.7k-token agents, first-token p50 | 132 s default, 83 s with `--prefill-srpt` |

In practice: once an answer starts it streams at about 65-83 tokens per second, but a long
prompt takes up to about half a minute before the first word, and four long prompts arriving
together take over two minutes.

## Known limits

- The KV pool holds 124,928 tokens, so four users at the full 32,768-token context do not
  fit at once.
- If the pool runs out, the server pauses a request and resumes it later; the resumed answer
  can differ from what an uninterrupted run would have produced.
- The options above trade one kind of waiting for another; that is why they are off by default.
  Details: [LIMITATIONS.md](docs/sm70/LIMITATIONS.md).

## Where to read more

- [README-SM70.md](README-SM70.md): results, trade-offs and the original quickstart
- [BENCHMARKS-SM70.md](BENCHMARKS-SM70.md): all measurements with their receipts
- [docs/sm70/EXPORT.md](docs/sm70/EXPORT.md): preparing a package
- [docs/sm70/SERVE.md](docs/sm70/SERVE.md): every server flag and the API
- [docs/sm70/VALIDATE.md](docs/sm70/VALIDATE.md): the correctness checks
- [docs/sm70/BENCHMARK.md](docs/sm70/BENCHMARK.md): how the numbers were measured
- [docs/sm70/ARCHITECTURE.md](docs/sm70/ARCHITECTURE.md): how the V100 path works, and numerics
- [docs/sm70/LIMITATIONS.md](docs/sm70/LIMITATIONS.md): what does not work or was not tested
- [docs/sm70/WHY-NOT-LOW-BIT.md](docs/sm70/WHY-NOT-LOW-BIT.md): comparison with low-bit alternatives
- [README-UPSTREAM.md](README-UPSTREAM.md): NVIDIA's original README

## Reviews

Commit-level review and sign-off records are in `git log` and [docs/sm70/LIMITATIONS.md](docs/sm70/LIMITATIONS.md): of 104 commits ahead of `NVIDIA/hyperflare-inference:main` at `ca9ef61ba6`, 88 carry `Design-Signed-Off-By:`, 4 carry `Reviewed-By:`, and 12 (`88a888aa49`..`8fdc604bf5` from 2026-10-21 plus `0b041f28a4`, `c49a503472`, and `ca9ef61ba6` from 2026-10-25) carry neither trailer.
