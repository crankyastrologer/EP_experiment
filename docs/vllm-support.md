# vLLM support for Qwen3.6-35B-A3B + EP/EPLB

Checked 2026-11-27 against **vLLM v0.34.0** (released 2026-11-16), source at tag
`v0.34.0`, not `main`. Everything below is from code/docs, not from a run.
Status: **unverified on hardware** until Session 1's smoke test.

Model: `Qwen/Qwen3.6-35B-A3B-FP8`, revision `c653bba4` (checkpoint Nov 2026;
Qwen3.6-35B-A3B released April 2026).
The architecture string is `Qwen3_5MoeForConditionalGeneration`, identical to
Qwen3.5-35B-A3B, so every statement below applies to both. **v0.34.0 shipped
nine days after this checkpoint**, so the first job on the box is a one-prompt
smoke test:
tokenizer, chat template, image path, and FP8 load. Do not start the sweep until
it passes.

Pinned image: `vllm/vllm-openai:v0.34.0`.

## 1. Model is supported

| Item | Value | Source |
|---|---|---|
| Architecture | `Qwen3_5MoeForConditionalGeneration` (3.6 and 3.5) | HF config.json |
| vLLM registry | `Qwen3_5MoeForConditionalGeneration` -> `vllm.models.qwen3_5` | `registry.py:639` |
| Causal LM class | `Qwen3_5MoeForCausalLM(Qwen3_5ForCausalLMBase, QwenNextMixtureOfExperts)` | `vllm/models/qwen3_5/nvidia/model.py:786` |
| EPLB interface | `Qwen3_5_MoeMixtureOfExperts` implements `update_physical_experts_metadata`, registers `moe_layers` | same file, `:965-1018` |
| MTP layer | `Qwen3_5MoeMTP` registered; ignored unless speculative decoding is on | `registry.py:775` |
| MoE block | `Qwen3NextSparseMoeBlock`; shared expert either fused (`SharedFusedMoE`) or replicated dense | `qwen3_next.py:139-225` |
| Quantization | FP8 block-wise 128x128, dynamic activations (Hopper-supported) | FP8 `config.json` |

Consequence: **EPLB-aware**. This is not a model that merely runs under EP; it
implements the `MixtureOfExperts` interface EPLB uses to move experts.

## 2. EP on 8xH100 does not need DeepEP

- EP size is `TP_SIZE * DP_SIZE`, so 8 GPUs with no tensor parallel is
  `--tensor-parallel-size 1 --data-parallel-size 8 --enable-expert-parallel`.
- Attention is replicated across the 8 DP ranks; only experts are sharded. For
  this model that is good: the Gated DeltaNet state is per-request and lives
  with its own rank's requests.
- Default `--all2all-backend auto` on H100 resolves to `allgather_reducescatter`
  (`docs/serving/expert_parallel_deployment.md`). That path is implemented with
  `dist_group.all_gatherv` / `reduce_scatterv`
  (`vllm/distributed/device_communicators/all2all.py:57-194`) — **plain torch,
  no DeepEP build, no NVSHMEM, no gdrcopy**. Pin it explicitly rather than
  relying on `auto`.
- DeepEP is only required for `deepep_high_throughput` / `deepep_low_latency`.
  Those are not needed for a 50-minute single-node validation.

## 3. Only ONE static placement is loadable (biggest scope change)

`ExpertPlacementStrategy = Literal["linear", "round_robin"]`
(`vllm/config/parallel.py:37`), and `--expert-placement-strategy` defaults to
`linear`.

`round_robin` is **rejected and silently falls back to `linear`** unless all of:

1. `num_expert_group > 1` (grouped routing, DeepSeek-style),
2. `num_redundant_experts == 0`,
3. EPLB disabled,
4. backend is DeepEP low-latency or NIXL EP.

See `expert_map_manager.py:116-147`. Qwen3.5-35B-A3B routes top-8 over a flat
256 experts with no expert groups, so condition 1 fails and vLLM logs a warning
and uses linear placement.

Implications for the plan:

- **E7 can measure:** `linear` placement, with EPLB off vs on, at EP2/EP4/EP8.
- **E7 cannot measure:** round-robin, greedy LPT, greedy + replication, or any
  custom map. There is no CLI or config path to load an arbitrary expert map.
  Those stay **simulated**, as section 2 of the plan already requires.
- The simulator's "contiguous vs round-robin" comparison has no real-run
  counterpart. Say so explicitly; do not imply the real run validates it.
- This is a documentation gap worth an upstream issue: a user who passes
  `--expert-placement-strategy round_robin` on a non-grouped MoE gets linear
  placement and a warning buried in the log. It should fail loudly or the docs
  should state the constraint at the flag, not only at the backend table.

## 4. EPLB: usable, but the defaults are unusable for a 50-minute run

Flags: `--enable-eplb --eplb-config '{...}'`
(`vllm/config/parallel.py:65-145`).

| Key | Default | Use here |
|---|---|---|
| `window_size` | 1000 steps | 64-128 |
| `step_interval` | 3000 steps | 64-128, or `1e9` to freeze |
| `num_redundant_experts` | auto -> 0 (256 is divisible by 8) | 0 for static; 8 for replication |
| `log_balancedness` | false | true |
| `log_balancedness_interval` | 1 | 1 |
| `use_async` | true | true (default), or false to be safe |
| `policy` | `"default"` | only value allowed |
| `communicator` | auto (nixl -> torch_gloo) | leave unset |

Constraints:

- `(num_routed_experts + num_redundant_experts) % ep_size == 0`. With 256
  experts: R=0 (no replication) or R=8 (one spare slot per rank) at EP8.
  R=8 at EP8, or R=4 at EP4, etc.
- Memory cost of redundancy is tiny here: 40 layers x 3.15 MB x R. R=8 -> ~1 GB
  total across the node, ~126 MB per rank.
- Async EPLB rejects `torch_nccl`/`pynccl` communicators; leave auto.

### The useful trick: log without rebalancing

`log_balancedness` records and prints every step, while rearrangement only
happens at `step_interval`. So:

```
--enable-eplb --eplb-config '{"num_redundant_experts":0,"step_interval":1000000000,
                              "window_size":64,"log_balancedness":true}'
```

gives **static linear placement plus a per-step balancedness log**, with no
expert movement. That is the only way to get load numbers out of vLLM without
patching it, because `log_stats` is an EPLB-path feature. Turn EPLB fully off
for the clean throughput baseline.

### What the balancedness log actually contains

```
EPLB step: <n> for model <name>: avg_tokens=<f>, max_tokens=<i>, balancedness=<f>,
steps until the next rearrangement: <n>
```

(`vllm/distributed/eplb/eplb_state.py`, `_maybe_log_balancedness`.)

- It is **summed over all MoE layers**, then `mean across ranks / max across
  ranks`, of **token counts**, per logged step.
- It is *not* per-layer and *not* a per-expert load vector. So it compares
  directly with the simulator's aggregate `gpu_imbalance` (inverted), but it
  cannot validate per-expert placement.
- Getting the raw `expert_load_pass` tensor `(num_moe_layers,
  num_physical_experts)` out would need a patch or a small export hook. That is
  a candidate for the section-12 contribution, *after* the weekend.

## 5. Runtime facts that hit the budget

- Base image is **CUDA 13.0.3** (`docker/Dockerfile:25`). Rented boxes need
  driver **>= 580.65** on Linux. `check_box.sh` must fail hard otherwise.
- v0.34.0 sizes KV cache from memory free after warmup and defaults
  `gpu_memory_utilization` to 1.0. Do not set it manually; but expect a slower
  startup than older versions.
- Default `--block-size` is now 64 (was 16). Fine for us, just record it.
- The 3.6 FP8 checkpoint is **42 shards** (`layers-<i>.safetensors` +
  `outside.safetensors`), unlike 3.5's 14; expect more open/close calls, same
  total bytes.
- 8 DP processes each load the 35 GB checkpoint. Page cache makes processes
  2-8 fast, but startup is still minutes, not seconds. Budget 4-6 min per
  launch, which caps Session 2 at roughly **4 launches**, not 8.
- `huggingface_hub >= 2.0.0` is required by v0.34.0. If weights are
  pre-downloaded outside the container, use a matching client.
- `--language-model-only` (used by the JarvisLabs benchmark) skips the vision
  tower for text-only serving. **Verify it exists in v0.34.0** before relying on
  it; the flag may have been renamed.

## 6. Consequences for the experiment plan

| Plan item | Before this check | After |
|---|---|---|
| E7 real EP | EP2/4/8 x EPLB on/off x placements | EP2/4/8 x EPLB on/off, **linear only**, **text only** |
| E3 placement strategies | 3+ strategies "validated" | 3+ strategies **simulated**; real run validates linear + EPLB only |
| Q5 rebalancing | bytes/ms estimate | unchanged, but vLLM's EPLB move cost can be *estimated* from expert bytes and measured rearrange latency, not per-move |
| Balancedness | assumed available | only on the EPLB path; use the freeze trick |
| Driver | "CUDA/driver" logged | hard requirement: >= 580.65, or the image will not start |

### Precedent: this exact benchmark exists as a blog post

JarvisLabs (Apr 2026) ran Qwen3.5-35B-A3B on 4x H100 with no-EP TP2, EP+TP2,
EP+TP4, EP+DP2, EP+DP4 and EP+DP2+EPLB. EP+TP4 won on all metrics; **EPLB made
throughput, TTFT, TPOT and ITL worse**; EP+DP4 collapsed at concurrency 300;
EP+DP4+EPLB failed. See `docs/prior-art.md`.

Consequences:

- We cannot claim "EPLB hurts here" as a novel finding. Our E7 claim is the
  **trace-based prediction vs measured ordering**, plus the balancedness trace,
  neither of which the blog has.
- Their EPLB run used the defaults (`window_size=1000`, `step_interval=3000`), so
  it almost never rebalanced inside a benchmark. Our frozen-vs-live contrast is
  the controlled version.
- `--language-model-only` and the `TP=1, DP=k` shape come from their commands and
  are worth copying.

### Smoke test before the sweep (Session 1, 10 minutes)

```bash
vllm serve Qwen/Qwen3.6-35B-A3B-FP8 --max-model-len 8192 \
  --language-model-only --port 8000 &
# text
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.6-35B-A3B-FP8","messages":[{"role":"user","content":"hi"}],"max_tokens":8}'
# one image, to prove the vision path and the processor
# (exact payload per docs; if this fails, E8 falls back to synthetic-only or is dropped)
```

If the text call fails, stop and fix before downloading anything else. If the
image call fails, continue with text and mark E8 missing.

Session 2 minimum viable run, given ~4 launches in 50 minutes:

1. EP8, EPLB frozen at R=0, linear, balancedness on. Record throughput, TPOT,
   balancedness trace.
2. EP8, EPLB live, R=8, interval 64. Same measurements.
3. EP4, EPLB frozen R=0. Same.
4. EP2, EPLB frozen R=0, only if time remains.

That gives the two things the write-up needs: EP scaling (2/4/8) and the
EPLB-on-vs-off comparison at EP8, plus the trace to compare with the simulator's
predicted ordering.

## 7. Open items still to verify on hardware

- **3.6 loads at all**: v0.34.0 predates the model by nine days. Tokenizer,
  chat template, image processor and FP8 load are checked with one prompt and
  one image before anything else runs.
- The FP8 block-wise checkpoint loads under EP without a custom quant config.
- `--data-parallel-size 8` with `--enable-expert-parallel` starts on one node
  with the `mp` backend (no external launcher, no Ray).
- Whether the frontend's DP request balancing adds enough noise to swamp the
  expert-load signal at fixed concurrency. If it does, pin requests per rank
  with `--data-parallel-rank` routing or accept it and report it.
- Whether `log_balancedness` at interval 1 costs measurable throughput (docs
  say it adds communication overhead).
- Whether `--language-model-only` exists under that name in v0.34.0.

## Sources

- `https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/registry.py`
- `https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/models/qwen3_5/nvidia/model.py`
- `https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/fused_moe/expert_map_manager.py`
- `https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/parallel.py`
- `https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/eplb/eplb_state.py`
- `https://github.com/vllm-project/vllm/blob/v0.34.0/docs/serving/expert_parallel_deployment.md`
- `https://github.com/vllm-project/vllm/blob/v0.34.0/docker/Dockerfile`
- `https://github.com/vllm-project/vllm/releases/tag/v0.34.0`
