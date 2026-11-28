# GLM-5.3-Flash

This experimental branch records a partial integration. See the [validation and known limits](GLM-PORT-STATUS.md) before running the full checkpoint over HTTP.

Inferd loads the `glm5_next` oQ4e MLX checkpoint directly into Metal buffers. The weight loader checks the affine group size and bit width on each tensor. The checkpoint can include 4-bit and 8-bit matrices, BF16 weights, and the native MTP head.

## Start the server

Build the engine with the Metal compiler, then pass the local checkpoint directory to the regular server launcher.

```sh
cd engine
./build.sh
PREFILL_STEP=512 ./run.sh start \
  --model /path/to/GLM-5.3-Flash-oQ4e-mtp --draft none \
  --agents 4 --context 40960 --kv 6 --snapshots 8 --port 8300
```

For native MTP, use `--draft mtp`. For DFlash2, set `--draft` to the matching GLM-5.3-Flash DFlash2 checkpoint directory. The engine checks the draft geometry and supports one mode at a time. Add `--spill /path/to/cache` for an SSD-backed prefix cache.

The HTTP server advertises the local checkpoint directory name as the model ID unless an explicit name is supplied. GLM's reasoning effort accepts `none`, `low`, `high` and `max`. The server uses the checkpoint's sampling defaults and preserves the GLM tool-call format in conversation history.

## Memory and performance

GLM shares the engine's physical page pool, prefix cache, and SSD tier. `KV8=1` stores the shared MLA latent as signed INT8 with one FP32 scale per token. The default is BF16. Both formats store DSA index pages in BF16 and KDA snapshots in FP32. The disk manifest ties persisted pages to their layout, model and draft checkpoint. Use a dedicated spill directory when alternating formats.

A Mac Studio with 256 GiB unified memory loaded the complete plain checkpoint at 170.32 GiB of Metal allocations with four streams, eight snapshots, and a 512-token test context. Including the MTP head required 174.90 GiB under the same conditions. Wider context pools, additional snapshots, and the image encoder increase memory use. Give the image encoder its own budget with `VISION=1` and `VISION_MARGIN_GIB`.

On M5-family GPUs, `GLM_NAX_PREFILL=1` batches quantized projections and groups routed rows by expert. `GLM_NAX_DSA=1` enables tiled pooled-key scoring and latent attention over the physical pages. `GLM_KDA_PREFILL=1` shares recurrence inputs across value rows in longer prefill steps. `GLM_BATCHED_HEAD=1` uses batched INT8-weight matrix products for the query and output projections across MLA heads on steps with at least 64 rows. `QA8=1` uses INT8 activations for eligible 4-bit projections and routed expert matrices during prefill. The checkpoint's weight scale and bias are preserved. Large and small steps can round differently and change generated tokens. The options are independent and currently opt-in. `GET /v1/contexts` reports the configured latent bit width and the number of QA8 dispatches.

The benchmark client reports each stream's time to first token, token rate and maximum pause, the wall time to finish the batch, and the throughput observed while all streams were generating simultaneously. Use `--prompt-ids` to supply fixed tokenized inputs from a comparative test.

```sh
python tools/bench_glm_server.py --socket /path/to/inferd.sock \
  --tokenizer /path/to/GLM-5.3-Flash-oQ4e-mtp/tokenizer.json \
  --input 32768 --output 1024 --lanes 1 2 4 --modes cold warm mixed
```

Run `tools/test_glm_engine.py` with the built binary and checkpoint to check deterministic four-stream generation, prefix reuse and SSD restart recovery. Pass `--draft mtp` or a matching DFlash2 path to exercise the corresponding verifier.
