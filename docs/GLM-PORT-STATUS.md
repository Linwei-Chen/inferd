# GLM-5.3-Flash port status

This branch preserves an experimental native Metal backend for follow-up work. It is based on InferD `b453762f`. The model was GLM-5.3-Flash-oQ4e-mtp on a Mac Studio M5 Ultra with 30 CPU cores, 64 GPU cores and 256 GiB unified memory, running macOS 27.2.1. The measurements below were taken on November 28, 2026.

## Verified

- Full 45-layer text inference used the original mixed-affine checkpoint. Metal allocations at the small test context were about 170.32 GiB for plain decode and 174.90 GiB with the native MTP head.
- Four short requests tested the shared paged cache, INT8 MLA, recurrent-state snapshots, prefix hits in RAM, session offload and SSD restore across a process restart. A standalone DFlash2 checkpoint and the native MTP head each showed draft acceptance and rollback. The MTP path verified one draft token per cycle.
- An independent MLX reference and the native implementation agreed on the top token for the tested short input. Four Qwen 27B prompts produced byte-identical logits on the branch and its upstream base.

## Performance boundaries

In a matched cold test with a 512-token prefill step, 32,768 input and 1,024 output tokens per stream, zero cache hits and no speculation, adding the tiled DSA kernels changed single-stream TTFT from 71.84 to 64.28 s and generation from 13.54 to 15.86 tok/s. Four-stream batch wall time changed from 386.24 to 316.97 s. These numbers predate the later KDA, QA8 and batched MLA projection changes.

With the batched MLA projection path, the query and output projections across heads took 44.88 ms of GPU time, including layout transforms, versus 1,097.85 ms on the earlier path in a sequential, layer-by-layer 2,304-token diagnostic. Both runs chose the same top token as the independent MLX reference. This is a component measurement. See [experiment details](EXPERIMENTS.md#glm-53-flash-native-port-2026-11-28).

## Open validation

The full resident model plus the HTTP front end showed sustained memory pressure during two attempts. The first ended in a system watchdog restart while another inference process was present. The second still showed sustained pressure without another large inference process and was stopped by a test guard. The exact source of the peak remains unconfirmed. The five-layer HTTP smoke test accepted image input. Full-weight HTTP stability, image semantics, tool streaming, and final long-context cold, warm and mixed throughput all remain open.

The [engine checks](GLM.md) include a short four-stream SSD restart fixture and a client for matched long-context runs. The branch is a research reference for [InferD issue #6](https://github.com/Incept5-AI/inferd/issues/6).
