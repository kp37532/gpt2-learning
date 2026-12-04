# gpt2-learning

My learning playground for GPT-2 (124M) inference from scratch — no PyTorch at runtime.

| Folder | What | Runs on |
| ------ | ---- | ------- |
| `cpu/` | Plain C++20 engine (`inference/main.cc`) | Any machine (works on macOS) |
| `gpu/` | CUDA engine with custom kernels + KV cache (`inference/main.cu`) | NVIDIA GPU only |

## Setup

Export the weights once (either `modelLoader/` works — they're the same format):

```bash
cd cpu/modelLoader
uv sync && mkdir -p ../weights && uv run main.py
```

`weights/` is gitignored (~1.4 GB). Locally, `cpu/weights` and `gpu/weights` are symlinks to one shared copy.

## CPU

```bash
cd cpu/inference
clang++ -std=c++20 -O3 -o gpt2 main.cc -I.
./gpt2
```

## CPU server (HTTP)

Loads weights once, then serves requests on `127.0.0.1` (localhost only).

```bash
cd cpu/server
clang++ -std=c++20 -O3 -I../inference -Iinclude -o gpt2-server server.cc
./gpt2-server          # port 8080; Ctrl+C to stop
```

Web UI: open http://localhost:8080 (served from `cpu/server/ui/index.html`, edits show up on reload).

```bash
curl localhost:8080/health
curl -d '{"prompt":"Once upon a time","tokens":30}' localhost:8080/generate
# optional: "temperature": 0.8, "top_k": 40, "seed": 42 (same seed → same output)
```

Uses [cpp-httplib](https://github.com/yhirose/cpp-httplib) v0.69.0 (MIT), vendored in `cpu/server/include/`.

## Tests

```bash
cd cpu/tests
uv run --project ../modelLoader python hf_reference.py   # record HF outputs (once)
clang++ -std=c++20 -O3 -I../inference -o check check.cc && ./check
```

Checks tokenizer ids, next-token logits, and greedy output against Hugging Face.

## GPU (NVIDIA machine, e.g. Colab / RunPod)

```bash
cd gpu/inference
nvcc -std=c++20 -O3 --extended-lambda --expt-relaxed-constexpr -o gpt2 main.cu
./gpt2
```

## Learning log

| Date | Change | tok/s (cpu) | tok/s (gpu) |
| ---- | ------ | ----------- | ----------- |
| 2026-12-04 | Baseline copy | — | — |
