# local-llm-assistant

tiny local LLM assistant i hacked together for learning. runs a mock model by default so tests pass fast. you can plug in HF transformers or llama.cpp later.

## quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
llm-local --help
```

config lives at `~/.config/lla/config.yaml` by default. you can create it with:

```yaml
model:
  backend: mock
  model_path: none
memory:
  store: sqlite
  vector_db: faiss
```

REPL:

```bash
llm-local
```

one-shot:

```bash
llm-local "explain Fourier transform"
```

### memory examples

```bash
llm-local mem add "i like PDEs" --tags personal
llm-local mem search "PDE" --top 5
llm-local mem list --limit 50
llm-local mem export --out memories.json
llm-local mem clear --confirm
```

### ingest

```bash
llm-local ingest ./notes
```

### safety + licenses
- please download models yourself from huggingface and follow their licenses. don’t redistribute weights.
- internet tools are off by default. code execution is off by default. turn them on only if you know what you’re doing.

### hardware
- GPU fp16: needs a decent GPU (10–16GB vram helps). smaller ones might work with quantization.
- CPU: try `llama.cpp`/`ggml` quantized models for slow but portable inference.

### dev notes
- this repo ships a mock backend so CI is light.
- transformers/llama.cpp/vLLM are optional extras.

### totally optional extras
- Dockerfile exists for a quick container.
- simple tests under `tests/` with mock backend.

have fun. PRs welcome but keep it simple please :) 