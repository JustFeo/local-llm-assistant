# docs (super casual)

- model choices: try small mistral/llama on HF. read their licenses please.
- cpu: use llama.cpp with gguf. it's slower but runs basically anywhere.
- gpu: install torch + transformers. bnb 4/8-bit can help.
- privacy: memory stays in `~/.local/lla/`. delete it with `llm-local mem clear --confirm`.
- web/code tools are off by default. 