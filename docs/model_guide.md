# model guide (casual)

- pick a small open-weight: mistral, llama, phi, etc. read the license on HF.
- do not commit/redistribute weights.
- hf download: `pip install transformers` and then `from_pretrained()` or `git lfs clone`.
- cpu users: try `llama.cpp` with `gguf` files (quantized). it's slower but works.
- gpu users: transformers + torch. 4/8-bit quant (bitsandbytes) can help.
- embeddings: the code will try sentence-transformers automatically if available. 