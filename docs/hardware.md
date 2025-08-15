# hardware + perf

- fp16 on gpu: 10–16GB vram makes life easier. 8GB might work with small models.
- cpu: quantized gguf (q4/q5/q8) via llama.cpp. expect lower throughput.
- tips:
  - reduce `max_tokens`
  - use smaller model
  - try 4-bit quant
  - close other gpu apps 