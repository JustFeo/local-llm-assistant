# add a backend (quick)

1) implement `InferenceBackend` in `src/lla/backends/`.
2) wire it in `get_backend_class()`.
3) support `.generate()` and `.embed()` at minimum.
4) keep it simple and avoid heavy deps if possible. 