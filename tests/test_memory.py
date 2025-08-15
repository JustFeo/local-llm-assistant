import os
import tempfile

from lla.backends.mock_backend import MockBackend
from lla.memory import MemoryManager


def test_memory_insert_and_search():
    with tempfile.TemporaryDirectory() as d:
        os.environ["LLA_HOME"] = d
        mem = MemoryManager(dim=128)
        backend = MockBackend()
        backend.load_model("")
        text = "i like PDEs and Fourier series"
        emb = backend.embed([text])[0]
        mem_id = mem.add_memory(text=text, summary=text[:20], tags=["test"], embedding=emb)
        qemb = backend.embed(["PDE"])[0]
        hits = mem.search(qemb, top_k=3)
        assert any(m.id == mem_id for m, _ in hits) 