"""rag2g — a Graph RAG that fits in 2 GB of RAM (CPU only, no LLM inside, no torch)."""
import os as _os

# numpy and scipy each bundle OpenBLAS, which commits a ~32 MB buffer *per CPU thread* at
# import: ~490 MB each on a 16-thread CPU (~1 GB committed before any work). Our matrix
# work is tiny and ONNX Runtime has its own thread pool, so one BLAS thread is enough.
# Must run before numpy is imported anywhere.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

__version__ = "0.5.0"
