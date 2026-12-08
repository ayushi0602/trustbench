"""TrustBench backend package."""
import os

# FAISS and PyTorch each bundle an OpenMP runtime on macOS/Apple Silicon. Loading
# both in one process with multi-threaded OpenMP can segfault, so we pin OpenMP
# to a single thread. Must run before either library is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
