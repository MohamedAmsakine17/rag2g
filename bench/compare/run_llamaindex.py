"""LlamaIndex, local and LLM-free: SimpleDirectoryReader (its default file readers),
default SentenceSplitter, in-memory VectorStoreIndex, BAAI/bge-m3 embeddings on CPU.
usage: python bench/compare/run_llamaindex.py <corpus_dir> <questions.json> <out_dir>"""
import sys
import time
from pathlib import Path

T0 = time.time()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import run  # noqa: E402

from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex  # noqa: E402
from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # noqa: E402

corpus, questions, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
MODEL = "BAAI/bge-m3"
import os  # noqa: E402
# LlamaIndex keeps its own model cache unless told otherwise: use the Hugging Face one
_cache = os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None
Settings.embed_model = HuggingFaceEmbedding(model_name=MODEL, device="cpu", cache_folder=_cache)
Settings.llm = None
state = {}


def index(files):
    docs = SimpleDirectoryReader(input_files=[str(f) for f in files]).load_data()
    state["retriever"] = VectorStoreIndex.from_documents(docs).as_retriever(similarity_top_k=5)


def search(q):
    return [(n.node.metadata.get("file_name", ""), n.node.get_content()) for n in state["retriever"].retrieve(q)]


run("llamaindex_bge-m3", f"LlamaIndex defaults (SimpleDirectoryReader, SentenceSplitter 1024/200, "
    f"VectorStoreIndex) + {MODEL} on CPU", corpus, questions, out_dir, index, search, T0)
