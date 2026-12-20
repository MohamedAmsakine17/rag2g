"""LangChain, local and LLM-free: the usual community loaders per file type,
RecursiveCharacterTextSplitter(1000, 200), FAISS, paraphrase-multilingual-MiniLM-L12-v2 on CPU.
usage: python bench/compare/run_langchain.py <corpus_dir> <questions.json> <out_dir>"""
import sys
import time
from pathlib import Path

T0 = time.time()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import run  # noqa: E402

from langchain_community.document_loaders import (BSHTMLLoader, CSVLoader, Docx2txtLoader,  # noqa: E402
                                                  PyPDFLoader, TextLoader, UnstructuredExcelLoader,
                                                  UnstructuredPowerPointLoader)
from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

corpus, questions, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LOADERS = {".pdf": PyPDFLoader, ".docx": Docx2txtLoader, ".pptx": UnstructuredPowerPointLoader,
           ".xlsx": UnstructuredExcelLoader, ".csv": lambda p: CSVLoader(p, encoding="utf-8"),
           ".html": lambda p: BSHTMLLoader(p, open_encoding="utf-8"), ".htm": lambda p: BSHTMLLoader(p, open_encoding="utf-8"),
           ".md": lambda p: TextLoader(p, encoding="utf-8"), ".txt": lambda p: TextLoader(p, encoding="utf-8")}
def _pptx_loader(path):
    """UnstructuredPowerPointLoader hung (>1 h, one core) on a 6-slide deck of this corpus: slides are
    read with python-pptx instead (text of every shape and table, one Document per slide)."""
    from langchain_core.documents import Document
    from pptx import Presentation

    class _L:
        def load(self):
            out = []
            for i, slide in enumerate(Presentation(path).slides, 1):
                parts = []
                for sh in slide.shapes:
                    if sh.has_text_frame:
                        parts.append(sh.text_frame.text)
                    if getattr(sh, "has_table", False) and sh.has_table:
                        parts += [" | ".join(c.text for c in row.cells) for row in sh.table.rows]
                out.append(Document(page_content="\n".join(parts), metadata={"source": path, "page": i}))
            return out
    return _L()


LOADERS[".pptx"] = _pptx_loader
emb = HuggingFaceEmbeddings(model_name=MODEL, model_kwargs={"device": "cpu"})
state = {}


def index(files):
    docs = []
    for f in files:
        loader = LOADERS.get(f.suffix.lower())
        if loader is None:
            print("   no loader:", f.name)
            continue
        try:
            docs += loader(str(f)).load()
        except Exception as ex:  # noqa: BLE001 — a file the stack cannot read counts as a miss
            print("   load failed:", f.name, type(ex).__name__, str(ex)[:120])
    chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
    state["db"] = FAISS.from_documents(chunks, emb)


def search(q):
    return [(d.metadata.get("source", ""), d.page_content) for d in state["db"].similarity_search(q, k=5)]


run("langchain_minilm", f"LangChain community loaders (.pptx via python-pptx: UnstructuredPowerPointLoader hung) + RecursiveCharacterTextSplitter 1000/200 + FAISS + "
    f"{MODEL} on CPU", corpus, questions, out_dir, index, search, T0)
