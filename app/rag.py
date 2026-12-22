import hashlib
import re
from pathlib import Path

import chromadb

from app.config import settings
from app.db import Chunk, Document
from app.llm import embed_texts

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_docs"
_client = None
_collection = None


def _collection_name() -> str:
    if settings.llm_provider == "mock":
        return "learning_notes_v2"
    if settings.llm_provider == "ollama":
        model = settings.ollama_embed_model
    else:
        model = settings.openai_embed_model
    model_slug = re.sub(r"[^a-zA-Z0-9_-]", "_", model)[:40].strip("_")
    return f"learning_notes_{settings.llm_provider}_{model_slug}"


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=settings.chroma_dir)
        _collection = _client.get_or_create_collection(_collection_name())
        if _collection.count() == 0:
            try:
                legacy = _client.get_collection("learning_notes")
            except chromadb.errors.NotFoundError:
                legacy = None
            if legacy is not None:
                previous = legacy.get(include=["documents", "metadatas"])
                if previous["ids"]:
                    documents = previous["documents"]
                    metadatas = previous["metadatas"]
                    _collection.upsert(
                        ids=previous["ids"],
                        documents=documents,
                        metadatas=metadatas,
                        embeddings=embed_texts(documents),
                    )
    return _collection


def use_ephemeral_collection() -> None:
    """Give evaluation runs a clean vector index without touching the user's persistent index."""
    global _client, _collection
    _client = chromadb.EphemeralClient()
    _collection = _client.get_or_create_collection("learning_notes_v2")


def split_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size")
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            boundary = cleaned.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def ingest_document(db, title: str, content: str, source: str | None = None) -> dict:
    if not content.strip():
        raise ValueError("Document content must not be empty")
    source = source or f"{title}.txt"
    document = Document(title=title, source=source)
    db.add(document)
    db.flush()

    texts = split_text(content)
    chunk_ids = []
    ids = []
    for index, text in enumerate(texts):
        chunk_id = hashlib.sha256(f"{document.id}:{index}:{text}".encode()).hexdigest()[:24]
        chunk_ids.append(chunk_id)
        ids.append(chunk_id)
        db.add(Chunk(id=chunk_id, document_id=document.id, source=source, content=text))
    if ids:
        collection = _get_collection()
        collection.add(
            ids=ids,
            documents=texts,
            metadatas=[{"source": source, "title": title} for _ in texts],
            embeddings=embed_texts(texts),
        )
    db.commit()
    return {"document_id": document.id, "title": title, "source": source, "chunks_created": len(chunk_ids), "chunk_ids": chunk_ids}


def ingest_sample_file(db, filename: str, title: str | None = None) -> dict:
    safe_name = Path(filename).name
    path = (SAMPLE_DIR / safe_name).resolve()
    if path.parent != SAMPLE_DIR.resolve() or path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError("Only .txt and .md files inside data/sample_docs are accepted")
    if not path.is_file():
        raise FileNotFoundError(f"Sample document not found: {safe_name}")
    return ingest_document(db, title or path.stem, path.read_text(encoding="utf-8"), source=safe_name)


def retrieve(query: str, top_k: int | None = None) -> list[dict]:
    collection = _get_collection()
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=embed_texts([query]),
        n_results=min(top_k or settings.top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    items = []
    for index, chunk_id in enumerate(result["ids"][0]):
        items.append(
            {
                "chunk_id": chunk_id,
                "source": result["metadatas"][0][index]["source"],
                "text": result["documents"][0][index],
                "distance": result["distances"][0][index],
            }
        )
    return items
