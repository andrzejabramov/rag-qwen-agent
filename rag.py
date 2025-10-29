# rag.py
import os
from pathlib import Path
from typing import List
from loguru import logger
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from settings import settings

# Инициализация
logger.info("Загрузка эмбеддинг-модели...")
embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL)
embedding_fn = SentenceTransformerEmbeddingFunction(model_name=settings.EMBEDDING_MODEL)

client = chromadb.PersistentClient(path=settings.CHROMA_PATH)
collection = client.get_or_create_collection(
    name="docs",
    embedding_function=embedding_fn,
    metadata={"hnsw:space": "cosine"}
)

def load_documents() -> List[str]:
    docs = []
    data_dir = Path(settings.DATA_PATH)
    if not data_dir.exists():
        data_dir.mkdir(parents=True)
        (data_dir / "sample.txt").write_text(
            "Qwen — это серия крупных языковых моделей, разработанных Alibaba Cloud. "
            "Модель qwen3:8b поддерживает генерацию текста, ответы на вопросы и многое другое."
        )
        logger.info("Создан пример документа в data/sample.txt")

    for file_path in data_dir.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        docs.append(text)
        logger.info(f"Загружен документ: {file_path.name}")
    return docs

def ingest_documents():
    if collection.count() == 0:
        logger.info("Индексация документов в Chroma...")
        docs = load_documents()
        # Простое разбиение по абзацам (можно улучшить)
        chunks = []
        ids = []
        for i, doc in enumerate(docs):
            paragraphs = [p.strip() for p in doc.split("\n") if p.strip()]
            for j, para in enumerate(paragraphs):
                chunks.append(para)
                ids.append(f"doc_{i}_para_{j}")
        collection.add(documents=chunks, ids=ids)
        logger.info(f"Добавлено {len(chunks)} чанков.")
    else:
        logger.info("Документы уже проиндексированы.")

def retrieve(query: str, n_results: int = 3) -> List[str]:
    results = collection.query(query_texts=[query], n_results=n_results)
    return results["documents"][0]  # top-k документов