# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests
from loguru import logger
from settings import settings
from rag import ingest_documents, retrieve

app = FastAPI(title="RAG Agent with Qwen3")

# Инициализация при запуске
@app.on_event("startup")
def startup_event():
    logger.info("Запуск RAG-агента...")
    ingest_documents()

class QueryRequest(BaseModel):
    question: str

@app.post("/ask")
def ask(query: QueryRequest):
    try:
        # 1. Поиск релевантных фрагментов
        context_list = retrieve(query.question)
        context = "\n\n".join(context_list)

        # 2. Формирование промпта
        prompt = (
            f"Ты — помощник, отвечающий на вопросы ТОЛЬКО на основе предоставленного контекста. "
            f"Если в контексте нет ответа, скажи: «Я не знаю».\n\n"
            f"Контекст:\n{context}\n\n"
            f"Вопрос: {query.question}\n\n"
            f"Ответ:"
        )

        # 3. Запрос к Ollama
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": settings.OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.3}
            },
            timeout=120
        )
        response.raise_for_status()
        answer = response.json()["response"].strip()

        return {"answer": answer, "context_used": context_list}

    except Exception as e:
        logger.error(f"Ошибка при обработке запроса: {e}")
        raise HTTPException(status_code=500, detail="Внутренняя ошибка сервера")