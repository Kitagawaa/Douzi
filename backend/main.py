from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.extract import router as extract_router
from app.api.kb import router as kb_router, stop_evaluation
from app.api.mining import router as mining_router
from app.api.reviews import router as reviews_router
from app.api.tickets import router as tickets_router
from app.common.logging_config import setup_logging
from app.core.tracing import start_tracing, stop_tracing


setup_logging()

@asynccontextmanager
async def lifespan(app: FastAPI):
    start_tracing()
    try:
        yield
    finally:
        await stop_evaluation()
        stop_tracing()


app = FastAPI(title="豆子客服", lifespan=lifespan)
app.include_router(chat_router)
app.include_router(extract_router)
app.include_router(kb_router)
app.include_router(mining_router)
app.include_router(reviews_router)
app.include_router(tickets_router)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
