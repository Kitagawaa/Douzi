from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.extract import router as extract_router
from app.api.kb import router as kb_router
from app.api.mining import router as mining_router


app = FastAPI(title="豆子客服")
app.include_router(chat_router)
app.include_router(extract_router)
app.include_router(kb_router)
app.include_router(mining_router)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
