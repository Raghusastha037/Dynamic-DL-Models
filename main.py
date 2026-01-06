from fastapi import FastAPI
from app.views import router

app = FastAPI(title="Dynamic Deep Learning Framework")
app.include_router(router)
