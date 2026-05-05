from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routes.upload import router as upload_router
from app.routes import download

app = FastAPI(title='AI Audio Editing System')

# ✅ ADD THIS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all (for development)
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload_router, prefix='/api')
app.include_router(download.router, prefix="/api", tags=["Download"])
