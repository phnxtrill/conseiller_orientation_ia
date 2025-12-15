from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes.chat import router as chat_router
from .routes.metiers import router as metiers_router

app = FastAPI()

# ✅ ✅ ✅ AJOUT CORS ICI ✅ ✅ ✅
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # autorise tous les frontends (ok pour un projet étudiant)
    allow_credentials=True,
    allow_methods=["*"],  # autorise POST, GET, OPTIONS, etc.
    allow_headers=["*"],
)

# ✅ Routes
app.include_router(chat_router)
app.include_router(metiers_router)
