from typing import List, Optional
from fastapi import APIRouter
from pydantic import BaseModel
from ..services.rag_service import index_metiers, search_metiers

router = APIRouter(prefix="/metiers", tags=["Metiers"])


class Filters(BaseModel):
    domaine: Optional[str] = None
    salaire_min: Optional[int] = None
    competences: Optional[List[str]] = None


class SearchRequest(BaseModel):
    query: str
    filters: Optional[Filters] = None
    top_k: int = 4


@router.post("/search")
def search_metiers_endpoint(request: SearchRequest):
    filters = request.filters.model_dump(exclude_none=True) if request.filters else {}
    hits = search_metiers(
        query=request.query,
        filters=filters,
        top_k=request.top_k,
    )
    # On renvoie la fiche complète + score pour affichage côté front
    return {
        "results": [
            {**hit["metadata"], "score": hit.get("score")}
            for hit in hits
        ]
    }


@router.post("/index")
def reindex_metiers():
    """Reconstruit l'index Chroma depuis le JSON (optionnel)."""
    return index_metiers()

