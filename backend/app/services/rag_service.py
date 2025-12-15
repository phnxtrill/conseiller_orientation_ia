"""
Service RAG basé sur la nouvelle API Chroma (PersistentClient).
Indexe les fiches métiers et expose une recherche simple + filtres.
"""
from pathlib import Path
from typing import Dict, List, Optional
import json
import chromadb
from chromadb.utils import embedding_functions

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "metiers.json"
CHROMA_DIR = BASE_DIR / "data" / "chroma"
COLLECTION_NAME = "metiers"

# Embeddings locaux (léger, compatible CPU)
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Client persistant (nouvelle API)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)
client = chromadb.PersistentClient(path=str(CHROMA_DIR))


def _get_collection(reset: bool = False):
    """Retourne la collection persistante. Si reset=True, on la recrée."""
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            # La collection peut ne pas exister encore : on ignore
            pass
    try:
        return client.get_collection(COLLECTION_NAME, embedding_function=embedding_fn)
    except Exception:
        return client.create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )


def index_metiers() -> Dict:
    """
    Reconstruit complètement l'index à partir du fichier JSON.
    Utile en développement ou si l'on modifie les fiches métiers.
    """
    with open(DATA_FILE, encoding="utf-8") as f:
        metiers = json.load(f)

    collection = _get_collection(reset=True)

    documents: List[str] = []
    ids: List[str] = []
    metadatas: List[Dict] = []

    for metier in metiers:
        description = " ".join(
            [
                metier.get("nom", ""),
                metier.get("domaine", ""),
                metier.get("description", ""),
                " ".join(metier.get("missions", [])),
                " ".join(metier.get("competences", [])),
                " ".join(metier.get("evolutions", [])),
            ]
        )
        ids.append(metier["id"])
        documents.append(description)
        metadatas.append(_sanitize_metadata(metier))

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return {"indexed": len(ids)}


def search_metiers(
    query: str,
    filters: Optional[Dict] = None,
    top_k: int = 4,
) -> List[Dict]:
    """
    Recherche des métiers pertinents pour une requête texte.
    Filtres possibles : domaine (str), salaire_min (int), competences (list[str]).
    """
    collection = _get_collection(reset=False)
    try:
        if collection.count() == 0:
            index_metiers()
            collection = _get_collection(reset=False)
    except Exception:
        # En cas d'erreur (ex: collection absente), on tente de réindexer
        index_metiers()
        collection = _get_collection(reset=False)
    where: Dict = {}

    where_filter = None
    requested_competences: List[str] = []

    if filters:
        domaine = filters.get("domaine")
        salaire_min = filters.get("salaire_min")
        competences = filters.get("competences")

        conditions = []
        if domaine:
            conditions.append({"domaine": domaine})
        if salaire_min is not None:
            # On filtre sur les métiers dont le salaire max est >= attendu
            conditions.append({"salaire_max": {"$gte": salaire_min}})
        if conditions:
            where_filter = conditions[0] if len(conditions) == 1 else {"$and": conditions}

        # Filtre compétences appliqué côté Python après la requête
        requested_competences = competences if competences else []

    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        where=where_filter,
    )

    hits = []
    for doc, meta, score in zip(
        results.get("documents", [[]])[0],
        results.get("metadatas", [[]])[0],
        results.get("distances", [[]])[0],
    ):
        if filters and filters.get("competences"):
            # post-filtrage sur compétences: on vérifie que toutes les compétences demandées sont présentes dans la chaîne
            comp_filter = [c.lower() for c in filters["competences"]]
            comp_meta = str(meta.get("competences", "")).lower()
            if not all(c in comp_meta for c in comp_filter):
                continue
        hits.append(
            {
                "texte": doc,
                "metadata": meta,
                "score": score,
            }
        )
    return hits


def _sanitize_metadata(metier: Dict) -> Dict:
    """
    Chroma n'accepte pas les listes en metadata. On aplatit en chaînes.
    """
    sanitized = {}
    for key, value in metier.items():
        if isinstance(value, list):
            sanitized[key] = ", ".join(str(v) for v in value)
        else:
            sanitized[key] = value
    return sanitized
