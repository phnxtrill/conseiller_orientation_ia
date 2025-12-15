"""
Script optionnel pour reconstruire l'index Chroma depuis le JSON.
Utilise la nouvelle API PersistentClient pour rester cohérent avec l'app.
"""
import json
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

DATA_FILE = Path(__file__).resolve().parents[1] / "backend" / "app" / "data" / "metiers.json"
PERSIST_DIR = Path(__file__).resolve().parents[1] / "backend" / "app" / "data" / "chroma"
COLLECTION_NAME = "metiers"

PERSIST_DIR.mkdir(parents=True, exist_ok=True)

def _sanitize_metadata(metier):
    sanitized = {}
    for k, v in metier.items():
        if isinstance(v, list):
            sanitized[k] = ", ".join(str(x) for x in v)
        else:
            sanitized[k] = v
    return sanitized


with open(DATA_FILE, encoding="utf-8") as f:
    metiers = json.load(f)

documents = []
metier_ids = []
metier_metas = []
for m in metiers:
    text = " ".join(
        [
            m.get("nom", ""),
            m.get("domaine", ""),
            m.get("description", ""),
            " ".join(m.get("missions", [])),
            " ".join(m.get("competences", [])),
            " ".join(m.get("evolutions", [])),
        ]
    )
    documents.append(text)
    metier_ids.append(m["id"])
    metier_metas.append(_sanitize_metadata(m))

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(path=str(PERSIST_DIR))
try:
    client.delete_collection(COLLECTION_NAME)
except Exception:
    pass

collection = client.create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_fn,
)

collection.add(
    ids=metier_ids,
    documents=documents,
    metadatas=metier_metas,
)
print(f"Index créé ({len(metier_ids)} fiches) dans {PERSIST_DIR}")
