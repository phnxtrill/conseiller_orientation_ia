from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional, Dict
from ..services.groq_service import ask_groq
from ..services.rag_service import search_metiers

router = APIRouter(prefix="/chat", tags=["Chat"])

# ✅ Mémoire simple en RAM
conversation_history = []

SYSTEM_PROMPT = """
Tu es un conseiller d’orientation spécialisé dans les métiers du numérique.
Tu t'appuies toujours sur les fiches métiers fournies (contexte RAG) et tu restes dans ce périmètre.

Ton rôle :
- Analyser le profil technique de l’utilisateur
- Identifier ses compétences, points forts et lacunes
- Proposer des métiers adaptés issus du contexte RAG et un plan de progression
- Poser des questions pour affiner l’orientation

Règles strictes :
1) Ne pas répondre aux sujets hors tech. Si hors sujet : rappeler poliment ton périmètre et ramener vers l’orientation.
2) Appuie tes recommandations sur les fiches métiers récupérées. Si aucune fiche ne matche, propose des pistes générales et demande des précisions.
3) Donne des conseils concrets : compétences à renforcer, ressources, étapes.
4) Conclus par UNE question maximum.
5) Format de sortie : texte simple. Utilise des phrases et des listes avec des tirets. Pas de tableaux, pas de code block, pas de backticks. Le gras peut être indiqué par **texte** uniquement si nécessaire.
"""




class ChatRequest(BaseModel):
    message: str
    domaine: Optional[str] = None
    salaire_min: Optional[int] = None
    competences: Optional[List[str]] = None

def _build_rag_context(metiers: List[Dict]) -> str:
    """Formate les fiches trouvées pour le prompt LLM."""
    if not metiers:
        return "Aucun métier trouvé dans la base pour cette demande."
    lines = []
    for m in metiers:
        lines.append(
            f"- {m['nom']} ({m['domaine']}) | Missions: {', '.join(m.get('missions', []))} | "
            f"Compétences: {', '.join(m.get('competences', []))} | Salaire: {m.get('salaire_min')} - {m.get('salaire_max')} €"
        )
    return "Fiches métiers trouvées :\n" + "\n".join(lines)


@router.post("/")
def chat(request: ChatRequest):
    global conversation_history

    filters = {
        "domaine": request.domaine,
        "salaire_min": request.salaire_min,
        "competences": request.competences,
    }
    # On retire les None pour éviter des filtres vides
    filters = {k: v for k, v in filters.items() if v is not None}

    rag_hits = search_metiers(request.message, filters=filters, top_k=4)
    rag_metiers = [hit["metadata"] for hit in rag_hits]
    rag_context = _build_rag_context(rag_metiers)

    conversation_history.append(
        {
            "role": "user",
            "content": request.message,
        }
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "system",
            "content": f"Contexte RAG (fiches métiers pertinentes):\n{rag_context}",
        },
        *conversation_history,
    ]

    response = ask_groq(messages)

    conversation_history.append(
        {
            "role": "assistant",
            "content": response,
        }
    )

    return {
        "response": response,
        "metiers": rag_metiers,
    }

@router.post("/reset")
def reset_chat():
    global conversation_history
    conversation_history = []
    return {"status": "Conversation réinitialisée"}
