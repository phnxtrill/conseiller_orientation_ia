from groq import Groq
from ..config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)


def ask_groq(messages: list, model: str = "openai/gpt-oss-120b", temperature: float = 0.2):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=1000
        )
        return response.choices[0].message.content
    except Exception as e:
        # log si besoin
        raise RuntimeError(f"Erreur Groq: {e}")
