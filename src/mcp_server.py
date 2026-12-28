"""Serveur MCP (stdio) : donne à Claude un outil de recherche dans la doc de scikit-learn.

Claude Desktop ou Claude Code le lance ; pour le démarrer à la main :
    python src/mcp_server.py

stdout est réservé au protocole MCP : ne jamais y écrire. Les logs vont sur stderr.
"""
import threading
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

mcp = MCPServer("sklearn-docs")

_retriever = None
_lock = threading.Lock()  # le SDK lance chaque appel dans un thread : un seul chargement, une recherche à la fois


class Passage(BaseModel):
    source: str
    section: str
    text: str
    score: float


def get_retriever():
    """Charge le modèle et l'index au premier appel, puis les garde en mémoire."""
    global _retriever
    if _retriever is None:
        from retriever import Retriever  # import lent (torch) : pas au démarrage du serveur
        _retriever = Retriever()
    return _retriever


@mcp.tool(
    title="Search the scikit-learn docs",
    annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
)
def search_sklearn_docs(
    query: Annotated[str, Field(description="Search query, in English, using scikit-learn vocabulary.")],
    k: Annotated[int, Field(ge=1, le=10, description="Number of passages to return (1 to 10).")] = 5,
) -> list[Passage]:
    """Search the scikit-learn user guide and return the most relevant passages.

    How to search:
    - Write the query in English, with scikit-learn vocabulary (class, function, parameter and concept
      names), even if the user writes in another language.
    - If the user describes a symptom, search for its likely causes and solutions rather than for the
      symptom itself. Run several searches if needed.

    How to answer:
    - Answer in the user's language, using only the returned passages.
    - Cite the source of every claim as "file › section", using the source and section fields.
    - If the passages do not contain the answer, say clearly that the documentation does not answer the
      question. Do not fill the gap from memory.

    The score only ranks the passages of one search. It is not a probability, and a high score does not
    mean that the passage answers the question.
    """
    if not query.strip():
        raise ToolError("query is empty: write a few English keywords or a short question.")
    with _lock:
        results = get_retriever().search(query, k=k)
    return [
        Passage(source=r["source"], section=r["section"], text=r["text"], score=round(r["score"], 3))
        for r in results
    ]


if __name__ == "__main__":
    mcp.run()  # stdio par défaut
