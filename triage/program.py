"""Programa DSPy: triage de tickets de soporte en dos pasos."""
from typing import Literal

import dspy

CATEGORIES = ["billing", "bug", "account", "feature_request", "other"]
PRIORITIES = ["low", "medium", "high"]


class Classify(dspy.Signature):
    """Clasifica un ticket de soporte, lo resume y extrae identificadores citados (pedidos, facturas, emails)."""

    ticket: str = dspy.InputField()
    category: Literal["billing", "bug", "account", "feature_request", "other"] = dspy.OutputField()
    priority: Literal["low", "medium", "high"] = dspy.OutputField(
        desc="high si hay perdida de dinero, bloqueo total o seguridad"
    )
    summary: str = dspy.OutputField(desc="una sola frase")
    identifiers: list[str] = dspy.OutputField(desc="ids citados; lista vacia si no hay")


class DraftReply(dspy.Signature):
    """Redacta una respuesta breve, cordial y concreta al cliente, en el idioma del ticket."""

    ticket: str = dspy.InputField()
    category: str = dspy.InputField()
    priority: str = dspy.InputField()
    reply: str = dspy.OutputField()


class Triage(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify = dspy.Predict(Classify)
        self.draft = dspy.Predict(DraftReply)

    def forward(self, ticket: str, with_reply: bool = True):
        c = self.classify(ticket=ticket)
        out = dict(category=c.category, priority=c.priority, summary=c.summary,
                   identifiers=list(c.identifiers))
        if with_reply:
            out["reply"] = self.draft(ticket=ticket, category=c.category, priority=c.priority).reply
        return dspy.Prediction(**out)


def metric(example, pred, trace=None) -> float:
    """1 punto por categoria correcta, 1 por prioridad; normalizado a 0..1."""
    return ((pred.category == example.category) + (pred.priority == example.priority)) / 2
