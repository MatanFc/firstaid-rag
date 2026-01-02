"""
Data models for FirstAidQA RAG Service.
"""

from dataclasses import dataclass


@dataclass
class RetrievedContext:
    question: str
    answer: str
    score: float

    def format(self, index: int) -> str:
        return (
            f"### Passage {index} (relevance: {self.score:.2f})\n"
            f"**Q:** {self.question}\n"
            f"**A:** {self.answer}"
        )
