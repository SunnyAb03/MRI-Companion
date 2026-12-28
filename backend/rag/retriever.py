"""Small-corpus cosine retrieval with source diversity and a clinical subset."""

import json
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
from .embedding import EmbeddingModel

CATALOG = {
    int(k): v
    for k, v in json.loads(
        Path(__file__).with_name("catalog.json").read_text(encoding="utf8")
    ).items()
}
CLINICAL = (3, 5, 18, 19, 20, 21)


def store_dir():
    return Path(
        os.getenv("RAG_STORE_DIR") or Path(__file__).resolve().parents[1] / "rag_data"
    )


class Retriever:
    def __init__(self, directory=None, encoder=None):
        self.embedding = encoder or EmbeddingModel()
        path = Path(directory or store_dir()) / "index.npz"
        self.count = 0
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                self.ids, self.texts, self.v = data["ids"], data["texts"], data["v"]
            if self.v.shape != (len(self.ids), 1024) or len(self.texts) != len(
                self.ids
            ):
                raise ValueError("Incompatible BGE-M3 index")
            self.count = len(self.ids)

    def retrieve(self, query, patient=True):
        if not self.count:
            return []
        v = np.asarray(self.embedding.embed_query(query))
        scores = self.v @ (v / max(np.linalg.norm(v), 1e-12))
        order = np.argsort(-scores)
        if patient:
            order = order[np.isin(self.ids[order], CLINICAL)]
        pool = order[:30]
        valid = [i for i in pool if scores[i] >= 0.48]
        if not valid:
            return []

        def quality(k):
            group = [scores[i] for i in pool if self.ids[i] == k]
            return (group[0] + (group[1] if len(group) > 1 else scores[pool[-1]])) / 2

        primary = max(dict.fromkeys(self.ids[valid]), key=quality)
        same = [i for i in valid if self.ids[i] == primary]
        others = {}
        for i in valid:
            if self.ids[i] != primary and scores[i] >= scores[pool[0]] - 0.075:
                others.setdefault(self.ids[i], i)
        chosen = (same[:1] + list(others.values())[:2] + same[1:2])[:3]
        return [
            dict(ref=int(self.ids[i]), text=str(self.texts[i]), score=float(scores[i]))
            for i in chosen
        ]


@lru_cache(maxsize=1)
def get_retriever():
    return Retriever()
