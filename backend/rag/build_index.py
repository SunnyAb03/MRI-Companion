"""Build a private index from the catalogue. Use a local numbered PDF when available."""

import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from html import unescape
import re
import numpy as np
from env_config import configure
from .retriever import CATALOG, store_dir
from .embedding import EmbeddingModel
from .document_loader import PDFLoader


def abstract(record):
    params = urlencode(
        dict(
            query="EXT_ID:" + str(record["pmid"]) + " AND SRC:MED",
            format="json",
            resultType="core",
        )
    )
    with urlopen(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + params, timeout=25
    ) as response:
        rows = json.load(response)["resultList"]["result"]
    for row in rows:
        if (
            str(row.get("pmid")) == str(record["pmid"])
            and row.get("doi", "").lower() == record["doi"].lower()
            and row.get("abstractText")
        ):
            return (
                row["title"]
                + " "
                + unescape(re.sub("<[^>]+>", " ", row["abstractText"]))
            )
    raise ValueError("No matching abstract")


def main():
    configure()
    loader = PDFLoader(chunk_size=800, chunk_overlap=150)
    ids, texts = [], []
    for n, record in CATALOG.items():
        path = Path(__file__).resolve().parents[2] / "literature_pdf" / f"{n}.pdf"
        try:
            chunks = (
                [x.content for x in loader.load(path)]
                if path.exists()
                else loader._chunk_text(abstract(record))
            )
            if not chunks:
                raise ValueError("empty source")
        except Exception as exc:
            raise RuntimeError(
                f"Cannot index reference {n}. Check access or supply a permitted PDF. Existing index unchanged."
            ) from exc
        ids.extend([n] * len(chunks))
        texts.extend(chunks)
        print(n, len(chunks), "PDF" if path.exists() else "abstract", flush=True)
    v = np.asarray(EmbeddingModel().embed_documents(texts), dtype="float32")
    dest = store_dir()
    dest.mkdir(exist_ok=True, parents=True)
    tmp = dest / "building.npz"
    np.savez_compressed(tmp, ids=ids, texts=texts, v=v)
    tmp.replace(dest / "index.npz")
    print(len(CATALOG), "sources,", len(ids), "chunks. Restart backend.")


if __name__ == "__main__":
    main()
