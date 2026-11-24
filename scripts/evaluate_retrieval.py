"""Compare BM25 and a local dense hybrid on fixed evidence labels."""

import json
from pathlib import Path

from thndr_compliance.github import DocumentEvidence, Repository, RepositorySnapshot
from thndr_compliance.retrieval import BM25Index, document_chunks

TOP_K = 5
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/retrieval.json"


def _fused(sparse, dense):
    scores = {}
    for ranking in (sparse, dense):
        for rank, chunk in enumerate(ranking, 1):
            scores[chunk] = scores.get(chunk, 0) + 1 / (60 + rank)
    return sorted(scores, key=lambda chunk: (-scores[chunk], chunk.path))[:TOP_K]


def main():
    from fastembed import TextEmbedding

    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    snapshot = RepositorySnapshot(Repository("example", "speech"), "main", "a" * 40)
    documents = tuple(DocumentEvidence(path, text) for path, text in fixture["documents"].items())
    chunks = [chunk for document in documents for chunk in document_chunks(snapshot, document)]
    sparse = BM25Index(snapshot, documents)
    encoder = TextEmbedding(model_name=MODEL, threads=2)
    vectors = list(encoder.embed([f"{chunk.path}\n{chunk.text}" for chunk in chunks]))
    queries = list(encoder.embed([item["query"] for item in fixture["questions"]]))
    totals = {"expected": 0, "bm25": 0, "hybrid": 0}
    for question, vector in zip(fixture["questions"], queries, strict=True):
        bm25 = sparse.search(question["query"], limit=TOP_K)
        dense = [
            chunk for _, chunk in sorted(
                zip((float(candidate @ vector) for candidate in vectors), chunks, strict=True),
                key=lambda pair: (-pair[0], pair[1].path),
            )
        ][:TOP_K]
        hybrid = _fused(bm25, dense)
        expected = set(question["expected"])
        results = {"bm25": bm25, "hybrid": hybrid}
        counts = {name: len(expected & {chunk.path for chunk in hits}) for name, hits in results.items()}
        totals["expected"] += len(expected)
        for name, count in counts.items():
            totals[name] += count
        for hits in results.values():
            assert all(
                chunk.text in fixture["documents"][chunk.path] and str(snapshot.commit_sha) in chunk.source_url
                for chunk in hits
            )
        print(f'{question["kind"]} | BM25 {counts["bm25"]}/{len(expected)} | hybrid {counts["hybrid"]}/{len(expected)}')
    print(f'\nExpected evidence found at {TOP_K}: BM25 {totals["bm25"]}/{totals["expected"]}, '
          f'hybrid {totals["hybrid"]}/{totals["expected"]}. Citation checks passed.')


if __name__ == "__main__":
    main()
