"""Rank source-addressable repository excerpts with BM25."""

import re
from collections import Counter
from dataclasses import dataclass
from math import log1p

from thndr_compliance.github import DocumentEvidence, RepositorySnapshot

TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
CHUNK_LINES = 12
CHUNK_CHARS = 3200
K1 = 1.2
B = 0.75


@dataclass(frozen=True)
class EvidenceChunk:
    evidence_id: str
    path: str
    start_line: int
    end_line: int
    text: str
    source_url: str


def document_chunks(snapshot: RepositorySnapshot, document: DocumentEvidence) -> list[EvidenceChunk]:
    lines = document.text.split("\n")
    chunks = []
    for offset in range(0, len(lines), CHUNK_LINES):
        window = lines[offset:offset + CHUNK_LINES]
        if not any(line.strip() for line in window):
            continue
        first = next(index for index, line in enumerate(window) if line.strip())
        last = len(window) - next(index for index, line in enumerate(reversed(window)) if line.strip())
        text = "\n".join(window[first:last])[:CHUNK_CHARS]
        start_line = offset + first + 1
        end_line = start_line + text.count("\n")
        source = snapshot.file_url(document.path, line=start_line)
        if end_line != start_line:
            source += f"-L{end_line}"
        chunks.append(
            EvidenceChunk(
                f"{snapshot.commit_sha}:{document.path}:{start_line}-{end_line}",
                document.path,
                start_line,
                end_line,
                text,
                source,
            )
        )
    return chunks


class BM25Index:
    def __init__(self, snapshot: RepositorySnapshot, documents: tuple[DocumentEvidence, ...]):
        self._chunks = tuple(chunk for document in documents for chunk in document_chunks(snapshot, document))
        self._counts = tuple(
            Counter(TOKEN.findall(f"{chunk.path} {chunk.text}".casefold())) for chunk in self._chunks
        )
        self._lengths = tuple(sum(counts.values()) for counts in self._counts)
        self._average_length = sum(self._lengths) / len(self._lengths) if self._lengths else 1
        self._document_frequency = Counter(term for terms in self._counts for term in terms)

    def search(self, query: str, *, limit: int) -> tuple[EvidenceChunk, ...]:
        terms = set(TOKEN.findall(query.casefold())) & self._document_frequency.keys()
        total = len(self._chunks)
        scored = []
        for chunk, counts, length in zip(self._chunks, self._counts, self._lengths, strict=True):
            matching = terms & counts.keys()
            if not matching:
                continue
            normalizer = K1 * (1 - B + B * length / self._average_length)
            score = 0.0
            for term in sorted(matching):
                frequency = self._document_frequency[term]
                idf = log1p((total - frequency + 0.5) / (frequency + 0.5))
                count = counts[term]
                score += idf * count * (K1 + 1) / (count + normalizer)
            scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].path, item[1].start_line))
        return tuple(chunk for _, chunk in scored[:limit])
