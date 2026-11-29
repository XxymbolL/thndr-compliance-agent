import base64

import httpx
import pytest

from thndr_compliance.evidence import EvidenceCatalog
from thndr_compliance.github import GitHubClient, GitHubError, Repository, RepositorySnapshot
from thndr_compliance.github import DocumentEvidence
from thndr_compliance.retrieval import BM25Index

SHA = "a" * 40
TREE = "b" * 40
SNAPSHOT = RepositorySnapshot(Repository("example", "research"), "main", SHA)
ENDPOINT = "/repos/example/research"


def repo_transport(*, truncated=False, file_status=200, objective=False, extra_documents=None,
                   documents=None, blocked_path=None, license_spdx="MIT"):
    contents = {
        "README.md": (
            "[Supplement](reports/eval.md) "
            "[Off repo](https://github.com/external/research/blob/main/card.md) "
            "[Other revision](https://github.com/example/research/blob/other/private.md) "
            "[Pinned](/examples/inference.md)"
        ),
        "docs/guide.md": "Guide.",
        "models/model_card.md": "[Evaluation](../bench/testing.md)",
        "reports/eval.md": "Limitations are documented here.",
        "examples/inference.md": "Transcription examples.",
        "bench/testing.md": "Model evaluation.",
        "unrelated.py": "Out of scope.",
        "src/main.py": "print(1)",
    }
    if documents is not None:
        contents = dict(documents)
    contents.update(extra_documents or {})

    def respond(request):
        assert request.url.host == "api.github.com"
        path = request.url.path.removeprefix(ENDPOINT)
        if path == f"/commits/{SHA}":
            return httpx.Response(200, json={"sha": SHA, "commit": {"tree": {"sha": TREE}}})
        if path.startswith("/commits/"):
            return httpx.Response(404)
        if path == f"/git/trees/{TREE}":
            assert request.url.params["recursive"] == "1"
            return httpx.Response(200, json={
                "sha": TREE,
                "tree": [{"path": item, "type": "blob", "mode": "100644"} for item in contents],
                "truncated": truncated,
            })
        assert request.url.params["ref"] == SHA
        if objective and path == "/license":
            return httpx.Response(200, json={"type": "file", "path": "LICENSE", "license": {"spdx_id": license_spdx}})
        if path == "/license":
            return httpx.Response(404)
        if path == "/contents":
            return httpx.Response(200, json=[{"path": file} for file in contents if "/" not in file])
        if objective and path.endswith("/SECURITY.md"):
            return httpx.Response(404)
        if path == "/readme" and "README.md" not in contents:
            return httpx.Response(404)
        file_path = "README.md" if path == "/readme" else path.removeprefix("/contents/")
        assert file_path in contents
        if file_path == blocked_path:
            return httpx.Response(429)
        status = 200 if file_path == "README.md" else file_status
        return httpx.Response(status, json={
            "type": "file",
            "path": file_path,
            "encoding": "base64",
            "content": base64.b64encode(contents[file_path].encode()).decode(),
        })

    return httpx.Client(transport=httpx.MockTransport(respond))


def test_catalog_discovers_pinned_prose_and_excludes_source_files():
    with repo_transport() as transport:
        catalog = EvidenceCatalog(GitHubClient(transport), SNAPSHOT)
        coverage = catalog.discover()
        assert coverage.candidates == (
            "README.md", "models/model_card.md", "bench/testing.md", "docs/guide.md",
            "examples/inference.md", "reports/eval.md",
        )
        assert coverage.read == ("README.md",)
        assert not coverage.complete
        card = catalog.read("models/model_card.md")
        assert card.text.startswith("[Evaluation]")
        for path in catalog.discover().unread:
            catalog.read(path)
        assert catalog.discover().complete
        with pytest.raises(GitHubError, match="outside the evidence catalog"):
            catalog.read("unrelated.py")


def test_truncated_inventory_never_establishes_complete_coverage():
    with repo_transport(truncated=True) as transport:
        catalog = EvidenceCatalog(GitHubClient(transport), SNAPSHOT)
        for path in catalog.discover().unread:
            catalog.read(path)
        coverage = catalog.discover()
        assert not coverage.complete
        assert any("truncated" in issue for issue in coverage.issues)


def test_read_limit_keeps_unread_documents_visible():
    with repo_transport() as transport:
        catalog = EvidenceCatalog(GitHubClient(transport), SNAPSHOT, read_limit=1)
        doc = catalog.read("docs/guide.md")
        assert catalog.read("docs/guide.md") is doc
        with pytest.raises(GitHubError, match="read limit"):
            catalog.read("reports/eval.md")
        assert "reports/eval.md" in catalog.discover().unread


def test_rate_limited_document_records_incomplete_coverage():
    with repo_transport(file_status=429) as transport:
        catalog = EvidenceCatalog(GitHubClient(transport), SNAPSHOT)
        with pytest.raises(GitHubError, match="rate limit"):
            catalog.read("reports/eval.md")
        coverage = catalog.discover()
        assert "reports/eval.md" in dict(coverage.unavailable)
        assert not coverage.complete


@pytest.mark.parametrize(
    ("question", "expected_paths"),
    [
        ("transcription examples", {"examples/inference.md"}),
        ("where is model performance evaluated?", {"bench/testing.md"}),
        ("limitations and model evaluation", {"reports/eval.md", "bench/testing.md"}),
    ],
)
def test_ranked_search_returns_labeled_evidence(question, expected_paths):
    with repo_transport() as transport:
        catalog = EvidenceCatalog(GitHubClient(transport), SNAPSHOT)
        hits = catalog.search(question)

    assert expected_paths <= {hit.path for hit in hits}
    for hit in hits:
        assert hit.start_line <= hit.end_line
        assert f"/blob/{SHA}/" in hit.source_url
        assert hit.source_url.endswith(f"#L{hit.start_line}")
    assert len({hit.evidence_id for hit in hits}) == len(hits)


def test_ranked_search_keeps_unread_scope_visible_when_budget_runs_out():
    with repo_transport() as transport:
        catalog = EvidenceCatalog(GitHubClient(transport), SNAPSHOT, read_limit=1)
        assert catalog.search("model card")
        assert not catalog.discover().complete
        assert "reports/eval.md" in catalog.discover().unread


def test_explicit_rerun_refreshes_discovery_failures_and_read_budget():
    class FlakyDiscovery:
        available = False

        def list_files(self, snapshot):
            if not self.available:
                raise GitHubError("Inventory is temporarily unavailable.")
            from thndr_compliance.github import FileInventory
            return FileInventory(frozenset({"docs/first.md", "docs/second.md"}), True)

        def get_readme(self, snapshot):
            if not self.available:
                raise GitHubError("README is temporarily unavailable.")
            return None

        def get_file(self, snapshot, path):
            return DocumentEvidence(path, "Evidence.")

    github = FlakyDiscovery()
    catalog = EvidenceCatalog(github, SNAPSHOT, read_limit=1)
    assert len(catalog.discover().issues) == 2

    github.available = True
    catalog.begin_turn(retry_failed=True)
    assert not catalog.discover().issues
    assert catalog.read("docs/first.md").text == "Evidence."
    with pytest.raises(GitHubError, match="read limit"):
        catalog.read("docs/second.md")
    catalog.begin_turn(retry_failed=True)
    assert catalog.read("docs/second.md").text == "Evidence."
    assert catalog.discover().complete


def test_bm25_indexes_long_lines_and_preserves_following_source_ranges():
    from thndr_compliance.github import DocumentEvidence
    from thndr_compliance.retrieval import CHUNK_CHARS, document_chunks

    document = DocumentEvidence("model-card.md",
        "intro " * 1200 + "tailword\nAccuracy drops with overlapping speakers.\nReport recognized limitations.")
    chunks = document_chunks(SNAPSHOT, document)
    assert len(chunks) >= 3
    assert len({chunk.evidence_id for chunk in chunks}) == len(chunks)
    assert all(len(chunk.text) <= CHUNK_CHARS for chunk in chunks)
    index = BM25Index(SNAPSHOT, (document,))
    [tail] = index.search("tailword", limit=1)
    [limitation] = index.search("overlapping speakers", limit=1)
    assert tail.source_url.endswith("#L1")
    assert limitation.source_url.endswith("#L2-L3")
    assert limitation.text.startswith("Accuracy drops with overlapping speakers.")


def test_catalog_discovers_unlinked_documentation_anywhere_in_the_pinned_inventory():
    docs = {
        "LIMITATIONS.md": "The model may omit overlapping speakers.",
        "cards/models/NOTES.rst": "Accuracy drops in noisy rooms.",
        "usage/INTENDED_USE": "For researchers reviewing interview recordings.",
    }
    with repo_transport(extra_documents=docs) as transport:
        catalog = EvidenceCatalog(GitHubClient(transport), SNAPSHOT)
        assert set(docs) <= set(catalog.discover().candidates)
        assert catalog.read("LIMITATIONS.md").text == docs["LIMITATIONS.md"]


def test_unsupported_document_keeps_absence_coverage_incomplete():
    with repo_transport(extra_documents={"evaluation/LIMITATIONS.pdf": "binary fixture"}) as transport:
        catalog = EvidenceCatalog(GitHubClient(transport), SNAPSHOT)
        for path in catalog.discover().unread:
            catalog.read(path)
        coverage = catalog.discover()

    assert not coverage.complete
    assert any("evaluation/LIMITATIONS.pdf" in issue for issue in coverage.issues)


def test_citation_context_preserves_table_columns_and_referenced_notes():
    from thndr_compliance.evidence import source_context

    row = "| English | 65% [^sample] |"
    document = "\n".join([
        "## Evaluation", "", "| Language | Share of benchmark examples |", "|---|---|",
        "| French | 11% |", "| Spanish | 24% |", row, "", "## Notes", "",
        "[^sample]: This is benchmark composition, not a transcription error rate.",
    ])
    context = source_context(document, 7, 7, row)
    assert "Share of benchmark examples" in context
    assert "[^sample]: This is benchmark composition" in context


def test_source_reads_stay_in_inventory_and_limit_distinct_files_per_turn():
    paths = [f"src/module_{index}.py" for index in range(12)]
    documents = {path: "VALUE = 1\n" for path in paths}
    with repo_transport(documents=documents) as transport:
        catalog = EvidenceCatalog(GitHubClient(transport), SNAPSHOT)
        matches = catalog.find_source_files("module")
        assert len(matches["paths"]) == 10 and matches["truncated"]
        for path in paths[:4]:
            assert catalog.read_source(path).text == "VALUE = 1\n"
        assert catalog.read_source(paths[0]).path == paths[0]
        with pytest.raises(GitHubError, match="source file limit"):
            catalog.read_source(paths[4])
        with pytest.raises(GitHubError, match="file inventory"):
            catalog.read_source("../module.py")
        catalog.begin_turn()
        assert catalog.read_source(paths[4]).path == paths[4]


@pytest.mark.parametrize("query", ["Please check DOCS/limitations.md.", "What limitation is documented?"])
def test_document_search_prioritizes_matching_paths_within_the_read_budget(query):
    documents = {f"docs/{index:02d}-notes.md": "Release checklist." for index in range(16)}
    documents["docs/limitations.md"] = "One documented limitation is that accuracy drops in noisy rooms."
    documents["README.md"] = "# Project"
    with repo_transport(documents=documents) as transport:
        catalog = EvidenceCatalog(GitHubClient(transport), SNAPSHOT)
        hits = catalog.search(query)
        coverage = catalog.coverage()

    assert hits[0].path == "docs/limitations.md"
    assert len(coverage.read) == 17
    assert len(coverage.unread) == 1
    assert not coverage.complete
