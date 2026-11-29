"""Share pinned evidence with the assessment and chat agents."""

import asyncio
import re
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Annotated, Literal
from urllib.parse import unquote, urlsplit

from pydantic import BaseModel, Field, StringConstraints
from pydantic_ai import RunContext, Tool as AgentTool, ToolDefinition

from thndr_compliance.assessment import Citation, CitationKind, ControlResult, Finding, FindingStatus, check_objective_controls
from thndr_compliance.evidence import (
    ActivityEvent, AssessmentScope, EvidenceCatalog, ReviewCoverage, is_model_card_path,
    markdown_headings, source_context, unfenced_lines,
)
from thndr_compliance.github import MAX_DOCUMENT_BYTES, GitHubClient, GitHubError, RepositorySnapshot
from thndr_compliance.retrieval import CHUNK_CHARS, EvidenceChunk, document_chunks
from thndr_compliance.timing import TurnBudget

FACTS = "check_repository_facts"
EVIDENCE_BUDGET = 48_000
READ_PAGE_LINES = 80
MAX_CITATION_CHARS = CHUNK_CHARS
EXCERPT_ID = re.compile(r"excerpt:(.+):([1-9][0-9]{0,5}):([1-9][0-9]{0,5})")
CARD_HEADING = re.compile(r"\bmodel[-_ ]card\b", re.IGNORECASE)
LINK = re.compile(r"!?\[[^\[\]]*\](?:\([^()]*\)|\[[^\]]*\])|<?(?:https?://|www\.)[^\s>]+>?")

EvidenceID = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class EvidenceReference(BaseModel):
    evidence_id: EvidenceID
    start_line: Annotated[int, Field(strict=True, ge=1)] | None = None
    end_line: Annotated[int, Field(strict=True, ge=1)] | None = None


@dataclass(frozen=True)
class FindingReference:
    control: str
    status: FindingStatus
    explanation: str
    missing_paths: tuple[str, ...] = ()
    source_url: str | None = None
    remediation: str | None = None
    retest: str | None = None


@dataclass(frozen=True)
class _SharedSource:
    path: str
    text: str
    start_line: int
    truncated: bool = False
    complete_document: bool = False

    def already_shared(self, key: str) -> dict:
        return {"evidence_id": key, "path": self.path, "already_shared": True, "truncated": self.truncated}


@dataclass
class _TurnEvidence:
    sources: dict[str, _SharedSource] = field(default_factory=dict)
    search_ids: dict[str, str] = field(default_factory=dict)
    finding_sources: dict[str, Citation] = field(default_factory=dict)
    finding_references: dict[str, FindingReference] = field(default_factory=dict)
    shared_findings: dict[str, list[dict]] = field(default_factory=dict)
    budget: int = field(default_factory=lambda: EVIDENCE_BUDGET)
    budget_limited: bool = False
    inspected_catalog: bool = False


@dataclass
class ControlReview:
    reviewed: dict[str, set[int]] = field(default_factory=dict)
    citations: set[Citation] = field(default_factory=set)
    accepted: tuple[Citation, ...] = ()
    rejected: set[tuple[Citation, ...]] = field(default_factory=set)
    finding: Finding | None = None


@dataclass
class AssessmentProgress:
    selected: dict[str, tuple[str, ...]] | None = None
    chunk_counts: dict[str, int] = field(default_factory=dict)
    controls: dict[str, ControlReview] = field(default_factory=dict)

    def fully_reviewed(self, control: str, path: str) -> bool:
        count = self.chunk_counts.get(path)
        return count is not None and len(self.controls[control].reviewed.get(path, ())) == count


def _line_excerpts(line: str) -> list[str]:
    """Split an oversized line into verbatim, numbered excerpts."""
    excerpts = []
    while len(line) > MAX_CITATION_CHARS:
        window = line[:MAX_CITATION_CHARS]
        sentence = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
        if sentence >= 0:
            end = sentence + 1
        else:
            space = max(window.rfind(" "), window.rfind("\t"))
            end = space + 1 if space >= len(window) // 2 else len(window)
        excerpts.append(line[:end])
        line = line[end:]
    excerpts.append(line)
    return excerpts


def _without_links(text: str) -> str:
    while (plain := LINK.sub("", text)) != text:
        text = plain
    return text


def _card_prose(text: str, line: int, quote: str, *, dedicated: bool) -> bool:
    card_level = None
    heading_end = -1
    lines = text.split("\n")
    headings = {index: (level, title) for index, level, title in markdown_headings(lines)}
    parts = quote.split("\n")
    for offset, text_line in unfenced_lines(lines):
        index = offset + 1 - line
        if index >= len(parts):
            break
        if offset in headings:
            level, title = headings[offset]
            heading_end = offset + title.count("\n")
            if card_level is not None and level <= card_level:
                card_level = None
            if CARD_HEADING.search(title):
                card_level = level
        if offset <= heading_end or index < 0 or not (dedicated or card_level is not None):
            continue
        part = _without_links(parts[index]).strip()
        if part and part in _without_links(text_line) and any(character.isalpha() for character in part):
            return True
    return False


class EvidenceTools:
    def __init__(self, github: GitHubClient, snapshot: RepositorySnapshot):
        self.github = github
        self.catalog = EvidenceCatalog(github, snapshot)
        self.activity: list[ActivityEvent] = []
        self._turn = _TurnEvidence()
        self._facts: tuple[ControlResult, ...] | None = None
        self._refresh_facts = False
        self._assessment = False
        self.assessment_progress = AssessmentProgress()

    @property
    def snapshot(self) -> RepositorySnapshot:
        return self.catalog.snapshot

    @property
    def review_budget(self) -> int:
        return EVIDENCE_BUDGET

    def bind(self, github: GitHubClient, *, snapshot: RepositorySnapshot | None = None) -> None:
        if snapshot is not None:
            if snapshot.repository != self.snapshot.repository or snapshot.commit_sha != self.snapshot.commit_sha:
                raise ValueError("Evidence tools can only be reused at the same repository and commit.")
        self.github = github
        self.catalog.bind(github, snapshot or self.snapshot)

    def begin_turn(self, *, retry_failed: bool = False, chat: bool = False, assessment: bool = False) -> None:
        self.catalog.begin_turn(retry_failed=retry_failed, include_license=chat)
        self._refresh_facts = retry_failed
        self._assessment = assessment
        self._turn = _TurnEvidence()

    def start_assessment(self, *, resume: bool) -> None:
        if not resume:
            self.assessment_progress = AssessmentProgress()
            self._facts = None
        self.begin_turn(retry_failed=True, assessment=True)

    def share_findings(self, findings: tuple[ControlResult, ...], *, prefix: str) -> list[dict]:
        output = []
        self._turn.finding_sources = {
            key: value for key, value in self._turn.finding_sources.items() if not key.startswith(f"{prefix}:")
        }
        self._turn.finding_references = {
            key: value for key, value in self._turn.finding_references.items() if not key.startswith(f"{prefix}:")
        }
        file_prefix = self.snapshot.file_url("")
        for index, control in enumerate(findings):
            finding = control.finding
            reference_id = f"{prefix}:{index}"
            details = self.finding_details(control)
            self._turn.finding_references[reference_id] = details
            source_url = details.source_url
            citations = finding.citations
            if not citations and source_url and finding.excerpt:
                citations = (Citation(source_url, finding.excerpt),)
            entries = []
            for number, citation in enumerate(citations):
                if not citation.quote.strip() or not citation.source_url.startswith(file_prefix):
                    continue
                key = f"{prefix}:{index}:{number}"
                self._turn.finding_sources[key] = citation
                entries.append({"evidence_id": key, "quote": citation.quote, "kind": citation.kind,
                                "path": citation.source_url.removeprefix(file_prefix).partition("#")[0]})
            output.append({"evidence_id": reference_id, "control": control.name, "criterion": control.criterion,
                           "status": finding.status, "explanation": finding.explanation,
                           "missing_paths": finding.missing_paths, "remediation": finding.remediation,
                           "retest": finding.retest, "evidence": entries})
        self._turn.shared_findings[prefix] = output
        return output

    @property
    def has_shared_evidence(self) -> bool:
        return self.has_shared_documents or bool(self._turn.finding_references)

    @property
    def has_shared_documents(self) -> bool:
        return any(source.text for source in self._turn.sources.values())

    def finding_reference(self, evidence_id: str) -> FindingReference | None:
        return self._turn.finding_references.get(evidence_id)

    def finding_details(self, control: ControlResult) -> FindingReference:
        finding = control.finding
        snapshot = self.snapshot
        tree_url = f"https://github.com/{snapshot.repository.full_name}/tree/{snapshot.commit_sha}"
        source_url = finding.source_url
        if source_url and source_url != tree_url and not source_url.startswith(snapshot.file_url("")):
            source_url = None
        return FindingReference(control.name, finding.status, finding.explanation, finding.missing_paths,
                                source_url, finding.remediation, finding.retest)

    def get_facts(self, *, origin: str) -> tuple[ControlResult, ...]:
        outcome = "cached"
        if self._facts is None or (self._refresh_facts and any(c.finding.retrieval_failed for c in self._facts)):
            self._facts = check_objective_controls(
                self.github, self.snapshot, previous=self._facts or (), get_readme=self.catalog.get_readme,
                get_license=self.catalog.get_license,
            )
            outcome = "incomplete" if any(c.finding.status == "UNKNOWN" for c in self._facts) else "ok"
        self.activity.append(ActivityEvent(FACTS, "README, license, SECURITY.md", outcome, origin))
        self._refresh_facts = False
        return self._facts

    def save_license_finding(self, finding: Finding) -> None:
        if self._facts is not None:
            self._facts = tuple(control._replace(finding=finding) if control.name == "Licensing" else control
                                for control in self._facts)

    def list_documents(self, query: str = "") -> dict:
        self._turn.inspected_catalog = True
        coverage, paths = self.catalog.document_paths(query)
        limit = 40
        return {
            "candidates": list(paths[:limit]),
            "total_candidates": len(coverage.candidates),
            "omitted_paths": max(0, len(paths) - limit),
            "issues": list(coverage.issues),
        }

    def assessment_scope(self, *, include_project_documents: bool = True) -> AssessmentScope:
        return self.catalog.assessment_scope(self.assessment_progress.selected,
                                             include_project_documents=include_project_documents)

    def read_document(self, path: str, start_line: int = 1) -> dict:
        if start_line < 1:
            raise ValueError("Start at line 1 or later.")
        document = self.catalog.read(path)
        lines = document.text.split("\n")
        if start_line > len(lines):
            raise ValueError("The start line is beyond the end of the file.")
        self._turn.inspected_catalog = True
        end_line = min(start_line + READ_PAGE_LINES - 1, len(lines))
        key = f"file:{path}" if start_line == 1 else f"document:{path}:{start_line}"
        text = "\n".join(lines[start_line - 1:end_line])
        result = self._share_lines(key, path, text, start_line, whole_file=start_line == 1 and end_line == len(lines))
        return result | {"next_line": end_line + 1 if end_line < len(lines) and not result["truncated"] else None}

    def search_documents(self, query: str, limit: int) -> dict:
        hits = self.catalog.search(query, limit=limit)
        self._turn.inspected_catalog = True
        matches = self._share_search_hits(hits)
        result = {"matches": matches}
        if len(matches) < len(hits):
            result["truncated"] = True
        return result

    def _share_search_hits(self, hits: tuple[EvidenceChunk, ...]) -> list[dict]:
        matches = []
        for hit in hits:
            if key := self._turn.search_ids.get(hit.evidence_id):
                matches.append(self._turn.sources[key].already_shared(key))
                continue
            document = self.catalog.cached_document(hit.path)
            lines = document.text.split("\n") if document is not None else []
            if not 1 <= hit.start_line <= hit.end_line <= len(lines):
                raise ValueError("Search hit is outside the pinned document.")
            if hit.text not in "\n".join(lines[hit.start_line - 1:hit.end_line]):
                raise ValueError("Search hit does not match its pinned source lines.")
            if len(hit.text) > self._turn.budget:
                self._turn.budget_limited = True
                continue
            key = f"match:{len(self._turn.search_ids) + 1}"
            self._turn.search_ids[hit.evidence_id] = key
            self._turn.budget -= len(hit.text)
            source = _SharedSource(hit.path, hit.text, hit.start_line)
            self._turn.sources[key] = source
            matches.append(self._numbered_source(key, source))
        return matches

    def read_source(self, path: str, start_line: int) -> dict:
        if start_line < 1:
            raise ValueError("Start at line 1 or later.")
        document = self.catalog.read_source(path)
        lines = document.text.split("\n")
        if start_line > len(lines):
            raise ValueError("The start line is beyond the end of the file.")
        text = "\n".join(lines[start_line - 1:start_line + READ_PAGE_LINES - 1])
        return self._share_lines(f"source:{path}:{start_line}", path, text, start_line) | {"total_lines": len(lines)}

    def share_cached_matches(self, question: str) -> list[dict]:
        return self._share_search_hits(self.catalog.search_cached(question, limit=4))

    def review_parts(self, path: str) -> list[EvidenceChunk]:
        document = self.catalog.read(path, required=True)
        if not document.text.strip():
            return []
        if len(document.text) <= self.review_budget and len(document.text.encode("utf-8")) <= MAX_DOCUMENT_BYTES:
            return [EvidenceChunk(f"file:{path}", path, 1, document.text.count("\n") + 1,
                                  document.text, self.snapshot.file_url(path))]
        return document_chunks(self.snapshot, document, max_chars=min(CHUNK_CHARS, self.review_budget))

    @contextmanager
    def review_sources(self, parts: list[EvidenceChunk]) -> Iterator[list[dict]]:
        previous = self._turn.sources
        self._turn.sources = {
            part.evidence_id if part.evidence_id.startswith("file:") and len(part.evidence_id) <= 400
            else f"review:{index}": _SharedSource(part.path, part.text, part.start_line)
            for index, part in enumerate(parts, start=1)
        }
        try:
            yield [self._numbered_source(key, source) for key, source in self._turn.sources.items()]
        finally:
            self._turn.sources = previous

    def reviewed_documents(self) -> dict[str, str]:
        return {source.path: source.text for source in self._turn.sources.values() if source.complete_document}

    def synthesis_context(self) -> dict:
        coverage = self.review_coverage()
        return {
            "repository": self.snapshot.repository.full_name,
            "commit": self.snapshot.commit_sha,
            "coverage": {label: items[:100] for label, items in coverage.sections()},
            "complete_review": coverage.covers_all_documents,
            "shared_findings": self._turn.shared_findings,
            "sources": [self._numbered_source(key, source) for key, source in self._turn.sources.items() if source.text],
        }

    @staticmethod
    def _numbered_source(key: str, source: _SharedSource) -> dict:
        lines = source.text.split("\n") if source.text else []
        numbered = []
        for number, line in enumerate(lines, source.start_line):
            if len(line) <= MAX_CITATION_CHARS:
                numbered.append(f"{number}: {line}")
            else:
                numbered.extend(f"{number}. [evidence_id excerpt:{key}:{number}:{index}] {part}"
                                for index, part in enumerate(_line_excerpts(line), 1))
        return {"evidence_id": key, "path": source.path, "start_line": source.start_line,
                "end_line": source.start_line + len(lines) - 1 if lines else None,
                "text": "\n".join(numbered), "truncated": source.truncated}

    def _share_lines(self, key: str, path: str, text: str, start_line: int, *, whole_file: bool = False) -> dict:
        if previous := self._turn.sources.get(key):
            return previous.already_shared(key)
        excerpt = text[:self._turn.budget]
        self._turn.budget -= len(excerpt)
        truncated = len(excerpt) < len(text)
        self._turn.budget_limited |= truncated
        if truncated and text[len(excerpt)] != "\n":
            excerpt = excerpt.rpartition("\n")[0]
        source = _SharedSource(path, excerpt, start_line, truncated, complete_document=whole_file and not truncated)
        self._turn.sources[key] = source
        return self._numbered_source(key, source)

    def citation(
        self, reference: EvidenceReference, *, kind: CitationKind | None = None,
        allowed_sources: Collection[str] | None = None,
    ) -> Citation | None:
        key, start, end = reference.evidence_id, reference.start_line, reference.end_line
        excerpt = EXCERPT_ID.fullmatch(key)
        source_id = excerpt[1] if excerpt else key
        if allowed_sources is not None and source_id not in allowed_sources:
            return None
        whole_excerpt = start is None and end is None and kind is None
        if whole_excerpt and key in self._turn.finding_sources:
            return self._turn.finding_sources[key]
        source = self._turn.sources.get(source_id)
        if source is None or not source.text:
            return None
        lines = source.text.split("\n")
        if whole_excerpt and excerpt is None:
            start, end = source.start_line, source.start_line + len(lines) - 1
        if start is None or end is None:
            return None
        if not source.start_line <= start <= end < source.start_line + len(lines):
            return None
        selected = lines[start - source.start_line:end - source.start_line + 1]
        if excerpt:
            if start != end or start != int(excerpt[2]) or len(selected[0]) <= MAX_CITATION_CHARS:
                return None
            segments = _line_excerpts(selected[0])
            index = int(excerpt[3]) - 1
            if index >= len(segments):
                return None
            selected = [segments[index]]
        quote = "\n".join(selected)
        if not quote.strip() or len(quote) > MAX_CITATION_CHARS:
            return None
        if kind == "model_card":
            document = self.catalog.cached_document(source.path)
            if self._assessment:
                scope = self.assessment_scope()
                eligible = source.path in scope.model_documentation
                dedicated = source.path in scope.cards and source.path != scope.readme
            else:
                dedicated = is_model_card_path(source.path)
                eligible = dedicated or source.path.rsplit("/", 1)[-1].split(".", 1)[0].casefold() == "readme"
            if document is None or not eligible or not _card_prose(document.text, start, quote, dedicated=dedicated):
                return None
        permalink = self.snapshot.file_url(source.path, line=start)
        if end != start:
            permalink += f"-L{end}"
        return Citation(permalink, quote, kind)

    def citation_context(self, citation: Citation) -> str:
        url = urlsplit(citation.source_url)
        line = re.fullmatch(r"L([1-9][0-9]*)(?:-L([1-9][0-9]*))?", url.fragment)
        path = unquote(url.path.split("/", 5)[-1])
        document = self.catalog.cached_document(path)
        if not line or document is None:
            return citation.quote
        start, end = int(line[1]), int(line[2] or line[1])
        return source_context(document.text, start, end, citation.quote)

    def review_coverage(self) -> ReviewCoverage:
        coverage = self.catalog.coverage()
        reviewed = self.reviewed_documents().keys()
        exposed = {source.path for source in self._turn.sources.values() if source.text}
        issues = list(coverage.issues)
        if not self._turn.inspected_catalog:
            issues.append("The model did not request document discovery or review.")
        if (self._turn.budget_limited or not self._turn.budget) and set(coverage.candidates) - reviewed:
            issues.append("The model evidence budget limited the text sent for review.")
        unavailable = {path for path, _ in coverage.unavailable}
        return ReviewCoverage(
            reviewed=tuple(path for path in coverage.candidates if path in reviewed),
            partial=tuple(path for path in coverage.candidates if path in exposed and path not in reviewed),
            unreviewed=tuple(path for path in coverage.candidates
                             if path not in reviewed and path not in exposed and path not in unavailable),
            unavailable=coverage.unavailable,
            issues=tuple(issues),
            outside_scope=coverage.outside_scope,
        )


def framework_tools(
    evidence: EvidenceTools, turn: TurnBudget,
    on_activity: Callable[[ActivityEvent], None] | None = None, *, mode: Literal["discovery", "chat"],
) -> tuple[AgentTool, ...]:
    """Expose the selected commit's evidence to Pydantic AI."""

    async def invoke(name: str, read: Callable[[], dict], scope: str = "repository") -> dict:
        start = len(evidence.activity)
        turn.tool_calls += 1
        outcome = "ok"
        with turn.measure("retrieval"):
            work = asyncio.create_task(asyncio.to_thread(read))
            try:
                result = await asyncio.shield(work)
            except asyncio.CancelledError:
                # Finish the bounded GitHub call before closing or reusing its client.
                await asyncio.gather(work, return_exceptions=True)
                raise
            except GitHubError as error:
                outcome = "unavailable"
                result = {"error": str(error)}
            except ValueError as error:
                outcome = "rejected"
                result = {"error": str(error)}
        if len(evidence.activity) == start:
            evidence.activity.append(ActivityEvent(name, scope, outcome))
        if on_activity is not None:
            for event in evidence.activity[start:]:
                on_activity(event)
        return result

    async def check_repository_facts() -> dict:
        """Check the README, license and SECURITY.md file at the active commit."""
        def read() -> dict:
            return {"facts": evidence.share_findings(evidence.get_facts(origin="model"), prefix="fact")}
        return await invoke(FACTS, read)

    async def list_candidate_documents(query: str = "") -> dict:
        """List document paths at the pinned commit, optionally matching filename or directory terms."""
        return await invoke("list_candidate_documents", lambda: evidence.list_documents(query))

    async def list_repository_files(query: str = "", offset: int = 0) -> dict:
        """Search paths in the pinned file tree by path terms. Continue with next_offset."""
        return await invoke("list_repository_files", lambda: evidence.catalog.assessment_paths(query, offset), query)

    async def read_document(path: str, start_line: int = 1) -> dict:
        """Read up to 80 numbered document lines. Use next_line to continue when relevant."""
        return await invoke("read_document", lambda: evidence.read_document(path, start_line), path)

    async def search_repository_evidence(query: str, limit: int = 5) -> dict:
        """Find numbered evidence passages from repository documents."""
        return await invoke("search_repository_evidence",
                            lambda: evidence.search_documents(query, limit))

    async def find_source_files(query: str) -> dict:
        """Find up to ten source or configuration paths by filename or path terms."""
        return await invoke("find_source_files", lambda: evidence.catalog.find_source_files(query))

    async def read_source(path: str, start_line: int = 1) -> dict:
        """Read up to 80 numbered source lines from a path at the active commit."""
        return await invoke("read_source", lambda: evidence.read_source(path, start_line), path)

    async def before_final_request(context: RunContext, definition: ToolDefinition) -> ToolDefinition | None:
        limits = context.usage_limits
        limit = limits.request_limit if limits is not None else None
        if limit is None or context.usage.requests + 1 < limit:
            return definition
        return None

    if mode == "discovery":
        return (AgentTool(list_repository_files, sequential=True),)
    functions = (check_repository_facts, list_candidate_documents, read_document, search_repository_evidence,
                 find_source_files, read_source)
    return tuple(AgentTool(function, sequential=True, prepare=before_final_request) for function in functions)
