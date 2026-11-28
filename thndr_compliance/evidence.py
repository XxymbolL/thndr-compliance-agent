"""Track document discovery, provenance, and read coverage for one revision."""

import posixpath
import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache
from pathlib import PurePosixPath
from urllib.parse import unquote, urlsplit

from thndr_compliance.github import (
    DocumentEvidence,
    FileInventory,
    GitHubClient,
    GitHubError,
    LicenseEvidence,
    RepositorySnapshot,
)
from thndr_compliance.retrieval import TOKEN, BM25Index, EvidenceChunk

TEXT_EXTENSIONS = {".adoc", ".htm", ".html", ".markdown", ".md", ".mdx", ".rst", ".txt"}
UNSUPPORTED_DOCUMENT_EXTENSIONS = {".doc", ".docx", ".ipynb", ".odt", ".pdf", ".rtf"}
DOCUMENTATION_DIRECTORIES = {"doc", "docs", "documentation"}
EXTENSIONLESS_DOC = re.compile(r"(?:readme|limitations?|intended[-_ ]?use|usage|documentation)", re.I)
MODEL_CARD = re.compile(r"(?:^|[-_ .])model[-_ .]?cards?(?=$|[-_ .])", re.IGNORECASE)
MARKDOWN_LINK = re.compile(
    r"(?:(?<!!)\[[^\]\n]*\]\(\s*|^ {0,3}\[(?!\^)[^\]\n]+\]:[ \t]*)"
    r"(?:<([^>\n]+)>|([^\s)]+))",
    re.MULTILINE,
)
ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+)")
SETEXT_HEADING = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
TABLE_DIVIDER = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
FOOTNOTE_REFERENCE = re.compile(r"(?<!\\)\[\^([^\]\s]+)\](?!:)")
FOOTNOTE_DEFINITION = re.compile(r"^ {0,3}\[\^([^\]\s]+)\]:")
CONTEXT_LIMIT = 3200


@dataclass(frozen=True)
class ActivityEvent:
    tool: str
    scope: str
    outcome: str
    origin: str = "model"


@dataclass(frozen=True)
class Coverage:
    candidates: tuple[str, ...]
    read: tuple[str, ...]
    unread: tuple[str, ...]
    unavailable: tuple[tuple[str, str], ...]
    issues: tuple[str, ...]
    excluded_notebooks: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not (self.unread or self.unavailable or self.issues)


@dataclass(frozen=True)
class ReviewCoverage:
    reviewed: tuple[str, ...]
    partial: tuple[str, ...]
    unreviewed: tuple[str, ...]
    unavailable: tuple[tuple[str, str], ...]
    issues: tuple[str, ...]
    excluded_notebooks: tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not (self.partial or self.unreviewed or self.unavailable or self.issues)

    @property
    def covers_all_documents(self) -> bool:
        return self.complete and not self.excluded_notebooks

    def blocker(self) -> str:
        parts = []
        if self.unavailable:
            path, reason = self.unavailable[0]
            parts.append(f"Could not read {path}: {reason}")
        if self.issues:
            parts.append(self.issues[0])
        if not parts:
            pending = (*self.partial, *self.unreviewed)
            if pending:
                parts.append(f"{len(pending)} candidate file(s) still need full review, including {pending[0]}.")
        return " ".join(parts)

    def sections(self) -> tuple[tuple[str, tuple[str, ...]], ...]:
        sections = (
            ("Reviewed in full", self.reviewed),
            ("Partially reviewed", self.partial),
            ("Not reviewed", self.unreviewed),
            ("Unavailable from GitHub", tuple(f"{path} — {reason}" for path, reason in self.unavailable)),
            ("Discovery and limits", self.issues),
            ("Outside document review scope", self.excluded_notebooks),
        )
        return tuple((label, items) for label, items in sections if items)


class EvidenceCatalog:
    def __init__(
        self, github: GitHubClient, snapshot: RepositorySnapshot, *, read_limit: int = 16
    ):
        self._github = github
        self.snapshot = snapshot
        self._read_limit = read_limit
        self._read_attempts = 0
        self._inventory: FileInventory | None = None
        self._inventory_error: str | None = None
        self._readme: DocumentEvidence | None = None
        self._readme_checked = False
        self._readme_error: str | None = None
        self._candidates: set[str] = set()
        self._documents: dict[str, DocumentEvidence] = {}
        self._document_links: dict[str, tuple[str, ...]] = {}
        self._unavailable: dict[str, str] = {}
        self._unsupported: tuple[str, ...] = ()
        self._index: BM25Index | None = None
        self._license: LicenseEvidence | None = None
        self._license_checked = False
        self._license_error: str | None = None
        self._include_license = False
        self._source_reads: set[str] = set()

    def bind(self, github: GitHubClient, snapshot: RepositorySnapshot) -> None:
        self._github = github
        if snapshot != self.snapshot:
            self.snapshot = snapshot
            self._document_links.clear()
            self._rebuild_candidates()

    def begin_turn(self, *, retry_failed: bool = False, include_license: bool = False) -> None:
        self._read_attempts = 0
        self._source_reads.clear()
        if include_license != self._include_license:
            self._include_license = include_license
            self._rebuild_candidates()
        if retry_failed:
            self._inventory_error = None
            self._license_error = None
            self._readme_error = None
            self._unavailable.clear()

    def cached_document(self, path: str) -> DocumentEvidence | None:
        return self._documents.get(path)

    def get_readme(self) -> DocumentEvidence | None:
        if self._readme_error is not None:
            raise GitHubError(self._readme_error)
        if not self._readme_checked:
            try:
                self._readme = self._github.get_readme(self.snapshot)
            except GitHubError as error:
                self._readme_error = str(error)
                raise
            self._readme_checked = True
            if self._readme is not None:
                self._documents[self._readme.path] = self._readme
                self._rebuild_candidates()
        return self._readme

    def get_license(self, snapshot: RepositorySnapshot) -> LicenseEvidence | None:
        if self._license_error is not None:
            raise GitHubError(self._license_error)
        if not self._license_checked:
            try:
                self._license = self._github.get_license(snapshot)
            except GitHubError as error:
                self._license_error = str(error)
                raise
            self._license_checked = True
            if self._license is not None and self._license.document is not None:
                self._documents[self._license.path] = self._license.document
            self._rebuild_candidates()
        return self._license

    def _discover_license(self) -> None:
        if self._include_license:
            try:
                self.get_license(self.snapshot)
            except GitHubError:
                # Other documents remain useful when license metadata is unavailable.
                pass

    @property
    def inventory_pending(self) -> bool:
        return self._inventory is None and self._inventory_error is None

    def _load_inventory(self) -> None:
        if self.inventory_pending:
            try:
                self._inventory = self._github.list_files(self.snapshot)
            except GitHubError as error:
                self._inventory_error = str(error)
            self._rebuild_candidates()

    def discover(self, *, include_license: bool = False) -> Coverage:
        self._load_inventory()
        try:
            self.get_readme()
        except GitHubError:
            pass
        if include_license:
            self._discover_license()
        return self.coverage()

    def coverage(self) -> Coverage:
        def priority(path: str) -> tuple[int, str]:
            return (0 if self._readme and path == self._readme.path else 1 if is_model_card_path(path) else 2, path)

        candidates = tuple(sorted(self._candidates, key=priority))
        unread = tuple(path for path in candidates if path not in self._documents and path not in self._unavailable)
        issues = []
        if self._inventory_error is not None:
            issues.append(f"File inventory: {self._inventory_error}")
        elif self._inventory is None:
            issues.append("GitHub file inventory has not been loaded.")
        elif not self._inventory.complete:
            issues.append("GitHub returned a truncated file inventory.")
        if self._readme_error is not None:
            issues.append(f"README: {self._readme_error}")
        excluded = self._excluded_notebooks()
        unsupported = tuple(path for path in self._unsupported if path not in excluded)
        if unsupported:
            issues.append(f"{len(unsupported)} document(s) have unsupported formats, "
                          f"including {unsupported[0]}.")
        if unread and not self._can_read():
            issues.append("The candidate document read limit was reached.")
        return Coverage(
            candidates,
            tuple(path for path in candidates if path in self._documents),
            unread,
            tuple((path, self._unavailable[path]) for path in candidates if path in self._unavailable),
            tuple(issues),
            tuple(sorted(excluded)),
        )

    def read(self, path: str) -> DocumentEvidence:
        self.discover()
        if path not in self._candidates:
            self._discover_license()
        if path not in self._candidates:
            raise GitHubError("The requested file is outside the evidence catalog.")
        if path in self._documents:
            return self._documents[path]
        if path in self._unavailable:
            raise GitHubError(self._unavailable[path])
        if not self._can_read():
            raise GitHubError("The candidate document read limit has been reached.")
        self._read_attempts += 1
        try:
            document = self._github.get_file(self.snapshot, path)
            if document is None:
                raise GitHubError("The indexed document could not be read at the assessed commit.")
        except GitHubError as error:
            self._unavailable[path] = str(error)
            raise
        self._documents[path] = document
        self._index = None
        if is_model_card_path(path):
            self._add_linked_documents(document)
        return document

    def find_source_files(self, query: str) -> dict:
        """Match paths in the pinned tree using filename and path terms."""
        terms = set(TOKEN.findall(query.casefold()))
        if not terms or len(query) > 200:
            raise ValueError("Supply a filename or path terms of up to 200 characters.")
        inventory = self._source_inventory()
        matches = []
        for path in inventory.paths:
            if _is_document(path):
                continue
            name = path.casefold()
            overlap = len(terms.intersection(TOKEN.findall(name)))
            if overlap:
                matches.append((query.casefold() not in name, -overlap, len(path), path))
        return {"paths": [item[-1] for item in sorted(matches)[:10]],
                "truncated": len(matches) > 10 or not inventory.complete}

    def read_source(self, path: str) -> DocumentEvidence:
        inventory = self._source_inventory()
        if path not in inventory.paths or _is_document(path):
            raise GitHubError("Use a source path from the active commit's file inventory.")
        if path in self._unavailable:
            raise GitHubError(self._unavailable[path])
        if path not in self._source_reads:
            if len(self._source_reads) >= 4:
                raise GitHubError("The source file limit for this question was reached.")
            self._source_reads.add(path)
        if path not in self._documents:
            try:
                document = self._github.get_file(self.snapshot, path)
                if document is None or "\0" in document.text:
                    raise GitHubError("The source file could not be read as text at the active commit.")
            except GitHubError as error:
                self._unavailable[path] = str(error)
                raise
            self._documents[path] = document
        return self._documents[path]

    def _source_inventory(self) -> FileInventory:
        self._load_inventory()
        if self._inventory is None:
            raise GitHubError(self._inventory_error or "The repository file inventory is unavailable.")
        return self._inventory

    def search(self, query: str, *, limit: int = 5) -> tuple[EvidenceChunk, ...]:
        if not query.strip() or len(query) > 500 or not 1 <= limit <= 10:
            raise ValueError("Supply a search query of up to 500 characters and a result limit from 1 to 10.")
        terms = _path_terms(query)
        paths = {word.removeprefix("./").rstrip(".") for word in re.findall(r"[\w./-]+", query.casefold())}

        @cache
        def priority(path: str) -> tuple[bool, int]:
            normalized = path.casefold()
            filename = normalized.rsplit("/", 1)[-1]
            exact = normalized in paths or filename in paths
            return not exact, -len(terms & _path_terms(normalized))

        pending = self.discover(include_license=True).unread
        while pending and self._can_read():
            try:
                self.read(min(pending, key=priority))
            except GitHubError:
                # Failed reads still count toward coverage and the read budget.
                pass
            pending = self.discover().unread
        return self.search_cached(query, limit=limit)

    def search_cached(self, query: str, *, limit: int) -> tuple[EvidenceChunk, ...]:
        if self._index is None:
            self._index = BM25Index(self.snapshot, tuple(
                document for path, document in self._documents.items() if path in self._candidates
            ))
        return self._index.search(query, limit=limit)

    def _can_read(self) -> bool:
        return self._read_attempts < self._read_limit

    def _rebuild_candidates(self) -> None:
        self._index = None
        paths = self._inventory.paths if self._inventory is not None else ()
        self._candidates = {path for path in paths if _is_document(path)}
        if self._include_license and self._license is not None:
            self._candidates.add(self._license.path)
        self._unsupported = tuple(sorted(path for path in paths
                                         if PurePosixPath(path).suffix.casefold() in UNSUPPORTED_DOCUMENT_EXTENSIONS))
        if self._readme is not None:
            self._candidates.add(self._readme.path)
            self._add_linked_documents(self._readme)
        pending = set(self._candidates)
        while pending:
            previous = set(self._candidates)
            for path in pending:
                if path in self._documents and is_model_card_path(path):
                    self._add_linked_documents(self._documents[path])
            pending = self._candidates - previous

    def _add_linked_documents(self, document: DocumentEvidence) -> None:
        for path in self._links(document):
            if _is_document(path):
                if self._inventory is None or not self._inventory.complete or path in self._inventory.paths:
                    self._candidates.add(path)

    def _links(self, document: DocumentEvidence) -> tuple[str, ...]:
        if document.path not in self._document_links:
            self._document_links[document.path] = tuple(
                path for match in MARKDOWN_LINK.finditer(document.text)
                if (path := _linked_path(match.group(1) or match.group(2), document.path, self.snapshot))
            )
        return self._document_links[document.path]

    def _excluded_notebooks(self) -> set[str]:
        notebooks = {path for path in self._unsupported
                     if PurePosixPath(path).suffix.casefold() == ".ipynb" and not _disclosure_notebook(path)}
        if not notebooks:
            return notebooks
        return notebooks.difference(
            target for path in self._candidates & self._documents.keys()
            for target in self._links(self._documents[path])
        )


def _path_terms(text: str) -> set[str]:
    return {term.removesuffix("s") if len(term) > 3 and not term.endswith("ss") else term
            for term in TOKEN.findall(text.casefold())}


def unfenced_lines(lines: list[str]) -> Iterator[tuple[int, str]]:
    fence = ""
    for index, line in enumerate(lines):
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~") and (not fence or marker == fence):
            fence = "" if fence else marker
        elif not fence:
            yield index, line


def markdown_headings(lines: list[str]) -> Iterator[tuple[int, int, str]]:
    previous_index = -2
    previous_line = ""
    for index, line in unfenced_lines(lines):
        if heading := ATX_HEADING.match(line):
            yield index, len(heading[1]), line
        elif (previous_index == index - 1 and previous_line.strip()
              and not ATX_HEADING.match(previous_line) and not SETEXT_HEADING.fullmatch(previous_line)
              and (underline := SETEXT_HEADING.fullmatch(line))):
            yield index - 1, 1 if underline[1][0] == "=" else 2, f"{previous_line}\n{line}"
        previous_index, previous_line = index, line


def _referenced_footnotes(lines: list[str], context: str) -> tuple[str, ...] | None:
    labels = dict.fromkeys(FOOTNOTE_REFERENCE.findall(context))
    if not labels:
        return ()
    definitions = {}
    for index, line in unfenced_lines(lines):
        definition = FOOTNOTE_DEFINITION.match(line)
        if not definition or (label := definition[1]) not in labels:
            continue
        if label in definitions:
            return None
        end = index + 1
        while end < len(lines) and (not lines[end].strip() or lines[end].startswith(("    ", "\t"))):
            end += 1
        definitions[label] = "\n".join(lines[index:end]).rstrip()
    if labels.keys() - definitions.keys():
        return None
    return tuple(definitions[label] for label in labels if definitions[label] not in context)


def _adjacent_paragraph(lines: list[str], *, before: bool) -> str:
    text = "\n".join(lines).strip()
    paragraphs = re.split(r"\n[ \t]*\n", text)
    return paragraphs[-1] if before else paragraphs[0]


def source_context(text: str, start: int, end: int, quote: str) -> str:
    """Provide the enclosing section, table labels, and local qualifications."""
    lines = text.split("\n")
    start -= 1
    passage = "\n".join(lines[start:end])
    if quote not in passage:
        return quote

    headings: list[tuple[int, str]] = []
    floor, ceiling = 0, len(lines)
    for index, level, heading in markdown_headings(lines):
        if index >= end:
            ceiling = index
            break
        if index > start:
            continue
        while headings and headings[-1][0] >= level:
            headings.pop()
        headings.append((level, heading))
        floor = min(start, index + heading.count("\n") + 1)

    left, right = start, end
    table_header = ""
    if any("|" in line for line in lines[start:end]):
        while left > floor and "|" in lines[left - 1]:
            left -= 1
        while right < ceiling and "|" in lines[right]:
            right += 1
        if left + 1 < start and TABLE_DIVIDER.fullmatch(lines[left + 1]):
            table_header = lines[left][:350]
        else:
            left, right = start, end

    offset = passage.index(quote)
    section = "\n".join(heading for _, heading in headings)[-400:]
    before = _adjacent_paragraph(lines[floor:left], before=True)[-350:]
    after = _adjacent_paragraph(lines[right:ceiling], before=False)[:350]
    quoted_context = passage[max(0, offset - 150):offset + len(quote) + 150]
    result = "\n\n".join(piece for piece in (section, before, table_header, quoted_context, after) if piece)
    footnotes = _referenced_footnotes(lines, result)
    if footnotes is not None:
        expanded = "\n\n".join((result, *footnotes))
        if len(expanded) <= CONTEXT_LIMIT:
            return expanded
    return result[:CONTEXT_LIMIT - 50] + "\n\nReferenced context is incomplete."


def _is_text(path: str) -> bool:
    return PurePosixPath(path).suffix.casefold() in TEXT_EXTENSIONS


def _is_document(path: str) -> bool:
    name = PurePosixPath(path).name
    return (_is_text(path) or is_model_card_path(path) or bool(EXTENSIONLESS_DOC.fullmatch(name))
            or ("." not in name and named_transparency_kind(path) is not None))


def named_transparency_kind(path: str) -> str | None:
    name = re.sub(r"[-_ ]+", "-", PurePosixPath(path).stem.casefold())
    if re.fullmatch(r"(?:(?:known|model)-)?limitations?", name):
        return "limitation"
    if re.fullmatch(r"(?:model-)?intended-use", name):
        return "intended_use"
    return None


def _disclosure_notebook(path: str) -> bool:
    notebook = PurePosixPath(path)
    directories = notebook.parts[:-1]
    return (any(part.casefold() in DOCUMENTATION_DIRECTORIES for part in directories)
            or any(MODEL_CARD.search(part) for part in (*directories, notebook.stem))
            or named_transparency_kind(path) is not None)


def is_model_card_path(path: str) -> bool:
    file = PurePosixPath(path)
    named_card = (_is_text(path) or not file.suffix) and MODEL_CARD.search(file.stem)
    return bool(named_card or (_is_text(path) and any(MODEL_CARD.search(part) for part in file.parts[:-1])))


def _linked_path(target: str, source: str, snapshot: RepositorySnapshot) -> str | None:
    try:
        url = urlsplit(target)
    except ValueError:
        return None
    if not url.path or url.query:
        return None
    path = unquote(url.path)
    if url.scheme or url.netloc:
        if url.scheme != "https" or url.netloc.casefold() != "github.com":
            return None
        prefix = f"/{snapshot.repository.full_name}/blob/"
        if not path.casefold().startswith(prefix.casefold()):
            return None
        ref_path = path[len(prefix):]
        for ref in sorted((snapshot.default_branch, snapshot.commit_sha), key=len, reverse=True):
            if ref_path.startswith(f"{ref}/"):
                path = "/" + ref_path[len(ref) + 1:]
                break
        else:
            return None

    resolved = posixpath.normpath(
        path.lstrip("/") if path.startswith("/") else posixpath.join(posixpath.dirname(source), path)
    )
    if resolved in {".", ".."} or resolved.startswith("../") or "\\" in resolved:
        return None
    if any(ord(character) < 32 for character in resolved):
        return None
    return resolved
