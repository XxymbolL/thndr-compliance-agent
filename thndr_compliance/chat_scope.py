"""Keep explicit repository and revision references inside the active snapshot."""

import re
from urllib.parse import unquote, urlsplit

from thndr_compliance.github import RepositorySnapshot

GITHUB_LINK = re.compile(r"(?<![\w.-])(?:https?://)?github\.com/[^\s<>`]+", re.I)
REPOSITORY_NAME = re.compile(r"\brepo(?:sitory)?\s+`?([\w.-]+/[\w.-]+)", re.I)
COMMIT = re.compile(r"\b(?:[0-9a-f]{40}|(?:commit|sha)\s+`?([0-9a-f]{7,39}))\b", re.I)
NAMED_REVISION = re.compile(r"\b(?:branch|tag|release)\s+`[^`\s]+`|\brefs/(?:heads|tags)/[\w./-]+", re.I)


def snapshot_mismatch(question: str, snapshot: RepositorySnapshot) -> str | None:
    repository = snapshot.repository.full_name
    commit = snapshot.commit_sha
    scope = f"This chat covers {repository} at commit {commit}."
    select_repository = f"{scope} Enter the other repository URL to review its evidence."
    refresh = f"{scope} Run a new assessment for the current default branch or ask about this commit."

    for match in GITHUB_LINK.finditer(question):
        link = match[0].rstrip(".,!?;)]")
        url = urlsplit(link if "://" in link else f"//{link}")
        parts = unquote(url.path).strip("/").split("/")
        if len(parts) < 2:
            continue
        if "/".join(parts[:2]).casefold().removesuffix(".git") != repository.casefold():
            return select_repository
        if len(parts) >= 4 and parts[2] in {"blob", "tree", "commit", "releases"}:
            if parts[3].casefold() != commit.casefold():
                return refresh

    question = GITHUB_LINK.sub("", question)
    for match in REPOSITORY_NAME.finditer(question):
        if match[1].rstrip(".").casefold().removesuffix(".git") != repository.casefold():
            return select_repository
    if NAMED_REVISION.search(question):
        return refresh
    if any(not commit.casefold().startswith((match[1] or match[0]).casefold()) for match in COMMIT.finditer(question)):
        return refresh
    return None
