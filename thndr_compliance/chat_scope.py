"""Keep explicit repository and revision references inside the active snapshot."""

import re
from urllib.parse import unquote, urlsplit

from thndr_compliance.github import RepositorySnapshot

GITHUB_LINK = re.compile(r"(?<![\w.-])(?:https?://)?github\.com/[^\s<>`]+", re.I)
SLUG = r"([a-z0-9][a-z0-9-]{0,38}/[a-z0-9_.-]{1,104})(?![\w./-])"
REPOSITORY_NAME = re.compile(r"\brepo(?:sitory)?\s+`?" + SLUG, re.I)
BARE_REPOSITORY = re.compile(
    r"(?:^|\b(?:assess|check|does|is|for|in|of|from|about|compare|with|versus|vs\.?)\s+)`?" + SLUG,
    re.I,
)
COMMIT = re.compile(r"\b(?:[0-9a-f]{40}|(?:commit|sha)\s+`?([0-9a-f]{7,39}))\b", re.I)
NAMED_REVISION = re.compile(
    r"\b(?:branch|tag|release)\s+`[^`\s]+`|\brefs/(?:heads|tags)/[\w./-]+"
    r"|\b(?:tag|release)\s+v?\d[\w.-]*"
    r"|\bbranch\s+(?:main|master|develop|[\w.-]+/[\w./-]+)\b", re.I,
)
FILE_DIRECTORIES = {"docs", "src", "tests", "reports", "assets", "examples", "models"}


def snapshot_mismatch(question: str, snapshot: RepositorySnapshot) -> str | None:
    repository = snapshot.repository.full_name
    commit = snapshot.commit_sha.casefold()
    scope = f"This chat covers {repository} at commit {snapshot.commit_sha}."
    refresh = f"{scope} Run a new assessment to check the current default branch or ask about this commit."

    def other_repository(target: str) -> str | None:
        target = target.rstrip(".").removesuffix(".git")
        if target.casefold() != repository.casefold():
            return f"{scope} Enter the GitHub URL for {target} to assess that repository."
        return None

    for match in GITHUB_LINK.finditer(question):
        link = match[0].rstrip(".,!?;)]")
        url = urlsplit(link if "://" in link else f"//{link}")
        parts = unquote(url.path).strip("/").split("/")
        if len(parts) < 2:
            continue
        if mismatch := other_repository("/".join(parts[:2])):
            return mismatch
        if len(parts) >= 4 and parts[2] in {"blob", "tree", "commit", "releases"}:
            if parts[3].casefold() != commit:
                return refresh

    question = GITHUB_LINK.sub("", question)
    if NAMED_REVISION.search(question):
        return refresh
    if any(not commit.startswith((match[1] or match[0]).casefold()) for match in COMMIT.finditer(question)):
        return refresh

    for match in REPOSITORY_NAME.finditer(question):
        if mismatch := other_repository(match[1]):
            return mismatch
    for match in BARE_REPOSITORY.finditer(question):
        target = match[1].rstrip(".").removesuffix(".git")
        owner, name = target.split("/", 1)
        if "." in name or owner.casefold() in FILE_DIRECTORIES or (owner.isdigit() and name.isdigit()):
            continue
        if mismatch := other_repository(target):
            return mismatch
    return None
