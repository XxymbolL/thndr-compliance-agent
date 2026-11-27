"""Resolve explicit revision references before answering from a pinned snapshot."""

import re
from urllib.parse import unquote, urlsplit

from thndr_compliance.github import COMMIT_SHA, GitHubClient, GitHubError, RepositorySnapshot

GITHUB_LINK = re.compile(r"https://github\.com/[^\s<>`]+", re.I)
REVISION = re.compile(
    r"\b(?:(?P<kind>release|tag|branch|commit|sha|cabang)\s*[:=]?\s+`?(?P<label>[\w][\w./-]{0,149})"
    r"|(?:at|on|in|pada)\s+`?(?P<version>v\d+(?:\.\d+)+(?:[-\w.]*)?))", re.I,
)
SHA = re.compile(r"\b[0-9a-f]{40}\b", re.I)
BRANCH_VERDICT = re.compile(
    r"\b(?:fail(?:ed)?|pass(?:ed)?|gagal|lulus|verdict|status)\b[^?.!\n]{0,55}?"
    r"\b(?:on|at|pada|di)\s+`?(?P<branch>main|master|develop)\b", re.I,
)
NON_REFERENCE = frozenset((
    "above", "active", "adds", "after", "at", "before", "by", "can", "changes", "did", "does", "from", "for",
    "has", "is", "notes", "of", "on", "previous", "policy", "recorded", "report", "should", "stays", "that",
    "the", "this", "was", "where", "which", "will", "with", "would", "yang", "ini",
))


def revision_mismatch(question: str, github: GitHubClient, snapshot: RepositorySnapshot) -> str | None:
    references: list[tuple[str, str]] = []
    for link in GITHUB_LINK.finditer(question):
        url = urlsplit(link.group().rstrip(".,!;?)]"))
        parts = unquote(url.path).strip("/").split("/")
        if len(parts) < 4 or parts[2] not in ("blob", "tree", "commit", "releases"):
            continue
        if "/".join(parts[:2]).casefold() != snapshot.repository.full_name.casefold():
            return f"This chat uses {snapshot.repository.full_name} at {snapshot.commit_sha}. Please select the requested repository."
        if parts[2:4] == ["releases", "tag"] and len(parts) > 4:
            name = "/".join(parts[4:])
            references.append((name, f"refs/tags/{name}"))
        elif parts[2] == "tree":
            name = "/".join(parts[3:])
            references.append((name, name))
        elif parts[2] == "commit" or SHA.fullmatch(parts[3]):
            references.append((parts[3], parts[3]))
        else:
            return (f"This chat uses the pinned commit {snapshot.commit_sha}. "
                    "Use a commit permalink or specify the branch for that file before comparing it.")
    question = GITHUB_LINK.sub("", question)
    for match in REVISION.finditer(question):
        kind = (match["kind"] or "tag").casefold()
        name = (match["label"] or match["version"]).rstrip(".")
        if name.casefold() in NON_REFERENCE:
            continue
        if kind in ("commit", "sha") and not re.fullmatch(r"[0-9a-f]{7,40}", name, re.I):
            continue
        ref = name
        if not name.startswith("refs/"):
            if kind in ("release", "tag"):
                ref = f"refs/tags/{name}"
            elif kind in ("branch", "cabang"):
                ref = f"refs/heads/{name}"
        references.append((name, ref))
    references.extend((match["branch"], f"refs/heads/{match['branch']}") for match in BRANCH_VERDICT.finditer(question))
    references.extend((match.group(), match.group()) for match in SHA.finditer(question))

    for name, ref in dict.fromkeys(references):
        try:
            sha = ref.lower() if COMMIT_SHA.fullmatch(ref.lower()) else github.resolve_ref(snapshot, ref)
        except GitHubError as error:
            return f"Could not verify revision {name}. {error} This chat uses the pinned commit {snapshot.commit_sha}."
        if sha is None:
            return f"GitHub could not resolve revision {name}. This chat uses the pinned commit {snapshot.commit_sha}."
        if sha != snapshot.commit_sha:
            return (f"Revision {name} points to {sha}. This chat uses the pinned commit {snapshot.commit_sha}. "
                    "Assess the requested revision before using its findings.")
    return None
