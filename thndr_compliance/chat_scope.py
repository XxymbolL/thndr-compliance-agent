"""Resolve explicit revision references before answering from a pinned snapshot."""

import re
from urllib.parse import unquote, urlsplit

from thndr_compliance.github import COMMIT_SHA, GitHubClient, GitHubError, RepositorySnapshot

GITHUB_LINK = re.compile(r"(?<![\w.-])(?:https?://)?github\.com/[^\s<>`]+", re.I)
REPO_SLUG = re.compile(r"(?<![\w./-])([a-z\d][a-z\d-]{0,38}/[\w.-]{1,100})(?![\w/-])", re.I | re.ASCII)
NON_REPO_SLUGS = {"and/or", "yes/no", "pass/fail", "fail/unknown", "mit/apache", "input/output", "true/false"}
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


def _github_parts(link: str) -> list[str]:
    url = urlsplit(link if "://" in link else f"//{link}")
    return unquote(url.path).strip("/").split("/")


def _repository_mismatch(question: str, snapshot: RepositorySnapshot) -> str | None:
    named = []
    for link in GITHUB_LINK.finditer(question):
        parts = _github_parts(link.group().rstrip(".,!;?)]"))
        if len(parts) >= 2:
            named.append("/".join(parts[:2]).removesuffix(".git"))
    question = GITHUB_LINK.sub("", question)
    # Branches and document paths can also contain a slash.
    question = REVISION.sub("", question)
    for match in REPO_SLUG.finditer(question):
        name = match[1].rstrip(".")
        if (name.casefold() not in NON_REPO_SLUGS and not re.fullmatch(r"\d+/\d+", name)
                and not name.lower().endswith((".md", ".rst", ".txt", ".py", ".json"))):
            named.append(name.removesuffix(".git"))
    active = snapshot.repository.full_name
    for name in named:
        if name.casefold() != active.casefold():
            checks = []
            if re.search(r"\b(?:licen[cs]\w*|spdx|lisensi)\b", question, re.I):
                checks.append("its SPDX license")
            if re.search(r"\b(?:security|vulnerabilit\w*|keamanan)\b", question, re.I):
                checks.append("its vulnerability reporting policy")
            next_step = f" Before signing off, verify {' and '.join(checks)} in that assessment." if checks else ""
            return (
                f"This report assesses {active} at commit {snapshot.commit_sha}. "
                f"Run a separate assessment for {name} at its own commit.{next_step}"
            )
    return None


def revision_mismatch(question: str, github: GitHubClient, snapshot: RepositorySnapshot) -> str | None:
    if mismatch := _repository_mismatch(question, snapshot):
        return mismatch
    references: list[tuple[str, str]] = []
    for link in GITHUB_LINK.finditer(question):
        parts = _github_parts(link.group().rstrip(".,!;?)]"))
        if len(parts) < 4 or parts[2] not in ("blob", "tree", "commit", "releases"):
            continue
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
