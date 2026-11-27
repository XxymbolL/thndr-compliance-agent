"""Conservative checks for quantitative answers and qualitative evidence."""

import re
from dataclasses import replace

from thndr_compliance.assessment import Citation
from thndr_compliance.retrieval import TOKEN

NUMERIC_QUESTION = re.compile(
    r"\b(?:how (?:many|much|often)|berapa)\b"
    r"|\b(?:what|which|by what) (?:was |is |were |are )?(?:the )?(?:exact |actual |measured |reported )?"
    r"(?:percent(?:age)?|numeric value|number)\b"
    r"|\bwhat (?:is the |was the |exact |actual |measured |reported )(?:[\w-]+ ){0,5}rate\b"
    r"|\b(?:give|provide|report|include) (?:me )?(?:an? |the )?(?:exact |numeric |measured )?"
    r"(?:percent(?:age)?|number|value in percent)\b",
    re.IGNORECASE,
)
PERCENT_QUESTION = re.compile(r"\b(?:percent(?:age)?|persen(?:tase)?)\b|%", re.IGNORECASE)
FALLBACK = re.compile(
    r"\b(?:if\s+(?:[^.!?]{0,75}\s+)?(?:unavailable|missing|unknown|undocumented|"
    r"not (?:available|reported|documented|known))|otherwise|jika[^.!?]{0,75}tidak ada)\b"
    r"|\bwhat\s+(?:can\s+(?:(?:you|we|i)\s+)?|(?:you|we|i)\s+can\s+)"
    r"(?:be\s+)?(?:verif\w*|confirm\w*|substantiate|support\w*)\b"
    r"|\bapa yang (?:bisa|dapat) diverifikasi\b",
    re.IGNORECASE,
)
QUANTITY = re.compile(r"(?<![\w.])([+−-]?\d+(?:[.,]\d+)*)(?!\w)(?:[ \t]*(%|percent\b|persen\b))?", re.I)
SPELLED_PERCENT = re.compile(
    r"\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|\w*teen|\w*ty|hundred)"
    r"(?:[- ]\w+)?\s+(?:percent|per cent)\b", re.I,
)
UNCERTAIN = re.compile(
    r"\b(?:not|no|may|might|could|hypothetical|estimated|assumed|up to|at least|approximately)\b", re.I
)
RATE = re.compile(r"\b(?:rates?|tingkat|laju)\b", re.I)
RELATIVE_MEASUREMENT = re.compile(
    r"\b(?:relative|percentage points?|percent change|compared (?:with|to)|"
    r"(?:fell|rose|increased|decreased|improved|dropped|declined|reduced|change[ds]?) by)\b", re.I,
)
RELATIVE_QUESTION = re.compile(
    r"\b(?:relative|percentage points?|percent change|by what (?:percent|percentage)|"
    r"how much (?:did|has) .{0,120}(?:change|drop|fall|rise|improve|increase|decrease))\b", re.I,
)
COHORT = re.compile(
    r"\bfor[ \t]+(?P<cohort>[\w-]+(?:[ \t]+[\w-]+){0,2})[ \t]+(?:audio|speech|speakers|recordings)\b"
    r"|\b(?P<specific>[a-z][\w-]*)-specific\b", re.I,
)

QUALITATIVE_OUTCOME = re.compile(
    r"\b(?:worse|better|more frequent|less frequent|more often|less often|more likely|less likely|"
    r"higher probability|lower probability|higher frequency|lower frequency|"
    r"occur(?:s|red)?|increase[sd]?|decrease[sd]?|drops?|decline[sd]?|degrad\w*|"
    r"omit[st]?|fails?|error-prone|reduced|variable|uneven|rare|common|"
    r"lebih (?:buruk|baik|sering|jarang)|menurun|meningkat)\b", re.I,
)
CLAUSE = re.compile(r"(?<=[.!?])\s+|[\n;]+|,?\s+\b(?:and|but|while|whereas)\s+", re.I)
NUMBERED_LINE = re.compile(r"^[ \t]*(?:[0-9]+[.)]|\([0-9]+\))[ \t]+", re.M)
REFERENCE_MARKER = re.compile(
    r"\[[0-9]+\]|\b(?:source|finding) [0-9]+\b|\bSOC[ -]?2\b|\bISO[ -]?27001\b", re.I,
)
USE_CAUTION = re.compile(
    r"\b(?:recommend(?:s|ed)? against|caution(?:s|ed)? against|advise(?:s|d)? against|"
    r"(?:do|does) not (?:recommend|advise)|"
    r"(?:never|do not|should not|must not) (?:be )?us(?:e|ed)|"
    r"not (?:recommended|appropriate|suitable|intended) (?:for|to))\b", re.I,
)
STOP = frozenset("""
    a an and are as at be been by can card citation cite did do does exact for from give had has have
    how i in is it many measured me model much number numeric observed of on or percentage percent
    per rate rates repo report reported repository say source subgroup tell than that the their them
    there these this those to verify was were what which who why will with would you dapat dengan
    yang pada berapa persentase angka apakah di ada hasil untuk apa bisa
""".split())
ALIASES = {"hallucinations": "hallucination", "halusinasi": "hallucination", "errors": "error",
           "lower": "low", "rendah": "low", "resources": "resource", "bahasa": "language",
           "languages": "language", "fell": "fall", "rose": "rise", "akurasinya": "accuracy", "akurasi": "accuracy"}


def _terms(text: str) -> set[str]:
    text = text.casefold().replace("sumber daya", "resource")
    return {ALIASES.get(word, word) for word in TOKEN.findall(text)
            if not word.isdecimal() and word not in STOP}


def _question_scope(question: str) -> set[str]:
    request = FALLBACK.split(question, maxsplit=1)[0].split("?", 1)[0]
    return _terms(request)


def _quantities(text: str) -> set[tuple[str, bool]]:
    return {(match[1].replace("−", "-"), bool(match[2])) for match in QUANTITY.finditer(text)}


def has_quantity(text: str) -> bool:
    prose = _claim_prose(text)
    return bool(QUANTITY.search(prose) or SPELLED_PERCENT.search(prose))


def _claim_prose(text: str) -> str:
    return REFERENCE_MARKER.sub("", NUMBERED_LINE.sub("", text))


def numeric_sources(question: str, answer: str, citations: tuple[Citation, ...]) -> tuple[Citation, ...]:
    """Use cited clauses covering the claimed value and the requested and asserted metrics."""
    scope = _question_scope(question) if NUMERIC_QUESTION.search(question) else set()
    needs_percent = PERCENT_QUESTION.search(question) is not None
    relative_question = RELATIVE_QUESTION.search(question) is not None
    selected = []
    answer = _claim_prose(answer)
    if SPELLED_PERCENT.search(answer):
        return ()
    for clause in CLAUSE.split(answer):
        claims = _quantities(clause)
        if not claims:
            continue
        terms = _terms(clause) | scope
        if len(claims) != 1 or not terms or (needs_percent and not all(percent for _, percent in claims)):
            return ()
        needs_rate = RATE.search(question) or RATE.search(clause)
        for citation in _citation_clauses(citations):
            relative_quote = RELATIVE_MEASUREMENT.search(citation.quote) is not None
            if (claims == _quantities(citation.quote) and terms <= _terms(citation.quote)
                    and (not NUMERIC_QUESTION.search(question) or relative_question == relative_quote)
                    and (not needs_rate or RATE.search(citation.quote))
                    and not UNCERTAIN.search(citation.quote)):
                selected.append(citation)
                break
        else:
            return ()
    return tuple(dict.fromkeys(selected))


def transparency_scope(question: str) -> set[str]:
    if not re.search(r"\b(?:intended (?:use|users?|audience)|limitations?|keterbatasan|penggunaan)\b", question, re.I):
        return set()
    return set().union(*(_terms(match["cohort"] or match["specific"]) for match in COHORT.finditer(question)))


def covers_scope(citation: Citation, scope: set[str]) -> bool:
    return scope <= _terms(citation.quote)


def qualitative_sources(question: str, citations: tuple[Citation, ...]) -> tuple[Citation, ...]:
    """Return only cited prose covering the subject and qualifiers in the metric question."""
    terms = _question_scope(question)
    if not terms:
        return ()
    return tuple(dict.fromkeys(source for source in _citation_clauses(citations)
                               if terms <= _terms(source.quote) and QUALITATIVE_OUTCOME.search(source.quote)
                               and not has_quantity(source.quote)))


def _citation_clauses(citations: tuple[Citation, ...]):
    for citation in citations:
        for clause in CLAUSE.split(citation.quote):
            quote = clause.strip()
            if quote:
                yield replace(citation, quote=quote)
