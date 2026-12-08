"""Small text utilities shared by ingestion, retrieval and evaluation."""
import re

STOPWORDS = frozenset(
    """a an the and or but if then else of to in on at by for with from as is are was were be been being
    this that these those it its it's they them their there here what which who whom whose when where why how
    do does did doing done have has had having can could should would may might must will shall not no nor
    so such than too very just only also about into over under again further once all any both each few more
    most other some own same up down out off i me my we our you your he him his she her us
    please tell explain describe give list according document documents say says said
    long much many often quickly soon mean means get gets used uses use""".split()  # interrogative modifiers
)

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_CITATION = re.compile(r"\[(\d+)\]")
_HEADING_LINE = re.compile(r"(?m)^([A-Z][^\n.!?:;,]{0,58})\n(?=[A-Z(])")
_CIT_AFTER_STOP = re.compile(r"([.!?])[ \t]+((?:\[\d+\][ \t]*)+)")
_CITATION_ONLY = re.compile(r"^(\[\d+\][\s,]*)+[.]?$")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-\.%$]*[A-Za-z0-9%]|[A-Za-z0-9]")
_NUMBER = re.compile(r"(?<![A-Za-z])\$?\d[\d,]*(?:\.\d+)?%?")


def clean_text(text: str) -> str:
    """Normalise whitespace and remove common PDF extraction artefacts."""
    text = text.replace("\x00", " ").replace("­", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)          # de-hyphenate line breaks
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Rule-based sentence splitter (no NLTK download required)."""
    out: list[str] = []
    # "Claim one. [1] Claim two." -> "Claim one [1]. Claim two." so citations stay with their sentence.
    # Short lines without end punctuation are headings ("Warranty and support"): make them their own block.
    text = _HEADING_LINE.sub(lambda m: m.group(1) + ("\n\n" if len(m.group(1).split()) <= 7 else "\n"), text)
    text = _CIT_AFTER_STOP.sub(lambda m: f" {' '.join(m.group(2).split())}{m.group(1)} ", text)
    for block in re.split(r"\n\s*\n|\n(?=[-*•]\s)|\n(?=#)", text):
        block = " ".join(block.split())
        if not block:
            continue
        for s in _SENT_SPLIT.split(block):
            s = s.strip(" -*•#")
            if _CITATION_ONLY.match(s) and out:
                out[-1] = f"{out[-1]} {s}"   # re-attach "[1]" that follows a full stop
            elif len(s) >= 3:
                out.append(s)
    return out


def extract_citations(sentence: str) -> list[int]:
    return [int(n) for n in _CITATION.findall(sentence)]


def strip_citations(sentence: str) -> str:
    text = _CITATION.sub("", sentence)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)   # "receipt ." -> "receipt." (matters for NLI)
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    return [t.lower().rstrip(".") for t in _TOKEN.findall(text)]


def content_words(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and (len(t) > 2 or t.isdigit())}


def numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in _NUMBER.findall(strip_citations(text))}


def keyword_coverage(question: str, context: str) -> tuple[float, list[str]]:
    """Share of the question's content words (5-char stems) that appear in the context."""
    q_words = content_words(question)
    if not q_words:
        return 1.0, []
    ctx = {w[:5] for w in content_words(context)}
    missing = sorted(w for w in q_words if w[:5] not in ctx)
    return 1.0 - len(missing) / len(q_words), missing


_QUANTITY_Q = re.compile(r"\b(how (many|much|long|often|quickly|fast|soon|old|far)|what (percentage|percent|time|date|year)|when)\b", re.I)
_QUANTITY_A = re.compile(r"(?<![A-Za-z])\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|once|twice|daily|weekly|"
                         r"monthly|annually|yearly|every|each|hours?|minutes?|seconds?|milliseconds?|days?|weeks?|months?|"
                         r"years?|monday|tuesday|wednesday|thursday|friday|saturday|sunday|immediately|never)\b", re.I)


def expects_quantity(question: str) -> bool:
    """True for questions whose answer should contain a number, duration or time expression."""
    return bool(_QUANTITY_Q.search(question))


def has_quantity(text: str) -> bool:
    return bool(_QUANTITY_A.search(strip_citations(text)))
