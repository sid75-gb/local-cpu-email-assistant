import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from bs4 import BeautifulSoup

# ~4,200 chars ≈ ~1,050 tokens, safely leaving headroom inside n_ctx=2048
# for the system prompt, task instructions, and generated output.
DEFAULT_MAX_CHARS = 4200

HTML_TAG_RE = re.compile(
    r"<(?:html|head|body|div|p|br|table|tr|td|style|script|span|a|ul|ol|li|b|strong)\b",
    re.IGNORECASE,
)

# Patterns that mark the beginning of older quoted reply threads
REPLY_SPLIT_PATTERNS = [
    re.compile(r"(?im)^\s*-{2,}\s*Original Message\s*-{2,}\s*$"),
    re.compile(r"(?im)^\s*_{10,}\s*$"),
    re.compile(
        r"(?im)^\s*On\s+.{5,120}(?:\n.{0,80})?\bwrote:\s*$"
    ),
    re.compile(r"(?im)^\s*From:\s+.+\n\s*(?:Sent|Date):\s+.+"),
]

# Legal footers, confidentiality boilerplate, and standard signature markers
FOOTER_SPLIT_PATTERNS = [
    re.compile(
        r"(?im)^\s*(?:CONFIDENTIALITY NOTICE|DISCLAIMER)\s*:?.*$"
    ),
    re.compile(
        r"(?im)^\s*This e-?mail(?: and any attachments)? (?:is|are) confidential.*$"
    ),
    re.compile(
        r"(?im)^\s*Please consider the environment before printing.*$"
    ),
    re.compile(r"(?m)^\s*--\s*$"),
    re.compile(
        r"(?im)^\s*Sent from (?:my )?(?:iPhone|iPad|Android|Samsung|Galaxy|Outlook|Mail).*$"
    ),
]


@dataclass
class CleanedEmail:
    cleaned_text: str
    original_chars: int
    cleaned_chars: int
    reduction_pct: float
    est_tokens_before: int
    est_tokens_after: int
    was_truncated: bool

    def to_dict(self) -> dict:
        return asdict(self)


def strip_html(text: str) -> str:
    """Convert HTML email bodies to clean plain text while removing CSS/JS."""
    if not HTML_TAG_RE.search(text):
        return text

    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["script", "style", "head", "meta", "link", "noscript"]):
        tag.decompose()

    # Preserve readable line breaks across block tags
    for br in soup.find_all("br"):
        br.replace_with("\n")

    return soup.get_text(separator="\n")


def remove_quoted_replies(text: str) -> str:
    """Strip nested reply chains and '>' quoted lines while keeping the latest message."""
    cut_text = text
    for pattern in REPLY_SPLIT_PATTERNS:
        match = pattern.search(cut_text)
        if match:
            cut_text = cut_text[: match.start()]

    # Remove remaining inline '>' quoted lines
    kept_lines = [
        line for line in cut_text.splitlines()
        if not line.lstrip().startswith(">")
    ]
    result = "\n".join(kept_lines).strip()

    # Safety fallback: if the entire email was a forwarded/quoted block, don't return empty
    return result if result else text


def remove_footers_and_signatures(text: str) -> str:
    """Drop standard '--' signatures, mobile footers, and legal disclaimers."""
    cut_text = text
    for pattern in FOOTER_SPLIT_PATTERNS:
        match = pattern.search(cut_text)
        if match:
            candidate = cut_text[: match.start()].strip()
            if candidate:
                cut_text = candidate
    return cut_text


def normalize_whitespace(text: str) -> str:
    """Remove zero-width chars and collapse redundant spaces/blank lines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def clean_email(raw_text: str, max_chars: int = DEFAULT_MAX_CHARS) -> CleanedEmail:
    """Run the full deterministic email preprocessing pipeline."""
    original_chars = len(raw_text)

    text = strip_html(raw_text)
    text = normalize_whitespace(text)
    text = remove_quoted_replies(text)
    text = remove_footers_and_signatures(text)
    text = normalize_whitespace(text)

    was_truncated = False
    if len(text) > max_chars:
        head_budget = int(max_chars * 0.6)
        tail_budget = int(max_chars * 0.4)
        head = text[:head_budget].rsplit(" ", 1)[0].rstrip()
        tail = text[-tail_budget:].split(" ", 1)[-1].lstrip()
        text = f"{head}\n\n[...middle section trimmed for memory safety...]\n\n{tail}"
        was_truncated = True

    cleaned_chars = len(text)
    reduction_pct = (
        round((1 - (cleaned_chars / original_chars)) * 100, 1)
        if original_chars > 0
        else 0.0
    )

    return CleanedEmail(
        cleaned_text=text,
        original_chars=original_chars,
        cleaned_chars=cleaned_chars,
        reduction_pct=reduction_pct,
        est_tokens_before=max(1, original_chars // 4) if original_chars else 0,
        est_tokens_after=max(1, cleaned_chars // 4) if cleaned_chars else 0,
        was_truncated=was_truncated,
    )


if __name__ == "__main__":
    samples_path = Path(__file__).resolve().parent / "test_samples.json"
    samples = json.loads(samples_path.read_text(encoding="utf-8"))

    print("=== EMAIL CLEANER VERIFICATION ===\n")
    for sample in samples:
        res = clean_email(sample["raw_email"])
        print(
            f"[{sample['id']}] {res.original_chars} -> {res.cleaned_chars} chars "
            f"(-{res.reduction_pct}%) | ~{res.est_tokens_before} -> ~{res.est_tokens_after} tokens"
        )
        print(f"Cleaned output:\n{res.cleaned_text}\n" + "-" * 50)