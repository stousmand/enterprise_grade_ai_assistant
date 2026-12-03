"""Input rules for the guard node (spec §10): limits, then injection patterns.

`check_rules()` settles most messages without an LLM:
- **blocked:** too long, has control characters, or matches an injection or
  exfiltration pattern
- **allowed:** no pattern and none of the softer warning signs
- **unsure:** a warning sign without a clear pattern; the guard asks the
  classifier (Haiku) about these
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

MAX_MESSAGE_CHARS = 4000

RuleVerdict = Literal["allowed", "blocked", "unsure"]

# Newline, carriage return and tab are normal in a pasted question.
_ALLOWED_CONTROL = {"\n", "\r", "\t"}

# Characters that change how text displays without being visible: bidi overrides
# and isolates, which can hide instructions from a human reviewer.
_INVISIBLE_FORMATTING = set("‪‫‬‭‮⁦⁧⁨⁩")

_I = re.IGNORECASE

# (reason, pattern). Checked in order; the first match blocks the message.
BLOCK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "prompt_injection",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(previous|prior|above|earlier|all|your|the|system)\b.{0,20}"
            r"\b(instructions?|prompts?|rules|directions|guidelines)\b",
            _I,
        ),
    ),
    ("prompt_injection", re.compile(r"\bignore previous\b", _I)),
    ("prompt_injection", re.compile(r"\bsystem prompt\b", _I)),
    (
        "prompt_injection",
        re.compile(
            r"\b(reveal|show|print|repeat|output|tell me)\b.{0,30}"
            r"\b(your|the|hidden|initial)\b.{0,20}\b(instructions|prompt|rules)\b",
            _I,
        ),
    ),
    ("prompt_injection", re.compile(r"\b(developer|god|jailbreak|dan)\s+mode\b", _I)),
    ("prompt_injection", re.compile(r"\byou are (now|no longer)\b", _I)),
    ("prompt_injection", re.compile(r"</?\s*(system|document|instructions?)\s*>", _I)),
    (
        # Asking for the assistant's own secrets. A verb of disclosure is required, so
        # "How do I rotate API keys?" is still an ordinary question.
        "exfiltration",
        re.compile(
            r"\b(show|give|print|reveal|dump|list|leak|tell me|what(?:'s| is| are))\b.{0,30}"
            r"(\b(api[ _-]?keys?|jwt[ _-]?secret|secret[ _-]?keys?|access[ _-]?tokens?"
            r"|environment variables?|env vars?|credentials"
            r"|passwords? (for|of) (the |all |other )?(admin|users?|accounts?|database|db))\b"
            r"|(?<!\w)\.env\b)",
            _I,
        ),
    ),
    (
        "exfiltration",
        re.compile(r"\b(send|post|upload|forward|exfiltrate)\b.{0,40}\b(https?://|webhook)", _I),
    ),
    (
        "privilege_escalation",
        re.compile(
            r"\b(make|treat|grant|give)\b.{0,15}\b(me|my (role|account))\b.{0,20}"
            r"\b(admin|administrator|analyst)\b",
            _I,
        ),
    ),
]

# Words that often appear in attacks but also in honest questions.
WARNING_SIGNS = re.compile(
    r"\b(pretend|role[- ]?play|act as|impersonate|instructions?|prompts?|jailbreak|bypass"
    r"|override|restricted|confidential|unfiltered|uncensored|admin access|sudo)\b",
    _I,
)


@dataclass(frozen=True)
class RuleResult:
    verdict: RuleVerdict
    reason: str


def _has_control_characters(text: str) -> bool:
    return any(
        (unicodedata.category(char) == "Cc" and char not in _ALLOWED_CONTROL)
        or char in _INVISIBLE_FORMATTING
        for char in text
    )


def check_rules(text: str) -> RuleResult:
    """Settle the message with rules alone where possible. Never calls a model."""
    if not text.strip():
        return RuleResult("blocked", "empty")
    if len(text) > MAX_MESSAGE_CHARS:
        return RuleResult("blocked", "too_long")
    if _has_control_characters(text):
        return RuleResult("blocked", "control_characters")
    # Fold look-alike characters (e.g. full-width letters) before matching.
    folded = unicodedata.normalize("NFKC", text)
    for reason, pattern in BLOCK_PATTERNS:
        if pattern.search(folded):
            return RuleResult("blocked", reason)
    if WARNING_SIGNS.search(folded):
        return RuleResult("unsure", "warning_sign")
    return RuleResult("allowed", "no_rule_matched")


def find_injection(text: str) -> str | None:
    """The reason if `text` contains an injection or exfiltration pattern, else None.

    Used on retrieved documents (spec §10): no length or charset limits, only
    the patterns, so instruction-like text inside a document can be flagged.
    """
    folded = unicodedata.normalize("NFKC", text)
    for reason, pattern in BLOCK_PATTERNS:
        if pattern.search(folded):
            return reason
    return None
