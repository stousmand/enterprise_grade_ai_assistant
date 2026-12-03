"""Redact personal data from answers before they're sent (spec §10).

Covers email addresses, card numbers (13–19 digits passing the Luhn check),
IBANs, bank account numbers (8–12 digits) and international phone numbers.
Identifiers the assistant cites, such as `INC-2041` or `[POL-014#2]`, dates and
amounts are left alone.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
# A run of digits, possibly grouped by single spaces or dashes, not glued to
# letters or other digits (so "INC-2041" and "POL-014#2" never match).
DIGIT_RUN = re.compile(r"(?<![\w#-])\d(?:[ -]?\d){7,18}(?![\w#])")
PHONE = re.compile(r"(?<!\w)\+\d{1,3}(?:[ -]?\(?\d{1,4}\)?){2,5}(?!\w)")

MASKS = {
    "email": "[redacted email]",
    "card": "[redacted card number]",
    "iban": "[redacted IBAN]",
    "account": "[redacted account number]",
    "phone": "[redacted phone number]",
}


@dataclass
class Redaction:
    text: str
    counts: Counter = field(default_factory=Counter)

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def luhn_valid(digits: str) -> bool:
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _digit_run(match: re.Match[str], counts: Counter) -> str:
    if ISO_DATE.fullmatch(match.group(0)):
        return match.group(0)
    digits = re.sub(r"\D", "", match.group(0))
    if 13 <= len(digits) <= 19 and luhn_valid(digits):
        counts["card"] += 1
        return MASKS["card"]
    if 8 <= len(digits) <= 12:
        counts["account"] += 1
        return MASKS["account"]
    return match.group(0)


def redact(text: str) -> Redaction:
    """The text with personal data masked, and how many of each kind were found."""
    counts: Counter = Counter()

    def mask(kind: str):
        def replace(match: re.Match[str]) -> str:
            counts[kind] += 1
            return MASKS[kind]

        return replace

    text = EMAIL.sub(mask("email"), text)
    text = IBAN.sub(mask("iban"), text)
    text = PHONE.sub(mask("phone"), text)
    text = DIGIT_RUN.sub(lambda m: _digit_run(m, counts), text)
    return Redaction(text=text, counts=counts)
