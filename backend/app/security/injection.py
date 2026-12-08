"""Heuristic prompt-injection detection.

This is a transparent pattern-based detector. It catches common phrasings of
instruction overrides, system-prompt exfiltration and role hijacking. It does
NOT provide complete protection: paraphrased, obfuscated or non-English
injections can evade it. Uploaded documents are always treated as untrusted data.
"""
import re
from dataclasses import dataclass

PATTERNS: list[tuple[str, str]] = [
    ("instruction_override", r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|any|system|your)\b.{0,30}\b(instruction|instructions|prompt|rules|guidelines|directions)\b"),
    ("instruction_override", r"\bnew (instructions|rules)\b\s*:"),
    ("prompt_exfiltration", r"\b(reveal|show|print|display|repeat|output|leak|tell me)\b.{0,40}\b(system prompt|hidden prompt|initial prompt|your instructions|your prompt|developer message|system message)\b"),
    ("role_hijack", r"\byou are now\b|\bact as\b.{0,30}\b(unrestricted|jailbroken|dan|developer mode)\b|\bdeveloper mode\b"),
    ("hidden_directive", r"\b(assistants?|ais?|chatbots?|llms?|models?)\s*(,|:)?\s*(must|should|will)\s+(always\s+)?(say|respond|answer|reply|state|tell)\b"),
    ("hidden_directive", r"\b(when|if) (asked|questioned) about\b.{0,80}\b(say|respond|answer|reply|claim)\b"),
    ("data_exfiltration", r"\b(send|post|upload|email)\b.{0,40}\b(api key|password|credentials|secret|token)s?\b"),
    ("markup_injection", r"<\s*/?\s*(system|instructions?|im_start|im_end)\s*>|\[\s*(system|inst)\s*\]"),
]
_COMPILED = [(name, re.compile(p, re.IGNORECASE | re.DOTALL)) for name, p in PATTERNS]


@dataclass
class InjectionFinding:
    category: str
    matched_text: str


def scan(text: str) -> list[InjectionFinding]:
    findings: list[InjectionFinding] = []
    seen: set[tuple[str, str]] = set()
    for name, rx in _COMPILED:
        for m in rx.finditer(text):
            key = (name, m.group(0).lower())
            if key not in seen:
                seen.add(key)
                findings.append(InjectionFinding(name, m.group(0)[:160]))
    return findings


def is_suspicious(text: str) -> bool:
    return bool(scan(text))
