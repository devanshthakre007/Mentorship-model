from __future__ import annotations

import re
from typing import Optional


# Public-facing names / aliases for the primary knowledge speaker.
PRIMARY_ALIASES = {
    "alex hormozi",
    "hormozi",
    "alex",
    "acquisition.com",
}

GUEST_HINTS = {
    "dave ramsey",
    "chris bumstead",
    "chris williamson",
    "leila",
    "layla",
    "unspeakable",
    "guest",
    "host",
    "interviewer",
}


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def is_primary_name(name: Optional[str]) -> bool:
    if not name:
        return False
    n = normalize_name(name)
    if n in PRIMARY_ALIASES:
        return True
    return any(alias in n for alias in ("alex hormozi", "hormozi"))


def detect_conversation_mode(title: str, paragraphs: list[str]) -> str:
    """Return solo | interview | multi based on title + early transcript cues."""
    t = title.lower()
    interview_markers = (
        "interview",
        "asked me",
        "conversation",
        "podcast",
        "with ",
        "vs ",
        "confronted",
        "millionaires asked",
        "youtuber asked",
    )
    if any(m in t for m in interview_markers):
        return "interview"

    joined = " ".join(paragraphs[:4]).lower()
    dialogue_cues = (
        "welcome everyone",
        "i'm here with",
        "my friend",
        "let me ask you",
        "what do you think",
        "that's a great question",
    )
    cue_hits = sum(1 for c in dialogue_cues if c in joined)
    if cue_hits >= 2:
        return "interview"
    return "solo"


def score_hormozi_likelihood(text: str, title: str, mode: str) -> float:
    """
    Heuristic speaker attribution for unlabeled transcripts.

    YouTube JSON has no speaker labels. We bias toward Hormozi as the primary
    knowledge source, down-weight guest/interviewer turns when dialogue cues
    strongly suggest someone else is speaking.
    """
    lower = text.lower().strip()
    if not lower:
        return 0.0

    score = 0.72 if mode == "solo" else 0.55

    # First-person teaching / framework language typical of Hormozi.
    primary_cues = (
        "in my experience",
        "what i've learned",
        "the framework",
        "the offer",
        "grand slam offer",
        "value equation",
        "ltv",
        "cac",
        "acquisition.com",
        "gym launch",
        "i built",
        "i sold",
        "my companies",
        "here's the thing",
        "the reason",
        "root cause",
        "leverage",
        "constraint",
        "volume",
        "lead magnet",
        "money model",
    )
    score += 0.04 * sum(1 for c in primary_cues if c in lower)

    # Guest / interviewer patterns.
    guest_cues = (
        "alex, how",
        "alex how",
        "tell us about",
        "welcome to the show",
        "our guest",
        "thanks for having me",
        "my channel",
        "i'm dave",
        "dave ramsey",
        "as a youtuber",
        "my audience",
        "subscribers",
    )
    score -= 0.08 * sum(1 for c in guest_cues if c in lower)

    # Short reactive turns in interviews are often the other party.
    if mode == "interview" and len(lower.split()) < 18:
        score -= 0.15

    # Title-named guests appearing as "I" statements about their own brand.
    for guest in GUEST_HINTS:
        if guest in title.lower() and guest in lower and "i " in lower:
            score -= 0.05

    return max(0.0, min(1.0, score))


def attribute_speaker(
    text: str,
    title: str,
    mode: str,
    paragraph_index: int,
) -> tuple[str, float, bool]:
    """
    Returns (speaker_label, confidence, is_primary_speaker).

    For solo content, treat nearly everything as primary.
    For interviews, keep high-signal teaching turns and soft-filter guest turns.
    """
    confidence = score_hormozi_likelihood(text, title, mode)

    # Opening host intros in interviews are often Hormozi framing the guest.
    if mode == "interview" and paragraph_index == 0:
        confidence = max(confidence, 0.7)

    is_primary = confidence >= 0.42
    speaker = "Alex Hormozi" if is_primary else "Other speaker"
    return speaker, round(confidence, 3), is_primary
