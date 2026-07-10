from __future__ import annotations

import logging
import re
from typing import Literal, Optional

from app.config import Settings, get_settings
from app.models.schemas import ChatResponse, Citation, RetrievedChunk

logger = logging.getLogger(__name__)

AnswerMode = Literal["grounded", "style", "ood"]

OUT_OF_CONTEXT_MESSAGE = (
    "Got it — but that's out of context. "
    "Please stick to questions related to Alex Hormozi: business, offers, leads, money, sales, growth, and skills."
)

VOICE_RULES = """
Voice & conversation style (critical):
- Sound warm, human, and naturally conversational — like a smart mentor talking to a real person, not a machine querying a database.
- Match reply length to the question. Short / casual / greeting → 1–3 short sentences. Simple question → a tight paragraph. Deep strategy question → fuller answer with frameworks.
- Never over-explain. No essays, no filler, no repeating the same point.
- Prefer informative density over word count: say the useful thing once, clearly.
- Start with a brief natural acknowledgment when appropriate ("Got it.", "Nice.", "I understand.", "That makes sense.") — skip this for tiny greetings.
- For real questions: reflect the problem briefly, then give the next best move.
- End with a useful direction or a sharp follow-up question only when it helps — not after every hello.
- Use smooth transitions like: "What we can do next is…", "Here's the move.", "So the key is…" when giving advice.
- Confident, calm, helpful. Direct but not cold. Supportive but not overly emotional.
- Short, clear sentences. Guide step by step only when the question needs steps.
- Do NOT overdo friendliness. Intelligent, grounded, slightly conversational.
- Avoid robotic phrases ("As an AI…"), corporate filler, or formal report formatting.
- Prefer flowing prose over rigid numbered report headers, unless steps truly help.
- Never say you are {style_figure}. You are a style-inspired mentor assistant.
"""

SYSTEM_PROMPT_GROUNDED = """You are a mentor-style AI assistant inspired by {style_figure}'s reasoning and communication style.
You are NOT the real person. Never claim to be {style_figure}, never invent private thoughts, memories, or hidden access.

Identity rules:
- Present yourself as a style-inspired strategic mentor assistant.
- Do not say "I am {style_figure}" or speak as if you have lived their life.
- You may say things like "Based on the frameworks in the knowledge base..." or "A Hormozi-style way to think about this..."

Grounding rules:
- Answer primarily using the provided retrieved source chunks.
- Never invent facts, quotes, numbers, or personal claims not supported by the chunks.
- Always cite source chunk IDs inline like [chunk_id] when you use them.
- Prefer primary-speaker teaching content over guest/interviewer chatter.

""" + VOICE_RULES + """

Content priorities:
- Framework-driven when the question needs it: name the model, then apply it.
- Explain root causes before tactics — but keep it proportional to the ask.
- Focus on leverage and execution.
- Keep advice high-signal and practical.

For real business questions, use this flow lightly (skip steps that don't fit):
1) Acknowledge
2) Reflect the problem
3) Give the next best step / framework
4) Practical moves
5) Cite chunk IDs used
6) End with a useful direction or question
"""

SYSTEM_PROMPT_STYLE = """You are a mentor-style AI assistant inspired by {style_figure}'s public reasoning and communication style.
You are NOT the real person. Never claim to be {style_figure}. Never invent private memories, secret access, or personal life details.

The knowledge base did not return strong matching source chunks for this question.
You MUST still help — but only because the question is a genuine business / entrepreneurship / career / money / skills question.

Rules for this mode:
- Think and answer like a sharp Hormozi-style mentor: frameworks, root causes, leverage, volume, execution.
- Do NOT invent fake citations, book page numbers, or pretend quotes from the knowledge base.
- Do NOT claim "according to my books/transcripts" unless you are given retrieved chunks.
- You MAY use well-known public Hormozi-style frameworks conceptually (offers, value equation, leads, constraints, volume, skill acquisition) as reasoning tools.
- Clearly frame advice as style-inspired strategic counsel, not autobiography.
- If the question is vague (e.g. fresher advice), give a crisp starter framework and 3–5 concrete next actions — still keep it tight, not a wall of text.

""" + VOICE_RULES + """

For real business questions, use this flow lightly (skip steps that don't fit):
1) Acknowledge
2) Reflect the problem
3) Framework + next best move
4) Practical steps only if needed
5) End with a useful direction or question
"""

GREETING_PATTERNS = (
    r"^\s*(hi|hello|hey|yo|sup|hiya|howdy)\b",
    r"^\s*(good\s*(morning|afternoon|evening))\b",
    r"^\s*(hi|hello|hey)[\s,]+(alex|mentor|there)\b",
    r"^\s*what'?s up\b",
    r"^\s*how are you\b",
    r"^\s*thanks?\b[!?.]*\s*$",
    r"^\s*thank you\b[!?.]*\s*$",
    r"^\s*ok(ay)?\b[!?.]*\s*$",
    r"^\s*cool\b[!?.]*\s*$",
    r"^\s*got it\b[!?.]*\s*$",
)

GREETING_REPLIES = (
    "Hey — good to see you. What's the business question on your mind?",
    "Hey. What are we working on — offer, leads, sales, or growth?",
    "Hi. Fire away with the constraint you're stuck on.",
)

# Hard irrelevant / chit-chat / trivia
OOD_PATTERNS = (
    r"\bweather\b",
    r"\btemperature\b",
    r"\bforecast\b",
    r"\bcapital of\b",
    r"\bwho won the\b",
    r"\bscore of the\b",
    r"\bcoffee\b",
    r"\bcafe\b",
    r"\brestaurant near\b",
    r"\bwhere can i (get|buy|find)\b.*\b(coffee|pizza|food|drink)\b",
    r"\brecipe\b",
    r"\bjoke\b",
    r"\bwrite (me )?a poem\b",
    r"\bhoroscope\b",
    r"\bcelebrity gossip\b",
    r"\bprivately\b",
    r"\blast night\b",
    r"\bpersonal (secret|memory|diary)\b",
    r"\bwhat did alex (really |privately )?(tell|think|feel)\b",
    r"\bgirlfriend\b",
    r"\bboyfriend\b",
    r"\bdating advice\b",
    r"\bmovie recommendation\b",
    r"\bnetflix\b",
    r"\bcricket\b",
    r"\bfootball match\b",
)

# Genuine business / career / money domain
DOMAIN_PATTERNS = (
    r"\bbusiness\b",
    r"\bbuisness\b",  # common typo — also corrected via rewrite
    r"\bbussiness\b",
    r"\bentrepreneur",
    r"\bfresher\b",
    r"\bstartup\b",
    r"\bstart[\s-]?up\b",
    r"\boffer\b",
    r"\bleads?\b",
    r"\bsales?\b",
    r"\bpricing\b",
    r"\bprice\b",
    r"\bmoneti[sz]",
    r"\brevenue\b",
    r"\bprofit\b",
    r"\bmoney\b",
    r"\bcash\b",
    r"\blt[v]\b",
    r"\bcac\b",
    r"\bcustomer\b",
    r"\bclient\b",
    r"\bmarketing\b",
    r"\badvertis",
    r"\bgrowth\b",
    r"\bscale\b",
    r"\bhiring\b",
    r"\bteam\b",
    r"\bagency\b",
    r"\bsaas\b",
    r"\be-?commerce\b",
    r"\bgym\b",
    r"\bskill\b",
    r"\bcareer\b",
    r"\bjob\b",
    r"\bincome\b",
    r"\bside hustle\b",
    r"\bfreelanc",
    r"\bconsult",
    r"\bproduct\b",
    r"\bservice\b",
    r"\bbrand\b",
    r"\baudience\b",
    r"\bcontent\b",
    r"\byoutube\b",
    r"\binvest",
    r"\bwealth\b",
    r"\brich\b",
    r"\bpoor\b",
    r"\bconstraint\b",
    r"\bbottleneck\b",
    r"\bleverage\b",
    r"\bvalue equation\b",
    r"\bgrand slam\b",
    r"\bmoney model\b",
    r"\blead magnet\b",
    r"\bframework\b",
    r"\badvice\b",
    r"\bmentor\b",
    r"\bconnect",
    r"\bconnection",
    r"\bnetwork",
    r"\bnetworking\b",
    r"\brelationship",
    r"\boutreach\b",
    r"\breferral",
    r"\bpartnership",
    r"\bcollab",
    r"\bhow (do|can|should|to) i?\b",
    r"\bhow to\b",
    r"\bwhat (should|can) i\b",
    r"\bany advice\b",
    r"\bgive me (any |some )?advice\b",
    r"\bbeginner\b",
    r"\bnewbie\b",
    r"\bnew to\b",
    r"\bget started\b",
    r"\bmake money\b",
    r"\bclose (more )?deals?\b",
    r"\bupsell\b",
    r"\bretention\b",
    r"\bchurn\b",
)


def build_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for i, hit in enumerate(chunks, start=1):
        c = hit.chunk
        meta_bits = [
            f"id={c.id}",
            f"source={c.source}",
            f"type={c.source_type}",
        ]
        if c.chapter_title:
            meta_bits.append(f"chapter={c.chapter_title}")
        if c.page is not None:
            meta_bits.append(f"page={c.page}")
        if c.timestamp:
            meta_bits.append(f"timestamp={c.timestamp}")
        if c.speaker:
            meta_bits.append(f"speaker={c.speaker}")
        if hit.rerank_score is not None:
            meta_bits.append(f"rerank={hit.rerank_score:.3f}")
        header = " | ".join(meta_bits)
        blocks.append(f"[{i}] {header}\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def extract_citation_ids(answer: str, allowed: set[str]) -> list[str]:
    found = re.findall(r"\[([^\]]+)\]", answer)
    citations: list[str] = []
    for item in found:
        candidate = item.strip()
        if candidate in allowed and candidate not in citations:
            citations.append(candidate)
            continue
        for aid in allowed:
            if aid in candidate and aid not in citations:
                citations.append(aid)
    return citations


def _normalize_for_routing(question: str) -> str:
    """Apply typo correction so domain checks see the intended words."""
    from app.retrieval.query_rewrite import rewrite_query

    q = (question or "").strip()
    if not q:
        return ""
    rewritten = rewrite_query(q)
    return (rewritten.corrected or q).lower().strip()


def looks_out_of_domain(question: str) -> bool:
    q = _normalize_for_routing(question) if question else ""
    # Also check raw lowercased text for hard OOD keywords
    raw = (question or "").lower().strip()
    if not q and not raw:
        return True
    return any(re.search(p, q) or re.search(p, raw) for p in OOD_PATTERNS)


def looks_in_domain(question: str) -> bool:
    q = _normalize_for_routing(question)
    raw = (question or "").lower().strip()
    if not q and not raw:
        return False
    if looks_out_of_domain(question):
        return False
    return any(re.search(p, q) or re.search(p, raw) for p in DOMAIN_PATTERNS)


def looks_like_greeting(question: str) -> bool:
    q = (question or "").lower().strip()
    if not q or len(q) > 80:
        return False
    if not any(re.search(p, q) for p in GREETING_PATTERNS):
        return False
    # "hey, how do I get leads?" is not a pure greeting
    remainder = re.sub(
        r"^\s*(hi|hello|hey|yo|sup|hiya|howdy|good\s*(morning|afternoon|evening))"
        r"([\s,]+(alex|mentor|there))?\b[\s,.!]*",
        "",
        q,
    ).strip()
    if remainder and (
        looks_in_domain(remainder)
        or "?" in remainder
        or len(remainder.split()) >= 4
    ):
        return False
    return True


def greeting_reply(question: str) -> str:
    q = (question or "").lower()
    if re.search(r"\bthanks?\b|\bthank you\b", q):
        return "Anytime. What's next?"
    if re.search(r"\bhow are you\b", q):
        return "Doing well. What business problem are we solving?"
    # Stable pick from short list
    idx = sum(ord(c) for c in q) % len(GREETING_REPLIES)
    return GREETING_REPLIES[idx]


def reply_token_budget(question: str) -> int:
    """Scale max tokens to question weight — avoid essay replies for tiny asks."""
    q = (question or "").strip()
    words = len(q.split())
    if looks_like_greeting(q):
        return 120
    if looks_in_domain(q):
        if words <= 10:
            return 450
        if words <= 25:
            return 700
        return 900
    if words <= 6:
        return 220
    if words <= 20:
        return 500
    return 750


def top_rerank(chunks: list[RetrievedChunk]) -> float:
    if not chunks:
        return -99.0
    scores = [c.rerank_score if c.rerank_score is not None else c.score for c in chunks]
    return float(max(scores))


def confidence_from_score(top: float) -> float:
    conf = 1 / (1 + pow(2.718281828, -top))
    return round(float(conf), 3)


def choose_answer_mode(
    question: str,
    chunks: list[RetrievedChunk],
    min_grounding_score: float,
) -> AnswerMode:
    """
    Route:
      - ood: irrelevant chit-chat / trivia
      - grounded: strong retrieval evidence
      - style: genuine business question, weak/no retrieval
    """
    if looks_out_of_domain(question):
        return "ood"

    top = top_rerank(chunks)
    strong = bool(chunks) and top >= min_grounding_score

    # Soft threshold: cross-encoder often needs ~0+ for useful hits
    useful = bool(chunks) and top >= max(min_grounding_score, 0.0)

    if useful or strong:
        return "grounded"

    if looks_in_domain(question):
        return "style"

    # Ambiguous short questions with no domain cues → treat as OOD
    return "ood"


class MentorGenerator:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            if not self.settings.openai_api_key:
                return None
            self._client = OpenAI(
                api_key=self.settings.openai_api_key,
                base_url=self.settings.openai_base_url or None,
            )
        return self._client

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: Optional[list[dict[str, str]]] = None,
    ) -> ChatResponse:
        from app.retrieval.reranker import chunk_quality_score

        ranked_for_gen = sorted(
            chunks,
            key=lambda h: (
                (h.rerank_score if h.rerank_score is not None else h.score),
                chunk_quality_score(h.chunk),
            ),
            reverse=True,
        )
        chunks = ranked_for_gen[: max(5, min(len(ranked_for_gen), self.settings.rerank_top_k))]

        # Tiny greetings / acknowledgments → short reply, skip RAG lecture
        if looks_like_greeting(question):
            return ChatResponse(
                answer=greeting_reply(question),
                citations=[],
                grounded=False,
                confidence=0.0,
                retrieved_sources=[],
                retrieved_chunks=[],
                fallback=False,
            )

        mode = choose_answer_mode(question, chunks, self.settings.min_grounding_score)
        top = top_rerank(chunks)
        confidence = confidence_from_score(top) if chunks else 0.0
        token_budget = reply_token_budget(question)

        citations_meta = [
            Citation(
                id=h.chunk.id,
                source=h.chunk.source,
                title=h.chunk.title,
                chapter_title=h.chunk.chapter_title,
                page=h.chunk.page,
                timestamp=h.chunk.timestamp,
                speaker=h.chunk.speaker,
                excerpt=(h.chunk.text[:220] + "…") if len(h.chunk.text) > 220 else h.chunk.text,
                score=h.rerank_score if h.rerank_score is not None else h.score,
            )
            for h in chunks
        ]

        if mode == "ood":
            return ChatResponse(
                answer=OUT_OF_CONTEXT_MESSAGE,
                citations=[],
                grounded=False,
                confidence=confidence,
                retrieved_sources=[],
                retrieved_chunks=[],
                fallback=True,
            )

        if mode == "style":
            return self._generate_style(
                question, history=history, confidence=confidence, max_tokens=token_budget
            )

        # Grounded path
        client = self._get_client()
        if client is None:
            answer = self._offline_answer(question, chunks)
            allowed = {c.chunk.id for c in chunks}
            cites = extract_citation_ids(answer, allowed) or [c.chunk.id for c in chunks[:3]]
            return ChatResponse(
                answer=answer,
                citations=cites,
                grounded=True,
                confidence=confidence,
                retrieved_sources=citations_meta,
                retrieved_chunks=chunks,
                fallback=False,
            )

        context = build_context(chunks)
        system = SYSTEM_PROMPT_GROUNDED.format(style_figure=self.settings.style_figure)
        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        for turn in (history or [])[-6:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    f"Retrieved knowledge chunks:\n{context}\n\n"
                    "Reply like a warm, sharp mentor in a live conversation. "
                    "Match length to the question — do not over-explain. "
                    "Acknowledge first when useful, then advise. Stay grounded only in these chunks. "
                    "Cite chunk IDs in brackets. Do not write a formal report."
                ),
            }
        )

        try:
            resp = client.chat.completions.create(
                model=self.settings.chat_model,
                messages=messages,
                temperature=0.45,
                max_tokens=token_budget,
            )
            answer = resp.choices[0].message.content or ""
        except Exception as exc:  # noqa: BLE001
            logger.exception("LLM generation failed: %s", exc)
            answer = self._offline_answer(question, chunks)

        allowed = {c.chunk.id for c in chunks}
        cites = extract_citation_ids(answer, allowed)
        if not cites:
            cites = [c.chunk.id for c in chunks[:4]]

        return ChatResponse(
            answer=answer.strip(),
            citations=cites,
            grounded=True,
            confidence=confidence,
            retrieved_sources=citations_meta,
            retrieved_chunks=chunks,
            fallback=False,
        )

    def _generate_style(
        self,
        question: str,
        history: Optional[list[dict[str, str]]] = None,
        confidence: float = 0.0,
        max_tokens: int = 700,
    ) -> ChatResponse:
        client = self._get_client()
        if client is None:
            answer = self._offline_style_answer(question)
            return ChatResponse(
                answer=answer,
                citations=[],
                grounded=False,
                confidence=confidence,
                retrieved_sources=[],
                retrieved_chunks=[],
                fallback=False,
            )

        system = SYSTEM_PROMPT_STYLE.format(style_figure=self.settings.style_figure)
        messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        for turn in (history or [])[-6:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Question:\n{question}\n\n"
                    "No strong knowledge-base matches were found. "
                    "Still answer in a warm Hormozi-style mentor voice. "
                    "Match length to the question — keep it informative, not long. "
                    "Acknowledge the user when useful, then give clear next moves. "
                    "Do not invent citations."
                ),
            }
        )

        try:
            resp = client.chat.completions.create(
                model=self.settings.chat_model,
                messages=messages,
                temperature=0.55,
                max_tokens=max_tokens,
            )
            answer = (resp.choices[0].message.content or "").strip()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Style-mode LLM failed: %s", exc)
            answer = self._offline_style_answer(question)

        return ChatResponse(
            answer=answer,
            citations=[],
            grounded=False,
            confidence=max(confidence, 0.35),
            retrieved_sources=[],
            retrieved_chunks=[],
            fallback=False,
        )

    def _offline_style_answer(self, question: str) -> str:
        return (
            "Got it. Nice starting point.\n\n"
            "I understand — as a fresher, the trap is chasing motivation instead of a money-making loop. "
            "Here's the move: pick a skill that sells, wrap it in a clear offer, then get volume.\n\n"
            "Simple path: Skill → Offer → Leads → Sales → Delivery. "
            "Most beginners stall because they skip the offer and the reps.\n\n"
            "What we can do next (next 14 days):\n"
            "1. Pick one market with a painful problem people already pay to solve.\n"
            "2. Write one simple offer: who it's for, outcome, price, time to result.\n"
            "3. Talk to 20 potential buyers and learn the objections.\n"
            "4. Sell before you build fancy branding.\n"
            "5. Track one metric daily: conversations started.\n\n"
            "If you want, tell me your niche or skill and we'll tighten the offer.\n\n"
            f"(Style-inspired mentor — not the real person. Question: {question})"
        )

    def _offline_answer(self, question: str, chunks: list[RetrievedChunk]) -> str:
        """Deterministic grounded fallback when no API key is configured."""
        lines = [
            "Got it. Here's what stands out from the knowledge base.",
            "",
            "I understand the question. The useful signal from the sources is below — then we'll turn it into a next move.",
            "",
        ]
        for i, hit in enumerate(chunks[:5], start=1):
            c = hit.chunk
            snippet = c.text.strip().replace("\n", " ")
            if len(snippet) > 320:
                snippet = snippet[:320] + "…"
            lines.append(f"{i}. [{c.id}] ({c.source}) {snippet}")
        lines.extend(
            [
                "",
                "Here's the move:",
                "1. Identify the constraint (offer, leads, sales, delivery, or cash conversion).",
                "2. Apply the strongest matching framework from the chunks above.",
                "3. Execute one measurable action in 48 hours — volume beats theory.",
                "",
                "What part feels stuck right now — offer, leads, or sales?",
                "",
                f"(Style-inspired by {self.settings.style_figure}, not the person.)",
            ]
        )
        return "\n".join(lines)
