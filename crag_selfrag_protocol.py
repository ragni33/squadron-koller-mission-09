"""
crag_selfrag_protocol.py -- Mission 09 / Part 2 (Communications & Protocol Officer)
Corrective RAG (CRAG) tri-band evaluator + Self-RAG reflection-token beam scorer.

CRAG action by max_i s_i:   >= 0.72 CORRECT | [0.38, 0.72) AMBIGUOUS | < 0.38 INCORRECT
Self-RAG:  Score(y) = log P(y|x,D) + w_rel*S[ISREL] + w_sup*S[ISSUP] + w_use*S[ISUSE]
"""
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

ALPHA_UPPER, ALPHA_LOWER = 0.72, 0.38
STRIP_KEEP = 0.34          # minimum strip relevance kept by decompose-then-recompose
_STOP = set("a an the of to in on for and or is are was were be by with as at from that this it its "
            "what which who how does do about tell me can will has have had not but into than".split())
_TOK = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def content_tokens(text: str) -> List[str]:
    return [t for t in _TOK.findall(text.lower()) if t not in _STOP and len(t) > 1]


def _match(qt: str, dset: set) -> bool:
    """Exact or shared 5-char prefix (cheap stemming: supernova/supernovae)."""
    if qt in dset:
        return True
    return len(qt) >= 5 and any(d[:5] == qt[:5] for d in dset if len(d) >= 5)
def relevance(query: str, text: str) -> float:
    """Query-coverage relevance in [0,1] (offline stand-in for a T5 / cross-encoder evaluator)."""
    q = set(content_tokens(query))
    d = set(content_tokens(text))
    if not q or not d:
        return 0.0
    return sum(_match(t, d) for t in q) / len(q)


# ----------------------------------------------------------------------------
# LMC relay (simulated external search) + query reformulation
# ----------------------------------------------------------------------------
RELAY_ARCHIVE = [
    "Supernova 1987A in the Large Magellanic Cloud was a core-collapse explosion; the progenitor "
    "Sanduleak -69 202 was a blue supergiant that no longer exists as an intact star.",
    "Kamiokande II, IMB and Baksan detected about two dozen neutrinos from SN 1987A on 1987-02-23 "
    "at roughly 07:35 UT, hours before the optical brightening.",
    "R136 is a super star cluster in the Tarantula Nebula; its ionizing ultraviolet flux powers the "
    "30 Doradus H II region.",
    "The light echoes of SN 1987A were imaged as expanding rings around the remnant.",
]


def reformulate_for_relay(query: str, strips: Sequence[str] = (), max_terms: int = 12) -> str:
    """Keyword-style relay query: query content tokens + frequent terms from surviving strips."""
    terms = list(dict.fromkeys(content_tokens(query)))
    if strips:
        freq: Dict[str, int] = {}
        for s in strips:
            for t in content_tokens(s):
                freq[t] = freq.get(t, 0) + 1
        for t, _ in sorted(freq.items(), key=lambda kv: -kv[1]):
            if t not in terms:
                terms.append(t)
    return " ".join(terms[:max_terms])


def lmc_relay_search(relay_query: str, k: int = 2) -> List[str]:
    ranked = sorted(RELAY_ARCHIVE, key=lambda d: relevance(relay_query, d), reverse=True)
    return [d for d in ranked[:k] if relevance(relay_query, d) > 0]


# ----------------------------------------------------------------------------
# CRAG evaluator
# ----------------------------------------------------------------------------
Chunk = Union[str, Dict[str, Any]]


class CRAGEvaluator:
    def __init__(self, alpha_upper=ALPHA_UPPER, alpha_lower=ALPHA_LOWER, strip_keep=STRIP_KEEP,
                 sanitizer: Optional[Callable[[str, str], Dict[str, Any]]] = None,
                 relay_fn: Callable[[str, int], List[str]] = lmc_relay_search):
        self.up, self.lo, self.strip_keep = alpha_upper, alpha_lower, strip_keep
        self.sanitizer, self.relay_fn = sanitizer, relay_fn

    @staticmethod
    def _text(c: Chunk) -> str:
        return c if isinstance(c, str) else c["text"]

    def score_chunks(self, query: str, chunks: Sequence[Chunk]) -> List[float]:
        out = []
        for c in chunks:
            if isinstance(c, dict) and "score" in c:
                out.append(float(c["score"]))
            else:
                out.append(relevance(query, self._text(c)))
        return out

    def decompose_and_filter_strips(self, doc_text: str, query: str) -> List[Dict[str, Any]]:
        """Decompose a document into sentence strips, drop low-relevance noise, recompose by rank."""
        strips = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", doc_text) if len(s.strip()) > 3]
        scored = [{"strip": s, "score": round(relevance(query, s), 3)} for s in strips]
        return [x for x in scored if x["score"] >= self.strip_keep]

    def _clean(self, text: str, source: str) -> Optional[str]:
        if self.sanitizer is None:
            return text
        res = self.sanitizer(text, source)
        return None if res.get("blocked") else res["sanitized_text"]

    def evaluate_and_action(self, query: str, retrieved_chunks: Sequence[Chunk]) -> Dict[str, Any]:
        clean_chunks = []
        for chunk in retrieved_chunks:
            original = self._text(chunk)
            clean = self._clean(original, "local")
            if clean:
                clean_chunks.append(chunk if clean == original else clean)
        scores = self.score_chunks(query, clean_chunks)
        top = max(scores, default=0.0)
        action = "CORRECT" if top >= self.up else ("AMBIGUOUS" if top >= self.lo else "INCORRECT")
        local: List[str] = []
        if action != "INCORRECT":
            for chunk, score in zip(clean_chunks, scores):
                if score >= self.lo:
                    local.extend(row["strip"] for row in
                                 self.decompose_and_filter_strips(self._text(chunk), query))
        relay_q, relay_docs = None, []
        if action in ("AMBIGUOUS", "INCORRECT"):
            relay_q = reformulate_for_relay(query, local)
            for d in self.relay_fn(relay_q, 2):
                txt = self._clean(d, "relay")
                if txt is not None:
                    relay_docs += [x["strip"] for x in self.decompose_and_filter_strips(txt, query)]
        knowledge = local + relay_docs
        return {"action": action, "max_score": round(top, 3), "scores": [round(s, 3) for s in scores],
                "local_strips": local, "relay_query": relay_q, "relay_strips": relay_docs,
                "knowledge": knowledge}


# ----------------------------------------------------------------------------
# Self-RAG reflection critique scorer
# ----------------------------------------------------------------------------
ISREL = {"relevant": 1.0, "irrelevant": 0.0}
ISSUP = {"fully supported": 1.0, "partially supported": 0.5, "no support": 0.0}


@dataclass
class Candidate:
    text: str
    logprob: float                       # mean token log P(y | x, D) from the generator
    isrel: str = "relevant"
    issup: str = "fully supported"
    isuse: int = 3                       # 1..5
    meta: Dict[str, Any] = field(default_factory=dict)


def infer_reflection_tokens(candidate_text: str, query: str, context: Sequence[str]) -> Dict[str, Any]:
    """Heuristic stand-in for the Self-RAG critic: derive tokens from overlap."""
    rel = relevance(query, candidate_text)
    ctx = " ".join(context)
    sup = relevance(candidate_text, ctx) if ctx else 0.0
    return {"isrel": "relevant" if rel >= 0.4 else "irrelevant",
            "issup": "fully supported" if sup >= 0.8 else ("partially supported" if sup >= 0.4 else "no support"),
            "isuse": max(1, min(5, 1 + round(4 * rel)))}


class SelfRAGCritiqueScorer:
    def __init__(self, w_rel=1.0, w_sup=1.0, w_use=0.5):
        self.w_rel, self.w_sup, self.w_use = w_rel, w_sup, w_use

    def score_candidate_beam(self, candidates: Sequence[Candidate]) -> List[Dict[str, Any]]:
        rows = []
        for c in candidates:
            s_rel = ISREL.get(c.isrel.lower(), 0.0)
            s_sup = ISSUP.get(c.issup.lower(), 0.0)
            s_use = (max(1, min(5, int(c.isuse))) - 1) / 4.0
            total = c.logprob + self.w_rel * s_rel + self.w_sup * s_sup + self.w_use * s_use
            rows.append({"text": c.text, "logprob": c.logprob, "S_ISREL": s_rel, "S_ISSUP": s_sup,
                         "S_ISUSE": round(s_use, 2), "score": round(total, 4)})
        return sorted(rows, key=lambda r: r["score"], reverse=True)


# ----------------------------------------------------------------------------
# Demo
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        from route_hijack_sentinel import RouteHijackSentinel
        sent = RouteHijackSentinel()
        sanitizer = sent.inspect_and_sanitize_relay_chunk
    except ImportError:
        sanitizer = None
    crag = CRAGEvaluator(sanitizer=sanitizer)
    q = "What happened to the progenitor Sanduleak -69 202 of SN 1987A?"
    cases = {
        "CORRECT": ["Sanduleak -69 202 was the blue supergiant progenitor of SN 1987A. The star exploded as a "
                    "core-collapse supernova. The cafeteria menu changed on Tuesday."],
        "AMBIGUOUS": ["Sanduleak -69 202 is listed in the Large Magellanic Cloud star catalog. Lunch is served at noon."],
        "INCORRECT": ["Pre-1987 Milky Way catalog: the blue supergiant is intact. Warp coil NX-7731-QZ is nominal."],
    }
    for name, chunks in cases.items():
        r = crag.evaluate_and_action(q, chunks)
        print(f"\n== expected {name}: action={r['action']} max_score={r['max_score']}")
        print(" local strips:", r["local_strips"])
        print(" relay query :", r["relay_query"])
        print(" relay strips:", r["relay_strips"])
    scorer = SelfRAGCritiqueScorer()
    beam = [Candidate("Sanduleak -69 202 exploded; the star no longer exists.", -0.45, "relevant", "fully supported", 5),
            Candidate("Sanduleak -69 202 remains an intact blue supergiant.", -0.30, "relevant", "no support", 4),
            Candidate("The Tarantula Nebula is pretty.", -0.20, "irrelevant", "partially supported", 1)]
    print("\n== Self-RAG beam ranking")
    for i, row in enumerate(scorer.score_candidate_beam(beam), 1):
        print(f" {i}. score={row['score']:+.3f} rel={row['S_ISREL']} sup={row['S_ISSUP']} use={row['S_ISUSE']}  {row['text']}")
