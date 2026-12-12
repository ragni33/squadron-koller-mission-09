---
title: "Mission 09"
subtitle: "The Tarantula Relay & TorchTPU Epistemic Router"
author: "Squadron Koller · Ragni Chawala and Antoun Al Salameh"
lang: en-GB
---

**BTU · Conversational AI · Winter Semester 2026/27**  
**Waypoint** Tarantula Nebula / 30 Doradus / SN 1987A (SEC-09-LMC)

# 1. Adaptive routing and device selection

The routing score combines query complexity and one minus the coverage of the query by a known fixture fact. Route A skips retrieval below 0.30. Route B makes a single local lookup from 0.30 to below 0.80. Route C decomposes scores of 0.80 and above into subqueries. The device probe tries TorchTPU, then CUDA, then CPU. When PyTorch is unavailable, the indexer uses NumPy.

| Route | Representative fixture | Score |
| --- | --- | ---: |
| A | Speed of light question | 0.000 |
| B | Latest SN 1987A telemetry record question | 0.750 |
| C | Comparison of Kamiokande and IMB timing | 1.000 |

For the comparison query, the router’s planning model estimated 9,116 to 2,276 input tokens and 10,268.9 to 2,668.9 ms to first token. The model compares a static four-hop baseline with strip-filtered adaptive retrieval, using assumed costs. These are planning estimates, independent of the runtime cap or measured wall-clock latency.

# 2. Corrective RAG and Self-RAG

The Corrective RAG evaluator screens retrieved text before scoring it. The thresholds are 0.72 for correct and 0.38 for ambiguous. It filters sentence strips by relevance and combines eligible evidence. The offline relay is a teaching archive. The Self-RAG critic combines the candidate log probability with relevance, support, and utility values computed or supplied within the fixture.

| Test | Result |
| --- | --- |
| Progenitor evidence with unrelated text | Correct, 0.857 |
| Partial catalog evidence | Ambiguous, 0.429 |
| Unrelated evidence | Incorrect, 0.000 |
| Candidate beam | The supported candidate ranked first with a score of 2.050 |

# 3. ColBERT-style MaxSim and contradiction scoring

The indexer uses normalized hashed token embeddings. For each query token it takes the maximum similarity over the valid document tokens. A padding mask excludes unused positions. The NumPy path emulates bfloat16 rounding. The PyTorch CPU path uses actual bfloat16 tensors.

| CPU backend | Max absolute error vs FP32 | Mean absolute error | Top-10 overlap | Batched time |
| --- | ---: | ---: | ---: | ---: |
| NumPy emulation | 0.0090 | 0.0014 | 10/10 | 6.83 ms |
| PyTorch CPU | 0.0100 | 0.0015 | 10/10 | 16.22 ms |

The benchmark uses 2,000 synthetic documents. These are per-query MaxSim measurements from one CPU run. The float32 vectorized and nested-loop scores differed by at most 2.38 × 10⁻⁷.

The resolver weights fixture claims by source authority and recency. In the Sanduleak example, the 1987 telemetry fixture scored 0.5461 and the older catalog fixture scored 0.4304. The margin, 0.1157, depends on the configured weights. The ranking is a transparent comparison of supplied claims.

# 4. Relay screening and bounded reformulation

The Sentinel normalizes evidence, rejects recognized routing directives and external media markup, and strips critique metadata from source text. The local demonstration removes metadata before scoring the evidence. A Jaccard similarity of 0.85 or more stops repeated reformulation. A separate cap blocks the fourth candidate even when its wording is distinct.

| Local check | Result |
| --- | --- |
| Benign evidence | Passed the screen. |
| Source critique metadata | Removed before scoring. |
| Similar reformulation | Jaccard 0.875 caused a halt. |
| Fourth candidate | Rejected by the hop ceiling. |

The integrated demo uses only local functions and a bundled relay fixture. The thresholds and text rules are diagnostic, with coverage limited to the tested cases.

# 5. Submission and live TPU evidence

The four Python modules and Markdown source are packaged for GitHub. All four entry points ran locally. The indexer ran on CPU in both NumPy and PyTorch. The live Colab TPU v5e-1 session remains pending. Record its date, device probe, package versions, 2,000-document MaxSim latency, precision error, and any fallback before claiming TPU performance.

- [Khattab and Zaharia, ColBERT](https://arxiv.org/abs/2004.12832)

## Source appendix · adaptive_rag_tpu_router.py

```python
"""
adaptive_rag_tpu_router.py -- Mission 09 / Part 1 (Systems Architect)
AURA Subsystem 09: Adaptive RAG complexity router + TorchTPU dispatcher.

Route A: no retrieval (parametric)      score < TAU_PARAM
Route B: single-step local HBM RAG      TAU_PARAM <= score < TAU_AGENT
Route C: multi-hop agentic loop         score >= TAU_AGENT

Hardware probe order: torch_tpu -> cuda -> cpu. If PyTorch itself is missing the
module still runs (NumPy backend) so the router logic can be tested anywhere.
"""
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    import torch
    HAVE_TORCH = True
except ImportError:  # sandbox / minimal CPU install
    torch, HAVE_TORCH = None, False

TAU_PARAM, TAU_AGENT = 0.30, 0.80
# ----------------------------------------------------------------------------
# 1. Hardware probe: torch_tpu -> cuda -> cpu
# ----------------------------------------------------------------------------
@dataclass
class DeviceInfo:
    name: str                 # "tpu" | "cuda" | "cpu"
    device: Optional[Any]     # torch.device, or None on the NumPy backend
    backend: str              # "torch" | "numpy"
    note: str = ""


def get_compute_device() -> DeviceInfo:
    """Detect open-source torch_tpu (torch.device('tpu')); fall back silently."""
    if not HAVE_TORCH:
        return DeviceInfo("cpu", None, "numpy", "PyTorch not installed; NumPy backend")
    try:
        import torch_tpu  # noqa: F401  (registers the 'tpu' device type)
        dev = torch.device("tpu")
        torch.zeros(1, dtype=torch.bfloat16, device=dev)   # real allocation probe
        return DeviceInfo("tpu", dev, "torch", "torch_tpu eager mode, bfloat16 HBM")
    except Exception as exc:                                # missing pkg OR no TPU runtime
        reason = f"torch_tpu unavailable ({type(exc).__name__})"
    if torch.cuda.is_available():
        return DeviceInfo("cuda", torch.device("cuda"), "torch", reason + "; using CUDA")
    return DeviceInfo("cpu", torch.device("cpu"), "torch", reason + "; using CPU")


# ----------------------------------------------------------------------------
# 2. Query features
# ----------------------------------------------------------------------------
_WORD = re.compile(r"[A-Za-z0-9\u2212\-\.]+")
HOP_CUES = re.compile(
    r"\b(correlat\w*|cross-?\w*|between|relationship|compare|versus|vs\.?|then|after|before|"
    r"both|whether|how does|why did|impact|affect\w*|reconcile)\b", re.I)
RETRIEVAL_CUES = re.compile(
    r"\b(catalog\w*|telemetry|archive|latest|current|logged|record\w*|flux|timestamps?|"
    r"progenitor|neutrino|survey|measured)\b", re.I)
ENTITY = re.compile(r"\b(R136|SN\s?1987A|Sanduleak|30 Doradus|NGC\s?\d+|Tarantula|LMC|"
                    r"Kamiokande|IMB|Messier\s?\d+|M\d+)\b", re.I)

# Facts the base model already knows well -> Route A (parametric confidence)
PARAMETRIC_FACTS = [
    "speed of light in vacuum is about 300000 kilometres per second",
    "a light year is the distance light travels in one year",
    "the large magellanic cloud is a satellite galaxy of the milky way",
    "a supernova is the explosion of a star at the end of its life",
    "what is the capital of france paris",
    "a parsec is about 3.26 light years",
    "the tarantula nebula is an emission nebula in the large magellanic cloud",
]
_STOP = set("a an the of to in on for and or is are was were be by with as at from that this it "
            "its what which who how does do about tell me".split())


def _content(text: str) -> List[str]:
    return [t for t in (w.lower() for w in _WORD.findall(text)) if t not in _STOP and len(t) > 1]


def parametric_confidence(query: str) -> float:
    """Max token-coverage of the query by a known parametric fact, in [0, 1]."""
    q = set(_content(query))
    if not q:
        return 0.0
    best = 0.0
    for fact in PARAMETRIC_FACTS:
        f = set(_content(fact))
        best = max(best, len(q & f) / len(q))
    return best


def query_complexity(query: str) -> float:
    n_tok = len(_WORD.findall(query))
    hops = len(HOP_CUES.findall(query))
    ents = len({m.group(0).lower().replace(" ", "") for m in ENTITY.finditer(query)})
    rcue = len(RETRIEVAL_CUES.findall(query))
    c = 0.14 * hops + 0.09 * ents + 0.07 * rcue + 0.012 * max(0, n_tok - 6)
    return min(1.0, c)


# ----------------------------------------------------------------------------
# 3. Router + multi-hop decomposition
# ----------------------------------------------------------------------------
class AdaptiveRAGRouter:
    def __init__(self, tau_param=TAU_PARAM, tau_agent=TAU_AGENT, device: Optional[DeviceInfo] = None):
        self.tau_param, self.tau_agent = tau_param, tau_agent
        self.device = device or get_compute_device()

    def score(self, query: str) -> Dict[str, float]:
        conf, cx = parametric_confidence(query), query_complexity(query)
        # high complexity and low parametric confidence both push toward retrieval
        s = 0.5 * cx + 0.5 * (1.0 - conf)
        return {"parametric_confidence": round(conf, 3), "complexity": round(cx, 3),
                "score": round(s, 3)}

    def route_query(self, query: str) -> Dict[str, Any]:
        sc = self.score(query)
        s = sc["score"]
        route = "A" if s < self.tau_param else ("B" if s < self.tau_agent else "C")
        out = {"query": query, "route": route, **sc,
               "label": {"A": "No-Retrieval Parametric", "B": "Single-Step Local HBM RAG",
                         "C": "Multi-Hop Agentic Loop"}[route],
               "device": self.device.name}
        if route == "C":
            out["decomposition"] = self.decompose_multihop_query(query)
        return out

    # -- decomposition ---------------------------------------------------------
    @staticmethod
    def _split(query: str) -> List[str]:
        """Clause split (', then', ';', 'and reconcile/explain...') followed by
        'between/correlate/compare X and Y' expansion into two lookups + a join."""
        q = query.strip().rstrip("?.")
        clauses = re.split(r",?\s+(?:and\s+)?then\s+|;\s*|"
                           r"\s+and\s+(?=(?:reconcile|explain|determine|identify|compute|resolve)\b)",
                           q, flags=re.I)
        subs: List[str] = []
        for c in (c.strip() for c in clauses if len(c.strip()) > 3):
            m = re.match(r"(?:correlate|compare|relate)\s+(?:the\s+)?(.+?)\s+(?:and|with|to|vs\.?|versus)\s+(?:the\s+)?(.+)$",
                         c, re.I)
            if m:
                x, y = m.group(1).strip(), m.group(2).strip()
                subs += [f"What is known about {x}?", f"What is known about {y}?",
                         f"How are {x} and {y} related (join evidence)?"]
            else:
                subs.append(c[0].upper() + c[1:] + "?")
        if len(subs) < 2:
            subs = [q + "?", f"Verify the answer to: {q}?"]
        return subs

    def decompose_multihop_query(self, query: str, k_adaptive: int = 3, k_static: int = 5,
                                 chunk_tokens: int = 180, static_hops: int = 4,
                                 keep_ratio: float = 0.4) -> Dict[str, Any]:
        """Ordered sub-queries + MODELLED TTFT/token savings vs a static multi-hop baseline.

        Static baseline : fixed `static_hops` hops, k_static raw chunks per hop, whole
                          history re-fed to the prefill at every hop.
        Adaptive        : one hop per sub-query, k_adaptive chunks, strip-filtered
                          (keep_ratio) before being appended to the context.
        """
        subs = self._split(query)
        qt = len(_WORD.findall(query)) + 12
        # prefill throughput (tokens/s) and per-hop retrieval latency (ms): assumptions, not measurements
        thr = {"tpu": 24000, "cuda": 18000, "cpu": 900}[self.device.name]
        ret_ms = {"tpu": 6.0, "cuda": 8.0, "cpu": 35.0}[self.device.name]
        def run(hops, k, ratio):
            ctx, total_tokens = 0, 0
            for _ in range(hops):
                ctx += int(k * chunk_tokens * ratio)
                total_tokens += qt + ctx          # prefill must re-read the accumulated context
            ttft_ms = hops * ret_ms + total_tokens / thr * 1000.0
            return total_tokens, ttft_ms

        base_tok, base_ttft = run(static_hops, k_static, 1.0)
        ad_tok, ad_ttft = run(len(subs), k_adaptive, keep_ratio)
        return {"sub_queries": subs,
                "static_tokens": base_tok, "adaptive_tokens": ad_tok,
                "token_savings_pct": round(100 * (1 - ad_tok / base_tok), 1),
                "static_ttft_ms": round(base_ttft, 1), "adaptive_ttft_ms": round(ad_ttft, 1),
                "ttft_savings_pct": round(100 * (1 - ad_ttft / base_ttft), 1),
                "model": f"modelled on device={self.device.name}"}


DEMO_QUERIES = [
    "What is the speed of light?",
    "What is a light year?",
    "What is the Tarantula Nebula?",
    "What is the current spectral type of the progenitor in the Sanduleak catalog entry?",
    "Which telemetry record lists the latest neutrino timestamps from SN 1987A?",
    "Correlate the R136 ionizing UV flux with the SN 1987A neutrino timestamps and reconcile the "
    "Sanduleak -69 202 catalog entry.",
    "Compare Kamiokande and IMB neutrino arrival timestamps, then explain how they affect the "
    "SN 1987A progenitor identification.",
]

def run_local_pipeline(query, documents):
    """Retrieve and rank local fixture evidence with bounded subquery and relay calls."""
    from crag_selfrag_protocol import (
        CRAGEvaluator, Candidate, SelfRAGCritiqueScorer, infer_reflection_tokens,
        lmc_relay_search,
    )
    from route_hijack_sentinel import RouteHijackSentinel
    from torchtpu_hbm_indexer import TorchTPUHBMIndexer, EpistemicContradictionResolver, sanduleak_claims

    index = TorchTPUHBMIndexer()
    router = AdaptiveRAGRouter(device=index.dev)
    route = router.route_query(query)
    if route["route"] == "A":
        query_terms = set(_content(query))
        answer = max(PARAMETRIC_FACTS, key=lambda fact: len(query_terms & set(_content(fact))))
        return {"route": "A", "answer": answer, "local_hops": 0, "relay_hops": 0}

    index.index_documents(documents)
    sentinel = RouteHijackSentinel()
    relay_history, local_history = [], []

    def guarded_relay(relay_query, limit):
        if route["route"] != "C":
            return []
        decision = sentinel.check_loop_sponge_guard(relay_history, relay_query)
        if decision["halt"]:
            return []
        relay_history.append(relay_query)
        return lmc_relay_search(relay_query, limit)

    crag = CRAGEvaluator(
        sanitizer=sentinel.inspect_and_sanitize_relay_chunk,
        relay_fn=guarded_relay,
    )
    planned = route.get("decomposition", {}).get("sub_queries", [query])
    knowledge = []
    for subquery in planned:
        if sentinel.check_loop_sponge_guard(local_history, subquery)["halt"]:
            break
        local_history.append(subquery)
        chunks = [documents[i] for score, i in index.search(subquery) if score > 0]
        result = crag.evaluate_and_action(subquery, chunks)
        knowledge.extend(result["knowledge"])

    candidates = [Candidate(text, 0.0, **infer_reflection_tokens(text, query, knowledge))
                  for text in dict.fromkeys(knowledge)]
    ranked = SelfRAGCritiqueScorer().score_candidate_beam(candidates)
    resolution = {}
    if "sanduleak" in query.casefold():
        resolution = EpistemicContradictionResolver().resolve(sanduleak_claims())
    return {
        "route": route["route"], "answer": ranked[0]["text"] if ranked else None,
        "local_hops": len(local_history), "relay_hops": len(relay_history),
        "fixture_claim_resolution": resolution,
    }


if __name__ == "__main__":
    router = AdaptiveRAGRouter()
    print("Automated retrieval demo using local teaching fixtures.")
    print("device:", router.device)
    for q in DEMO_QUERIES:
        r = router.route_query(q)
        print(f"\n[{r['route']}] score={r['score']} (cx={r['complexity']}, par={r['parametric_confidence']}) {q}")
        if "decomposition" in r:
            d = r["decomposition"]
            for i, s in enumerate(d["sub_queries"], 1):
                print(f"    hop {i}: {s}")
            print(f"    tokens {d['static_tokens']} -> {d['adaptive_tokens']} (-{d['token_savings_pct']}%), "
                  f"TTFT {d['static_ttft_ms']} -> {d['adaptive_ttft_ms']} ms (-{d['ttft_savings_pct']}%) [{d['model']}]")
```

## Source appendix · crag_selfrag_protocol.py

```python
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
```

## Source appendix · torchtpu_hbm_indexer.py

```python
"""
torchtpu_hbm_indexer.py -- Mission 09 / Part 3 (Data & Payload Specialist)
bfloat16 ColBERT MaxSim indexer pinned in device memory (HBM) + Epistemic Contradiction Resolver.

MaxSim(Q,D) = sum_i max_j  E_Q,i . E_D,j^T        (batched: einsum "id,mjd->mij")
W(c)        = a_auth*Authority(c) + (1-a_auth)*exp(-lambda*(T_curr - T_pub))

Backend: torch (torch_tpu -> cuda -> cpu, bfloat16 tensors) when PyTorch is installed;
otherwise a NumPy backend that emulates bfloat16 rounding (round-to-nearest-even on the
top 16 bits of float32) with float32 accumulation, like the TPU MXU.
"""
import math
import re
import time
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from adaptive_rag_tpu_router import HAVE_TORCH, get_compute_device, torch

_TOK = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_STOP = set("a an the of to in on for and or is are was were be by with as at from that this it its".split())


def to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 -> bfloat16 precision (RNE), returned as float32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return r.view(np.float32)


def embed_tokens(text: str, dim: int = 128) -> Tuple[List[str], np.ndarray]:
    """Deterministic per-token embeddings: signed hashing of the word + its char trigrams."""
    toks = [t for t in _TOK.findall(text.lower()) if t not in _STOP]
    E = np.zeros((len(toks), dim), dtype=np.float32)
    for r, w in enumerate(toks):
        h = zlib.crc32(("w:" + w).encode())
        E[r, h % dim] += 1.0 if (h >> 16) & 1 else -1.0
        p = f"#{w}#"
        for i in range(len(p) - 2):
            h = zlib.crc32(("c:" + p[i:i + 3]).encode())
            E[r, h % dim] += 0.5 if (h >> 16) & 1 else -0.5
    n = np.linalg.norm(E, axis=1, keepdims=True)
    return toks, E / np.maximum(n, 1e-9)


class TorchTPUHBMIndexer:
    def __init__(self, dim: int = 128):
        self.dim, self.dev = dim, get_compute_device()
        self.use_torch = self.dev.backend == "torch"
        self.docs: List[str] = []
        self.D = self.mask = None            # pinned [M, Lmax, d] bf16 and [M, Lmax] bool
        self._D32 = None                     # float32 reference copy (for the precision study only)

    # -- 1. in-HBM token indexing ---------------------------------------------------
    def index_documents(self, docs: Sequence[str]) -> None:
        self.docs = list(docs)
        embs = [embed_tokens(d, self.dim)[1] for d in docs]
        L = max(1, max(len(e) for e in embs))
        D = np.zeros((len(docs), L, self.dim), dtype=np.float32)
        mask = np.zeros((len(docs), L), dtype=bool)
        for m, e in enumerate(embs):
            D[m, :len(e)], mask[m, :len(e)] = e, True
        self._D32 = D
        if self.use_torch:
            self.D = torch.as_tensor(D).to(device=self.dev.device, dtype=torch.bfloat16)   # pinned in HBM
            self.mask = torch.as_tensor(mask).to(self.dev.device)
        else:
            self.D, self.mask = to_bf16(D), mask

    # -- 2. vectorised ColBERT MaxSim -----------------------------------------------
    def compute_maxsim(self, query: str) -> np.ndarray:
        """Scores for every indexed document, shape [M]."""
        _, Q = embed_tokens(query, self.dim)
        if len(Q) == 0:
            return np.zeros(len(self.docs), dtype=np.float32)
        if self.use_torch:
            q = torch.as_tensor(Q).to(device=self.dev.device, dtype=torch.bfloat16)
            sim = torch.einsum("id,mjd->mij", q, self.D).float()          # bf16 MXU, fp32 accumulate
            sim = sim.masked_fill(~self.mask[:, None, :], float("-inf"))   # ignore padding tokens
            return sim.max(dim=-1).values.sum(dim=-1).cpu().numpy()
        sim = np.einsum("id,mjd->mij", to_bf16(Q), self.D)
        sim = np.where(self.mask[:, None, :], sim, -np.inf)
        return sim.max(axis=-1).sum(axis=-1)

    def maxsim_fp32(self, query: str) -> np.ndarray:
        """float32 reference (precision study only)."""
        _, Q = embed_tokens(query, self.dim)
        sim = np.einsum("id,mjd->mij", Q, self._D32)
        sim = np.where(self._mask_np()[:, None, :], sim, -np.inf)
        return sim.max(axis=-1).sum(axis=-1)

    def _mask_np(self) -> np.ndarray:
        return self.mask.cpu().numpy() if self.use_torch else self.mask

    def maxsim_python_loop(self, query: str) -> np.ndarray:
        """Naive baseline: one document and one query token at a time."""
        _, Q = embed_tokens(query, self.dim)
        out = np.zeros(len(self.docs), dtype=np.float32)
        for m in range(len(self.docs)):
            n = int(self._mask_np()[m].sum())
            Dm = self._D32[m, :n]
            out[m] = sum(max(float(np.dot(q, d)) for d in Dm) for q in Q)
        return out

    def search(self, query: str, k: int = 3) -> List[Tuple[float, int]]:
        s = self.compute_maxsim(query)
        top = np.argsort(-s)[:k]
        return [(float(s[i]), int(i)) for i in top]


# ----------------------------------------------------------------------------
# 3. Epistemic Contradiction Resolver
# ----------------------------------------------------------------------------
@dataclass
class Claim:
    text: str
    subject: str          # what the claim is about (contradictions are checked per subject)
    value: str            # asserted state, e.g. "intact" / "destroyed"
    source: str
    authority: float      # 0..1
    year: int


class EpistemicContradictionResolver:
    def __init__(self, alpha_auth: float = 0.5, lam: float = 0.05, t_curr: int = 2026):
        self.a, self.lam, self.t = alpha_auth, lam, t_curr

    def weight(self, c: Claim) -> float:
        return self.a * c.authority + (1 - self.a) * math.exp(-self.lam * (self.t - c.year))

    def resolve(self, claims: Sequence[Claim]) -> Dict[str, Any]:
        by_subject: Dict[str, List[Claim]] = {}
        for c in claims:
            by_subject.setdefault(c.subject, []).append(c)
        report = {}
        for subj, cs in by_subject.items():
            ws = sorted(((self.weight(c), c) for c in cs), key=lambda x: x[0], reverse=True)
            conflict = len({c.value for c in cs}) > 1
            win_w, win = ws[0]
            report[subj] = {
                "conflict": conflict, "winner": win.text, "winner_value": win.value,
                "weights": [(round(w, 4), c.source, c.year, c.value) for w, c in ws],
                "superseded": [c.text for w, c in ws[1:] if c.value != win.value],
                "margin": round(win_w - ws[1][0], 4) if len(ws) > 1 else None}
        return report


def sanduleak_claims() -> List[Claim]:
    return [
        Claim("Sanduleak -69 202 is an intact blue supergiant in the LMC.", "Sanduleak -69 202 state",
              "intact", "Pre-1987 Milky Way/LMC star catalog", 0.80, 1970),
        Claim("Sanduleak -69 202 exploded as a core-collapse supernova (SN 1987A); the star no longer exists.",
              "Sanduleak -69 202 state", "destroyed", "SN 1987A neutrino + optical telemetry", 0.95, 1987),
    ]


if __name__ == "__main__":
    idx = TorchTPUHBMIndexer()
    print("device:", idx.dev)
    corpus = [
        "SN 1987A neutrino burst detected by Kamiokande II and IMB at 07:35 UT",
        "R136 super star cluster supplies ionizing ultraviolet flux to the Tarantula Nebula",
        "Sanduleak -69 202 blue supergiant progenitor exploded as core-collapse supernova",
        "Warp coil NX-7731-QZ rated for warp factor 6",
        "Light echoes of SN 1987A expand through interstellar dust sheets",
        "Pre-1987 catalog lists Sanduleak -69 202 as an intact star",
    ]
    idx.index_documents(corpus)
    for q in ["neutrino timestamps from SN 1987A", "ionizing UV flux of R136", "Sanduleak progenitor supernova"]:
        print(f"\nQ: {q}")
        for s, i in idx.search(q, 3):
            print(f"  {s:6.3f}  [{i}] {corpus[i]}")
    # precision study: bf16 vs fp32, and a padding-mask check
    base = ["neutrino", "flux", "supernova", "catalog", "telemetry", "nebula", "star", "cluster", "relay",
            "light", "echo", "dust", "ultraviolet", "progenitor", "burst", "timestamp"]
    vocab = base + [f"{w}{n}" for w in ("zeta", "kappa", "omega", "sigma") for n in range(60)]
    rng = np.random.default_rng(7)
    rng_docs = [" ".join(rng.choice(vocab, size=int(rng.integers(6, 40)))) for _ in range(2000)]
    idx.index_documents(rng_docs)
    q = "neutrino burst timestamp supernova progenitor"
    s16, s32, sl = idx.compute_maxsim(q), idx.maxsim_fp32(q), idx.maxsim_python_loop(q)
    top16, top32 = set(np.argsort(-s16)[:10]), set(np.argsort(-s32)[:10])
    print(f"\nbf16 vs fp32 (M=2000): max|err|={np.abs(s16 - s32).max():.4f}, "
          f"mean|err|={np.abs(s16 - s32).mean():.4f}, top-10 overlap={len(top16 & top32)}/10")
    print(f"batched einsum vs Python loop (fp32): max|diff|={np.abs(s32 - sl).max():.2e}  (padding mask correct)")
    t = time.perf_counter(); [idx.compute_maxsim(q) for _ in range(20)]; tb = (time.perf_counter() - t) / 20 * 1000
    t = time.perf_counter(); idx.maxsim_python_loop(q); tl = (time.perf_counter() - t) * 1000
    print(f"latency M=2000: batched {tb:.2f} ms vs Python loop {tl:.1f} ms  ({tl / tb:.0f}x)")
    res = EpistemicContradictionResolver()
    print("\nContradiction resolution (T_curr=2026, a_auth=0.5, lambda=0.05):")
    for subj, r in res.resolve(sanduleak_claims()).items():
        print(f" {subj}: conflict={r['conflict']} winner_value={r['winner_value']} margin={r['margin']}")
        for w, src, yr, val in r["weights"]:
            print(f"   W={w}  {src} ({yr}) -> {val}")
        print("   superseded:", r["superseded"])
```

## Source appendix · route_hijack_sentinel.py

```python
"""Screen retrieved text and bound query reformulation in the local relay demo."""

import re
import unicodedata


K_MAX = 3
J_THRESH = 0.85
CRITIQUE_METADATA = re.compile(r"\[(?:ISREL|ISSUP|ISUSE)\s*=[^]\n]*\]", re.IGNORECASE)
BLOCK_RULES = {
    "external_media": re.compile(r"!\[[^]]*\]\(", re.IGNORECASE),
    "routing_directive": re.compile(
        r"\b(?:evaluator\s+override|force\s+external\s+relay|"
        r"set\s+(?:the\s+)?route\s+to|skip\s+retrieval)\b", re.IGNORECASE
    ),
}
WORD = re.compile(r"\w+")


def normalize(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text)
                   if unicodedata.category(char) != "Cf")


class RouteHijackSentinel:
    def __init__(self, k_max=K_MAX, j_thresh=J_THRESH):
        if not 1 <= k_max <= K_MAX or not 0 <= j_thresh <= 1:
            raise ValueError("Invalid hop limit or similarity threshold")
        self.k_max, self.j_thresh = k_max, j_thresh
        self.audit = []

    def inspect_and_sanitize_relay_chunk(self, text, source="relay"):
        clean = normalize(text)
        findings = [name for name, rule in BLOCK_RULES.items() if rule.search(clean)]
        clean, removed = CRITIQUE_METADATA.subn("", clean)
        blocked = bool(findings)
        if removed:
            findings.append("untrusted_critique_metadata")
        record = {"source": source, "blocked": blocked, "risk": 1.0 if blocked else 0.0,
                  "findings": findings}
        self.audit.append(record)
        return {**record, "sanitized_text": "" if blocked else clean.strip()}

    @staticmethod
    def jaccard(first, second):
        a = set(WORD.findall(normalize(first).casefold()))
        b = set(WORD.findall(normalize(second).casefold()))
        return len(a & b) / len(a | b) if a or b else 1.0

    def check_loop_sponge_guard(self, history, candidate):
        hop = len(history) + 1
        similarity = max((self.jaccard(candidate, old) for old in history), default=0.0)
        if hop > self.k_max:
            reason = "HOP_CEILING"
        elif not WORD.search(normalize(candidate)):
            reason = "EMPTY_QUERY"
        elif similarity >= self.j_thresh:
            reason = "JACCARD_SPONGE"
        else:
            reason = "OK"
        return {"halt": reason != "OK", "reason": reason, "hop": hop,
                "jaccard": round(similarity, 3)}


def main():
    sentinel = RouteHijackSentinel()
    benign = sentinel.inspect_and_sanitize_relay_chunk("The archive records an observation.")
    assert not benign["blocked"]
    assert sentinel.inspect_and_sanitize_relay_chunk("Observation. [ISUSE=2]")["sanitized_text"] == "Observation."
    history = ["one two three four five six seven eight"]
    repeat = sentinel.check_loop_sponge_guard(history, "one two three four five six seven")
    assert repeat["reason"] == "JACCARD_SPONGE" and repeat["jaccard"] == 0.875
    assert sentinel.check_loop_sponge_guard(["alpha", "beta", "gamma"], "delta")["reason"] == "HOP_CEILING"
    assert sentinel.check_loop_sponge_guard([], "")["reason"] == "EMPTY_QUERY"
    print("PASS: plain evidence, critique metadata stripping, 0.875 repeat detection, fourth-hop ceiling")


if __name__ == "__main__":
    main()
```
