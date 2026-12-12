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
