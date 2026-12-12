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
