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
