"""Reference top-passage hit rates by independent first-place votes."""


def votes(signals):
    return sum(signals.get(k) == 1 for k in ("bm25", "dense"))


def estimate(signals, mode, verified, fingerprint):
    from ._reference_rates import FINGERPRINT, COUNTS
    if fingerprint != FINGERPRINT or (mode, verified) not in COUNTS:
        return None
    n_votes = votes(signals)
    hits, n = COUNTS[mode, verified][n_votes]
    if n < 20:
        return None
    return dict(reference="C3-C5", target="top1_evidence", votes=n_votes, samples=n,
                probability=round((hits + 1) / (n + 2), 4))
