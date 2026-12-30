"""Finding groups of near-duplicate items."""

from collections.abc import Iterable


def connected_components(pairs: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Group indices that are linked, directly or through others, by the given pairs."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        parent[find(b)] = find(a)

    groups: dict[int, list[int]] = {}
    for x in sorted(parent):
        groups.setdefault(find(x), []).append(x)
    return list(groups.values())


def near_duplicate_pairs(
    texts: list[str], ngram: int, threshold: float = 0.2, num_perm: int = 256
) -> set[tuple[int, int]]:
    """Pairs (i, j), i < j, whose word n-grams probably have a Jaccard similarity above the threshold."""
    from datasketch import MinHash, MinHashLSH

    index = MinHashLSH(threshold=threshold, num_perm=num_perm)
    hashes = []
    for i, text in enumerate(texts):
        words = text.split()
        minhash = MinHash(num_perm=num_perm)
        minhash.update_batch({" ".join(words[k : k + ngram]).encode() for k in range(len(words) - ngram + 1)})
        index.insert(i, minhash)
        hashes.append(minhash)
    return {(i, j) for i, minhash in enumerate(hashes) for j in index.query(minhash) if i < j}
