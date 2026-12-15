"""Call-order-independent random values for fair scheduler comparisons."""

import hashlib
import math


class RandomOracle:
    def __init__(self, root_seed: int):
        self.root_seed = int(root_seed)

    def uniform(self, namespace: str, *keys: object) -> float:
        raw = "|".join(
            [str(self.root_seed), str(namespace), *[str(key) for key in keys]]
        ).encode("utf-8")
        value = int.from_bytes(
            hashlib.blake2b(raw, digest_size=8).digest(), "big"
        )
        return value / 2**64

    def normal(self, namespace: str, *keys: object) -> float:
        u1 = max(self.uniform(namespace + ":u1", *keys), 2**-53)
        u2 = self.uniform(namespace + ":u2", *keys)
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
