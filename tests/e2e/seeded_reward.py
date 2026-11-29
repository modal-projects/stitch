"""Deterministic seeded reward for infrastructure e2e runs."""

import hashlib


async def seeded_random_reward(args, sample, **kwargs) -> float:
    """Returns 0.0 or 1.0 as a fixed hash of seed, sample index, and response."""
    key = f"{args.rollout_seed}:{sample.index}:{sample.response}".encode()
    return float(hashlib.sha256(key).digest()[0] & 1)
