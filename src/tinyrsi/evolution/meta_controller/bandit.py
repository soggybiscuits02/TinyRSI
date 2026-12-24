"""UCB meta-controller (Breakthrough 4, Level 1).

Observes compact state s_g and selects the next operator by verified
reward per GPU-minute. See docs/mathematics.md §7 and docs/proofs.md P5.
"""

from __future__ import annotations

import math
from typing import Dict, List


class MetaControllerUCB:
    def __init__(self, actions: List[str], c: float = 0.5):
        self.actions = actions
        self.c = c
        self.counts: Dict[str, int] = {a: 0 for a in actions}
        self.values: Dict[str, float] = {a: 0.0 for a in actions}
        self.total = 0

    def select(self) -> str:
        for a in self.actions:
            if self.counts[a] == 0:
                return a  # explore every operator at least once
        ucb = {
            a: self.values[a] + self.c * math.sqrt(math.log(self.total + 1) / self.counts[a])
            for a in self.actions
        }
        return max(ucb, key=ucb.get)

    def update(self, action: str, reward_per_min: float) -> None:
        self.total += 1
        self.counts[action] += 1
        n = self.counts[action]
        self.values[action] += (reward_per_min - self.values[action]) / n

    def to_dict(self) -> dict:
        return {"counts": self.counts, "values": self.values, "total": self.total, "c": self.c}

    @classmethod
    def from_dict(cls, actions: List[str], d: dict) -> "MetaControllerUCB":
        obj = cls(actions, c=d.get("c", 0.5))
        obj.counts.update(d.get("counts", {}))
        obj.values.update(d.get("values", {}))
        obj.total = d.get("total", 0)
        return obj
