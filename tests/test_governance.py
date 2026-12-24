"""Governance unit tests — Fisher frontier + UCB controller (no GPU)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tinyrsi.evolution.meta_controller.bandit import MetaControllerUCB
from tinyrsi.evolution.task_discovery.frontier import classify_task, fisher_utility, success_weight


def test_fisher_peaks_at_half():
    assert fisher_utility(0.5) > fisher_utility(0.9) > fisher_utility(1.0) == 0.0
    assert fisher_utility(0.0) == 0.0


def test_success_weight():
    assert success_weight(0.5) == 2.0
    assert success_weight(1.0) == 1.0


def test_classify():
    assert classify_task(1.0) == "solved_all"
    assert classify_task(0.5) == "frontier"
    assert classify_task(0.0) == "unsolved"


def test_ucb_explores_then_exploits():
    c = MetaControllerUCB(["A", "B"])
    assert c.select() == "A"  # unexplored first
    c.update("A", 0.01)
    assert c.select() == "B"  # B still unexplored
    c.update("B", -0.01)
    # A has higher value now; with c=0.5 and tiny counts, A should win
    assert c.select() == "A"
