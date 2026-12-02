"""Retail τ-bench handoff experiment.

Agent 1 runs until it proposes a database write. That snapshot is given to
Agent 2 through one of three handoffs, or the original agent continues.
"""

__all__ = ["config"]
