"""协调层：共享信号 + 候选动作 + 边际价值分配。"""
from parkies.model.coordination.marginal import CandidateCollector
from parkies.model.coordination.signals import CoordSignals, build_signals

__all__ = ["CoordSignals", "build_signals", "CandidateCollector"]
