# -*- coding: utf-8 -*-
from __future__ import annotations

"""实验协议参数：种子、回合、检查点、评测节奏。"""

from dataclasses import dataclass


@dataclass
class ProtocolCfg:
    """实验协议参数（种子、回合、检查点、评测节奏）。"""

    seed: int = 0

    # Randomness is disentangled: seed controls training/exploration; scenario_seed
    # controls weather, wind and demand profiles.  This makes multi-seed stability
    # a training-stability test rather than a different-day test.
    scenario_seed: int | None = 2026
