# -*- coding: utf-8 -*-
from __future__ import annotations

"""方法清单、论文表格列与实验协议常量（回合数、评测节奏、种子）。"""


LEARNING_METHODS = {"RPCD-LyDDPG": "lyddpg", "DDPG": "ddpg", "TD3": "td3", "SAC": "sac"}


POLICY_METHODS = {"Simple-MPC", "MPC", "Rule", "PureLyap"}


MAIN_METHODS = ["RPCD-LyDDPG", "DDPG", "TD3", "SAC", "PureLyap", "Simple-MPC", "Rule"]


EPISODES = 300


EVAL_MAIN = 10          # 主对比 / 训练曲线


EVAL_ABLATION = 25      # 消融 / 敏感性


EVAL_GENERAL = 50       # 泛化 / 鲁棒 / 轨迹 / 运行时


SEEDS_FIVE = (42, 123, 256, 777, 2024)   # E1/E2 的五个报告种子


SEEDS_ONE = (2024,)                      # 其余实验的代表种子


METHODS = {
    "main": tuple(MAIN_METHODS),          # RPCD + 全部基线
    "learning": tuple(LEARNING_METHODS),  # 只有学习型（E2 训练曲线）
    "rpcd": ("RPCD-LyDDPG",),             # 只跑所提方法
    "policy": tuple(POLICY_METHODS),      # 规则/优化基线
}
