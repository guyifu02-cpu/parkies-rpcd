"""v2：第四章 RPCD-LyDDPG 安全强化学习调度（独立重写版）。

公开入口：
    CampusEnv   日调度环境
    Config      全局参数
    Case        单算例开关（设备参数、队列权重、基线模式）
    rollout     单日评估
    train       训练入口
    run_experiments / list_experiments   实验清单
"""
from .config import Case, Config
from .env import CampusEnv
from .evaluate import rollout, trajectory
from .experiments import list_experiments, run_experiments
from .train import train, train_agent, validate

__all__ = ["Case", "Config", "CampusEnv", "rollout", "trajectory",
           "train", "train_agent", "validate", "run_experiments", "list_experiments"]
