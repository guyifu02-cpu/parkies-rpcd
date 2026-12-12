"""第四章 RPCD-LyDDPG 包。

core      通用数值 / 向量 / 裁剪工具（单一实现，无内部依赖）
model     物理模型与 MDP：config / env / phases / devices / ev / ges / safety / carbon_load / trajectory_export
agents    算法：ddpg(+safe_bc) / td3_agent / sac_agent / networks / replay / buffer
metrics   指标口径（schema）与计算（compute）
framework 实验框架：setup / train / evaluate / checkpoint / io / policies / design
"""
