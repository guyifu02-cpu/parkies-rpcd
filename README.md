# parkies — RPCD-LyDDPG

园区综合能源系统（Park IES）中 EV 车队有序充电调度的强化学习实现，论文第 4 章配套代码。

## 快速开始

使用 Python 3.10 或更高版本。在虚拟环境中进入仓库根目录，按需安装依赖。

    python -m pip install -e ".[dev]"       # 运行、测试和静态检查
    python -m pip install -e ".[dev,plot]"  # 同时安装绘图依赖


    python main.py smoke                 # 30 秒自检：环境 + 规则基线
    python main.py list                  # 列出 16 个实验
    python main.py run E1                # 跑一个实验
    python main.py run E1 --episodes 10 --seeds 2024 --out runs
    python main.py all                   # 按顺序跑全部实验
    python main.py figures               # 生成论文图（只读 results/）

模型依赖 NumPy、PyTorch 和 scikit-learn。实验入口依赖仓库内的规格和脚本，请从仓库根目录运行。

## 目录

    main.py              CLI 入口
    specs/methods.py     实验全局参数（回合数、种子、方法清单）
    specs/               场景与扫描规格定义
    experiments.py       16 个实验的声明与执行
    parkies/
      core/              数值工具（无内部依赖）
      model/             物理模型与 MDP
        config/          十个配置域及兼容旧实验的字段入口
        env.py           环境骨架：reset / _state / step
        phases.py        编排单步调度的 13 个阶段
        dispatch.py      动作解码、资源协调、安全投影与执行
        reward.py        即时基线与漂移目标的成本分项
        step_info.py     按既定列序生成单步诊断
        phases_state.py  动作、资源、碳、队列、奖励和审计状态
        physics/         碳、设备、广义储能包络
        resources/       BES / EV / HVAC 资源模型
        coordination/    边际 GES 协调器与 RPCD 信号
        constraints/     Lyapunov 虚拟队列与 GSAOM 安全层
      agents/            DDPG(+safe-BC) / TD3 / SAC，统一接口
      metrics/           指标口径（schema）与计算
      framework/         io → policies → setup → evaluate → checkpoint → train
    plotting/code/       论文图（只读 results/）
    tools/               回归与静态检查工具
    tests/               不变量测试与黄金基线
    docs/参数手册.md     配置字段说明

## 调度与实验协议

第四章默认每小时决策一次，每天 24 步。日内实验使用 `--step-minutes 15`，每天 96 步，市场前瞻最多 4 小时。基础输入由小时场景展开，尚未接入第三章的日前计划。日内结果单独保存到 `runs/intraday_15min/`。A3 的实际停留时长与行程能耗见输出的 `A3_mobility.csv`。

    python main.py smoke --step-minutes 15
    python main.py run A3 --step-minutes 15 --episodes 25 --seeds 2024 --out runs
    python tools/check_scenarios.py --step-minutes 15

[调度、训练与实验验证](docs/模块化与时间尺度.md) 包括两章对照、A3 修订、训练入口和固定预算基线的复现命令。

启用 EV 时，RPCD-LyDDPG 的六维动作依次表示 HVAC 蓄能与释放、BES 充放电、EV 弹性充电与 V2G 预算。关闭 EV 后保留前四维。普通 DRL 基线使用直接物理动作。以 `cfg.action_dim` 为准，`env.step` 要求一维有限向量，并把数值裁剪至 [-1, 1]。

边际协调器按资源包络分配预算。启用安全层时，GSAOM 依次检查 EV、BES、HVAC 和剩余碳预算。投影异常会记录失败并中止当前步。物理执行后更新队列并计算奖励。约束冲突可能导致场景不可行，最终判定见 `OverallFeasible`。

- `parkies/metrics/schema.py` 的 `FeasibilityThresholds` 定义阈值。检查点和统计表共用可行性判定。
- 默认 `validation_3seed` 对每个验证种子分别判定可行性，再汇总评分。最终在训练种子下确定性评估。固定 `scenario_seed` 时，不同训练种子可共享物理场景。
- `make_cfg` 在合并覆盖项后只扩展一次建筑模板。未知字段及派生维度会触发错误。配置说明见 [参数手册](docs/参数手册.md) 和 [模型常数表](docs/模型常数表.md)。

## 保存与恢复

`agent.save(path)` 和 `agent.load(path)` 用于策略检查点。不同算法的文件名包含各自的方法名。旧 SAC 文件中缺失的温度无法还原，会沿用当前智能体的值。

在训练更新之间调用 `agent.save_training(path)`。重新构造同算法、同维度、同配置的智能体后调用 `agent.load_training(path)`。快照含目标网络、优化器、回放池、探索参数和进程随机数状态。环境、实验循环进度和检查点选择历史由调用方管理。加载会还原进程随机数状态，请仅加载可信文件。

## 验证

    python -m pytest tests -q
    python tools/run_gates.py                # 全部必跑检查
    python tools/run_gates.py --fast         # 静态检查
    python tools/check_scenarios.py          # 逐实验场景运行 24 小时
    python tools/find_duplicate_specs.py --active  # 按默认实验检查重复设置
    python tools/regression.py verify        # 当前六组回归探针
    python tools/regression.py verify --historical  # 对比旧版结果，存在差异时返回非零

当前回归文件为 `tests/golden/dispatch_v2.json`。历史结果保留在 `tests/golden/baseline.json`。核对差异来源后才应执行 `python tools/regression.py capture`，该命令会更新当前回归文件。训练探针对 PyTorch 版本和浮点环境敏感。

[重构与验证记录](docs/调度重构与验证.md) 说明行为变更、短训练对照和复现范围。
