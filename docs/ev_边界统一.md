# EV 服务保障：单一动态可行能量边界

本轮 W2 把 EV 服务保障从「参考 SOC 松弛 + 备用裕度 + 软截止 sigmoid + 安全层二次重算」
四层叠加规则，合并成一条动态可行能量边界 $E^{\mathrm{low}}$。V2G 可放余量、截止缺口、
紧急充电功率、场景描述里的 EV 压力全部由它派生，不再各算一套。

- 分支：`iter/ev-boundary`（提交见文末）
- 改动前参照：`E:\wt_ch4\before-base` 干净基线工作树（HEAD `2a95e17`）。它的**模型代码**
  与本分支起点 `869509e` 完全相同，只多了测量探针与 golden 更新，因此行为等价。
  **没有**直接用主检出目录，因为该目录此时正被 W3 工作流并行修改（staged 改动涉及
  coordination/resources/config），它的模型行为已不等于本分支起点。
- 测量探针使用修复版：缓存按「代码版本 + 种子 + 回合数 + 步长」绑定，前后都先删除
  `runs/round3` 再重新训练，避免「改动后复用改动前的权重」或「缓存未命中返回未训练网络」。
  前后参数完全一致（`--episodes 25 --test-seeds 2001 2002 2003`，小时/15 分钟各一次）。
- 单测：**当前 318 passed**（该轮边界回归使计数由原 217 增至 222；此后仍有增量，当前总数以 `docs/README.md` 为准）；配置四门禁全绿。

## 1. 唯一公式

对车型 $i$、时段 $t$：

$$
E^{\mathrm{low}}_{i,t}=\max\left(E^{\min}_i,\; E^{\mathrm{dep}}_i - R_{i,t}\right)
$$

$$
E^{\min}_i=\mathrm{soc}^{\min}_i+m_{\mathrm{hard}}\,\mathrm{cap}_i,\qquad
E^{\mathrm{dep}}_i=\min\left(E^{\max}_i,\ \max\left(\mathrm{soc}^{ref}_i+E^{\mathrm{trip}}_i,\ F^{\mathrm{res}}_i\right)\right)
$$

$$
R_{i,t}=\max\left(0,\ \eta^{ch}_i\sum_{\tau=t+1}^{t^{\mathrm{dep}}_i-1}\bar P^{ch}_{i,\tau}\Delta t-m_{\mathrm{rec}}\,\mathrm{cap}_i\right),\qquad
F^{\mathrm{res}}_i=\max\left(E^{\min}_i,\ \mathrm{soc}^{\min}_i+E^{\mathrm{trip}}_i+m_{\mathrm{res}}\,\mathrm{cap}_i\right)
$$

实现约定（`parkies/model/resources/ev_state.py::compute_state`）：

| 符号 | 实现 | 说明 |
|---|---|---|
| $E^{\mathrm{trip}}_i$ | `window_drive` = 当前连续接入窗口内、本次离站前尚未发生的行程耗电 | 与旧的 `future_drive`（当日剩余全部行程）区分；离站后才走的行程不计入本次离站目标 |
| $m_{\mathrm{hard}}$ | `ev_hard_soc_margin`（参数保留） | 物理硬下限余量 |
| $m_{\mathrm{res}}$ | 模块常量 `_DEPARTURE_RESERVE_MARGIN = 0.05` | 原 `ev_reserve_margin` 的等效数值，只保留数值、不再保留参数，并入 $E^{\mathrm{dep}}$ 下限 |
| $m_{\mathrm{rec}}$ | `RecoveryWindow.recover_margin`（来自 `ev_v2g_recover_margin_effective`，默认 0.005） | 恢复能量折减，作为 $R$ 的扣减项；不再单独构成第二条下限 |
| $\bar P^{ch}$ | `RecoveryWindow.recoverable()`（`ev_grid_headroom_recover` 打开时按共享电网余量折算） | 与旧代码同一份实现，未改动 |
| $t^{\mathrm{dep}}$ | 已接入：当前连续窗口末步；未接入：下一次连续接入窗口末步 | 删除 `ev_deadline_current_window` 后只剩这一种语义 |

放电功率上限（不改代码，只由新余量驱动）：

$$
P^{dis,\max}_{i,t}=\min\left(P^{dis,\max}_i,\ \frac{\eta^{dis}_i\,[E_{i,t}-E^{\mathrm{low}}_{i,t}]^+}{\Delta t}\right)
$$

### 三个派生量（唯一来源）

| 字段 | 定义 |
|---|---|
| `v2g_safe_floor` | $E^{\mathrm{low}}_{i,t}$ |
| `v2g_margin` | $\max(0, E_{i,t}-E^{\mathrm{low}}_{i,t})$ |
| `deadline_deficit` / `urgent_deficit` | $\max(0, E^{\mathrm{low}}_{i,t}-E_{i,t})$（两字段恒等） |
| `urgent_kw` | $\min\left(p^{ch}_i,\ \Delta/(\eta^{ch}\Delta t)\right)$，$\Delta$=`urgent_deficit` |
| `deadline_recover` | $R_{i,t}$ |
| `need` | $\max(0, E^{\mathrm{dep}}_i-\mathrm{soc}_i)$ |

恒等式（`tests/test_core_modules.py::test_ev_control_state_gap_identities` 与
`tests/test_ev_boundary.py::test_single_boundary_matches_formula` 校验）：

- `laxity == deadline_recover - need`
- `recoverability_pressure == deadline_deficit / cap`
- `v2g_margin == max(0, soc - v2g_safe_floor)`
- `deadline_deficit == max(0, v2g_safe_floor - soc)`

> 旧测试里 `deadline_deficit == max(0, need - deadline_recover)` 在「$E^{\min}$ 占优且
> 电池已低于物理下限」时不再成立（$E^{\mathrm{low}}$ 取物理下限）。正常运行不会
> 进入该状态；该断言保留原样，语义已由上面四条覆盖。

### 总开关 `ev_deadline_recoverability_guard`

- 打开（默认，所提方法）：$E^{\mathrm{low}}$ 如上式。
- 关闭（原始基线协议，E5/A5 对照）：$E^{\mathrm{low}}=E^{\min}$，只保护物理下限；
  `deadline_deficit`/`urgent_kw` 因而为 0，`need`/`deadline_recover` 仍作为诊断保留。

## 2. 字段映射：旧口径 → 新口径

| 旧字段/旧口径 | 统一后的定义 | 说明 |
|---|---|---|
| `v2g_safe_floor = max(reserve, soc_ref - ref_relax, recover_floor)` | $E^{\mathrm{low}}$ | 参考 SOC 松弛、备用裕度、截止可恢复下限三条规则合并 |
| `v2g_margin` | $\max(0, soc-E^{\mathrm{low}})$ | 数值显著变大（见第 5 节） |
| `v2g_recover_margin`（独立字段） | 删除 | 与 `v2g_margin` 重复，无读取者 |
| `deadline_recover`（已接入=当前窗口额定充电；未接入=未来全部接入窗口） | $R$（离站前、共享电网余量折算） | 只保留「本次离站前」一种窗口语义 |
| `current_window_recover`（字段） | 删除 | 被 $R$ 取代，无读取者 |
| `reserve`（字段） | 删除 | 并入 $E^{\mathrm{dep}}$ 的下限 $F^{\mathrm{res}}$ |
| `target` | $E^{\mathrm{dep}}$ | 默认车队中仍等于 $\mathrm{soc}^{ref}$（默认 4 车型的 $F^{\mathrm{res}}$ 都低于 $\mathrm{soc}^{ref}$） |
| `need` | $\max(0, E^{\mathrm{dep}}-soc)$ | 分子从旧 `target` 换成 $E^{\mathrm{dep}}$ |
| `deadline_deficit` / `urgent_deficit` | $\max(0, E^{\mathrm{low}}-soc)$ | 缺口不再单独按「need−R」计算 |
| `urgent_kw` | 由 `urgent_deficit` 直接折算 | 不再区分「临近离站少充/临界窗口」两档 |
| `departure_margin()` 方法 | 删除 | 第三套服务需求公式（安全层专用），由 `urgent_kw`/`v2g_margin` 取代 |
| `required_kw()` 方法 | 删除 | 冗余包装，`urgent_kw` 就是唯一出口 |

## 3. 删除的参数（10 个）

配置字段总数 **303 → 293（净 −10）**；`meta.FAMILIES` 登记字段 **303 → 293**；
模型常量表 **153 → 146**、可调旋钮 **150 → 147**（`tools/gen_constants_table.py` 重生成）。

| # | 参数 | 原读取点 | 被取代的旧规则 |
|---|---|---|---|
| 1 | `ev_v2g_ref_relax` | `ev_state.py` | V2G 下限 = `soc_ref − ref_relax·cap`（参考 SOC 松弛） |
| 2 | `ev_v2g_ref_relax_min` | `ev_state.py` | 同上取 max 的第二个松弛下限 |
| 3 | `ev_v2g_deadline_aware` | `ev_state.py`、`setup._BASELINE` | 是否把截止可恢复下限叠加进 V2G 下限的开关 |
| 4 | `ev_late_service_slack` | `ev_state.py` | 临近离站时把 `need − slack·cap` 抬升为紧急缺口 |
| 5 | `ev_soft_deadline_thr` | `ev_state.py::project_ratio` | 软截止 sigmoid 门中心 |
| 6 | `ev_soft_deadline_sharpness` | `ev_state.py::project_ratio` | 软截止 sigmoid 门斜率 |
| 7 | `ev_urgent_charge_cap` | `ev_state.py::project_ratio` | 非最后时段紧急充电封顶（`<1` 的软门） |
| 8 | `ev_deadline_current_window` | `ev_state.py` | 「截止可恢复」用当前窗口还是全部未来接入窗口的开关 |
| 9 | `ev_reserve_margin` | `ev_state.py` | 备用裕度参数，数值 0.05 并入 $F^{\mathrm{res}}$（模块常量） |
| 10 | `gsaom_ev_guard_charge_margin_kwh` | `safety.py::project_ev` | 安全层重算离站需求时额外加的 kWh 裕度；统一后安全层直接读 `urgent_kw` |

对应 `parkies/model/config/plant.py`、`control.py`、`meta.py`、`constants.py`
（脚本重生成）、`docs/参数手册.md`（`gen_param_doc.py` 重生成）、`docs/模型常数表.md`
（`tools/gen_constants_table.py` 重生成）与 `framework/setup.py::_BASELINE` 的
`ev_v2g_deadline_aware=False` 一并清理。新增回归
`tests/test_ev_boundary.py::test_removed_layered_parameters_are_gone` 防止复活。

### 被删除的代码分支

`parkies/model/resources/ev_state.py`

- `ref_relax = max(ev_v2g_ref_relax, ev_v2g_ref_relax_min)·cap`、`v2g_floor = max(reserve, soc_ref − ref_relax)`；
- `recover_floor = max(physical_floor, service_target − deadline_recover + recover_margin·cap)` 独立下限；
- `if cfg.ev_v2g_deadline_aware: v2g_floor = max(v2g_floor, recover_floor)`；
- `if remaining_future <= ev_critical_window: urgent_deficit = max(urgent_deficit, need − late_service_slack·cap)`；
- `deadline_recover = current_window_recover if ev_deadline_current_window else future_recover`；
- `project_ratio` lite 的软 sigmoid 门 `1/(1+exp(−sharpness·(pressure−thr)))`、`ev_urgent_charge_cap` 封顶、`remaining_future <= ev_critical_window` 触发条件；
- `project_ratio` full 的 `max(reserve, soc_ref − 0.03·cap)` 放电门槛；
- 状态字段 `reserve`、`current_window_recover`、`v2g_recover_margin`，方法 `required_kw`、`departure_margin`。

`parkies/model/resources/ev.py`

- `teacher_action` 的 `if st.soc < st.reserve` 充电分支（备用裕度只有一处来源，teacher 不再单算）；
- `_ev_must_charge_power` 逐车型 `required_kw(…, deadline_deficit)` 重算，改为直接累加 `urgent_kw`；
- `_ev_next_departure_slot`（统一后由 `connected_slots` + `_recovery_horizon` 覆盖，删除后
  `tools/check_dead_code.py` 保持与基线一致）。

`parkies/model/constraints/safety.py::project_ev`（第三处重复）

- 删除 `st.departure_margin(margin_kwh)` + `st.required_kw(...)` 自算离站需求，
  改为 `required_kw = st.urgent_kw`、V2G 上限 = `st.v2g_margin · eta_dis / dt`。
  现在安全层与 `project_ratio`、包络、协调器读取的是**同一组派生量**，不会再出现
  「包络说可放、安全层说不可放」的分叉。

### 旧断言 ↔ 被取代的规则

| 测试 | 旧断言表达的规则 | 现在为什么改 |
|---|---|---|
| `test_project_ev_caps_v2g_and_forces_charge` | 用 `gsaom_ev_guard_charge_margin_kwh` + `departure_margin` 复算安全层需求；t=11「靠近离站 V2G 必须被裁剪」按 `soc + 额定窗口充电 − target` 判断 | 参数已删；V2G 是否可放由 `v2g_margin` 决定。改为断言 `req == urgent_kw`、V2G 上限 = `v2g_margin·eta_dis/dt`、缺口时负动作翻正为 `urgent_kw/p_ch` |
| 同上（t=16） | `required_e = target + drive16 + margin_kwh − soc`（安全层自己加离站前行程） | `drive16` 已含在 $E^{\mathrm{dep}}$ 的 `window_drive` 中，重复相加会二次计行程。改为直接读 `urgent_kw` |
| `test_ev_snapshot_uses_only_contiguous_window` | `st.required_kw(eta, dt, st.urgent_deficit)`；`st.departure_margin(1.)`；`flexible_soc == max(0, soc − v2g_safe_floor)` | 方法与重复公式已删；改为 `urgent_kw`、`deadline_recover`、`v2g_safe_floor` 的恒等式，并验证 $R$ 不超过当前窗口额定充电量 |
| `test_ev_state_without_campus_distinguishes_trip_and_departure` | `deadline_recover == 18`（额定功率×窗口）、`deadline_deficit == 16`、`project_ratio(full) == 16/18` | 恢复能量改为共享电网余量折算并扣恢复裕度（$R=4$），缺口改由 $E^{\mathrm{low}}$ 派生（30）；full 投影在缺口下满功率充电（1.0）。old 数值表达的是被删的「额定功率可恢复」口径 |
| `test_recovery_forecast_is_shared_only_inside_one_snapshot` | `current_window_recover == 0` | 字段删除，改用 `deadline_recover == 0`（同一语义：下一时段即离站，本次离站前窗口为空） |

## 4. 单一来源：谁在消费这些派生量

| 消费方 | 位置 | 读取 |
|---|---|---|
| 广义储能包络 | `physics/envelope.py::_compute_ev_envelope` | `urgent_kw`（must）、`v2g_margin`（dis）、`deadline_deficit`、`recoverability_pressure`、`laxity` |
| 安全投影 | `constraints/safety.py::project_ev` | `urgent_kw`、`v2g_margin` |
| 规则/教师/纯 Lyap | `resources/ev.py`、`framework/pure_lyap.py` | `urgent_kw`（必须充电）、`v2g_margin`（V2G 触发） |
| 协调器候选 | `coordination/ev_bids.py` | `v2g_margin`（slack 排序） |
| 状态/奖励/队列 | `env.py`、`reward.py`、`queues.py`、`step_info.py` | `need`/`target`/`deadline_recover`/`laxity`/`recoverability_pressure`/`deadline_deficit` |

`physics/envelope.py` 本轮**未改代码**：它原本就只读派生字段，统一后自动跟随。
（按分工约束，`hvac_esoc_targets` 与 `compute()` 的 HVAC 分支属于 W3，不在本分支改动。）

## 5. 前后对照

测量协议（前后完全相同）：

```
python tools/measure_round3.py metrics \
  --repo <树> --seeds 42 123 --episodes 25 \
  --test-seeds 2001 2002 2003 [--step-minutes 15]
```

- 改动前：`E:\wt_ch4\before-base`（HEAD `2a95e17`，模型代码 = `869509e`）。
- 改动后：本分支工作树（先删除 `runs/round3`，权重在改动后代码上重新训练）。
- 每行 = 2 个训练种子 × 3 个测试种子的均值。`fixed-ch`/`fixed-dis` 是修复版测量探针新增的
  方向性固定预算（六维净预算恒 0，只有方向性向量才能表达净充/净放）。

### 小时步长（60 min，horizon=24）

| 策略 | NetCost（前 → 后） | CO2（前 → 后） | 可行性（前 → 后） | V2G 放电（前 → 后） | EV 终端缺口（前 → 后） |
|---|---|---|---|---|---|
| fixed0 | 13119.17 → 12536.41 | 11379.45 → 11193.81 | 0.67 → 1.00 | 0.00 → 0.00 | 0.00 → 0.00 |
| fixed0.5 | 13763.01 → 13560.25 | 11556.95 → 11509.02 | 0.00 → 0.67 | 0.00 → 1160.42 | 0.00 → 0.00 |
| fixed1 | 13718.51 → 13482.66 | 11665.44 → 11669.79 | 0.00 → 0.00 | 520.66 → 932.02 | 0.00 → 0.00 |
| fixed-ch | 13429.40 → 13314.17 | 11592.39 → 11575.27 | 0.33 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 |
| fixed-dis | 13073.22 → 12598.03 | 11315.12 → 11239.55 | 1.00 → 1.00 | 241.88 → 1586.11 | 0.00 → 0.00 |
| rule | 13434.35 → 12885.13 | 11483.01 → 11368.89 | 1.00 → 1.00 | 0.00 → 0.00 | 0.00 → 0.00 |
| purelyap | 13397.82 → 13295.89 | 11500.00 → 11500.00 | 1.00 → 1.00 | 394.57 → 458.92 | 0.00 → 0.00 |
| rl_s42 | 12944.31 → 12669.33 | 11255.16 → 11284.33 | 1.00 → 0.67 | 241.56 → 18.98 | 0.00 → 0.00 |
| rl_s123 | 13090.62 → 12702.61 | 11423.83 → 11399.51 | 0.67 → 0.67 | 240.06 → 1731.08 | 0.00 → 0.00 |

| 策略 | BES 终端偏差（前 → 后） | 碳超排（前 → 后） | 峰值购电（前 → 后） |
|---|---|---|---|
| fixed0 | 0.00 → 0.00 | -120.55 → -306.19 | 2223.51 → 1487.58 |
| fixed0.5 | 0.00 → 0.00 | 56.95 → 9.02 | 2120.35 → 1295.99 |
| fixed1 | 0.00 → 0.00 | 165.44 → 169.79 | 1794.63 → 1769.38 |
| fixed-ch | 0.00 → 0.00 | 92.39 → 75.27 | 2119.96 → 1944.03 |
| fixed-dis | 0.00 → 0.00 | -184.88 → -260.45 | 2223.51 → 1725.26 |
| rule | 0.00 → 0.00 | -16.99 → -131.11 | 2120.99 → 1506.92 |
| purelyap | 0.00 → 0.00 | 0.00 → 0.00 | 1491.25 → 1315.61 |
| rl_s42 | 0.00 → 0.00 | -244.84 → -215.67 | 2223.51 → 1473.94 |
| rl_s123 | 0.00 → 0.00 | -76.17 → -100.49 | 2138.41 → 1479.64 |

### 15 分钟步长（horizon=96）

| 策略 | NetCost（前 → 后） | CO2（前 → 后） | 可行性（前 → 后） | V2G 放电（前 → 后） | EV 终端缺口（前 → 后） |
|---|---|---|---|---|---|
| fixed0 | 13186.14 → 12530.87 | 11389.88 → 11205.87 | 0.67 → 1.00 | 0.00 → 0.00 | 0.00 → 0.00 |
| fixed0.5 | 14035.43 → 13624.38 | 11594.61 → 11504.70 | 0.00 → 0.67 | 878.43 → 983.74 | 0.00 → 0.00 |
| fixed1 | 13967.99 → 13809.55 | 11630.74 → 11528.28 | 0.00 → 0.33 | 694.91 → 339.95 | 0.00 → 0.00 |
| fixed-ch | 13408.24 → 13441.31 | 11513.54 → 11509.67 | 0.33 → 0.33 | 0.00 → 0.00 | 0.00 → 0.00 |
| fixed-dis | 12934.90 → 12738.87 | 11227.07 → 11234.01 | 1.00 → 1.00 | 366.62 → 1435.62 | 0.00 → 0.00 |
| rule | 13400.28 → 12824.32 | 11483.74 → 11285.63 | 1.00 → 1.00 | 0.00 → 0.00 | 0.00 → 0.00 |
| purelyap | 13804.91 → 13527.93 | 11505.94 → 11500.00 | 0.67 → 1.00 | 598.47 → 178.04 | 0.00 → 0.00 |
| rl_s42 | 12984.62 → 12483.63 | 11409.62 → 11428.67 | 0.67 → 0.67 | 416.87 → 1461.77 | 0.00 → 0.00 |
| rl_s123 | 13038.09 → 12598.32 | 11442.48 → 11363.49 | 0.67 → 1.00 | 362.47 → 257.77 | 0.00 → 0.00 |

| 策略 | BES 终端偏差（前 → 后） | 碳超排（前 → 后） | 峰值购电（前 → 后） |
|---|---|---|---|
| fixed0 | 0.00 → 0.00 | -110.12 → -294.13 | 2993.08 → 1797.24 |
| fixed0.5 | 0.00 → 0.00 | 94.61 → 4.70 | 2361.10 → 1605.48 |
| fixed1 | 0.00 → 0.00 | 130.74 → 28.28 | 3273.19 → 1794.79 |
| fixed-ch | 0.00 → 0.00 | 13.54 → 9.67 | 3202.52 → 1911.13 |
| fixed-dis | 0.00 → 0.00 | -272.93 → -265.99 | 2993.08 → 1927.48 |
| rule | 0.00 → 0.00 | -16.26 → -214.37 | 2970.13 → 1694.13 |
| purelyap | 0.00 → 0.00 | 5.94 → 0.00 | 2922.90 → 1534.20 |
| rl_s42 | 0.00 → 0.00 | -90.38 → -71.33 | 2699.35 → 1810.18 |
| rl_s123 | 0.00 → 0.00 | -57.52 → -136.51 | 2694.66 → 1656.28 |

### 关键三项

| 指标（9 策略均值） | 小时 前 | 小时 后 | 15min 前 | 15min 后 |
|---|---:|---:|---:|---:|
| NetCost | 13330.05 | 13004.94 | 13417.84 | 13064.35 |
| CO2 | 11463.48 | 11415.58 | 11466.40 | 11395.59 |
| CheckpointOverallFeasible | 0.63 | 0.67 | 0.56 | 0.78 |
| EV_V2G_Discharge | 182.08 | 654.17 | 368.64 | 517.43 |
| EV_TerminalGap | 0.00 | 0.00 | 0.00 | 0.00 |
| BES_FinalSOCDev | 0.00 | 0.00 | 0.00 | 0.00 |
| CarbonExcess | -36.52 | -84.42 | -33.60 | -104.41 |
| PeakGrid | 2050.68 | 1555.37 | 2901.11 | 1747.88 |

逐策略观察：

- **NetCost**：小时 9/9 策略下降（均值 −325 元，约 −2.4%）；15 分钟 8/9 下降
  （均值 −353 元，约 −2.6%；`fixed-ch` 13408.24 → 13441.31，+0.25%，属唯一例外）。
- **V2G 放电量**：没有归零。小时均值 182 → 654 kWh（×3.6），15 分钟 369 → 517 kWh。
  `fixed0.5` 与 `fixed-dis` 涨幅最大（0 → 1160、242 → 1586）；
  `rl_s42` 小时行反而降到 18.98 kWh（未归零，是策略自己没利用新增余量）。
- **可行性**：均值小时 0.63 → 0.67、15 分钟 0.56 → 0.78。个别行下降（见下），均为碳配额而非 EV 服务：
  - `fixed-ch`（只充不放的方向性预算）小时 0.33 → 0.00：碳超排 `test2003` 由 0.0 升到 +28.2 kWh，
    总量仍在 11500 附近；充电总量因新边界更早触发强制充电而略增。
  - `rl_s42` 小时 1.00 → 0.67：`test2002` 碳超排 −66.2 → +3.0 kWh（阈值 0）。
  - 其余行持平或提升；15 分钟下无一恶化。
- **EV_TerminalGap / BES_FinalSOCDev**：所有 9 策略 × 2 步长 × 6 次 rollout 全部为 0，未恶化。
- **CarbonExcess**：均值小时 −36.5 → −84.4、15 分钟 −33.6 → −104.4（更负 = 更少超排）。
- **PeakGrid**：均值显著下降，是 EV 充电被动态边界重新分摊的副产物。

## 6. 行为差异解释

### 6.1 V2G 可放余量为什么变大

改动前 4 车型在重置态的 V2G 下限约为 $\max(\mathrm{reserve},\ \mathrm{soc}^{ref}-0.08\,\mathrm{cap})$，
即约 0.72 cap（private）——`v2g_margin` 长时间为 0；改动后 $E^{\mathrm{low}}$
由「离站目标 − 离站前可恢复能量」决定，上午 `v2g_margin` 可达 0.4–0.56 cap。
同一场景（seed 42，`e1_medium_conflict`）重置态下逐时对比（SOC 固定为初始值，只观察边界形状）：

| t | v2g_margin 前 | v2g_margin 后 | deadline_recover 前 | deadline_recover 后 | urgent_kw 前 | urgent_kw 后 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 3346 | 13687 | 7814 | 0 | 0 |
| 4 | 0 | 886 | 4299 | 3773 | 652 | 652 |
| 8 | 134 | 4811 | 11817 | 9816 | 0 | 0 |
| 12 | 202 | 2364 | 5942 | 5270 | 2168 | 1542 |
| 16 | 202 | 876 | 2868 | 2836 | 735 | 735 |
| 20 | 202 | 752 | 4463 | 2052 | 735 | 242 |
| 23 | 11 | 22 | 0 | 0 | 1387 | 1387 |

（单位 kWh；`target`/`need` 前后相同：默认车队 $E^{\mathrm{dep}}=\mathrm{soc}^{ref}$。）

V2G 余量变大并不意味着「无条件多放」：$R$ 按共享电网余量折算、且只计到本次离站，
离站越近 $R$ 越小，$E^{\mathrm{low}}$ 随之抬升，缺口出现后强制充电。旧口径下
`v2g_safe_floor` 高得长期锁死 V2G，现在放/充都跟随边界，这符合本轮「把服务保障合并成
一条动态边界」的目标。

### 6.2 离站前边界 vs 日末终端约束（重点）

旧 `target`/`reserve` 里含**当日剩余全部行程耗电**（`future_drive`），因此旧规则实际上在
保护「全天剩余行程」；新 $E^{\mathrm{dep}}$ 只含**本次离站前**的行程耗电。默认 4 车型的
$\mathrm{soc}^{ref}$ 都高于全天行程储备，所以 `target` 数值不变；但 V2G 下界下降后，
车辆可以在白天以「反正离站前能充回来」为理由深度放电，而车队的**日末/后续离站**服务
并不由 $E^{\mathrm{low}}$ 直接计价。这是本设计已知的口径差异，观测结果：

同一场景（`e1_medium_conflict`，种子 2001–2003，小时步长，规则/纯 Lyap/两种 V2G 预算策略）逐种子平均：

| 策略 | EV_V2G 放电（前 → 后） | EV_TerminalGap（前 → 后） | 离站缺口合计（前 → 后） | BES 终端 SOC 偏差（前 → 后） | CarbonExcess（前 → 后） | CO2（前 → 后） | 可行性 |
|---|---|---|---|---|---|---|---|
| rule | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 | −16.99 → −131.11 | 11483.0 → 11368.9 | 1.00 → 1.00 |
| purelyap | 394.57 → 458.92 | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 | 11500.0 → 11500.0 | 1.00 → 1.00 |
| fixed-dis | 241.88 → 1586.11 | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 | −184.88 → −260.45 | 11315.1 → 11239.6 | 1.00 → 1.00 |
| fixed-m05 | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 | 0.00 → 0.00 | −120.55 → −306.19 | 11379.5 → 11193.8 | 0.67 → 1.00 |

- 每个车型的离站事件数前后相同（private/taxi/bus/logistic = 3/1/3/2 次/日，合计 9 次），
  逐车型离站缺口（`ev_departure_gap_by_type`）前后均为 0。
- 深度放电策略 `fixed-dis` 的 V2G 放电量放大 6.6 倍（242 → 1586 kWh）时，车末 SOC 比例
  前后基本不变（private 0.85→0.85、taxi 0.66→0.66、bus 0.92→0.92、logistic 0.56→0.56），
  BES 终端恢复与碳配额反而改善。
- 结论：**「离站前边界」没有观测到日末终端约束恶化**。原因是边界只在「离站前可恢复能量
  足以补回」时才允许放电，且临离站时 $R$ 迅速变小、缺口自然出现并强制充电；本场景中
  V2G 主要发生在上午/中午的长时间停车窗口，离站前仍有充足充电时段。
- 需要说明的边界情况：若某车型在**一天最后一次离站后**才被要求深度放电（例如连续多个
  高碳/高价时段），$E^{\mathrm{low}}$ 不约束「离站后再不可充」的情形——这属于日末/后续
  行程的终端约束，不在本次「离站前服务」口径内。当前实验矩阵未触发该情形（gap 全 0）；
  若后续压力场景触发，应把日末终端约束作为**独立指标/惩罚项**，而不是把当日剩余行程
  重新塞回 $E^{\mathrm{dep}}$（那会退回到被删除的旧 reserve 规则）。

解释与结论：

- **EV_TerminalGap 未恶化**：小时/15 分钟两种步长、9 个策略、6 组 rollout 全部为 0。深度放电策略 `fixed-dis` 的 V2G 放大 6.6 倍时，逐车型离站缺口仍为 0。
- **BES_FinalSOCDev 未恶化**：始终为 0；BES 终端恢复是安全层独立约束，不由 EV 边界承担。
- **CarbonExcess 未恶化**：均值更负（更少超排），个别策略/种子出现小幅转正（`fixed-ch` test2003 +28.2、`rl_s42` test2002 +3.0，单位 kWh 碳当量，配额量级约 11500），属于碳配额边界而非 EV 服务违约，已在第 5 节逐行列出。
- **口径结论**：本轮的 $E^{\mathrm{dep}}$ 只含「本次离站前」的行程耗电，不再像旧 `reserve` 那样把当日剩余全部行程塞进目标；在本次实验矩阵内没有观测到日末终端约束因此变差，但这属于**建模口径假设**而非被证明的定理：若未来场景要求日末 SOC 硬约束，应作为独立指标/惩罚项加入，而不是把 `future_drive` 重新塞回 `E^{\mathrm{dep}}$。

### 6.3 恢复窗口语义收窄

- 已接入车辆：$R$ 只计当前连续接入窗口（旧：额定功率 × 窗口，或全部未来窗口）。
- 未接入车辆：$R$ 只计下一次接入窗口（旧：当日全部未来接入窗口）。
- `deadline_recover` 变小的直接效果：`laxity` 更早转负、`recoverability_pressure` 更早上升，
  规则/教师/协调器会更早开始服务充电。这是「临近离站强制充电」在旧代码里靠
  `ev_critical_window` + 软 sigmoid 才能做到的事，现在由边界自然给出。

### 6.4 `E_dep` 的备用下限

`F^{res} = max(E_min, soc_min + E_trip + 0.05·cap)` 保留了原备用裕度的等效数值，
但不再用当日剩余行程撑高目标。默认车队 $F^{res}<soc_ref$，所以对默认场景无可观测影响；
构造的低参考 SOC 用例仍会被下限托住（`test_ev_boundary`、`test_dispatch_contracts` 覆盖）。

## 7. 门禁与计数

| 项目 | 改动前（before-base `2a95e17`） | 改动后 |
|---|---|---|
| `python -m pytest -q` | 217 passed | 222 passed |
| `tools/check_config_meta.py` | 303 字段 / 26 族 / 幽灵参数 0 | 293 / 26 / 0 |
| `tools/check_cfg_reads.py` | 登记字段 303，可选钩子 11 | 293，11 |
| `tools/check_dead_code.py` | 完全未引用 2（均位于 `core/numeric.py`）、不可达 0 | 同左（无新增） |
| `tools/gen_constants_table.py --check` | 常量 153 / 旋钮 150 | 常量 146 / 旋钮 147 |
| `docs/参数手册.md` | 303 参数 | 293 参数（脚本重生成） |

> 表中"改动前 / 改动后"是**该轮（EV 边界统一）当时的计数**，不是当前值；
> 当前单测数量见 `docs/README.md` 的「当前 318 passed」。

## 8. 未纳入本次改动 / 需要决策的点

1. **日末终端约束不在 EV 边界内**：`EV_TerminalGap` 按离站时刻结算，不约束车辆之后的深度放电；
   BES 终端恢复（`BES_FinalSOCDev`）与 EV 无直接耦合，但 EV 充放电时序改变了净负荷，
   间接影响 BES 的充放机会（见 6.2 数据）。
2. **`v2g_margin` 上限**：新边界允许的放电深度只受 $E^{\mathrm{low}}$ 与物理功率限制；
   若后续要限制「单个时段/单日 V2G 吞吐」，应作为新的经济/退化项放进 Actor/奖励，
   不再叠加进服务边界（否则又回到本轮要消除的多层规则）。
3. 参考 SOC、备用裕度、软截止这些旧旋钮若论文实验需要复现旧行为，请用 `869509e` 出数，
   本分支不再提供对应开关。
