# PortSwitch-SR 使用与验证

本版本只处理 PortSwitch-SR。目标是让不同换流器共用一套符号回归程序。拓扑差异由输入列、门极配置和对称置换描述，各自得到一组显式表达式。论文中的历史模型和本仓库中新训练的模型需要分别评价。

## 从哪里开始

[第 5 轮 NPC 和 TNPC](models/run05/README.md) 为另存的新候选，前四轮模型保留在原目录。使用新版时把示例配置路径改为 `models/run05/TNPC/config.json` 或 `models/run05/NPC/config.json`。训练参数 `residual_steps` 默认是 0，设为正整数可启用区间搜索。程序在开发集的拟合部分搜索各门极上升沿、下降沿或无门极限制时的电压及电流区间。每次只接受能净减少至少 4 个拟合错误的表达式，再通过复杂度和验证集筛选。

第 5 轮在已使用的留出工况上，NPC 路径错误从 380 降到 17，TNPC 从 292 降到 15。NPC 仍新增了 3 个误判。10 μs 模型移至 5 μs 时，路径错误从 5,009 降到 3,905，其中 80 项为新增错误。上述结果用于跟踪开发进展，仍需全新工况和闭环仿真。

自定义拓扑可直接用 `python -m portswitch_sr prepare case1.csv case2.csv --out data/custom/train.npz`。每个文件对应一条完整轨迹，列名为 `time,vfvd,G1,vce1,ice1,S1,G2,vce2,ice2,S2`，继续按序增加开关组。纯二极管省略 G 列。原始 CSV 同一行的所有量取同一时刻，S 按 0、1、2 编码。程序在每条轨迹内部生成历史量，前两个采样点用作初始化。测试文件单独转换。下述适配器用于原实验的双列时间序列格式。

- 查阅四种模型时，打开 [models](models) 下对应的目录。先看 `rules.csv` 中的输入顺序与符号表达式，再看 `evaluation.json` 中的样本数、错误数和各工况结果。
- 试运行时，依次执行 [README](README.md) 中的安装检查。演示数据由脚本产生，只用于检查接口。
- 训练真实模型时，先安装 `python -m pip install -e ".[search]"`。PySR 首次运行需要准备 Julia 依赖。每次使用新输出目录，避免覆盖已有结果。

~~~bash
python examples/prepare_cells.py data/raw --topology TNPC --test-vfvd 5e-6 --out data/tnpc
python -m portswitch_sr fit data/tnpc/train.npz --config models/TNPC/config.json --out runs/tnpc01
python -m portswitch_sr evaluate runs/tnpc01/model.json data/tnpc/test.npz
python -m portswitch_sr evaluate runs/tnpc01/model.json data/tnpc/test.npz --recursive
python -m portswitch_sr export runs/tnpc01/model.json --out runs/tnpc01-kernel
~~~

NPC、ANPC 使用相同命令，更换拓扑名、数据目录和配置文件。储能 VSC 用 `python examples/prepare_vsc.py data/raw --test-count 2 --out data/vsc` 转换数据，再选用 `models/VSC/config.json`。公开仓库没有附带原始仿真录波。

## 方法与论文的对应关系

| 环节 | 当前代码与验证范围 |
|---|---|
| 求解前变量 | 仅使用本步门极和已完成时步的响应。按轨迹重置历史，保留器件电压、电流参考方向。 |
| 极性与事件变量 | `physics.py` 生成带死区的正负判据、导通可行性、历史状态以及一阶差分外推量。严格反号且预测幅值超过阈值才记为过零，恰好为零时不记。 |
| 物理约束 | 先预测 X，再在门极使能且导通时区分 IGBT 和二极管。映射保证每个器件只取一个合法状态。无门极的箝位二极管无法输出 IGBT。 |
| 符号搜索 | `evolution.py` 调用 PySR，`calibration.py` 在训练数据上拟合比较阈值，`search.py` 执行布尔组合、按复杂度筛选和时间窗验证。选中表达式的来源见 `selection.json`。 |
| 对称性 | 通道路由由配置声明。储能 VSC 同时置换三相门极、状态及全部电气历史，变换后的表达式在目标通道重新评分。该阶段在 PySR 返回后执行。 |
| 导出与接入 | 从同一表达式生成 Python、C/C++、Fortran、CSV 与 LaTeX。宿主提供上一时步量、初始化、电阻表和网络求解。 |

当前程序实现的是上述可重复运行的搜索流程。论文中的岛内对称候选注入、完整电路约束与可调惩罚项、各平台联调和全套鲁棒性实验仍需完善。模型没有按拓扑写入旧算例的专用修正规则。

## 怎样解读结果

每条完整轨迹仅属于开发集或测试集之一。开发集内部按多个时间段保留验证窗，避免末段门极封锁造成失真。单步回放使用详细模型的上一时步状态。递推回放只在每条轨迹开始时初始化状态，此后使用预测状态。两种回放都沿用记录的电气量，不能由此推算电流闭环 RMSE 或加速倍数。

TNPC 的早期模型在状态递推时出现误差累积。新模型采用通用的 `state_memory=false` 选项，继续使用上一时步和更早的电压、电流，舍去路径状态记忆。更改后重复观察了原留出工况。后续需用全新工况检验泛化能力。单元工况间可能共用控制轨迹，论文原始独立划分也仍待确认。模型目录内的成绩只适用于所记录的协议。

使用前请先核对单位、通道顺序和采样步长。原始训练包的 y 列按二极管、关断、IGBT 依次编码为 −1、0、+1。历史状态、模型输出和电阻表下标按关断、二极管、IGBT 依次编码为 0、1、2。NPZ 中每行表示一个时间步，每列对应明确通道，禁止把工况和器件维度分开拼接后再按行号配对。
