# PortSwitch-SR 桌面版

## 端口对偶研究预览 56

[下载 Windows x64 ZIP](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/download/v0.2.0-lab56-preview/PortSwitch-SR-Lab56-x64.zip) · [SHA256SUMS](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/download/v0.2.0-lab56-preview/SHA256SUMS.txt) · [误差及限制](../docs/run56.md)

完整解压后双击 `PortSwitch-SR-Lab56-x64.exe`。先用“搜索并导出 C99”选择训练 NPZ 和新目录，再用“用冻结模型回放”选择生成的模型和目标轨迹。程序从训练数据识别镜像，无需联网或安装 Python。未签名，包内不含训练数据或预训练公式。构建命令为 `python desktop/build_search.py --port-resolution build56`，需指定全新目录。

本版支持 NPC、TNPC 和 ANPC。原精度下仅 NPC 完成真实第二步长回放。两类电气量同时舍入时仍可能超过 9 错。请保留原始精度和正负零。

## 双母线原精度研究预览 55

[下载 Windows x64 ZIP](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/download/v0.2.0-lab55-preview/PortSwitch-SR-Lab55-x64.zip) · [核对文件哈希](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/download/v0.2.0-lab55-preview/SHA256SUMS.txt) · [验证报告](../docs/run55.md)

完整解压，双击 `PortSwitch-SR-Lab55-x64.exe`。选择“搜索并导出 C99”，指定训练 NPZ 和新目录。程序识别镜像关系，配对拟合后导出模型、公式、列顺序和 C99 源码。选择“用冻结模型回放”，指定同一份模型和含真实时间轴的验证 NPZ。无需联网、Python 或大模型。程序未签名，包内不含原始录波或预训练公式。

本版支持 NPC、TNPC 和 ANPC。仅 NPC 已核实真实第二步长。保留原始精度和正负零。半精度与四位有效数字的跨步长误差高于第 53 轮，闭环验证尚未完成。

在配置好构建依赖的 Windows x64 环境中，运行 `python desktop/build_search.py --port-edge build55`，使用全新输出目录。此前的构建选项和独立版本继续保留。

## 早期桌面版本

[下载 Windows x64 研究预览 dev36](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev36) · [实测与限制](../docs/run42.md) · [X 与 S 错误次数](https://xu-zhou-scu.github.io/PortSwitch-SR/#complement42) · [上版 dev35](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev35)

下载 PortSwitch-SR-Windows-x64.exe，双击运行。程序未做代码签名。可在 PowerShell 运行 Get-FileHash .\PortSwitch-SR-Windows-x64.exe -Algorithm SHA256，与同一版本的 SHA256SUMS.txt 核对。原始研究轨迹不随程序分发。

## 镜像训练研究预览

[下载独立搜索版 search2](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/download/v0.2.0-dev36-search2/PortSwitch-SR-Search-x64.zip) · [验证报告](../docs/run45.md)

解压完整目录，双击程序，选择“镜像训练并导出（实验，需独立验证）”。训练开始前确定轨迹和输出位置，搜索过程无需交互。命令行可使用 `PortSwitch-SR-Search-x64.exe fit train.npz new_fit --mirror --seed 97`。镜像训练自动使用两组激励系数校准双模态试算，原轨迹和镜像都参与搜索。主界面的普通拟合保留原有配置。储能 VSC 的 50 μs 历史留出仍错 5 次 X，第二步长尚缺。其他拓扑的镜像结果尚未达到替换条件。

## 无内置模型的独立搜索版

[下载 Windows x64 免安装包](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/download/v0.2.0-dev36-search1/PortSwitch-SR-Search-x64.zip) · [第 43 轮验证与使用说明](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/blob/main/docs/run43.md)

解压整个目录后双击 PortSwitch-SR-Search-x64.exe。选择训练轨迹即可自动识别输入格式、拟合和导出。评估时选冻结目录。跨步长验证要求用不同步长生成的真实录波。NPC 从 10 μs 迁移到 5 μs 的 X 错 5,307 次，其他三种拓扑缺测。原有桌面版与内置候选仍可单独使用。

## 互补门极试验

选择“互补门极 · ANPC”，载入训练轨迹后点击“拟合模型”，再另选评估轨迹。该模式可离线运行。命令行使用新的输出目录。

```powershell
.\PortSwitch-SR-Windows-x64.exe --fit-complement ANPC train.npz complement-fit
.\PortSwitch-SR-Windows-x64.exe --evaluate-fit complement-fit/model.json test.npz complement-eval
```

查看训练结果 archive.json 中的 path_pairs。当前数据只在 ANPC 识别出符合条件的互补器件对。TNPC 保留上一轮的反向串联判据，NPC 保留原路径。储能 VSC 使用“端口拟合”。该实验不会替换内置模型。

## 端口增量试验

在训练轨迹下方选“端口增量 · TNPC”，点“拟合模型”，再选择独立评估轨迹。此模式可离线运行。它从训练样本估计电流变化量的中位数，修复了第 40 轮历史留出中 8 次路径错误。使用新的结果目录。命令行示例如下。

```powershell
.\PortSwitch-SR-Windows-x64.exe --fit-slew TNPC train.npz slew-fit
.\PortSwitch-SR-Windows-x64.exe --evaluate-fit slew-fit/model.json test.npz slew-eval
```

此入口支持 TNPC、NPC 和 ANPC。当前数据只有 TNPC 找到合格器件对。储能 VSC 请选“端口拟合”。可在训练结果的 archive.json 中查看 path_pairs 记录。原有模式和内置模型均可继续使用。

## 对偶试验

选择“对偶试验 · TNPC”，使用自己的训练轨迹重新拟合，或在命令行按下面的方式运行。两个输出目录都应使用新名称。程序可独立运行。

```powershell
.\PortSwitch-SR-Windows-x64.exe --fit-series TNPC train.npz series-fit
.\PortSwitch-SR-Windows-x64.exe --evaluate-fit series-fit/model.json test.npz series-eval
```

**适用范围**　TNPC 在整组开发复验中少错 1,998 次 S，但在历史留出新增 8 次 S 错误，X 均未变化。原步长的历史条件建议沿用“母线试验 · TNPC”。对偶试验在母线试验基础上搜索反向串联的电流路径，保留所有通断公式。提供 TNPC、NPC、ANPC 三种双轨配置。目前只在 TNPC 找到符合条件的器件对，其他配置保留原路径。储能 VSC 使用端口拟合。窗口上方载入的内置模型与本次实验分开保存。

## 从自己的录波拟合

1. 点击「选择训练轨迹」。使用与[单元](../examples/prepare_cells.py)或[储能 VSC](../examples/prepare_vsc.py)输入列名、顺序、单位和时序相同的 NPZ。按拓扑拟合必须带时间戳，门极为 0 或 1。TNPC、NPC、ANPC、储能 VSC 分别为 5、10、50、50 μs。原控制与初值条件仍需自行核对。
2. 在训练轨迹下方的下拉框选择拟合方式和拓扑，再点「拟合模型」。从零拟合只读取训练轨迹、配置和输入结构。窗口顶部的下拉框可直接载入内置规则，操作会切换当前模型。
3. 点击「打开上次结果」，查看当前搜索的 model.json、archive.json 和按拓扑拟合的 training.json。训练文件摘要覆盖解析后的输入数组、时间、标签、分组和列序。原精度及零的符号需要保留。
4. 另选一份评估轨迹，运行单步与递推评估。两张卡片各自显示 X、S 错误次数及判断总数。X 按完整评估集的误导通与漏导通总数判定。S 包含 X，两者之差为仅导通路径判错的次数。打开该次结果，accuracy.csv 同时保留错误次数和 0 至 1 的准确率。导入相同训练数组时提示重叠，部分重复工况仍需自行排除。

| 拟合方式 | 运行要求 | 适用范围 |
|---|---|---|
| 通用布尔搜索 | 可独立运行，原来的默认选项 | 兼容原有示例与自定义数据 |
| 端口拟合 | 四种拓扑均可独立运行，含耦合校准 | 角色置换、端点斜率和布尔搜索 |
| 母线试验 | TNPC、NPC、ANPC 需有两路直流母线电压，可独立运行 | 续流预测可选项。只有 TNPC 的实测表达式改变 |
| 研究拟合 | ANPC、VSC 可独立运行。TNPC、NPC 需另选可信 Python | 第 17 轮 joint 配置，种子 97 |

在训练轨迹下方选择“母线试验 · TNPC”，点击“拟合模型”。也可运行 `PortSwitch-SR-Windows-x64.exe --fit-bus TNPC train.npz fit39`。若 archive.json 的 x_refinement 内有 bus_guard，表示训练选用了母线判据。无合格证据时使用原端口判据。TNPC 历史原精度留出零错，整组交叉验证仍有 2 次 X 错误。保留原始时间戳、精度与控制条件。

PySR 模式会执行所选的解释器。仅使用自己信任的环境。请预先安装与本仓库相符的搜索及耦合依赖，确认 PySR 1.5.10 和 Julia 已能离线拟合。程序以隔离模式调用该环境，用自带训练代码临时写入本机训练数组，结束时清理临时目录。不会自动安装依赖。失败时查看本次目录的 search.log。每次新建输出目录。

~~~powershell
.\PortSwitch-SR-Windows-x64.exe --fit-ports NPC train.npz outputs\ports
.\PortSwitch-SR-Windows-x64.exe --evaluate-fit outputs\ports\model.json test.npz outputs\eval
.\PortSwitch-SR-Windows-x64.exe --fit-research NPC train.npz outputs\research --python (Resolve-Path .\.venv\Scripts\python.exe).Path
~~~

端口拟合仅为可选实验。TNPC 在开发录波原精度新增两次误导通。独立激励与闭环验证仍缺。[保留的 dev30](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev30)

## dev30 使用 NPC 端点复训规则

1. 选择 **NPC** 或 **NPC-890**，点击「导出三版规则」。
2. 点击「打开上次结果」。新目录 `endpoints` 中的 `model.c` 为 C99 内核，`complexity.json` 记录输入顺序、通道和算子数。两个候选分别使用 893 和 854 个算子。
3. 需要在程序中回放时，导入 `endpoints/model.json` 后选择对应的评估轨迹。自行核对步长、精度和控制条件。通用模型导入时不会自动识别内置模型的适用范围。

两份规则都只适用于原控制、原精度、10 μs 的研究回放。浮点边界上可能出现差异。八套内置模型的选择、评估和原有导出保持不变。新的半精度实验没有写入桌面推断。[保留的 dev29](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev29)

## dev29 核对端口量和支路量的正负零

如果评估后看到「请核对电压、电流的正负零」，请先保留原始精度，核对转换前后各列的正零、负零数量。CSV 需保留 `-0` 的负号。导出或表格软件重新保存可能抹去该符号。零值本身不能证明发生过丢失。

点击「打开上次结果」，查看 `evaluation.json` 中的 `signed_zeros`。其中 `uses_signbit` 表明精简模型是否读取符号位，`by_column` 逐列列出 `positive_zero` 和 `negative_zero`。当模型使用符号位且任一电气历史列出现零时，`check_signs` 为真。程序不会推测丢失的符号，也不会修改输入或验收计数。

旧控制与历史步长的研究重放仍要求原精度。半精度开发试验和实际导出说明见[第 35 轮](../docs/run35.md)。[下载上一版 dev28](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev28)

## dev28 查看完整导出提示

点击「导出三版规则」后，底部显示各版算子数，以及适用的 `dual/model.c`、`loop/model.c` 或 `roles.html`。点击「打开上次结果」可直接进入刚生成的目录。为让提示在窄窗口中也能完整显示，导出成功时省去了末尾的子目录名。每次仍写入新目录。

在本次 Windows 环境中，八份模型在 1120 × 774 和 930 × 650 两种窗口下均能完整显示该提示。八个模型、默认评估和规则导出内容都保留。跨种子导通复用仅用于命令行开发实验，半精度区间诊断尚未用于桌面推断。

[第 34 轮验证范围](../docs/run34.md) · [下载上一版 dev27](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev27)

## dev27 导出对偶化简内核

在内置模型中选择「TNPC」「NPC」或「NPC-890 实验」，点击「导出三版规则」。新目录保留原有导出，另在 `dual` 下生成 C99 源码 `model.c`、算子记录 `complexity.json` 和使用范围 `SCOPE.txt`。其余五份模型的图没有变小，因此没有这个附加目录。

三份图分别由 769、1,062、890 个算子缩至 764、1,054、884。96 项配对回放的全部输出相同，本机实测单步中位耗时均略增。桌面评估和默认模型未变。新训练算子仅在命令行开放。请保留原控制、步长和精度。

[对照实测](https://xu-zhou-scu.github.io/PortSwitch-SR/#dual33) · [下载上一版 dev26](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev26)

## dev26 选用 NPC-890

1. 在内置模型下拉框选择「NPC-890 实验」。原来的「NPC」仍是默认版本。切换模型时，旧评估结果会清空。
2. 用原控制、10 μs 和原精度的 NPC 录波进行评估。若文件没有时间戳，软件只能记录标称步长，无法验证实际步长。历史留出两种回放均错 3 次，半精度错 10 次。5 μs 迁移错 5,307 次，两个压力条件均超出容差。
3. 点击「导出三版规则」，在新目录打开 `operations.json`、`roles.html` 和 `SCOPE.txt`。原版有 1,333 个算子，精简版 1,112 个，共享版 890 个。实测 C 内核在 `factored/model.c`。桌面评估用精简图，数值等价还须在实际平台检验。

[实验记录与论文对照](../docs/run30.md) · [下载上一版 dev25](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev25)

## dev25 导出储能 VSC 循环内核

1. 从下拉框选择「VSC」，点击「导出三版规则」，再点击「打开上次结果」。导出内置模型无需录波。也可在 PowerShell 中运行下方命令，指定尚不存在的输出目录。
2. 在 `loop/model.c` 查看可选 C99 内核。六个器件同步试算，整组状态保持不变且零值符号一致时可提前结束，每个采样步最多试算四次。接口沿用精简版的 `step` 与 `resistance`。用 GCC 编译时建议使用 `-O2 -ffp-contract=off -fno-fast-math`，保留双精度和有符号零。
3. 在 `loop/certificate.json` 查看四阶段的节点映射和跨阶段传递关系。证书只说明代码转换的结构依据。只有通过重复结构检查的图才会生成 `loop` 目录。原版、精简版、共享版照常导出，当时的四个默认模型和三个实验备选均未替换。

~~~powershell
.\PortSwitch-SR-Windows-x64.exe --export-bundled VSC outputs\vsc25
~~~

**对称核验请保留时间戳。** 选择匹配的训练轨迹并点击「对称核验」。在状态栏和 `symmetry.html` 顶部查看步长提示，或读取 `symmetry.json` 的 `step_checked` 和 `nominal_step_us`。内置模型遇到不匹配的步长会中止。缺少时间戳时仍可生成单步报告，标称值不代表已核验。自定义模型未指定标称步长时也不核验。

TNPC、NPC、ANPC 和储能 VSC 的原步长分别为 5、10、50 和 50 μs，须沿用原控制条件。储能 VSC 保持 50 μs 但更换门极序列后仍有 838 次通断误判。比较两份已拟合模型可使用源码中的实验命令 [examples.compare_fits](../GUIDE.zh.md#开发集模型比较)，该命令不随桌面按钮运行。

[循环试算演示](https://xu-zhou-scu.github.io/PortSwitch-SR/#loop) · [保留 dev24](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev24) · [第 27 轮对称核验](../docs/run27.md)

## dev24 对称核验报告

选择一个内置模型和列顺序、步长相符的开发 NPZ，点击「对称核验」，选择新目录。报告只做单步比较，不修改模型。对照结果见[网页](https://xu-zhou-scu.github.io/PortSwitch-SR/#duality)。

- 打开 `symmetry.html` 查看排除恒等映射后的导通与电流路径。先比较对原预测的差异，再核对标签误差。两项都要看。
- `symmetry.csv` 列出候选的汇总，`symmetry_groups.csv` 按工况、器件和映射列出误导通、漏导通、修复与新增。分组名加 `group=` 前缀。`symmetry.json` 保留详细变换。储能 VSC 支持旋转方向校正。
- 七个内置模型的原始规则不变。仅在运算图变小时采用等价的零电流条件。输入应保留有符号零，原生代码编译不要开启 fast-math。半精度按需重建未加入桌面推断。

[上一版下载](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev23)

## dev23 录波与门极检查

内置模型要求当前和历史门极只有 0 或 1。评估 NPZ 时，如门极关闭或缺失而标签为受控导通，程序保留原标签，在 evaluation.json 的 gate_conflicts 字段按通道列出冲突次数。请核对列顺序、逻辑极性和采样时序。原始 CSV 的转换器仍会拒绝这类冲突。

NPZ 的输入、时间戳和标签须为实数。缺少时间戳时不核验步长。内置模型在创建评估输出前检查列顺序、门极和已提供的步长。导出图、七个模型及标准接口保持不变。桌面版不自动降低存储精度，也未启用实验性三相重建。请保留原始输入精度。

[相序与历史精度实验](../docs/run26.md) · [上一版下载](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev22)

## dev22 共享图导出

选择「VSC」后点击「导出三版规则」。打开 roles.html 查看共享算子，dev24 为 1,228 个。factored/complexity.json 记录提前求值的 30 个乘法，其中 18 个原在固定点可跳过的区段内。计数变化不能直接折算为提速。

导出的 C 和 C++ 在支持 SSE2 的平台成对检查全部输入。编译时定义 `PORTSWITCH_SCALAR_CHECK` 可强制使用标量检查。七个模型的标准接口和原始规则未变。[对照数据](../docs/run25.md) · [上一版下载](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev21)

**请保留原始输入精度。** NPC 原步长历史留出在半精度输入下已有 10 项 X 错误。三种 ANPC 实验模型不适用于无门极续流、闭锁或死区。跨步长和更换门极序列仍超限。

## dev21 镜像拟合与 ANPC-26

从下拉框选择「ANPC-26 实验」，点击「导出三版规则」。原版、精简版、共享版各有 34、34、26 个算子。打开 roles.html 查看对偶关系。S5 和 S6 共用定向电流区间。[交互演示](https://xu-zhou-scu.github.io/PortSwitch-SR/#mirror)可切换两对器件。

**三种 ANPC 实验规则只适用于原控制和 50 μs。** X 跟随本拍门极。禁止用于无门极续流、死区或闭锁。复制导出文件时请同时保留 SCOPE.txt。桌面版保留全列输入检查。

可选命令在匹配的开发数据上执行门极分层与镜像区间两阶段拟合。输入须使用内置模型的字段及单位，建议保留步长信息。输出必须是尚不存在的目录。查看 training.json 中两阶段的 accepted、step_checked 和拟合前后误差。没有合格改动时保留原规则。此命令只支持声明单一反向电流的内置映射。桌面「拟合模型」按钮继续执行通用布尔搜索。

```powershell
.\PortSwitch-SR-Windows-x64.exe --refine-mirror ANPC-41 development.npz outputs\mirror24
```

## dev20 共享版与 ANPC-39

选中「ANPC-39 实验」，点击「导出三版规则」。打开上次结果，查看 operations.json 和 roles.html。原版、精简版、共享版分别有 50、47、39 个算子。[在线演示](https://xu-zhou-scu.github.io/PortSwitch-SR/#mirror)展示 S2 与 S3 如何共用上拍电流和门极阈值。原步长历史回放的 X 均为零错，S 从 9 错降至 1 错。[保留 dev19](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev19)。

**两个实验模型仅适用于原控制和 50 μs。** 门极为零时无法预测续流二极管导通，禁用于死区或闭锁。复制模型时请保留随附的 SCOPE.txt。原 ANPC 和 ANPC-41 均可选择。六个内置模型的 C 和 C++ 精简及共享导出分段检查所有输入列。

## dev19 共享版与 ANPC-41

四个默认规则不变。导出时可以复用不同极性的同一比较，并消去已知分支内的冗余判断。四张图共减少 86 个算子。储能 VSC 加大查表空间，实测耗时下降 4.9%，三种半桥略慢。[保留 dev18](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev18)。

实验备选 ANPC-41 在下拉框中单列。**仅限原控制和 50 μs**。六路 X 等于本拍门极，门极为零时无法判出二极管续流，禁用于死区和闭锁。评估时请自行核实控制条件。原 ANPC 仍然可选。点击「导出三版规则」，打开输出目录中的 SCOPE.txt 和 roles.html。复制或分享导出代码时请一并保留范围说明。原版、精简版和共享版各有 53、49 和 41 个算子。与手工对照的 49 个相比，单步未测得加速。

## dev18 共享版

点击「导出三版规则」。在 factored 目录中查看真值表化简后的表达式。四张图共减少 262 个算子。储能 VSC 在本次计时中稍慢，可同时测量 compact 的精简版。[保留 dev17](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev17)。

## 查看拓扑内部对偶

选择内置模型，点击「导出三版规则」和「打开上次结果」，双击 roles.html。无需轨迹，也无需联网。先看完整输出能否换位，再展开角色映射和子图匹配表。点击节点编号可直接跳到对应运算。roles.json 保存了映射、节点、严格及放宽后的匹配结果。不同角色需要代入不同的输入，不能用引用数推算加速比。

内置映射随程序分发。[浏览四个报告](https://xu-zhou-scu.github.io/PortSwitch-SR/#software) · [保留 dev16](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev16)

## 三版导出与对称核验

[保留 dev15](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev15) · [交互查看十二种相序映射和耗时](https://xu-zhou-scu.github.io/PortSwitch-SR/symmetry.html) · [算子与复核方法](../docs/compact.md) · [保留 dev14](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev14)

1. 从下拉框选择内置模型，点击「导出三版规则」。打开上次结果，原版在 export，精简版在 compact，布尔共享版在 factored。operations.json 汇总三版算子数。后两套都含 model.json、complexity.json、Python、C99、C++11、Fortran 以及 CSV 和 LaTeX 规则表。C 和 C++ 内核带有跳步和校验，GCC 编译使用 `-O2 -ffp-contract=off`，保留负零与次正规数。
2. 选择与模型匹配的训练轨迹，点击「对称核验」。程序检查固定模型在各候选变换下的单步结果。symmetry.json 中的 x_diff、s_diff 是与原预测的差异，x_errors、s_errors 是对标签的错误。内置储能 VSC 还提供 oriented 字段，给出同步校正旋转方向后的结果。程序保留原模型。
3. 导入的普通模型只核验直接换位。该功能需要完整的端口和支路历史，支持 2–6 个器件。内置合成示例用于演示拟合、评估和导出，不能替代物理约束所需的开发轨迹。对偶搜索训练使用[研究配置](../docs/compact.md)。

共享版会合并重复逻辑并调整短路判断次序。静态图较小不保证实际加速。请在目标 CPU 上比较 compact 和 factored。桌面评估仍使用原精简图，四个默认模型已核对共享图与精简图的单步和递推结果。导入自己的模型时，应在新工况上逐项比较各版输出。

## 从示例开始

1. 点击右上角「运行内置示例」。程序在本机生成两份不同的合成 CSV，完成拟合、单步和递推验证、规则导出。
2. 点击「打开上次结果」查看 CSV 表头、预测和评估结果。可在底部更改输出目录，每次操作创建新目录。
3. 使用自有数据时，分别选择整段训练轨迹和评估轨迹。按示例准备 UTF-8 CSV，每条轨迹一个文件，时间以秒为单位，状态 0 为关断、1 为二极管、2 为受控导通。也支持[预处理 NPZ](../README.md#fit-from-measured-traces)，其中 y 编码为 −1、0、+1。
4. 拟合自己的规则，或使用「导入模型」加载已有 JSON。点击「运行单步与递推评估」。按工况筛选表格只改变明细，顶部仍是整组总数。详见 evaluation.json、by_group.csv、errors.csv 和 predictions.npz。

## 使用内置模型

从顶部下拉框选用模型。可直接导出 Python、C99、C++11、Fortran、CSV 和 LaTeX。运行评估需提供与模型输入及顺序一致的轨迹。普通示例 CSV 只用于演示，未包含论文电路所需的全部电气量。可使用[单元转换脚本](../examples/prepare_cells.py)或[储能转换脚本](../examples/prepare_vsc.py)准备对应格式。缺少时间戳时需另核步长。

| 候选 | 步长 | 历史留出标签 | 误导通 | 漏导通 | X 合计 |
|---|---:|---:|---:|---:|---:|
| TNPC | 5 μs | 240,000 | 1 | 2 | 3 |
| NPC | 10 μs | 119,994 | 2 | 1 | 3 |
| ANPC | 50 μs | 24,000 | 0 | 0 | 0 |
| 储能 VSC | 50 μs | 395,964 | 5 | 0 | 5 |
| ANPC-41 实验备选，仅限原控制 | 50 μs | 24,000 | 0 | 0 | 0 |
| ANPC-39 实验备选，仅限原控制 | 50 μs | 24,000 | 0 | 0 | 0 |
| ANPC-26 实验备选，仅限原控制 | 50 μs | 24,000 | 0 | 0 | 0 |
| NPC-890 实验备选，仅限原控制 | 10 μs | 119,994 | 2 | 1 | 3 |

NPC-890 为第 29 轮种子 641 的完整复训模型，经第 30 轮冻结后复核。四个默认候选使用第 17 轮的种子 97。ANPC-41、ANPC-39 和 ANPC-26 分别使用第 22、23、24 轮的种子 97。单步和离散状态递推的 X 计数相同。误导通和漏导通按完整评估集相加，0 次为零错，1–9 次为容差内，10 次起超限。缺测需另核。TNPC 修复旧模型 15 次误判，同时新增 3 次。**内置模型不支持迁移验收**。NPC 换至 5 μs 时错 5,307 次。储能 VSC 更换门极序列仍错 838 次。独立激励和闭环 EMT 验证仍缺。

桌面的通用布尔搜索采用 iterations=0、steps=4、width=6、tune=False。多种子并行搜索可用[研究配置](../docs/run17.md)，包括 PySR 及耦合端口校准。四个默认模型和四个实验备选可在桌面版直接运行。数值循环消解是单独的开发实验。

## 自动化与构建

以下命令的输出目录都要使用新名称。在 PowerShell 中可用 `Start-Process -Wait` 等待图形程序退出。

~~~text
PortSwitch-SR-Windows-x64.exe --self-test demo-check
PortSwitch-SR-Windows-x64.exe --export-bundled TNPC exported
PortSwitch-SR-Windows-x64.exe --export-bundled NPC-890 npc890-export
PortSwitch-SR-Windows-x64.exe --evaluate-bundled TNPC test.npz evaluated
PortSwitch-SR-Windows-x64.exe --symmetry-bundled VSC train.npz role-check
~~~

从仓库根目录在 Windows x64 上构建，使用带 Tk 的 Python 3.12。脚本打包运行时、许可证、四个默认模型和四个实验备选，自动测试示例、Tk 窗口和模型导出，输出校验和。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==2.4.4 scipy==1.17.1 pyinstaller==6.22.3
.\.venv\Scripts\python.exe desktop/build_windows.py dist/windows-preview
~~~
