# 第 43 轮 · 无人干预复现与跨步长验证

[免安装 ZIP](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/download/v0.2.0-dev36-search1/PortSwitch-SR-Search-x64.zip) · [版本与校验值](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev36-search1) · [实验记录](run43.json) · [进度网页](https://xu-zhou-scu.github.io/PortSwitch-SR/#reproduce43)

**四种拓扑的当前公式可以在断网状态下从训练轨迹重新搜索并导出。跨步长仍未达标。** NPC 的 10 μs 模型直接用于 5 μs 录波，X 错 5,307 次。其余三种拓扑暂缺第二步长的原始仿真轨迹。当前结果仅用于研究。

## 如何运行

完整解压 ZIP，在 Windows x64 上双击 PortSwitch-SR-Search-x64.exe。保留同目录的 _internal 文件夹。程序未签名，无需 Python、Julia、PySR、API 密钥或大模型服务。选择“从训练轨迹搜索并导出”，指定带时间戳的训练 NPZ 文件与结果保存位置。程序根据输入列及通道顺序识别已支持的物理接口，创建新目录，一次完成搜索和导出。界面默认种子 97。

命令行也可全程运行，无需作中途选择。下例假设训练步长为 10 μs，两个不同的目标工况文件均为 5 μs，且组号互不重复。Windows 图形程序在 PowerShell 下可用 Start-Process 等待退出。

```powershell
$exe = (Resolve-Path .\PortSwitch-SR-Search-x64.exe).Path
$fit = Start-Process -FilePath $exe -ArgumentList 'fit train.npz fit97 --seed 97' -Wait -PassThru
if ($fit.ExitCode -ne 0) { throw 'Search failed' }
$test = Start-Process -FilePath $exe -ArgumentList 'cross fit97 eval5 targetA.npz targetB.npz' -Wait -PassThru
if ($test.ExitCode -ne 0) { throw 'Evaluation failed' }
Get-Content .\eval5\evaluation.json
```

- 输入采用[通用轨迹格式](../GUIDE.zh.md)，需有 X、names、y、channels、group、time 六个字段。时间单位为秒，组内按固定步长递增。目标标签 y 使用 −1、0、1 表示二极管、关断、受控通路。历史状态列使用 0、1、2 表示关断、二极管、受控通路。四套列顺序见 [layout 函数](../desktop/reproduce.py)。原始研究录波不随软件提供。
- plan.json 在搜索前固定输入摘要、配置、步长和种子。model.json 保存完整公式，archive.json 记录搜索过程，export 下有 rules.csv、rules.tex 及 C、C++、Python、Fortran 文件。frozen.json 记录 11 个输出文件的摘要。重新运行时请用新目录。
- check 用于同一步长，cross 要求源与目标步长不同。程序先验证冻结文件，再读目标数据，每个工况独立初始化状态，合并全部工况后统计。evaluation.json 包含误导通、漏导通、X 与 S 错误次数。devices.csv 按器件与工况拆分，predictions.npz 保留逐点预测。状态递推仍使用记录的电气量。
- 时间戳只能证明记录间隔。验证者还需核查数据来源、激励和完整性。用户应提供所有目标工况。软件无法仅凭改过时间戳的文件确认仿真器的真实步长，也不会自动判定正式验收通过。

## 无人干预的边界

在空目录放入程序与训练文件，使用零网络能力的 Windows AppContainer 分别执行。每种拓扑只执行一次固定配置的符号搜索，训练阶段不读目标文件或既有模型。程序包仅包含四套搜索配置、代码、运行库和许可文件。物理算子库、端口映射、搜索预算与内部筛选方式均由研究者预先设计，列布局决定使用的配置。早期研发中有人工和大模型辅助分析。这里验证的是在配置冻结之后，软件能独立产生现在的表达式。

将结果与[上一轮](run42.md)逐字段比较，四套模型的规则、绑定、系数和搜索记录中的模型参数一致。与独立源码运行相比，每种拓扑 11 个输出文件逐字节一致。导出的 C 源码统一换行后也与前次冻结核一致。ANPC 仅输入一个开发工况时，公式发生变化。普通桌面版 dev36 的储能 VSC 入口记录的衰减模式为 agreement，归档为 bus_guard，两者在这组数据上的公式一致。独立版统一沿用归档配置。内部状态递推使用同一数值图在内存中生成计算函数，避免受限环境下临时文件无法访问。

| 原精度历史留出 | 拟合步长 | 误导通 | 漏导通 | X 错误 | S 单步 / 递推 | 第二步长 |
|---|---:|---:|---:|---:|---:|---|
| TNPC | 5 μs | 0 | 0 | 0 | 0 / 0 | 缺测 |
| NPC | 10 μs | 2 | 1 | 3 | 9 / 9 | 5 μs 超限 |
| ANPC | 50 μs | 0 | 0 | 0 | 1 / 1 | 缺测 |
| 储能 VSC | 50 μs | 5 | 0 | 5 | 8 / 10 | 缺测 |

## 真实跨步长实验

逐一核对六份 NPC 原始文件的摘要和时间戳。三组压降下，10 μs 轨迹各 20,000 个原始点，5 μs 轨迹各 40,000 个原始点。在共同采样时刻，四路门极合计 240,000 个值逐点一致。共同时间点之间的门极变化和其余仿真条件仍需另行考虑。

从 10 μs 的开发数据拟合并冻结，5 μs 的三个工况合并后评估，不在目标步长重训。每种回放包含 719,982 次器件判断。三次搜索的公式相同，预测数组一致。X 的 0 次为零错，1 至 9 次为容差内，10 次及以上为超限。S 包含 X。

| 种子 | 误导通 | 漏导通 | X 单步 / 递推 | S 单步 / 递推 |
|---|---:|---:|---:|---:|
| 97 | 2,266 | 3,041 | 5,307 / 5,307 | 6,058 / 6,058 |
| 5471 | 2,266 | 3,041 | 5,307 / 5,307 | 6,058 / 6,058 |
| 5669 | 2,266 | 3,041 | 5,307 / 5,307 | 6,058 / 6,058 |

S5 的 X 错 3,020 次，S6 错 1,877 次，两条二极管支路合计 4,897 次。后续需优先验证换流时序与步长的关系。该定位无法单独证明错误原因。

## 另列的采样间隔压力测试

以种子 97 的冻结模型对原步长历史轨迹做等间隔抽样，从原始记录重建全部滞后列，跳过历史不足的起始段。没有重新求解电路。此项不计入真实跨步长验收。每格为 X 错误次数及 S 单步、递推错误次数。

| 拓扑 | 两倍间隔 X / S 单步 / S 递推 | 四倍间隔 X / S 单步 / S 递推 |
|---|---:|---:|
| TNPC | 28 / 50 / 50 | 62 / 79 / 79 |
| NPC | 56 / 118 / 118 | 99 / 169 / 169 |
| ANPC | 0 / 18 / 18 | 0 / 28 / 28 |
| 储能 VSC | 39 / 341 / 356 | 4 / 446 / 447 |

## 从源码构建

在 Windows x64 下使用[桌面版构建环境](../desktop/README.md)，从仓库根目录运行 `python desktop/build_search.py NEW_FOLDER`。分发生成的 PortSwitch-SR-Search-x64 整个目录。源码启动可用 `python desktop/reproduce.py`。现有复验针对指定数据、固定版本与配置，跨平台数学库可能带来系数差异。独立激励、完整论文部署及闭环验证仍待完成。
