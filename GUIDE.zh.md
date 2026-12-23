# PortSwitch-SR 使用与验证

本版本只处理 PortSwitch-SR。目标是让不同换流器共用一套符号回归程序。拓扑差异由输入列、门极配置和对称置换描述，各自得到一组显式表达式。论文中的历史模型和本仓库中新训练的模型需要分别评价。

## 无内置模型的独立搜索版

[下载 Windows x64 免安装包](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/download/v0.2.0-dev36-search1/PortSwitch-SR-Search-x64.zip) · [第 43 轮验证与使用说明](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/blob/main/docs/run43.md)

解压整个目录后双击 PortSwitch-SR-Search-x64.exe。选择训练轨迹即可自动识别输入格式、拟合和导出。评估时选冻结目录。跨步长验证要求用不同步长生成的真实录波。NPC 从 10 μs 迁移到 5 μs 的 X 错 5,307 次，其他三种拓扑缺测。原有桌面版与内置候选仍可单独使用。

## 第 42 轮 · 互补门极与导通路径

[下载 Windows dev36](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev36) · [查看错误次数](https://xu-zhou-scu.github.io/PortSwitch-SR/#complement42) · [手工对照与适用范围](docs/run42.md)

在桌面版选择“互补门极 · ANPC”，用自己的训练轨迹拟合，另选轨迹评估。程序从已声明的对称关系中寻找互补器件对，在门极刚开启时和持续使能时分别判断路径。ANPC 原精度历史留出 X 零错，S 从 9 次降至 1 次。修复的 8 次都是手工规则判对而旧公式误判的情况。四种拓扑原精度历史 X 共错 8 次，S 单步错 18 次、递推错 20 次。已有模式和内置模型保留。历史数据用于回归检查，新激励与闭环尚待验证。

## 第 41 轮 · 端口电流增量

[下载 Windows dev35](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev35) · [查看错误次数](https://xu-zhou-scu.github.io/PortSwitch-SR/#slew41) · [电流过零与历史回放](docs/run41.md)

选择“端口增量 · TNPC”训练，用电流增量的典型幅值判断能否外推。原精度历史留出上轮新增的 8 次路径错误已消除，TNPC 的 X、S 均零错。整组开发复验仍有同一拍的 2 次误导通。其他三种拓扑原精度历史 X 各错 NPC 3 次、ANPC 0 次、储能 VSC 5 次。新工况与闭环验证尚待完成。之前的拟合入口和内置模型都保留。

## 第 40 轮 · 对偶支路的电流方向

[下载 Windows dev34](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev34) · [逐项计数](https://xu-zhou-scu.github.io/PortSwitch-SR/#series40) · [手工判据和错因](docs/run40.md)

在训练轨迹下方选择“对偶试验 · TNPC”，点击“拟合模型”。它在母线试验的基础上搜索共用的电流方向。整组交叉验证中，S3 和 S4 的 999 次成对路径互换全部消除，S 从错 2,000 次降为错 2 次。剩下两次为同一拍的 X 误导通，手工规则也误判。历史留出的 TNPC 在 4 拍电流过零时新增 8 次 S 路径错误，X 仍是零错。该方法增加 26 个共享算子，仅用于研究。原步长的历史工况建议沿用“母线试验 · TNPC”。原来的默认选择和内置模型不变。独立激励与闭环验证尚待完成。

## 第 39 轮 · 母线试验

[下载 Windows dev33](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev33) · [查看完整错误次数](https://xu-zhou-scu.github.io/PortSwitch-SR/#bus39) · [本轮实验](docs/run39.md)

在训练轨迹下方选择“母线试验 · TNPC”。本轮用两拍母线电压估计二极管续流的结束时刻。原始步长与精度下，TNPC 历史留出 X 和 S 都为零错，整组交叉验证仍有 2 次 X 错误。原端口拟合与内置模型都保留。新激励和闭环验证尚未完成。

## 第 37 轮 · 桌面重新拟合和 X、S 计数

[下载 Windows dev32](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev32) · [桌面操作与命令行](desktop/README.md) · [查看四种拓扑错误次数](https://xu-zhou-scu.github.io/PortSwitch-SR/#fit37) · [试验记录](docs/run37.md)

dev32 将单步和递推的 X、S 错误次数并排列出。X 错误等于误导通加漏导通，S 错误还包含导通路径判错的次数。两列不能相加。网页的「显示」可以切回准确率。模型和搜索设置沿用 dev31。

选择训练轨迹，下方选「端口拟合」及对应拓扑，点「拟合模型」。选另一份评估轨迹，运行单步与递推评估。端口拟合可以独立运行。需复现原内置模型的训练配置时选择「研究拟合」。其中标为 PySR 的两项要求已完成本地环境配置。结果目录中的 accuracy.csv 分模式列出 X、S 的正确数、错误数和准确率。

## 第 36 轮 · 斜率端点和电流守恒

[下载 Windows dev30](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev30) · [开发回放对比](https://xu-zhou-scu.github.io/PortSwitch-SR/#support36) · [方法和复现步骤](docs/run36.md)

选择 NPC 或 NPC-890，导出后使用 `endpoints/model.c`，或导入同目录的 `model.json` 评估。两份端点复训模型各有 893 和 854 个共享算子。原控制、原精度、10 μs 历史留出各错 3 项，5 μs 仍错 5,307 项。默认模型不变。

完整训练时可用 `x_envelope=extremes`，以每个拟合支撑点、每个极性的两端斜率代替内部比较。研究半精度输入时可单独检查双向支路电流反演和储能 VSC 跨相投影，两种修正只经过开发回放核验。

## 第 35 轮 · 无门极支路的互斥与负零

[下载 Windows dev29](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev29) · [交互比较](https://xu-zhou-scu.github.io/PortSwitch-SR/#pair35) · [证据和复现步骤](docs/run35.md)

双击程序并评估后，可核对每个电压、电流历史列中的正负零。TNPC 固定规则在完整开发记录上以半精度输入时有 25 项导通错误。仅把负零改成正零后，每种回放各错 20,065 项。请使用原精度输入并保留正负零。

NPC 的研究实验用上拍状态区分导通和关断的伏安关系，并在每折拟合组寻找不能同时导通的互换支路。全宽区间下，九个种子的单步与递推各从 18 错降为 7 错，新增均为 0。复验使用同一批开发记录。这个结果不能用来判定新激励，桌面版保留原有八份模型。

## 第 34 轮 · 保留电流路径的导通复用

[Windows dev28](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev28) · [六种子区间对照](https://xu-zhou-scu.github.io/PortSwitch-SR/#guard34) · [实验范围](docs/run34.md)

Windows 版修复了小窗口下导出提示末尾被截断的问题。仍可双击运行，完成导出后点击「打开上次结果」。本轮训练实验在命令行运行，未替换软件中的八个模型。

以下示例从仓库根目录执行。第一步需要分组开发轨迹，NPC 和 TNPC 的基础搜索需要 PySR。数据、分组、方法、种子和折编号均须与本次训练清单一致。每次指定新目录。

~~~bash
python -m portswitch_sr sweep development.npz --plan examples/orbits34_npc.json --workers 3 --out runs/orbits
python -m examples.conduction development.npz runs/orbits runs/seed_transfer --seed 3671 --fold 0
python -m examples.conduction development.npz runs/orbits runs/budget_transfer --seed 3671 --fold 0 --quick
~~~

第二步比较同一外折的不同种子。第三步把同一种子在较小搜索预算下得到的导通子式作为候选。两者均从完整搜索结果开始，保留接收方的电流路径和中间量定义。命令行使用 Python 参考回放，长轨迹可能用时数分钟。

输出中的 `model.json` 是单折候选。`report.json` 列出参与拟合和排除的组、被跳过的供体、通过单步预筛后的候选、六种精度及两种回放的拟合组明细。`selected` 是从零开始的候选编号，空值表示保留原式。评估外折前应先冻结全部选择，再逐种子汇总。该命令不会读取独立留出文件。

## 第 33 轮 · 对偶化简与支路搜索

[Windows dev27](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev27) · [实测对照](https://xu-zhou-scu.github.io/PortSwitch-SR/#dual33) · [方法与限制](docs/run33.md)

选择 TNPC、NPC 或 NPC-890，点击「导出三版规则」，查看额外生成的 `dual/model.c` 与 `dual/complexity.json`。三份图各减少 5 到 8 个算子，本机实测单步中位耗时略增。默认路径、模型和原有导出保留。NPC 半精度、跨步长及储能 VSC 改门极仍有超限记录。

在仓库根目录可独立导出 C99，也可用自备完整分组开发数据比较两种拟合方式。第二条需要 PySR，两个命令均使用新目录。

~~~bash
python -m examples.polish_export desktop/models17/NPC.json new_output
python -m portswitch_sr sweep development.npz --plan examples/contrast33_npc.json --workers 3 --out runs/contrast33
~~~

## 第 32 轮 · 按支路角色简化伏安比较

[查看计时](https://xu-zhou-scu.github.io/PortSwitch-SR/#roles32) · [方法与验证](docs/run32.md) · [Windows dev26](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev26)

在源码仓库根目录运行下列命令，输出目录须为新路径。第一条仅需原精度开发集的 X、names、group。第二条需要完整训练数据，NPC 和 TNPC 配置需要 PySR。

~~~bash
python -m examples.role_contrasts development.npz examples/flow32_npc.json role_bits
python -m portswitch_sr sweep development.npz --plan examples/flow32_npc.json --workers 3 --out runs/flow32
~~~

- 第一条从两拍电气历史推导单交流口的支路分工。交流电压差涉及的器件与直流参考器件必须互斥且覆盖所有支路。生成 full.c、roles.c、schema.json。两个 C99 文件分别编译，各提供一个 step 函数，按清单输入 double 型数组，传入容量足够的 int 型输出数组。返回 0 时读取结果，非零时弃用本次输出。每一位为一个严格比较的结果。它们不能当成器件状态。三相储能 VSC 不适用这个单端口诊断。
- 第二条可选 flow32_npc、flow32_tnpc、flow32_anpc、flow32_vsc 四种计划。先核对列名、单位和极性。port_direction 默认为 off，设为 flow 时需要 compact 联合搜索和对称置换。原搜索先完成，第二路独立搜索电压、电流方向和变化。只作用于导通，电流路径继续单独判断。筛选需逐折独立完成，外折真值只用于评分。
- 现有 Windows 版可以导入搜索生成的模型 JSON 进行评估和导出。新增的拟合选项和诊断导出在命令行使用。上述诊断产物不用于桌面导入。

## 第 31 轮 · 由支路历史推导端口方向

[方向与舍入](https://xu-zhou-scu.github.io/PortSwitch-SR/#ports31) · [推导、错误与计时](docs/run31.md) · [Windows dev26](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev26)

研究命令在源码仓库根目录执行。桌面版保留原有八个模型。下例中的文件只含开发工况。第二条命令需要完整训练标签和配置对应的搜索环境。

~~~bash
python -m examples.derive_ports development.npz examples/share31_npc.json directions.json
python -m portswitch_sr sweep development.npz --plan examples/share31_npc.json --workers 3 --out runs/share31
~~~

- 第一条只读取 NPZ 中的 X、names、group。X 在 NPZ 中表示输入矩阵。使用有限浮点数，names 为唯一的 Unicode 列名，group 每行标明所在工况。至少提供连续两拍的支路电压 vce、支路电流 ice、端口电流 io 与直流电压 udc 或分裂母线 Udcp、Udcn，列后缀为 _prev 和 _prev2。各列应同步且保持量纲和极性。拟合前请保留全精度。新输出文件中含 B、E、C、L，W 按列向量列表存放。pairs 的三元组为两个从零开始的器件列索引 a、b 及正除数 r，电压为 (v[a] − v[b])/r。电压列顺序见 voltage。两种表决仅作方向诊断。数字 0 表示弃权。
- 第二条比较原搜索与加入支路分量的联合导通搜索。新选项 port_share 默认 off，level 加入单拍比较，motion 另加相邻两拍的变化。需要 role_pool 为 compact 并声明器件与端口置换。该命令生成两组拟合和整组外折结果。本轮额外的拟合组复核按报告条件独立进行，不能拿外折标签选规则。
- 四种配置分别为 share31_npc、share31_tnpc、share31_anpc、share31_vsc。先核对输入和配置文件中的通道及极性，NPC 和 TNPC 使用 PySR。程序根据历史量选择电压参考点。关联不足时停止推导，不以零代替。未通过的新增候选不用于桌面推断。

## 第 30 轮 · 以共享计算图选择完整模型

[下载 Windows dev26](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev26) · [桌面操作](desktop/README.md) · [图与计时对照](docs/run30.md) · [切换回放条件](https://xu-zhou-scu.github.io/PortSwitch-SR/#npc30)

桌面选用「NPC-890 实验」即可导出共享图。仅限原控制、原精度、10 μs。dev25 七个模型继续保留。以下命令供开发者在源码仓库根目录单独复验，用已准备好的开发数据和新的输出目录。

~~~bash
python -m examples.choose_shared development.npz desktop/models17/NPC.json runs/shared30 desktop/models26/NPC-890.json
python -m portswitch_sr sweep development.npz --plan examples/width30_npc.json --workers 3 --out runs/cv30
python -m examples.port_contrasts development.npz states.npy contrasts.json --feedback
~~~

- 第一条可以在最后追加更多完整模型。仅接受原精度 X 在容差内、六种精度单步及递推的 S 与对照逐点相同、共享图更小的模型。按算子数、C 源码字节数和文件摘要排序，找不到时保留对照。输出保留原 JSON 字节和配对明细。工具只读取开发数据，不知道输入模型的训练范围。真实研究还要另外核对外折及冻结后留出。
- 第二条按整组互留比较原束宽和半束宽。宽度指每轮保留的搜索候选数。根据拓扑选择对应的 width30 计划，核对端口、门极及所有拍次。NPC 和 TNPC 的计划需要 PySR 环境。两项拟合均使用对偶短式。第一条和第二条是独立试验。
- 第三条输入与完整开发行顺序对齐的二维状态数组，按 0 关断、1 二极管、2 受控导通编码。单步时去掉 `--feedback`，递推时传入已有递推输出。它仅测量既有比较下的标签冲突，不能将分组结果作为预测标签。训练与留出轨迹应分开保存。

## 第 29 轮 · 逐折选择与试算轨迹

[试算状态表](https://xu-zhou-scu.github.io/PortSwitch-SR/#cycles) · [完整方法及误差](docs/run29.md) · [Windows 桌面版 dev25](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev25)

桌面版保持 dev25 的七个模型与导出行为。以下两个研究命令在源码仓库根目录运行，适用于装有开发环境的用户。用新的目录或文件名保存输出。

### 在整组交叉验证中选择模型

将开发集整理为含两个或以上完整工况的 NPZ。按训练输入和对偶置换选用匹配的计划。下面以 NPC 的布尔搜索为例。若已有相同计划完成的 sweep 目录，只执行第二条命令。

~~~bash
python -m portswitch_sr sweep development.npz --plan examples/screen29_cpu_npc.json --workers 4 --out runs/cv29
python -m examples.screen_sweep development.npz examples/screen29_cpu_npc.json runs/cv29 runs/audit29
~~~

- [复验程序](examples/screen_sweep.py)只接受两项方法名为 base 和 compact 的计划。两项分别为原预算与同拓扑导通短式。换用其他输入时要同步检查端口、门极、历史列与器件顺序。不要传入独立测试轨迹。
- 程序先核对计划、开发文件摘要、种子与折覆盖、模型摘要及配置。每折只在拟合组按六种精度和两种回放比较。所有选择写入 choices.json 后，再在各折未参与拟合的整组数据上复算。缺测或摘要不符时中止。只有最终 report.json 包含完整验证结果。
- report.json 的 results 每个种子一项。totals 中 compact 指直接使用短式，screened 指整折选择后的结果，两者都与 base 比较。每列对应独立精度与回放方式。folds 下的 validation 保留短式相对原预算的完整逐工况和逐器件原始比较。若 selected 为 base，筛选结果使用 baseline_false_on 与 baseline_false_off，修复和新增均为零。不会把不同折的模型拼成部署模型。
- 只在所有种子的外折结果均符合要求后，才用全开发数据重新拟合并用 [compare_fits](examples/compare_fits.py) 检查新的一对模型。冻结后再评估未参与选型的轨迹。

### 复用循环末次求得的电压

~~~bash
python -m examples.terminal_kernel desktop/models17/VSC.json terminal.c
~~~

命令向标准输出打印结构证书。与 dev25 的循环版相比，此实验在退出时直接传递已经计算的六路电压，保留终态投影和安全检查。若无法证明有序表达式对应，程序拒绝导出。编译时保留严格双精度、有符号零，关闭浮点乘加收缩和 fast-math。单步时间需在目标机复验。

## 第 28 轮 · 储能 VSC 的循环导出与步长核验

[下载 dev25](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev25) · [桌面导出步骤](desktop/README.md) · [交互查看试算次数](https://xu-zhou-scu.github.io/PortSwitch-SR/#loop) · [方法与计时](docs/run28.md)

四个默认模型和三个实验备选均未替换。在桌面版选择「VSC」并点击「导出三版规则」，原有三版之外会生成可选的 C99 内核 `loop/model.c`。每个采样步内，六个器件同步更新。全部状态保持不变且零值符号一致时可以提前结束，否则最多试算四次。只有四阶段重复结构通过核验，导出器才会生成循环版和结构证书 `loop/certificate.json`。

在同一台机器上进行 60 轮配对计时，储能 VSC 精简版和循环版的单步耗时中位数分别为 199.79 ns 和 178.25 ns，降低 10.8%。循环版在其中 59 轮更快。请在目标硬件上复测。原精度历史留出共 395,964 次器件判定，循环版与精简版的三态输出一致，仍有 5 次误导通。

对称核验时先看 `symmetry.html` 顶部的步长提示。内置模型要求 TNPC 为 5 μs、NPC 为 10 μs、ANPC 和储能 VSC 为 50 μs。缺少时间戳时程序仍会给出单步结果，此时 `symmetry.json` 中的 `step_checked` 为 `false`，`nominal_step_us` 只表示模型标称步长。已提供的时间间隔不符时程序中止。步长匹配也须保持原控制条件，储能 VSC 更换门极序列后仍有 838 次通断错误。上述回放不能替代闭环 EMT 验证。

### 开发集模型比较

若已有两份相同输入列和器件顺序的模型，可在源码仓库根目录使用实验命令 [examples.compare_fits](examples/compare_fits.py)。依次传入原模型、候选模型、开发轨迹和新的输出目录。只用开发数据选模，保留独立测试轨迹供模型确定后验证。

```bash
python -m examples.compare_fits prior.json trial.json development.npz runs/compare01
```

工具对六种输入精度分别做单步预测与状态递推。候选须满足精简图算子数不增加、全部 12 组比较均无新增通断错误、原精度两种回放各自的通断错误不超过 9 次且三态错误不增加。同时须减少算子数，或降低至少一种原精度回放的通断或三态错误。

查看新目录中 `report.json` 的 `selected` 和 `decision.reasons`，再按工况和器件核对修复及新增错误。工具将选中的完整模型原样复制为 `model.json`，保留两份输入和桌面默认模型。

## 第 27 轮 · 同一拓扑的器件互换与电流方向

[下载 dev24](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev24) · [交互核验](https://xu-zhou-scu.github.io/PortSwitch-SR/#duality) · [方法、计时与误差](docs/run27.md)

在桌面版选择内置模型和匹配的开发录波，点击「对称核验」。先看识别导通状态的 X，再看区分二极管和 IGBT 的 S。打开 symmetry.html 比较换位前后的结果，使用 symmetry_groups.csv 定位各工况和器件的误导通、漏导通、修复和新增。直接换位在 TNPC、NPC 上分别新增 209、377 项 X 错误，不能直接共用整条规则。储能 VSC 的六种反向映射需要同步校正旋转方向。

四个默认模型的共享算子从 3,201 个降到 3,157 个，原步长历史留出误差未变。跨步长与更换门极仍超限。三相按需重建只作为研究示例。原始录波、独立激励、论文完整协议与闭环复现范围见实验说明。

## 第 26 轮 · 三相旋转方向和电气历史重建

[下载 dev23](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev23) · [切换相序和桥臂](https://xu-zhou-scu.github.io/PortSwitch-SR/#phase) · [存储精度比较](https://xu-zhou-scu.github.io/PortSwitch-SR/#precision) · [实验与限制](docs/run26.md)

储能 VSC 反相序时，须同时改变二维电流平面的旋转方向。12 种变换在方向校正和重建复核后逐点一致。半精度开发互留每种子、每回放修复 17 项漏导通，未新增。历史留出仅修复 1 项，更换门极没有改善。此项研究未接入桌面版。原精度历史留出 X 仍为 3、3、0、5。NPC 半精度 10 项超限。

电流存单精度、电压存双精度时，四类模型历史电气量节省 22.7%–28.1%，已核验的三态输出未变。保留原始数据，实际使用前应在自己的开发录波上复核。当前未测得内核提速。论文完整划分、独立激励与 EMT 闭环待核。

## 第 25 轮 · 化简常量分支并加速输入检查

[下载 dev22](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev22) · [对比耗时和算子数](https://xu-zhou-scu.github.io/PortSwitch-SR/#bench) · [实测与限制](docs/run25.md)

储能 VSC 共享图从 1,266 减到 1,236 个算子。化简本身未显示稳定提速。更新输入校验后，ANPC-26 在全部 49 列接口上的单步中位数从 23.11 降到 15.38 ns。该模型只适用于原控制 50 μs，不能用于死区、闭锁或无门极续流。

七个内置模型的原始规则不变。NPC 原精度历史留出错 3 项，半精度 10 项超限。独立激励、论文完整划分及闭环 RMSE 尚待验证。

## 第 24 轮 · 镜像电流区间

[下载 dev21](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev21) · [器件对互动演示](https://xu-zhou-scu.github.io/PortSwitch-SR/#mirror) · [同口径计时与复现](docs/run24.md)

ANPC-26 通过反向端口电流让 S5 与 S6 共享一个开区间。共享图从 39 个算子减至 26 个，手工对照为 49 个。标准接口单步耗时与 ANPC-39 接近。原控制历史留出每种子、每种回放共 24,000 项，X 零错。半精度输入下 S 错误从 31 降到 1，原精度仍错 1 项。

**三个实验模型只适用于原控制和 50 μs。** X 等于本拍门极，无法判断无门极续流，禁用于死区和闭锁。四个默认模型保留。跨步长和换门极仍超限，独立激励、原论文完整协议及 EMT 闭环待核验。

## 第 23 轮 · 上拍门极与定向电流

[下载 dev20](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev20) · [反向电流交互演示](https://xu-zhou-scu.github.io/PortSwitch-SR/#mirror) · [复现与对照](docs/run23.md)

ANPC-39 用上拍门极选择阈值，S2、S3 只需改变端口电流方向。原步长历史留出中，每个种子和回放方式各 24,000 项，X 零错，三态错误 9 → 1。共享图 39 个算子，手工对照 49 个，单步中位数 23.45 与 27.10 ns。

**ANPC-39 与 ANPC-41 只适用于原控制和 50 μs。** 六路 X 都跟随当拍门极，不能处理无门极续流，禁用于死区和闭锁。原四个默认模型仍保留。独立激励与闭环 EMT 尚未核验。

## 第 22 轮 · 极性复用与实验模型 ANPC-41

[下载 dev19](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev19) · [桌面操作](desktop/README.md) · [与论文对照的算子数、用时和误差](docs/run22.md)

ANPC-41 将共享图减至 41 个算子，低于手工对照的 49 个，计时未见加速。每个种子、每种回放的历史留出各有 24,000 个判定，X 零错，S 错 9 项。**仅用于原控制和 50 μs 的研究回放**。导通 X 只跟随本拍门极，无法表示无门极续流。禁止用于死区和闭锁。原 ANPC 保留。

四个默认模型的共享图共减少 86 个算子，原步长历史预测不变。储能 VSC 耗时降低 4.9%，三种半桥略有增加。TNPC、NPC 的经验剪枝在外折超限，未启用。迁移、独立激励和闭环仍未通过完整核验。

## 第 21 轮 · 对偶导通判据与逻辑化简

[下载 dev18](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev18) · [操作与构建](desktop/README.md) · [与论文对照的算子数、用时和误差](docs/run21.md)

选择内置拓扑，点击「导出三版规则」。查看 factored 目录的化简结果和 roles.html 的对偶关系。四张共享图由 3,579 个算子减至 3,317 个，原步长历史留出预测逐项一致。三个半桥的单步 C 内核用时下降，储能 VSC 用时上升 2.6%。四个内置模型不变。跨步长与换门极仍超限。

仅联合拟合是否导通，保留本地的 IGBT 和二极管分路候选，可以避免 ANPC 在开发折多出的 6 个路径错误。NPC 开发折的收益未在全量复训中重现。新训练选项需显式启用。

## 第 20 轮 · 拓扑内对偶

[下载 dev17](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev17) · [四张对偶报告](https://xu-zhou-scu.github.io/PortSwitch-SR/#software) · [完整方法和结果](docs/run20.md)

选择内置模型后点击「导出三版规则」。从结果目录打开 roles.html，点击子图编号查看各个开关之间的对应关系。只有 ANPC 的 S1 与 S4 整条输出能直接互换。若要比较原方向和换位后的实际预测，请用匹配的训练轨迹运行「对称核验」。

四个内置模型保持不变。多角色联合拟合在 NPC 布尔开发折修复 5 个 X 误导通，全量复训无改善。储能 VSC 的新诊断可以在可信支路特性下估计相对尺度。两项实验仅通过 Python 显式启用。

## 第 19 轮 · 布尔共享版

[下载 dev16 单文件程序](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev16) · [桌面操作](desktop/README.md) · [逐拓扑计数与实测](docs/run19.md) · [进度页](https://xu-zhou-scu.github.io/PortSwitch-SR/#software)

选择内置模型后点击「导出三版规则」。四个内置模型的精简图合计 3,785 个算子，布尔共享后为 3,579 个。单步速度随拓扑而变，储能 VSC 建议优先比较两版实际耗时。原模型和历史结果保留。电流增益诊断需要可信的电压与支路参数，未加入桌面推断。

## 第 18 轮对偶搜索与电流校正

[方法、计数与命令](docs/run18.md) · [进度页](https://xu-zhou-scu.github.io/PortSwitch-SR/#round)

储能 VSC 的五折开发回放中，24 种人工分相增益偏差经校正后，每种 X 错误从 15–62 次降至 0。另一个非对称设置新增了 5 次 S 错误，NPC 缩短搜索后跨步长错误增加。两项诊断只在 Python 中提供，桌面版继续使用 dev15。

## dev15 对称核验与精简导出

[下载 dev15 单文件程序](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev15) · [交互核验](https://xu-zhou-scu.github.io/PortSwitch-SR/symmetry.html) · [精简导出、对照实验与训练参数](docs/compact.md)

选择内置模型后，点击「原版与精简版」即可导出两套规则。使用匹配的开发轨迹可以进一步点击「对称核验」。储能 VSC 会同时显示直接交换和同步调整旋转方向的结果。已保留第 17 轮模型和旧版程序。

## 第 17 轮桌面研究预览

[下载 Windows x64 单文件程序](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev14) · [操作与数据格式](desktop/README.md) · [逐器件结果](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) · [技术报告](docs/run17.md)

双击程序并选「运行内置示例」，即可体验训练、评估和导出。四类原步长候选已经内置。误开与漏开按模型、种子、完整评估集和回放模式分别合计。0 次单列为零错，1–9 次在容差内，10 次及以上超限，缺测待核。原步长历史留出的两种回放中，TNPC、NPC、ANPC、储能 VSC 分别错 3、3、0、5 次。迁移仍超限。此前各轮记录沿用当时的严格零错要求。

## 第 16 轮的微弱电流恢复与负零核验

[方法和分组记录](docs/run16.md) · [TNPC 计划](examples/storage_tnpc.json) · [NPC 计划](examples/storage_npc.json) · [半精度重放](examples/audit_storage.py) · [逐器件检查](https://xu-zhou-scu.github.io/PortSwitch-SR/#round)

原始精度仍有三次误开。单步和状态递推下，TNPC S3、S4 和 NPC S6 在 100 ms 处的错误均未消除。ANPC 与储能 VSC 在原始精度开发折上保持 X 零错，独立验证尚缺。没有替换保留模型。

四组计划在同一套算子中分别开关压降修正与负零极性检查。训练参数 `x_underflow` 默认为 `"off"`。在可能发生半精度舍零时，`"affine"` 增加一个正向压降的正负偏移候选，`"polarity"` 利用电流与电压共同的负号，`"paired"` 合用两者。仅在压降为零时尝试恢复负向舍零电流。电压和电流均存为半精度时，TNPC 两个种子各从 20,048 错降至 48，NPC 两个种子从 259 和 73 均降至 18。两种模式均无新增 X 错误。若运行环境把电压或电流的负零改为正零，TNPC 的收益全部消失。

安装后可用下列命令检查一折的保留组。保证组号与该折清单一致。加 `--clear-sign both` 并换新输出文件可模拟负零丢失。脚本保留逐器件、逐工况的误开、漏开、修复、新增及哈希。有错误时严格检查返回非零退出码。

~~~bash
python examples/audit_storage.py runs/tnpc-r16/control-97-0/model.json runs/tnpc-r16/joint-97-0/model.json data/tnpc/train.npz --group 0 --out tnpc-fp16.json --require-zero-x
~~~

## 第 15 轮的同步试算与外部导纳核查

[分组计数和方法](docs/run15.md) · [储能 VSC 搜索计划](examples/budget_vsc.json) · [NPC 搜索计划](examples/budget_npc.json) · [逐器件进展](https://xu-zhou-scu.github.io/PortSwitch-SR/#round)

原始精度下，TNPC S3、S4 和 NPC S6 仍在 100 ms 误开。两个种子结果相同。ANPC 和储能 VSC 整组开发验证 X 零错，原先零错的 59 个工况通道全部保持。仍缺新独立激励与闭环核验，保留模型未更换。

- `x_coupled="four"` 和 `"six"` 分别将同步电压试算次数固定为 4 和 6。内部仍须检查单步与状态递推，最终表达式可能回退至原树。主方法仅在最后一次试算使用半阈值延续。储能 VSC 三组 500 ppm 扰动下，四次试算将错误从 17、18、22 降至 13、17、18。观察到部分路径循环，不能假定已收敛。
- `x_underflow="leakage"` 根据训练电流拟合正向阻断漏导，`"midpoint"` 使用舍入区间中点。仅适合评估可能被半精度舍零的电流。原始零值可能有物理意义，默认关闭。两者在本轮正式单元试验中均无 X 收益。
- `python examples/audit_admittance.py port.csv --reference reference.csv` 对两列无表头的端口电压、电流做离线变化点扫描。每个文件只含一条等间隔轨迹，采用相同采样间隔、单位和正方向。扫描假设一次主要变化，首尾各取 20% 拟合。计算用到了事件之后的观测。禁止以扫描位置或事后辨识结果决定当前开关状态。

## 第 14 轮的导通延续与输入精度

[方法与计数](docs/run14.md) · [相反标签近邻诊断](docs/ambiguity.md) · [进度网页](https://xu-zhou-scu.github.io/PortSwitch-SR/#round)

在 [NPC](examples/persist_npc.json) 和 [储能 VSC](examples/persist_vsc.json) 等计划中，主方法设为 `x_persistence="half"`。同向导通有两拍证据、门极保持时，考察原关断边界与零之间的中点。普通树使用线性外推电压，耦合图仅改变最后一次试算的同向释放阈值。默认关闭。网页可切换 26 种输入条件，逐器件检查相同精度下的修复和新增。

原始精度下，TNPC、NPC 分别剩 2、1 次误导通，ANPC 和储能 VSC 开发组为零。储能 VSC 的电压与电流共同保留四位或五位有效数字时，单步和递推均从 1 错降至 0。仅电压保留四位时仍有一次漏导通，测量扰动仍未通过。仅 ANPC 进入本轮冻结历史留出，24,000 个 X 标签全部正确，三态各错 9 项。原模型均保留。

## 第 13 轮的换相试算、电流重建和耦合搜索

[逐组结果](docs/run13.md) · [NPC 配置](examples/trial_npc.json) · [储能 VSC 配置](examples/trial_vsc.json) · [进度和冻结后复核](https://xu-zhou-scu.github.io/PortSwitch-SR/#round)

六批共 74 次训练。主搜索的开发集单步和状态递推 X 均为 TNPC 2 错、NPC 1 错、ANPC 0 错、储能 VSC 0 错。保住 58 个原零错工况通道。剩余三次误导通均发生在 100 ms，尚缺可在电气求解前获得的外部动作信号。

- `x_series_trial="project"` 通过电流和电压恒等式识别换相路径，再用两拍电压和拟合电阻试算分压。NPC 修复的 5 次误开均依赖外推。要求关断样本支持的 `supported` 模式未触发。
- `x_reconstruct=true` 用冗余支路电流与导通压降复核导通判据。仅对历史电气量做四位有效数字存储时，三类单元主组合的 X 和 S 未变。储能 VSC 新增 1 次漏导通。
- `x_coupled="search"` 在满足结构条件时搜索 1 至 3 次同步电压试算。安装 `python -m pip install ".[coupled]"`，提供同步时间列与两拍电气历史。时间只用于标定。每折使用训练轨迹前 80% 标定，后 20% 内部核对。五折均选中两次试算，共 989,910 个 X 标签零错。
- 共享表达式图采用 `portswitch-sr/2`，支持单步、状态递推与多语言导出。旧版独立表达式树仍用 `portswitch-sr/1`，整通道拼接只适用于独立树。

同一份冻结 VSC 候选在历史留出上从 26 错降至 12 错，但新增 8 次漏导通，破坏了 4 个原零错工况通道。历史迁移单步 840 错，递推 842 错。两项均未通过，保留原模型。论文原始划分、全新独立激励、闭环电流误差和仿真速度仍待核实。

## 第 12 轮的电流增量与分路径阻断

[逐组结果与参数](docs/run12.md) · [NPC 搜索配置](examples/increment_npc.json) · [耦合端口接口](docs/coupled.md) · [进度网页](https://xu-zhou-scu.github.io/PortSwitch-SR/#round)

六批共 64 次整组训练。NPC 两个种子各从 8 错降至 6 错，S1、S3 各修复 1 次，剩余均为工况 2 的 S6 误导通。TNPC 仍有 2 次误导通，ANPC 保持零错，储能 VSC 主搜索仍有 15 次误导通。单步与状态递推的 X 逐标签一致，56 个原零错工况通道全部保持。四位有效数字存储电气量时 NPC 新增 1 错，TNPC 新增 2 错。

- 开启 `x_open_path` 后可选 `x_open_mode="delta"`。用电流增量和历史回路电压估计下一拍电流变化。拟合窗与校验窗均须改善，并核对开路电压符号和导通标签。
- `x_path_response="maximum"` 根据电流和电压平衡自动匹配换相路径。在反向导通样本上拟合关断电压，预测量须位于训练范围内，超过最大残差余量才允许补关。事后电量仅用于标定。
- 多电流端口另有可选耦合试验。安装 `python -m pip install ".[coupled]"` 后，用 `python examples/evaluate_coupled.py data/vsc/train.npz --out runs/coupled-development` 在新目录逐组标定和回放。储能 VSC 五折 989,910 个 X 标签全对，单步与递推 S 各错 10、15 次。时间系数减少或增加 0.1% 后，X 分别错 18、15 次，未通过扰动检查。

三种主模型仍有 X 错误。所有新候选只在开发数据上研究，原有模型、留出与迁移记录保持不变。仍缺独立激励、论文原划分、闭环电流误差及仿真速度验证。

## 第 11 轮的关断电压、回路方向与开路试算

[开发集计数与方法](docs/run11.md) · [第一阶段配置](examples/response_npc.json) · [第二阶段配置](examples/open_path_npc.json) · [定位剩余错误](https://xu-zhou-scu.github.io/PortSwitch-SR/#round)

两阶段共 158 次训练，均与第 10 轮逐种子逐标签比较。NPC 开发折的 X 错误从 22 降至 8，误导通 8，漏导通 0。两个种子在工况 0 均为零错，工况 2 的 S1、S3、S6 分别错 1、1、6 次。四类模型的主组合没有新增错误，保住原有 53 个零错工况通道。TNPC 仍错 2 次，ANPC 维持 0，储能 VSC 仍错 15 次。新候选没有使用独立留出。研究预览保留原模型。

- `x_response="guarded"` 用训练侧关断样本拟合门极边沿后的阻断电压，拟合均方根误差的两倍以内保留原判断。去掉余量曾新增一次误导通。
- `x_loop="project"` 依据历史电压回路和双向通流证据推断续流方向。5 次修复在训练侧没有直接弱电流样本。设为 `"supported"` 可限制外推。
- `x_weak_decay=true` 由端口电流增量拟合衰减系数，只有器件电流和电压都支持时才补关。全门极关闭时，`x_leakage="physical"` 可用关断电导和受限电流外推识别二极管导通。设为 `"both"` 可要求训练和内部校验同时覆盖两类。
- `x_rebalance=true` 在深度超限时重排逻辑与或表达式的结合次序，保持原有算术与深度预算。两个种子在第一阶段分别错 12 和 18 次，重排后均为 12 次。
- `x_open_path=true` 自动搜索满足电流、电压平衡的支路组合。假设弱反向支路关断，若试算电压严格落在死区内，则允许补关。该判据又修复 4 项，相应训练区间没有直接关断样本。连同回路方向外推，14 项中有 9 项仍需独立激励复核。

上述选项默认关闭。训练时用相邻两行估计响应，只允许同一组、同一内部拟合窗或校验窗中的完整数据对。推断只使用求解前可用的门极、历史量和已知压降。复验时将下面的输出路径替换为新目录。

~~~bash
python -m portswitch_sr sweep data/npc/train.npz --plan examples/open_path_npc.json --workers 6 --out runs/npc-b --require-zero-x
~~~

储能 VSC 的单独耦合试算加入支路电流连续性后，在开发折上识别了此前漏掉的全部 15 次双关断。但电感扰动 ±0.1% 时又错 15 或 18 次。这项诊断未计入主组合，仍需验证闭环精度、计算开销和独立工况。

## 第 10 轮的换相区间与反向电流衰减

[实验与限制](docs/run10.md) · [TNPC 配置](examples/commutation_tnpc.json) · [NPC 配置](examples/commutation_npc.json) · [历轮错误与逐通道保护](https://xu-zhou-scu.github.io/PortSwitch-SR/#round)

开发集交叉验证中，TNPC 每个种子的 X 错误从 10 降至 2，NPC 从 27 降至 22。主组合没有新增错误，原有的 48 个零错工况通道均保持零错。ANPC 仍为 0，储能 VSC 仍有 15 个误导通。两个 TNPC 错误发生在同一拍，门极保持不变，端口电流突然降到接近零。已从原始开发记录复核这一拍的历史特征与真值。现有记录没有提供求解前可知的额外切换命令，时间和行号不参与推断。

六批开发实验中，将历史电压和电流以单精度存储、再以双精度计算，X 与 S 预测均未改变。全单精度计算尚未验证。历史电气量只保留十进制六位有效数字会使 TNPC 每个种子的 X 错误从 2 增至 6，新增的 4 次均为 S4 二极管漏导通。只保留四位时共错 44 次。建议保留原始精度。

新增参数默认关闭。`x_band="drop"` 在门极下降时用输出电流幅值与扣除正向压降后的母线分压拟合导通区间。`x_decay="agreement"` 在门极保持时跨器件共同标定反向电流过零判据，电流和电压给出一致结果时才修改。`x_boundary=true` 启用理想驱动、反压保持及低电流边界。理想驱动把零压降时的门极使能视为导通，这项物理假设可能在训练侧缺少直接样本。请查看各通道 `x_refinement` 中保存的支持数。其他仿真器可能对恰好为零的电流采用不同约定。

~~~bash
python -m portswitch_sr sweep data/tnpc/train.npz --plan examples/commutation_tnpc.json --workers 6 --out runs/commutation-tnpc --require-zero-x
python -m portswitch_sr sweep data/npc/train.npz --plan examples/commutation_npc.json --workers 6 --out runs/commutation-npc --require-zero-x
~~~

严格模式下任一方法有一个 X 错误就会在保存结果后返回 1。TNPC 在完整开发集重训后回放同一批数据为 0 错，仍未通过交叉验证。新候选未进入留出评估，独立激励、跨步长和闭环必须另外验证。

## 第 9 轮的串联压降与门极事件

[试验说明](docs/run09.md) · [TNPC 配置](examples/series_tnpc.json) · [NPC 配置](examples/series_npc.json) · [逐工况与器件计数](https://xu-zhou-scu.github.io/PortSwitch-SR/#round)

新增两类默认关闭的候选。`x_series_order=2` 从历史电流方向相反且同步开通的器件对中，估计串联电压残差和二倍正向压降的关系。辨识只在同一组的拟合窗或校验窗内用相邻行构造响应目标，推断只读当前门极、已完成的历史量和压降参数。`x_envelope="both"` 分别尝试保持段的电流组合、边沿的电压组合。每个候选族只在全部入选判据一致时改变 X。两类候选都要求单一输出电流，多端口无法消除歧义时跳过。

整组交叉验证中，TNPC 每个种子从 36 错降到 10 错，NPC 从 33 错降到 27 错。该组合没有新增 X 错误。间隔中点方案在两类布尔对照中各新增 1 错，已排除。ANPC 保持 0 错，储能 VSC 仍有 15 个误导通。TNPC 重新拟合全部开发轨迹后，回放同一批数据为 0 / 480,000 错，但交叉验证未通过，保留模型不变。只存六位有效数字时，TNPC 折外又增加 4 个漏导通，应保留原始测量精度。

## 第 8 轮的共性修复与通道保护

[本轮记录](docs/run08.md) 和 [NPC](examples/diode_npc.json)、[TNPC](examples/diode_tnpc.json) 配置可用于开发集整组验证。x_diode 检查带载时的弱反向电流，x_crossing 在训练数据支持导通方向时检查输出电流换向，x_drive 用历史有效电阻与外推电流构造压降判据。三项默认关闭。按每个种子分别汇总，TNPC 从 61 错降至 36 错，NPC 从 87 错降至 33 错，均未新增错误。外推项的有效支持很少，要求至少 12 次触发时，这一项的增益消失。

完整开发集复训后，NPC 相对保留版本修复 13 个 X，但新增 2 错。以下命令只在开发集上选择表达式。某个通道只要出现新增错误就保留原表达式。组合后再次检查所有通道，若有退步则整体回退。报告包含逐工况与逐器件的计数和文件摘要。

~~~bash
python -m portswitch_sr.protect runs/base/model.json runs/refit/model.json data/npc/train.npz --out runs/protected --require-zero-x
~~~

选择后 NPC 仍有 20 错，TNPC 仍有 6 错，均未晋级。参与选择的数据不得作为独立测试。执行交叉验证时，两个输入模型及规则选择只能使用当前折的训练部分。网页的模型核验区展示原冻结模型重放，并行搜索区展示各开发折候选。

## 第 7 轮的保持与换相

[试验记录和配置](docs/run07.md) 提供两个共用候选。门极向量不变时，x_hold 设为 weak_limited 会在弱电流域检验上一步电压及受限外推值。门极变化时，x_rails 可声明两个同单位的历史分压列，程序自动搜索器件电压与分压差的整数线性组合。x_span 控制系数范围，x_support 要求每个类别有足够的拟合样本。默认不启用新增候选。

在完整开发工况相互留出的两折中，TNPC 每个种子从 1,316 错降至 61 错，NPC 从 182 错降至 87 错。使用全部开发工况重新拟合时，NPC 相对现有模型新增 16 错。没有更新原模型。新版网页可以按工况、随机种子、回放方式查看误导通、漏导通、修复及新增错误。另有五组既有储能 VSC 轨迹用于迁移复验，不能据此声称全新独立验证或闭环仿真已通过。

## 第 6 轮的 X 验收与并行搜索

X 表示是否导通，二极管和 IGBT 导通均计为 1。任意工况、任意器件单步或状态递推错一个 X，就不能判为通过。迁移工况需要另测，缺测不算通过。S 改善不能抵消 X 错误。现有模型和上轮版本均已保留。[试验记录](docs/run06.md) 汇总全部四类模型的错误数。

~~~bash
python -m portswitch_sr sweep data/tnpc/train.npz --plan examples/x_guard.json --workers 4 --out runs/tnpc-cv --require-zero-x
python -m portswitch_sr audit models/TNPC/model.json models/run05/TNPC/model.json data/tnpc/test.npz --out runs/tnpc-audit.json --require-zero-x
~~~

第一条命令只从开发包中按整条轨迹轮流留出验证组，拟合侧的验证窗后再隔离两个历史步。第二条命令用两版冻结模型重放同一组记录，分别统计误导通、漏导通、纠正及新增错误。带严格参数时，第一条命令中任一方法有 X 错误，或第二条命令中候选有 X 错误，保存报告后返回退出码 1。检查结果保存在新目录或新文件，禁止用留出数据选择阈值。训练和验证需要原始录波，安装验证可使用[合成示例](docs/parallel.md)。

全门极闭锁时仍可能由二极管导通。启用 x_blocked 可以搜索该条件下的物理判据，x_limited 在电压变化不超过上步电压幅值时尝试一阶外推，优先保留含正向压降的比较式。搜索和复核不使用工况号、时间戳或通道特例。TNPC 两折验证的闭锁段由 39,877 错降至 0，其他时段仍错 2,491 项。NPC 和储能 VSC 仍需要新的激励及误差分析。

## 从哪里开始

[第 5 轮 NPC 和 TNPC](models/run05/README.md) 为另存的新候选，前四轮模型保留在原目录。使用新版时把示例配置路径改为 `models/run05/TNPC/config.json` 或 `models/run05/NPC/config.json`。训练参数 `residual_steps` 默认是 0，设为正整数可启用区间搜索。程序在开发集的拟合部分搜索各门极上升沿、下降沿或无门极限制时的电压及电流区间。第 5 轮每次只接受能净减少至少 4 个拟合错误的表达式，再通过复杂度和验证集筛选。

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
