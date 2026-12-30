# PortSwitch-SR

[研究进展 / Live progress](https://xu-zhou-scu.github.io/PortSwitch-SR/) · [中文说明](GUIDE.zh.md) · [Model snapshots](models)

**[Round 68 · Rail parity and cross-platform reproducibility](docs/run68.md)** With fixed-order summation and reorthogonalization, the second-order coefficient and residual hashes matched across three training environments on all nine matrices. This was a training diagnostic only. Four new rail observers failed screening. The joint correction removed the disputed two-device miss but introduced a different TNPC miss. Lab 56 remains the preview. [Per-condition errors](docs/run68-units.csv) · [All results](docs/run68.json)

**[Round 67 · Joint current and shunt correction](docs/run67.md)** tested four ways to update the dynamic current and parallel conductance. Two reproduced every prediction of the previous inner voltage interval. Three local hash seeds produced identical models, while the same seeds across training platforms still showed two extra missed TNPC decisions. All four methods failed screening. Lab 56 remains the preview. [Per-condition errors](docs/run67-units.csv) · [All results](docs/run67.json)

**[Round 66 · Voltage limits and missed conduction](docs/run66.md)** fixed the previous six extra TNPC misses in three experimental observers. Intersecting the original and shifted voltage intervals gave consistent predictions across the three training platforms. Subtracting the correction from the available radius also fixed the six misses but introduced a two-device disagreement between platforms under another stress condition. All four methods still exceeded the error budget in some conditions. Lab 56 remains the preview. [Limit audit](examples/voltage_band.py) · [Per-group counts](docs/run66-bands.csv) · [Full results](docs/run66.json)

**[Round 65 · Separating symmetric commands from conduction](docs/run65.md)** checked whether both driven branches carried current. Compared with checking gates alone, this prevented two false turn-ons on the TNPC development folds. Six extra misses remained relative to the round 62 observer. Varying the voltage estimate and its uncertainty together reproduced all six. None of the four experimental methods passed screening. Lab 56 remains the preview. [Path diagnostic](examples/path_support.py) · [Path counts](docs/run65-paths.csv) · [Full results](docs/run65.json)

**[Round 64 · Requiring agreement between reflected voltage paths](docs/run64.md)** brought a partial rounding test on NPC back from 999 errors in the previous experimental projection to the reference count of 7. Two methods matched this count. None cleared all development checks. Lab 56 remains the research preview. The new [diagnostic](examples/observer_history.py) separates current-sample and history effects using copies of the exported observer state. [Event counts](docs/run64-history.csv) · [Full results](docs/run64.json)

**[Round 63 · Separating current inputs from observer history](docs/run63.md)** tested four ways to reconcile voltage and current on the same branch. Squared weighting cut TNPC errors from 11 to 9 in one unit conversion, but raised NPC errors from 7 to 999 under a partial rounding perturbation. In the most affected trajectory, 958 of 987 errors recurred with perturbed history alone and disappeared with only the current sample perturbed. All four methods failed screening. Lab 56 remains the research preview. [Port measurements](docs/run63-projection.csv) · [Per-device results](docs/run63-fraction-devices.csv)

**[Round 62 · Weighting the current history](docs/run62.md)** preserved the improvement on NPC and prevented the extra TNPC errors seen in round 61. All four candidates still exceeded nine conduction errors on 156 of 2,088 development checks. Rounding either sensor family alone reproduced none of the new conduction errors. Rounding both together did. Lab 56 remains the research preview. [Sensor tests](docs/run62-sensors.csv) · [Frozen model at different units](docs/run62-frozen-units.csv)

**[Round 61 · Lagged current correction](docs/run61.md)** reduced the worst conduction error count from 68 to 9 on the development measurement sweep. Three methods repeated that improvement across three training platforms. A TNPC unit conversion raised errors from 9 to 11 or 13, so the automatic checks rejected those methods. Lab 56 remains the preview. [Audit current history](examples/shunt_history.py) · [Additional measurement tests](docs/run61-interior.csv)

**[Round 60 · Shunt estimation under measurement error](docs/run60.md)** tested four experimental observers. Zeroing the residual reduced false turn-ons to 7 in one NPC test but raised them from 49 to 872 in another. All four methods failed development checks. We kept Lab 56 and verified its 5 conduction errors across 719,982 original-precision decisions at the second NPC time step. [Development stress tests](docs/run60-fractions.csv) · [Shunt diagnostics](docs/run60-shunt.csv)

**[Round 59 · Sensitivity to partial rounding](docs/run59.md)** found that a small joint voltage and current perturbation can cause more false turn-ons than full rounding. A bounded current correction brought worst-case TNPC conduction errors from 11 to 9 across development unit conversions. It introduced errors on previously clean NPC devices in the new stress tests. The Lab 56 preview stays unchanged. Use original-precision inputs. [Measurement diagnostic](examples/port_displacement.py) · [Frozen model results](docs/run59-held.csv)

**[Round 58 · Signed port errors and TNPC symmetry](docs/run58.md)** traced 13,014 of 13,015 orientation disagreements in the archived TNPC manual rule to one gate combination. Software predictions agreed after mapping both orientations to the same devices. The new signed correction kept five conduction errors on original-precision NPC transfer, but increased errors under joint rounding. Lab 56 remains the desktop preview. [Gate and device counts](docs/run58-gate-devices.csv)

**[Round 57 · Measurement uncertainty](docs/run57.md)** tested a shorter current correction. On NPC 10 → 5 μs transfer it retained the five original-precision errors. With both fields rounded to half precision, it fixed two missed diode events and introduced four false turn-ons. The experimental rule was rejected. The [unit conversion audit](examples/port_pressure.py) checks how rounding changes with measurement units. [Results by orientation](docs/run57-reference.csv)

**[Windows x64 · Lab 56 research preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-lab56-preview)** reconstructs port measurements from paired branch laws. Rounding just the current or just the voltage to half precision or four significant digits preserved every original-precision prediction in the recorded tests. On real NPC 10 → 5 μs transfer, original precision still gives five conduction errors. Rounding both to half precision reduced errors from 15 to 13. Rounding both to four significant digits reduced them from 16 to 12. Both exceed nine. The extra checks cost time per step. [Results and limitations](docs/run56.md) · [Offline app](desktop/README.md) · [Measurement audit](examples/port_pressure.py)

**[Windows x64 · Lab 55 research preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-lab55-preview)** uses a measured current residual after a gate transition. With one frozen NPC model per seed, conduction errors on recorded 10 → 5 μs transfer fell from seven to five at original precision. Both recovered events were missed diode conduction. Half precision regressed from 13 to 15 errors and four significant digits from 12 to 16. Use original precision and preserve signed zeros. Only NPC has recorded second-step validation. [Results and limits](docs/run55.md) · [Counts by device](docs/run55-devices.csv) · [Build](desktop/README.md)

**[Round 54 · Recording checks and replay](docs/run54.md)** adds a per-device voltage/current audit and an optional converter for cumulative upper-bus probes. The two storage VSC archives differ in both drive and on-state characteristics. On all seven alternate recordings, recursive replay made 14,671 conduction errors versus 11,694 for the manual baseline. Four current-memory corrections did not pass development checks. The [Windows preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-lab53-preview) remains unchanged.

**[Windows x64 · Lab 53 research preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-lab53-preview)** exports paired binary64 C with a portable fallback. Compiled replay took 16–26% less time per cell step than Lab 52 across 12 traces. Every predicted state matched the previous version. The GUI still uses NumPy. NPC transfer from 10 to 5 μs has seven conduction errors at original precision and exceeds nine under two reduced-precision tests. [Scope, timing and remaining errors](docs/run53.md) · [Error counts](docs/run53.csv) · [Progress](https://xu-zhou-scu.github.io/PortSwitch-SR/#packed53)

**[Windows x64 · Lab 52 research preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-lab52-preview)** calibrates current memory near device switching boundaries. NPC and TNPC each made one conduction error on their original-precision historical holdout, down from two each. The same NPC model made seven errors at 5 μs, including one new false turn-on. With half-precision inputs the transfer count fell from 16 to 13, above the limit of nine. [Measurements, regressions and usage](docs/run52.md).

**[Windows x64 · Lab 51 research preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-lab51-preview)** reconstructs port history from mirrored voltage paths and dual current measurements. The same frozen NPC model made 7 conduction errors on recorded 10 → 5 μs transfer at original precision, versus 1,495 for manual inference. With half-precision inputs, 604 errors fell to 16, still above the limit of 9. Preserve signed zeros and original precision. [Results, failures and build instructions](docs/run51.md).

**[Windows x64 · Lab 50 research preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-lab50-preview)** adds automatic search for a reverse-voltage threshold scaled by port current or current memory. NPC grouped development errors fell from 9 to 8 for conduction and from 12 to 8 for device state. Recorded NPC holdout and transfer errors stayed at 2 and 7. Use original precision. FP16 transfer regressed from 603 to 604 conduction errors. The earlier builds and default search remain available. [Method and limits](docs/run50.md) · [Counts](docs/run50.csv) · [Progress](https://xu-zhou-scu.github.io/PortSwitch-SR/#margin50)

**[Windows x64 · Lab 49 research preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-lab49-preview)** exports the frozen split-bus model as a standalone C99 step function. The compiled code reproduced every tested NPC, TNPC and ANPC state, including signed mirrors and the recorded NPC 10 → 5 μs transfer. On the six historical traces, compiled batch replay took 70–106 ns per full cell step, 41.7–50.8× faster than the NumPy reference. The manual C comparator remains faster. The GUI uses NumPy. Other topologies still need a second measured step. [Interface and limits](docs/run49.md) · [Error counts](docs/run49.csv) · [Progress](https://xu-zhou-scu.github.io/PortSwitch-SR/#stream49)

**[Windows x64 · Lab 48 research preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-lab48-preview)** supports automatic offline mirror discovery, search and replay for split-bus NPC, TNPC and ANPC traces. One frozen NPC model made 2 conduction errors on the 10 μs holdout and 7 on the historical 5 μs transfer set. The manual baseline made 837 and 1,495 respectively. A second measured step is still missing for the other topologies. [Usage and limits](docs/run48.md) · [Counts](docs/run48.csv) · [Dashboard](https://xu-zhou-scu.github.io/PortSwitch-SR/#port48)

Discover explicit converter switching rules from recorded port responses. This research preview provides a shared Python trainer, a PySR backend, four newly fitted models and portable scalar kernels. The same search code handles different numbers of gates and switch groups. Each fit learns its own expressions.

**[Run 46 · Gate transitions and current crossings](docs/run46.md)** corrected 23 path errors on mirrored ANPC development folds with zero new conduction errors. The NPC candidate still missed the transfer requirement with 4,662 errors at 5 μs. The experiments are opt-in and the desktop defaults are unchanged. [Counts](docs/run46.csv) · [Dashboard](https://xu-zhou-scu.github.io/PortSwitch-SR/#boundary46)

## [Download the standalone search tool for Windows x64](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/download/v0.2.0-dev36-search2/PortSwitch-SR-Search-x64.zip)

**[Run 45 · Mirror training with separate excitation phases](docs/run45.md)** resolved all 15 false activations of the previous mirrored VSC fit in grouped development validation. The two-step reference made the same 15 errors. The 50 μs historical replay still has five false activations. A second VSC simulation step is missing. Choose the experimental mirror button or use `fit train.npz new_output --mirror`. The original search stays available. [Counts](docs/run45.csv) · [Evidence](docs/run45.json) · [Previous ZIP](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev36-search1)

Extract the entire ZIP and open **PortSwitch-SR-Search-x64.exe**. This optional package contains no pretrained models. A fixed physical search configuration and training traces reproduced all four dev36 expressions in Windows AppContainers without network capabilities. The frozen NPC fit failed the 10 to 5 μs transfer test with 5,307 conduction errors. Three topologies still need a second simulation step. [Protocol and commands](docs/run43.md) · [Evidence](docs/run43.json) · [Dashboard](https://xu-zhou-scu.github.io/PortSwitch-SR/#reproduce43)

**[Run 44 · Offline replication and current extrapolation](docs/run44.md)** reproduced all four published fits for three seeds each. A frozen NPC model extrapolated across a gate transition in 1,221 of 1,224 incorrectly forecast port reversals. The [offline diagnostic](examples/held_crossings.py) checks gate alignment and subsequent current direction without changing any prediction. Training on additional mirrored traces failed grouped development validation. This experimental option is off by default. [Counts](docs/run44.csv) · [Evidence](docs/run44.json) · [Dashboard](https://xu-zhou-scu.github.io/PortSwitch-SR/#crossing44)

## [Download the Windows x64 application](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev36)

**[Preview dev36 · Run 42](docs/run42.md)** adds the offline **互补门极 · ANPC** fit. Complementary gates share a signed port current with separate decisions for rising and held commands. ANPC state errors fell from 33 to 2 in grouped development validation and from 9 to 1 on the historical holdout. Conduction errors stayed at zero for ANPC at the original precision. The ANPC graph grew by 14 operators. Across all four historical holdouts the learned and local hand-derived rules still share seven false turn-ons and one missed turn-on. Independent excitation and closed-loop validation remain open. [Compare counts](https://xu-zhou-scu.github.io/PortSwitch-SR/#complement42) · [Counts by seed](docs/run42.csv) · [Previous executable](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev35)

**[Preview dev35 · Run 41](docs/run41.md)** adds **端口增量 · TNPC**. The fit learns a limit on the change in port current from training samples. TNPC recorded zero X and S errors on the original-precision historical holdout, fixing eight state errors from dev34. Grouped development validation still has two false turn-ons. The shared graph shrank by six operators, with no measured speedup. New excitation and closed-loop validation are pending. [Compare counts](https://xu-zhou-scu.github.io/PortSwitch-SR/#slew41) · [Counts by seed](docs/run41.csv) · [Previous executable](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev34)

**[Preview dev34 · Run 40](docs/run40.md)** adds an offline **对偶试验 · TNPC** fit. It shares a current direction between two opposing series branches. In grouped development validation, TNPC state errors fell from 2,000 to 2 per replay. Both remaining errors were false turn-ons shared with the local hand-derived rules. Switching errors were unchanged. **Historical TNPC state errors increased from 0 to 8** on four current reversals. Keep the dev33 bus fit for that operating range. The new expression costs 26 more shared operators, so the experiment is optional. The bundled models and existing fit modes are unchanged. [Compare counts](https://xu-zhou-scu.github.io/PortSwitch-SR/#series40) · [CSV by seed](docs/run40.csv) · [Previous executable](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev33)

**[Preview dev33 · Run 39](docs/run39.md)** adds an optional offline fit. Select **母线试验 · TNPC** below the training trace to estimate the end of diode conduction from the two DC rail voltages and current history. TNPC recorded zero X and S errors on the original-precision historical holdout, with two X errors remaining in grouped development validation. Across the four original holdouts, X fell from nine to eight errors per replay. Independent excitation and closed-loop validation remain open. The original port fit and bundled models are unchanged. [Explore the counts](https://xu-zhou-scu.github.io/PortSwitch-SR/#bus39) · [Counts by seed](docs/run39.csv) · [Previous preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev32)

**[Run 38 · Paired error analysis](docs/run38.md)** matched each switch and time step on the historical replay. The local hand-derived rules shared all nine X errors with the port fits. Using GateTreeV2 for TNPC reproduces the archived score table and reduces the overlap to eight. A diode decay test caused the remaining TNPC error. Disabling it introduced two missed conduction events per seed on grouped development folds. [Explore the counts](https://xu-zhou-scu.github.io/PortSwitch-SR/#audit38) · [Compare two models](examples/error_overlap.py)

**Preview dev32** shows X and S error counts side by side for one-step and feedback replay. X counts false turn-ons and missed turn-ons. S includes these errors plus mistakes in the conduction path. The X limit applies to each circuit separately. Rates remain available in `accuracy.csv` and on the [interactive results page](https://xu-zhou-scu.github.io/PortSwitch-SR/#fit37). The fitted rules and search settings are unchanged from [dev31](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev31).

**[Preview dev31 and Run 37](docs/run37.md)** add two fitting paths alongside the original Boolean search. For a standalone refit, choose a timestamped training trace, select **端口拟合** and its matching schema, then click **拟合模型**. Choose a separate evaluation file to see exact X and S counts and rates. The **研究拟合** profiles marked PySR require a trusted, locally configured Python and Julia environment. The other profiles run offline in the executable. [Compare the four circuits](https://xu-zhou-scu.github.io/PortSwitch-SR/#fit37) · [Previous Windows preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev30)

Open the standalone executable and click **运行内置示例** for an offline demonstration. The Chinese-language desktop app includes four standard rulesets, four experimental alternatives, CSV and NPZ input, Boolean fitting, per-device replay and four-language export. See the [desktop guide](desktop/README.md) for input formats and build instructions.

**[Preview dev30 and Run 36](docs/run36.md)** add two optional NPC exports. Select **NPC** or **NPC-890**, click **导出三版规则** and open `endpoints/model.c`. Refitting with extreme slopes at each shared support reduced the two graphs from 1,062 to 893 and from 890 to 854 operators. All 72 paired replays matched their original outputs. The smallest graph did not run fastest. Keep the original 10 μs control and input precision. [Half-precision experiments](https://xu-zhou-scu.github.io/PortSwitch-SR/#support36) on NPC and storage VSC remain separate from the desktop models. [Previous Windows build](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev29)

**[Preview dev29 and Run 35](docs/run35.md)** add signed-zero counts to the desktop evaluation report. Keep voltage and current histories at their original precision and preserve the sign of zero during conversion. The eight bundled models are unchanged. In a separate [nine-seed NPC experiment](https://xu-zhou-scu.github.io/PortSwitch-SR/#pair35), conditioning the branch laws on the previous state and rejecting new simultaneous conduction reduced half-precision errors from 18 to 7 per complete grouped replay. The [two-voltage diagnostic](examples/paired_current.py) is a separate, simpler experiment. Neither correction runs by default. [Previous Windows version](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev28)

**[Preview dev28 and Run 34](docs/run34.md)** fix clipped export messages in small Windows application windows. The eight bundled models are unchanged. New [development tools](examples/conduction.py) let a branch borrow a conduction condition while retaining its own current path. [Explore the six-seed replay](https://xu-zhou-scu.github.io/PortSwitch-SR/#guard34) to see which half-precision errors persist. The narrower interval is a sensitivity test. It still leaves 11 NPC errors and 17 storage VSC errors per replay. [Previous Windows version](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev27)

**[Preview dev27 and Run 33](docs/run33.md)** add an optional C99 export for TNPC, NPC and NPC-890. Click **导出三版规则** and open `dual/model.c`. The shared graphs lost 5 to 8 operators. All switch outputs matched in 96 paired replays. [Compare the timings](https://xu-zhou-scu.github.io/PortSwitch-SR/#dual33) before using this export. All three kernels ran slightly slower here. The eight bundled models and defaults stay unchanged. A separate development experiment reduced half-precision NPC conduction errors from 81 to 18 for one seed. This still exceeds tolerance. [Previous download](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev26)

**[Run 32](docs/run32.md)** uses the inferred voltage pairs and DC reference to select one electrical comparison per branch. This reduced the standalone diagnostic graph from 78 to 19 operations for TNPC and from 120 to 32 for NPC and ANPC. [Compare the C99 timings](https://xu-zhou-scu.github.io/PortSwitch-SR/#roles32). The [diagnostic exporter](examples/role_contrasts.py) produces Boolean features. It does not predict switching states. The experimental trainer now supports an independent second search over signed port directions. The eight Windows models are unchanged.

**[Run 31](docs/run31.md)** derives signed AC port voltages from unlabelled branch histories. The [interactive results](https://xu-zhou-scu.github.io/PortSwitch-SR/#ports31) show where rounding makes the direction uncertain. All eleven grouped development folds recovered complementary voltage and current constraints. A separate search with new branch comparisons introduced five false conduction events for one NPC seed. The fit-only screen rejected it. Desktop dev26 and its eight bundled models remain unchanged.

**[Preview dev26 and Run 30](docs/run30.md)** add an optional NPC-890 model. Select **NPC-890** and export the shared kernel in `factored/model.c`. It uses 890 scalar operators compared with 1,062 for the default. Both produced the same device states in 36 paired replays. At the original 10 μs step, historical replay with original precision gave two false conduction events and one missed event in each replay mode. Half precision gave 10 errors. At 5 μs the original precision gave 5,307 errors. Use only the original control and precision at 10 μs. [Interactive comparison](https://xu-zhou-scu.github.io/PortSwitch-SR/#npc30) · [Previous download](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev25)

**[Run 29](docs/run29.md)** checks the internal symmetry of the storage VSC and tests a post-fit decision on three new seeds. The [interactive trace](https://xu-zhou-scu.github.io/PortSwitch-SR/#cycles) separates conduction from current-path changes. All 17 missed conduction events under half-precision development replay share a four-trial pattern with 15 correct decisions. The [sweep audit](examples/screen_sweep.py) and [terminal voltage exporter](examples/terminal_kernel.py) are command-line experiments. That round used dev25 with seven bundled models.

**[Preview dev25 and Run 28](docs/run28.md)** keep all seven bundled models and the three standard exports. Select **VSC**, click **导出三版规则** and open `loop/model.c` for an optional C99 implementation of the energy-storage VSC. The exporter checks that the four stages repeat the same synchronous update and records the mapping in `loop/certificate.json`. Across 60 local timing rounds, median step time fell from 199.79 ns for the compact kernel to 178.25 ns for the loop. [Explore the four stages](https://xu-zhou-scu.github.io/PortSwitch-SR/#loop) · [Previous executable](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev24)

Keep the original control sequence and step size of 5 μs for TNPC, 10 μs for NPC and 50 μs for ANPC and VSC. Symmetry reports flag missing timestamps and record `step_checked` in `symmetry.json`. With a different gate sequence at 50 μs the storage VSC still made 838 conduction errors. The experimental [fit comparison tool](examples/compare_fits.py) runs separately on development traces.

**[Preview dev24 and Run 27](docs/run27.md)** add an offline symmetry report with grouped repairs and regressions. Correcting phase orientation preserves all 11 nonidentity transformations of the storage VSC on development traces. Mirroring the default ANPC preserves conduction but changes 58 current paths. The four default graphs now use 3,157 shared operations in total, down from 3,201. The largest measured reduction in median step time was 13.5% for TNPC. The seven bundled rules are unchanged. Original-precision historical holdouts still have 3, 3, 0 and 5 conduction errors. Step-size and gate-sequence transfer remain outside tolerance. [Explore symmetries](https://xu-zhou-scu.github.io/PortSwitch-SR/#duality) · [Experimental packed C99 kernel](examples/conditional/README.md) · [Previous executable](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev23).

**[Preview dev23 and Run 26](docs/run26.md)** validate present and past gates and flag inconsistent NPZ labels. All seven bundled models are unchanged. In an offline storage VSC study, correcting phase orientation preserved predictions across all 12 transformations. Reconstruction and review reduced half-precision conduction errors from 17 to 0 in development, from 7 to 6 on historical traces and from 839 to 839 with a different gate sequence. The last two results remain one error above the original precision. The postprocessor is experimental and disabled in the app. [Explore the 12 transformations](https://xu-zhou-scu.github.io/PortSwitch-SR/#phase) · [Compare 81 storage profiles](https://xu-zhou-scu.github.io/PortSwitch-SR/#precision) · [Previous executable](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev22).

**[Preview dev22 and Run 25](docs/run25.md)** fold 30 constant products out of the storage VSC graph and check pairs of inputs in native exports. ANPC-26 took 15.38 ns per step versus 23.11 ns with dev21 on the same 49-column interface. Folding alone did not accelerate the VSC kernel. All seven bundled rules produced identical states across the old and new exports on the recorded development and historical data. NPC had 3 conduction errors with the original inputs and 10 with half-precision histories, outside tolerance. [Compare costs and operation counts](https://xu-zhou-scu.github.io/PortSwitch-SR/#bench) · [Previous executable](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev21).

**[Preview dev21 and Run 24](docs/run24.md)** add ANPC-26 and a mirror fitting command. A signed current interval shared by S5 and S6 reduces the shared graph from 39 to 26 operations. The hand-derived reference uses 49. Standard interface times were similar to ANPC-39. Each seed and replay mode recorded zero X errors on the 24,000 historical decisions. With half-precision inputs, three-state errors fell from 31 to 1. Original precision still produced one error. [Explore both mirrored pairs](https://xu-zhou-scu.github.io/PortSwitch-SR/#mirror).

**Use all three experimental ANPC variants only for the original 50 μs control regime.** Conduction follows the current gate and misses freewheeling with a disabled gate. Avoid blocking and dead time. The defaults remain unchanged. Independent excitation, full paper-protocol reproduction and closed-loop verification are pending. [Previous executable](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev20).

**[Preview dev20 and Run 23](docs/run23.md)** add ANPC-39. Two mirrored devices use the same oriented current comparison, with a threshold chosen by the previous gate. On the historical 50 μs holdout, each seed and replay mode recorded zero conduction errors and one three-state error in 24,000 decisions, down from nine three-state errors. [Try the mirror comparison](https://xu-zhou-scu.github.io/PortSwitch-SR/#mirror).

ANPC-39 uses 39 shared operations versus 49 in the hand-derived reference. In 36 local rounds their median C step times were 23.45 and 27.10 ns. The four default models and ANPC-41 remain available. Both experimental alternatives follow the current gates for conduction. Limit them to the original control regime. They miss diode conduction with the gate off. Do not use them for blocking or dead time. Step-size and gate-sequence transfer remain outside tolerance. Independent excitation and closed-loop EMT checks are pending. [Previous Windows build](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev19).

**[Preview dev19 and Run 22](docs/run22.md)** add an optional ANPC-41 model. Its 41 shared operations compare with 49 for the hand-derived reference. It did not run faster. The six conduction decisions follow the current gates exactly. Use only for the original 50 μs control regime. It misses diode conduction with a gate off. Avoid dead time, blocking and new excitation. The original ANPC remains available.

The four standard models keep their historical predictions. Shared operations drop from 3,317 to 3,231. In a local C benchmark the storage VSC took 4.9% less time with larger coefficient tables. The three half bridges took 0.5%, 5.9% and 0.3% more time. Experimental role-based pruning overfit TNPC and NPC development folds and is off by default. Cross-step and gate-sequence transfer remain outside tolerance. Independent excitation and closed-loop EMT validation are pending. [Previous Windows build](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev18).

**[Preview dev18 and Run 21](docs/run21.md)** reduce the four factored graphs from 3,579 to 3,317 operations without changing any historical replay decision. The three half-bridge C kernels took 6.7%, 12.7% and 9.8% less time in a local benchmark. The storage VSC took 2.6% more time. Both step-size and gate-sequence transfer remain outside tolerance. The four fitted models are unchanged.

The optional trainer can share conduction predicates while keeping each device's own current path candidates. This avoided six additional path errors in ANPC development folds. A full NPC refit showed no gain. [Download the previous preview](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev17).

**[Preview dev17 and Run 20](docs/run20.md)** add an offline symmetry report. Select a built-in model, click **导出三版规则**, then open **roles.html** in the results folder. [Explore the four reports online](https://xu-zhou-scu.github.io/PortSwitch-SR/#software). Of 3,579 operations, 610 match another subexpression under an exact signed role permutation. Different instances still require separate evaluation. The four bundled models are unchanged.

The optional Python trainer fits a shared conduction predicate across declared roles. NPC Boolean search reduced development errors from six to one per seed. A full refit did not improve accuracy and added 33 operations. An optional relative-scale diagnostic removed all X errors in four simulated gain tests on storage VSC development traces. Both experiments are disabled by default.

**[Preview dev16 and Run 19](docs/run19.md)** add a third export that shares Boolean conditions. Across the four bundled models the operation count drops from 3,785 to 3,579 compared with [dev15](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev15). The NPC kernel ran 13.4% faster in a local benchmark. The storage VSC kernel was 0.8% slower. Both exports remain available. All 779,958 historical holdout decisions agreed in each replay mode. The switching models are unchanged. Cross-step and gate-sequence transfer remain outside tolerance.

The Python package also adds optional relative-rate search and a diagnostic for current gain errors with a trusted voltage reference. Both are experimental and disabled by default.

**[Run 18](docs/run18.md)** tests paired comparisons and relative current calibration. On five development folds, correcting 24 synthetic phase-gain patterns reduced X errors from 15–62 per pattern to zero. An additional asymmetric pattern introduced five new S errors. A shorter NPC search worsened cross-step transfer. Both diagnostics are optional Python tools. The desktop models remain unchanged.

**Preview dev15** adds [topology symmetry checks and compact export](docs/compact.md) to the [previous Windows build](https://github.com/Xu-Zhou-SCU/PortSwitch-SR/releases/tag/v0.2.0-dev14). The [interactive report](https://xu-zhou-scu.github.io/PortSwitch-SR/symmetry.html) compares all 12 three-phase mappings. The frozen models are unchanged. Compact C kernels took 35.4–41.3% less time than the original kernels at the same inputs on one CPU. All 779,958 labels matched the original predictions in each replay mode. The reference rules remain faster with both sides optimized. These figures concern the switching step alone.

**Run 17** adds [series-current guards, cycle replay and an exact X limit](docs/run17.md). At the original steps, packaged models had 3 TNPC, 3 NPC, 0 ANPC and 5 storage VSC X errors per mode on historical holdouts. Both transfer tests still exceed the nine-error limit. Closed-loop and independent evaluations remain open.

**Run 16** adds [paired weak-current recovery and a storage audit](docs/run16.md). With both current and voltage histories stored in binary16, X errors fell from 20,048 to 48 per TNPC seed and from 259 and 73 to 18 per NPC seed. The TNPC benefit disappears if either measurement loses its negative zero sign. At nominal precision the same three false ON labels remain. No model was promoted.

**Run 15** adds [fixed trial budgets, a weak-current experiment and an offline port diagnostic](docs/run15.md). Three nominal false ON labels remain across the main development folds. Four voltage trials corrected 17 storage VSC error records per replay mode across repeated precision and noise tests with zero new X errors. A common change in port admittance fits the three nominal failures retrospectively. The recorded inputs lack a verified advance command. No model was promoted.

**Run 14** adds [path persistence and precision checks](docs/run14.md) and an [opposite-label diagnostic](docs/ambiguity.md). With four or five significant digits on both voltages and currents, storage VSC improved from one X error to zero. Measurement perturbations still caused errors. At nominal precision TNPC has two false ON labels and NPC one. The new frozen ANPC candidate had zero X errors on 24,000 historical holdout labels. The original model snapshots remain unchanged.

**Run 13** adds [return commutation, current reconstruction and coupled graph search](docs/run13.md). In grouped development replay NPC improved from 6 to 1 X error per seed and storage VSC from 15 to 0. TNPC still had 2 errors and ANPC 0. The frozen VSC graph introduced 8 new mistakes on a historical holdout and left 842 errors in transfer feedback. The original models remain in place. Use the [dashboard](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) to compare individual devices.

**Run 12** adds [two optional blocking tests](docs/run12.md). NPC went from 8 to 6 X errors per seed in grouped development validation. All 56 previously clean group-channel pairs stayed clean. The [experimental coupled-port API](docs/coupled.md) separately reached zero X errors on 989,910 storage VSC development labels in both replay modes. A 0.1% parameter change caused 15 or 18 errors. The symbolic VSC result remains 15. No model was promoted.

**Run 11** adds [blocking-voltage, return-path and open-device tests](docs/run11.md). NPC dropped from 22 to 8 X errors per seed under grouped development validation. The main combination introduced no new errors and preserved 53 previously clean group-channel pairs. Nine of the 14 repairs involve physical extrapolation with missing examples. TNPC still had 2 errors and storage VSC 15. ANPC stayed at zero on the measured groups. The [progress page](https://xu-zhou-scu.github.io/PortSwitch-SR/#round) links each remaining channel to its replay counts. No model was promoted.

**Run 10** adds [commutation bands, reverse-current decay and boundary tests](docs/run10.md). In grouped development validation, TNPC dropped from 10 to 2 X errors and NPC from 27 to 22 per seed. The combination introduced no new binary errors. ANPC stayed at zero and storage VSC at 15. The two remaining TNPC errors occurred together when the measured current collapsed with no gate change. All published model snapshots remain unchanged.

**Run 09** adds [series voltage and separator agreement tests](docs/run09.md). In paired development folds, TNPC dropped from 36 to 10 X errors per seed and NPC from 33 to 27, with no newly wrong labels for the combined method. TNPC reached zero only when refitted and scored on the same development data. ANPC stayed at zero and storage VSC remained at 15 in grouped validation. No model was promoted.

**Run 08** adds [weak-path, current reversal and driven-branch candidates](docs/run08.md) and a development-only rule protection tool. Per seed, grouped X errors fell from 61 to 36 for TNPC and 87 to 33 for NPC with zero newly wrong labels. Both cases still fail the binary criterion. Published models remain unchanged.

**Run 07** adds [shared gate-hold and split-link voltage candidates](docs/run07.md). Paired development folds improved from 1,316 to 61 TNPC and 182 to 87 NPC binary errors per seed. A separate transfer check of the frozen VSC model found 838 false ON labels. No new candidate met the zero-X criterion.

**Run 06** introduces [grouped parallel search](docs/parallel.md) and [exact X audits](docs/run06.md). Any binary switching error fails the measured check. Only ANPC has zero X errors on all currently evaluated development and original holdout trajectories. The latest experiments leave the published snapshots in place.

**Run 05** adds optional gate-edge calibration and two versioned [NPC and TNPC candidates](models/run05). The original four snapshots remain available.

## Run without study data

Python 3.10+ and NumPy suffice for the synthetic installation check. From a fresh checkout run

```bash
python -m pip install -e .
python examples/demo.py data/demo
python -m portswitch_sr fit data/demo/train.npz --iterations 0 --out runs/check
python -m portswitch_sr evaluate runs/check/model.json data/demo/test.npz --recursive
python -m portswitch_sr export models/NPC/model.json --out runs/npc-kernel
python -B -m unittest discover -s tests -v
```

The demo uses generated signals. Zero iterations runs only the Boolean search stage. For symbolic evolution install `python -m pip install -e ".[search]"`. The first PySR import can provision Julia and download packages. Use a fresh output directory for every run. The core package has no network services or telemetry.

### Compare two fitted models on development data

Run this experimental command from the repository root with two complete fits that use the same input and channel order. Keep test and holdout traces out of selection.

```bash
python -m examples.compare_fits prior.json trial.json development.npz runs/compare01
```

The command tests six input precision settings in both one-step and state-feedback replay. It copies the selected fit unchanged to `model.json` in a new directory. Open `report.json` for the selection reasons, repairs and regressions. Neither input file nor the bundled defaults are modified.

## Fit from measured traces

For any number of switch groups, supply one numeric CSV per trajectory. Use headers
`time,vfvd,G1,vce1,ice1,S1,G2,vce2,ice2,S2` and continue numbering as needed.
Omit a gate only for a diode-only group. Optional port currents may be named `io`, `io14`, etc.
Every raw row contains synchronized quantities at the same instant, with states 0/1/2.
The importer lags electrical measurements by one and two steps and discards the first two rows
of each trace. Split entire files before fitting. Use separate invocations for development and test data.

```bash
python -m portswitch_sr prepare case1.csv case2.csv --out data/custom/train.npz
python -m portswitch_sr prepare case3.csv --out data/custom/test.npz
python -m portswitch_sr fit data/custom/train.npz --out runs/custom01
python -m portswitch_sr evaluate runs/custom01/model.json data/custom/test.npz --recursive
```

### Original paired-column recording format

For cell files named `NPC-Vfvd=<value>.csv`, run

```bash
python examples/prepare_cells.py data/raw --topology NPC --test-vfvd 5e-6 --out data/npc
python -m portswitch_sr fit data/npc/train.npz --config models/run05/NPC/config.json --out runs/npc01
python -m portswitch_sr evaluate runs/npc01/model.json data/npc/test.npz
python -m portswitch_sr evaluate runs/npc01/model.json data/npc/test.npz --recursive
```

Use `TNPC` or `ANPC` in place of `NPC` and select the corresponding model configuration. For the three-phase converter run `python examples/prepare_vsc.py data/raw --test-count 2 --out data/vsc`, then use the same trainer with `models/VSC/config.json`. CSV headers, history initialization and file naming are documented in the adapter docstrings. Each CSV must contain a single uniformly sampled trajectory. Never mix time steps within a data collection.

To integrate a different converter, supply an NPZ with numeric `X[N,F]`, Unicode `names[F]`, signed targets `y[N,J]`, Unicode `channels[J]` named S1 through SJ and a contiguous trajectory id vector `group[N]`. Column names are case sensitive. Supply current commands `G1` through `GJ` for gated devices, `vce1_prev`, `ice1_prev` and their `_prev2` histories for every group, with the same scheme at each index. Optional columns include previous gates, `s1_prev` state memory, `io_prev` output current histories and nonnegative `vfvd`. A missing gate means a diode-only channel. Keep the device-oriented reference positive for the transistor. NPZ targets use -1 diode, 0 off and +1 IGBT. Input state memory and all published kernels use **0 OFF, 1 diode, 2 IGBT**. Feed recorded electrical measurements only after the corresponding step has completed.

## Inspect and deploy

Each folder in [models](models) contains its input order and prefix expressions in `model.json`, the fit settings, selection statistics, evaluation counts, and standalone `model.py`, `model.c` (C99 or C++11), `model.f90`, `rules.csv` and `rules.tex`. The Python kernel exposes `step(x)` and `resistance(states, table)`. Each table row is ordered Roff, Rdiode, Rigbt. Native kernels expose `int step(const double *x, int *s)` and `int resistance(const int *s, const double *table, double *r)`. Supply contiguous buffers of the correct length and discard outputs on nonzero status. Disable fast math and fused contraction for comparisons near thresholds. Keep separate histories for each component instance. The host supplies channel mapping, initial conditions and electrical parameters and performs the nodal solve.

## Run 05 evaluation

The new search step fits voltage and current intervals either across the eligible training rows or at a rising or falling gate edge. The interval uses only completed electrical histories. To enable it set `residual_steps` to a positive integer in the search configuration. The default is zero. Setting it to six reproduces the search budget in the run 05 configurations. See [protocol and error counts](models/run05/README.md).

| Candidate | Scored switch labels | X errors | S errors | S accuracy | S with state feedback |
|---|---:|---:|---:|---:|---:|
| [NPC](models/run05/NPC) | 119,994 | 11 | 17 | 99.9858% | 99.9858% |
| [TNPC](models/run05/TNPC) | 240,000 | 15 | 15 | 99.9938% | 99.9938% |

The two candidates passed a development-only selection criterion before replay. These are repeated evaluations on previously inspected voltage-drop settings. Fresh operating scenarios and closed-loop validation are outstanding.

## Initial snapshots and evaluation protocol

These models were trained afresh. Historical training and test manifests could not be established. The recorded study traces, original components and platform SDKs are outside this repository. The generated models and the synthetic demo are available for inspection and execution. Exact refitting of the study cases requires the underlying recordings.

| Model | Development steps | Held-out steps | X accuracy | S accuracy | S with state feedback |
|---|---:|---:|---:|---:|---:|
| [TNPC](models/TNPC) | 120,000 | 60,000 | 99.8783% | 99.8783% | 99.8783% |
| [NPC](models/NPC) | 39,998 | 19,999 | 99.8225% | 99.6833% | 99.6833% |
| [ANPC](models/ANPC) | 8,000 | 4,000 | 100.0000% | 99.9958% | 99.9958% |
| [Storage VSC](models/VSC) | 164,985 | 65,994 | 99.9934% | 99.9045% | 99.9010% |

X denotes ON/OFF, S denotes the conduction path. Counts use time steps multiplied by switch groups, including both ungated NPC diodes. Holding out entire voltage-drop settings tests that specific parameter change. Controllers and waveforms can recur across settings. The cell experiments hold out 5e-6, with zero and the maximum available value for development. The VSC holds out 5e-5 and 1e-4 from seven values. The development pool includes blockwise validation. A TNPC feedback failure was diagnosed during development and the held-out traces were replayed again. Treat these numbers as development evidence. A fresh independent scenario set is still needed.

One-step replay uses measured previous states. Feedback replay uses model states after initialization and resets per trace. Both retain recorded voltage and current histories. Closed-loop EMT current error, solver stability, timing and speedup require separate platform runs. No closed-loop or speedup claim is made for these snapshots.

As a separate transfer test, the frozen 10 μs NPC model was replayed without refitting on three 5 μs trajectories. There were 3,959 X errors and 5,009 S errors in 719,982 switch labels, giving 99.4501% and 99.3043% respectively. This sensitivity to time step is an outstanding limitation.

## Method and limits

The shared terminal library constructs sign and deadband tests, conduction feasibility, state indicators and strict polarity crossings from past samples. Training fits ON and conditional IGBT expressions. A final projection selects a single path per device and prevents gate-disabled IGBT conduction. With `x` the inferred ON indicator, the output is `s = x * (1 + (gate AND igbt))`. This enforces local admissibility. Global circuit constraints require validation by the host.

PySR 1.5.10 evolves arithmetic and logical expressions using a binary loss and Nelder–Mead constant optimization. A separate bit-parallel Boolean refinement stage searches for clauses to add or veto. Thresholds use training rows. Optional permutations consistently remap histories and outputs. Transferred expressions enter the candidate pool before Pareto filtering and validation replay. This implementation uses equal replay weights, balanced subsampling for PySR, hard local constraints and external candidate exchange. It does not implement a custom Julia population hook, an explicit global circuit penalty or the complete manuscript validation protocol. See [implementation notes](GUIDE.zh.md).

## License

The new code and generated model snapshots are available under [MIT](LICENSE). Third-party dependencies retain their own licenses.
