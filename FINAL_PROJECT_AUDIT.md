# ESE 5420 Final Project 审计

审计日期 2026-12-03｜本地 `main`｜`c2d3f68e00385a609765cbec8885bef377027698`

## 1. Overall Verdict — PARTIAL

本地证据支持项目使用同一份小时级原始数据、同一清洗及留出划分，并在队友实验中改用 **2012 年五折验证**。提交的 Test MAE 支持约 41%、63%、95% 的差距缩减及 4.6 bikes/hour 的剩余差距。最新版论文源文件和正文 PDF 均未找到，Abstract、Method、Experiments、Results、Conclusion、表格引用和视频内容的逐项一致性为 **Unknown**。比较基准是任务提供的论文数值。动态结果与历史证据链的限制见下文。

## 2. Dataset Verdict — New（队友执行路径）／Mixed（仓库历史）

- `0b29424` 引入 raw、processed、旧 CV、A/B 与 checkpoint 产物。Ray Lin 的 `68fe7fe` 更新 checkpoint 并在 [baseline.txt:27](checkpoint/baseline.txt#L27) 记录计划中的新窗口。
- ATX1221 的 `85487c2` 引入 `run_prelim.py`、`mlp.py`、`analyze.py`、`test.py`。前三者均从传入训练 CSV 重算日期窗口，均未加载旧 `cv_folds.json)。`d5ac0cb` 引入冻结配置，`c2d3f68` 引入新版 combined/test JSON 和两张 PDF。三个提交均未改动 data/。训练与测试脚本使用位置参数，原始运行命令及输入哈希缺失。旧数据字节和新版 CV 数值的重跑用于验证本地候选输入，历史运行的实际绝对路径为 **Unknown**。
- 审计起点工作树干净，HEAD 等于本地 `origin/main` 引用。未执行 fetch，远端实时状态为 **Unknown**。Git 历史中数据文件只出现在 `0b29424`。
- 起点 31 个已跟踪文件。盘点覆盖九个 `src/*.py`、一个测试、两份配置、五份数据文件、十份结果、三份叙述文档和一个 `.gitignore`。没有 Notebook、论文源或正文 PDF，也没有实际存在的 ignored 或 untracked 文件。`.gitignore` 仅列 macOS 元数据。六个旧结果是历史 checkpoint 记录，四个新结果是队友提交的生成物。NPZ、MLP tuning summaries、新版折索引及运行日志均未入库。README 提及的空 `Test.py` 是历史占位描述，当前 `src/test.py` 是最终评估入口。
- `day.csv` 无代码读路径。`run_prelim.py` 是线性模型专项验证，`analyze.py` 为汇总而重拟合线性模型，`test.py` 为最终评估再次实现构造器。这些入口用途不同，有配置和实现漂移风险。旧 `model_a.py`、`model_b.py`、`evaluate.py` 仍可用于历史复现。

## 3. Data Lineage

| 输入／记录 | 数据行 × 列、日期 | SHA-256 |
| --- | --- | --- |
| [data/raw/hour.csv](data/raw/hour.csv) | 17,379 × 17，2011-01-01 至 2012-12-31 | `e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f` |
| [data/raw/day.csv](data/raw/day.csv) | 731 × 16，2011-01-01 至 2012-12-31；独立的未用日表 | `a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be` |
| [data/processed/train.csv](data/processed/train.csv) | 13,891 × 16，2011-01-01 至 2012-08-06 | `37702eaf04108fc85fad0d9ec0c755e93bf04259003c3cecf7354170d7e5b12d` |
| [data/processed/test.csv](data/processed/test.csv) | 3,488 × 16，2012-08-07 至 2012-12-31 | `b3a06e46976c29ace6be373aa76fd802ce356276e846a67bc941f9d79a0f5d05` |
| [data/processed/cv_folds.json](data/processed/cv_folds.json) | 旧 CV 五折，绑定上述 train SHA | `b6506d14a537414594c49f3d792c28c1dad0bed83194bcc029abe6de7799eb7c` |

[prepare_data.py:35–78](src/prepare_data.py#L35) 检查原始 SHA、列、日期/小时唯一性及 `cnt = casual + registered`。三条 weather 4 均在训练期（2011-01-26 16 时、2012-01-09 18 时、2012-01-21 01 时），固定映射为 3。保留全部观察，165 个缺失小时依旧缺失。12 个输入为 `season yr mnth hr holiday weekday workingday weathersit temp atemp hum windspeed`，目标为 `cnt`。`instant`、`casual`、`registered` 从派生表剔除。`dteday`、`timestamp`、`source_row_index` 是元数据，未进入模型输入。提案的 13,903/3,476 会把 2012-08-07 在 11 时和 12 时之间切开，仓库只在历史叙述提及，执行路径使用整日边界。临时运行准备脚本逐字节重建两份 CSV 与旧 manifest。

| 模型／阶段 | 输入与流程 | 输出 |
| --- | --- | --- |
| 旧 A、B | [evaluate.py:107](src/evaluate.py#L107) 固定读取 train，验证旧 manifest 后逐折训练、调参、预测；[cv_splits.py:61](src/cv_splits.py#L61) 重算并校验 manifest | baseline_metrics、model_a/b_cv、model_b_tuning、validation_predictions、validation_mae_by_hour；无 test 读取 |
| 新 A、B、B+ | [run_prelim.py:11–57](src/run_prelim.py#L11) 从 train 直接创建新折，按折拟合、Ridge 搜索，初步分析使用未裁剪预测 | 临时 summary、验证逐小时图 |
| 新 A、B、B+、log-B+ | [analyze.py:17–62](src/analyze.py#L17) 从 train 排序并重算新折，固定 B/B+ 的 lambda，CV 搜索 log-B+，再裁剪 | combined.json 和验证图 |
| 新 C、C+、log-C、log-C+ | [mlp.py:15–45](src/mlp.py#L15) 从 train 按日期/小时排序、重算新折、按参数选择目标和 alpha；[analyze.py:64–79](src/analyze.py#L64) 合并四个 NPZ，选择每个模型矩阵并裁剪 | 五 seeds × 4,505 验证预测、各 alpha 汇总、combined.json；上传的历史 NPZ 路径和哈希 Unknown |
| 最终八模型 | [test.py:13–41](src/test.py#L13) 接收 train、test、frozen config；[test.py:53–91](src/test.py#L53) 全训练期重拟合，用 test 预测与评分 | test_preds.npz → test_results.json → 两张 Test 图；提交了 JSON 和 PDF，原始 NPZ 缺失 |

新版日期由 `2012-02-01` 到训练最后一天共 188 天，最后一折吸收余数。所有模型在对应阶段内共享验证行。

| Fold | 旧验证范围 | 旧 train / val | 新验证范围 | 新 train / val |
| --- | --- | ---: | --- | ---: |
| 1 | 2011-04-10 至 2011-07-15 | 2,283 / 2,327 | 2012-02-01 至 2012-03-08 | 9,386 / 884 |
| 2 | 2011-07-16 至 2011-10-20 | 4,610 / 2,311 | 2012-03-09 至 2012-04-14 | 10,270 / 885 |
| 3 | 2011-10-21 至 2012-01-25 | 6,921 / 2,321 | 2012-04-15 至 2012-05-21 | 11,155 / 888 |
| 4 | 2012-01-26 至 2012-05-01 | 9,242 / 2,321 | 2012-05-22 至 2012-06-27 | 12,043 / 888 |
| 5 | 2012-05-02 至 2012-08-06 | 11,563 / 2,328 | 2012-06-28 至 2012-08-06 | 12,931 / 960 |
| OOF 合计 |  | **11,608** |  | **4,505** |

## 4. Model Audit

| 模型 | 实现与最后评估配置 |
| --- | --- |
| A | 12 列数值标准化，带截距 OLS，平方误差拟合。 |
| B | Ridge/SVD，one-hot `hr, weekday, mnth, season, weathersit`，未知类别忽略，另外七列标准化。冻结 lambda 0.0001。 |
| B+ | Ridge/SVD，以 `hr_wd` 联合类别替换独立 `hr` one-hot，保留数值 `workingday`。冻结 lambda 0.0001。 |
| log-B+ | B+ 输入，在 `log1p(cnt)` 尺度拟合平方误差，`expm1` 回原尺度。冻结 lambda 21.54434690031882。 |
| C | A 输入，原尺度目标，alpha 0.1。 |
| C+ | B 输入，原尺度目标，alpha 0.01。 |
| log-C | A 输入，log1p 目标，expm1 逆变换，alpha 0.1。 |
| log-C+ | B 输入，log1p 目标，expm1 逆变换，alpha 1.0。 |

- [mlp.py:47–111](src/mlp.py#L47)、[test.py:43–81](src/test.py#L43) 使用 64×64 ReLU、Adam、batch 256、学习率 0.001、L2 alpha、seeds 0–4。目标在拟合子集上标准化。时间顺序末尾约 10% 做早停，监测所用目标尺度的 MSE，耐心 20、最多 300 epochs；在整个允许的训练窗口从头拟合最佳 epoch 数。内部 batch shuffle 限于拟合子集。编码器、缩放器和目标均值/SD 均在相应训练子集重新计算。未看到直接把测试标签用于训练、缩放、早停、选择 alpha 或挑 seed 的路径。
- Ridge 搜索 25 个对数间隔值 `1e-4…1e4`，用均等折权重的验证 MAE 选择，B 和 B+ 均选中搜索下界，最优值是否还在网格外为 Unknown。MLP 搜索也使用折与 seed 的均值。CV 汇总和 Test 使用按观察池化 MAE，MLP 再平均五个 seed 的各自 MAE。Test 和 combined 将负数裁为 0；prelim 和 MLP alpha 搜索使用未裁剪预测。损失、早停分数、选参 MAE 和最终报告口径应分别描述。
- [frozen_config.json:2–20](frozen_config.json#L2) 宣称测试评分前冻结。Git 中配置上传先于结果上传，但两份 PDF 内嵌生成时间均早于两次上传，包括配置提交。较晚的 PDF 标记为 2026-11-30 15:20:29 UTC−04:00，配置提交为当日 19:44:28 UTC−05:00。PDF 元数据可变，提交次序只能证明上传顺序。代码直接读 lambda/alpha 并以固定的 `logC+` 计算 gap；`folds`、`clip_predictions_at_zero`、MLP 架构、seeds、`MLP_star` 和报告规则由代码独立硬编码或仅作说明。是否曾在仓库外反复测试并调参为 **Unknown**。
- 运营解释取决于预测时点。测试用实际记录的温度、湿度、风速与天气。可验证的是给定该小时天气协变量时的需求预测。若论文声称提前预测，需要明确天气输入届时如何获得。

## 5. Results Comparison

### 动态验证方式

临时目录 `/tmp/ese5420-audit.FHPCrY`，macOS arm64，Python 3.12.2，采用 `requirements-phase3a.txt` 的精确版本（NumPy 2.3.5、pandas 2.2.3、SciPy 1.18.1、scikit-learn 1.7.2、joblib 1.6.0），补装 Matplotlib 3.11.2 及 PDF 检查依赖 PyMuPDF。原解释器缺少所需包。BLAS/OpenMP 单线程，joblib 并发上限为 6 或 7。原脚本和冻结配置未改动。

- 旧工程的 `unittest discover -s tests -v` 全部 4 项通过。`src.evaluate --verify-repeat` 两次生成的数值产物逐字节一致。旧 A/B OOF 为 108.7474297393 / 80.1873237238，B 日区块 CI [78.2161943907, 82.2003849043]，均与旧记录一致。对旧五份 CSV 比对，列、行数与非数值字段一致，数值最大差异为 1.71e-13。
- 新 prelim 实际运行，B 和 B+ 均从 25 项搜索选中 0.0001。未裁剪 OOF 为 133.965813 / 94.072511 / 73.900249，折均为 133.605450 / 93.868595 / 73.791341。提交的 [combined.json:14–25](results/validation/combined.json#L14) 使用裁剪后的池化值 133.959956 / 93.902931 / 73.753158，对应任务提供的 134.0 / 93.9 / 73.8。两阶段指标要用相同裁剪口径再比较。
- 使用 `python -B src/test.py data/processed/train.csv data/processed/test.csv frozen_config.json <临时测试输出目录>` 完成一次冻结配置重跑，无 Test 调参。原 Test JSON 与重跑 JSON 的八个 MAE 差异均小于 1e-9，原始预测文件缺失，但重跑生成独立 NPZ。核验 `y/dteday/hr` 与测试 CSV 逐项一致，所有预测有限、非负，统计由该 NPZ 重新计算。
- 审计输入指纹为 `frozen_config.json` SHA-256 `3f2abb89f9c0ff2a4b2d8507d6ea8b5556fddd0e0b3d7eec068804ef6dac7747`；历史结果指纹为 `test_results.json` `6e54bc3501b76fdd0445d5661d4be2d274764a15c54c862e3f96a8698f7cd18f`、`combined.json` `01b454c01d5e4f48237499c48e628302ca51ae117828df58fe81f6bc4c7272bb`。

### 新版 CV 汇总与完整选参

用原 `mlp.py` 对 raw 和 log 各运行冻结配置所列七个 alpha，每次 2 种输入 × 7 个 alpha × 5 折 × 5 seeds，共 **700 个训练任务**。用固定 alpha 的四个缓存重跑 `analyze.py`，并确认所选模型的四个预测矩阵与完整搜索产物逐元素精确相等。C+ 的固定 alpha 缓存复制到该脚本要求的默认文件名，复制和重跑均在临时目录。命令中的 alpha 参数为 `1e-5,1e-4,1e-3,1e-2,1e-1,1.0,10.0`。四个模型的最优 alpha 均与冻结配置一致，log-B+ 的 25 项搜索复现了 21.54434690031882，裁剪池化排名选择 log-C+。

| 模型 | 冻结配置 val_mae | 未裁剪折均选参 MAE（实测） | 裁剪后池化 Git | 裁剪后池化重跑 | 重跑 − Git |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | — | — | 133.959956 | 133.959956 | < 1e-9 |
| B | — | — | 93.902931 | 93.902931 | < 1e-9 |
| B+ | — | — | 73.753158 | 73.753158 | < 1e-9 |
| log-B+ | — | — | 61.908574 | 61.908574 | < 1e-9 |
| C | 53.9 | 53.850410 | 53.453126 | 53.453126 | < 1e-9 |
| C+ | 56.0 | 56.041688 | 55.629588 | 55.629588 | < 1e-9 |
| log-C | 54.7 | 54.676979 | 54.631596 | 54.631596 | −0.000000032 |
| log-C+ | 49.1 | 49.103728 | 49.062207 | 49.053734 | −0.008472 |

任务所给 A/B/B+ 新 CV 值均在指定精度复现。配置的四个 `val_mae` 与未裁剪折均选参值的一位小数一致，解释了与裁剪池化表的主要口径差异。重跑的 log-C+ 池化 MAE 与提交快照相差 0.008472 bikes/hour，差异定位到 log-C+ CV 预测输入。可确认完整网格和固定 alpha 审计结果一致，当前缓存的未裁剪 MAE 与裁剪后相同，故裁剪与是否执行完整搜索均解释不了这个差值。两次历史运行的逐 seed epoch、原始预测、机器环境与原运行命令缺失，更细的根因为 **Unknown**。新版 CV 所有区间端点与提交值的最大差异小于 0.010。历史和重跑的赢家、冻结配置及报告到一位小数的 log-C+ MAE 一致，最终 Test 也精确复现。验证与测试的 gap 分开报告，提交 CV 的三个值为 47.18%、70.92%、84.87%。

### 最终 Test MAE（bikes/hour）

来源 [test_results.json:2](results/test/test_results.json#L2) 与 [test.py:83–137](src/test.py#L83)。偏差为重跑减任务所给论文一位小数值。

| 模型 | 论文值 | Git 保存值 | 实测重跑 | 偏差 | 状态 |
| --- | ---: | ---: | ---: | ---: | --- |
| A | 138.4 | 138.412477 | 138.412477 | +0.012477 | PASS |
| B | 98.8 | 98.765201 | 98.765201 | −0.034799 | PASS |
| B+ | 78.0 | 78.015315 | 78.015315 | +0.015315 | PASS |
| log-B+ | 46.9 | 46.866780 | 46.866780 | −0.033220 | PASS |
| C | 51.5 | 51.503073 | 51.503073 | +0.003073 | PASS |
| C+ | 47.0 | 46.953335 | 46.953335 | −0.046665 | PASS |
| log-C | 52.5 | 52.520545 | 52.520545 | +0.020545 | PASS |
| log-C+ | 42.3 | 42.299876 | 42.299876 | −0.000124 | PASS |

五个 seed 按 0、1、2、3、4 排列，分别先计算每个 seed 的 3,488 小时 MAE，再取均值。实测各 seed MAE 与保存值差异均小于 1e-9，早停 epochs 完全一致。

| MLP | 实测 seed MAE（四位小数） | 最佳 epochs |
| --- | --- | --- |
| C | 50.0142, 54.2372, 53.0596, 51.3215, 48.8829 | 135, 170, 104, 118, 178 |
| C+ | 47.1135, 48.4935, 48.1943, 41.5224, 49.4430 | 14, 43, 53, 39, 30 |
| log-C | 48.8113, 54.6072, 52.6526, 56.2806, 50.2510 | 275, 208, 153, 124, 125 |
| log-C+ | 44.2404, 42.9804, 41.3227, 41.1832, 41.7727 | 137, 46, 182, 30, 18 |

### 诊断与图表

- 八个模型的 24 个逐小时 MAE、8–12 月每月 MAE 及月均残差均从新 NPZ 独立复算，与提交 JSON 的一位小数记录逐项相等。残差符号为 actual − prediction，MLP 残差取种子平均，MAE 取各 seed 的绝对误差再平均。A 的最高小时误差出现在 08 时，原图也显示明显的 08 时与 17 时高峰。
- 双份 PDF 逐页渲染并核验矢量坐标。[Test 主图](results/test/test_main.pdf) 八个点及八个误差条与提交 JSON 的点估计和日区块 CI 一致。误差条端点与日区块 CI 的最大偏差低于 0.00002 bikes/hour（PDF 坐标精度）。[逐时/月残差图](results/test/test_hour_month.pdf) 七条曲线共 168 个逐小时 MAE 点及 35 个残差点，与提交 JSON 的最大差值约 0.0000511。两张图的文字与重跑一致。历史诊断图为 6.8 × 2.7 英寸且使用已舍入值，当前代码重跑为 6.8 × 2.6 英寸且使用舍入前数值（与 JSON 自然差异至多 0.05）。PDF 因此在数值精度内核验通过，原始绘图命令或后处理步骤仍为 Unknown。诊断图只展示七模型，JSON 保留 log-C。验证图同理只展示脚本中显式列出的六模型。

## 6. Statistical Audit

[Test bootstrap](src/test.py#L98) 对 147 个日区块及 21 个从 08-07 起锚定的非重叠七日区块分别用 seed 11、5,000 次有放回抽样。两个模型在同一次抽样共享日期行，保留缺失小时和不等区块计数。验证版在各折内重新分块和分层抽样（[analyze.py:85–121](src/analyze.py#L85)，seed 7；初步 A/B/B+ 为 seed 42）。用重跑预测、独立的区块误差和／计数实现复核 Test 全部百分位端点，与重跑 JSON 一致至 1e-10（绝对容差），提交快照与重跑差异为浮点量级。七日法是按固定起点的非重叠区块敏感性分析。

以验证排名选出的 log-C+ 为分母参照，`G(model) = (MAE_A − MAE_model) / (MAE_A − MAE_log-C+)`。分母实测 96.112601，日、周 CI 均远离 0。点估计证据及 95% 区间如下。

| Test 量 | 点估计 | 日区块 CI | 七日区块 CI |
| --- | ---: | ---: | ---: |
| A − log-C+ | 96.1126 | [90.0000, 101.7812] | [84.8908, 105.8979] |
| B 的 Gap Closed | 41.2509% | [37.9100%, 44.6742%] | [38.2254%, 44.8825%] |
| B+ 的 Gap Closed | 62.8400% | [59.5642%, 66.4612%] | [56.9511%, 69.2235%] |
| log-B+ 的 Gap Closed | 95.2484% | [91.8472%, 99.5550%] | [92.3822%, 99.9855%] |
| B − A | −39.6473 | [−43.3303, −35.7828] | [−43.3839, −34.9973] |
| B+ − B | −20.7499 | [−23.6345, −18.0192] | [−24.5773, −16.4280] |
| log-B+ − B+ | −31.1485 | [−34.9730, −27.2505] | [−37.6639, −24.2751] |
| log-B+ − log-C+ | 4.5669 | [0.4086, 7.9904] | [0.0137, 7.4316] |
| log-B+ − C+ | −0.0866 | [−5.1814, 7.2157] | [−6.5831, 7.5251] |
| C+ − C | −4.5497 | [−12.9302, 1.1822] | [−13.2745, 1.5964] |

- Test 日／七日的 4.6 差值区间都在零以上，但七日下界仅约 0.014。区间是名义 95% 百分位区间，多项比较没有校正。不能从接近 0、单模型误差条重叠或某个差值 CI 跨 0 推导等效；项目未预设等效容差。周下界用两位以上小数陈述，避免舍入误读。
- 点估计平均五个 seeds。Bootstrap 每次针对每种 MLP 独立抽一个 seed，故区间综合了固定模型对应日期的重采样及单运行 seed 变化。日期配对成立。两个 MLP 的 seed 没有成对抽取。该区间的含义应随文说明，五 seed 平均本身的抽样区间是不同估计目标。Bootstrap 不重训，不重做选参；季节漂移、少量周区块、重叠训练窗口和多重比较限制推论。
- 41% 是从 OLS 数值输入到 one-hot Ridge 的整个配置变化，包含表示与正则化。B+ 与 log-B+ 是逐步配置比较，log-B+ 同时改变目标和选出的 lambda。按配置差计算的贡献分解是描述量。若要归因到编码或 log 变换单独作用，需要控制训练与正则化的对照。当前数据支持“逐步关闭差距”和“log-B+ 留下约 4.6”。

补充稳定性检查沿用重跑预测与相同非重叠分块，对 log-B+ − log-C+ 单独做重采样。在其中一个 5,000 抽样随机流下，七日下界为 −0.019；50,000 抽样的七日区间约为 [0.065, 7.508]。这是审计敏感性检查，提交结果仍以冻结脚本的 seed 11 和 5,000 次为准。效应点估计可靠，周区块在零附近的判断对 Monte Carlo 抽样敏感。

## 7. Issues

### Critical — 0

冻结评估未发现直接的测试标签泄漏或八个 Test MAE 的数值错误。仓库外历史行为仍为 Unknown。

### Major — 5

| ID | 发现 | 可核查证据 |
| --- | --- | --- |
| M1 | 最新论文与视频不在本地仓库。当前 README 把历史 checkpoint 链接为论文草稿。论文正文、表格与视频版本不能签核。 | [README.md:14](README.md#L14)，[Checkpoint.md:3](Checkpoint.md#L3)，Git PDF 历史仅两张结果图 |
| M2 | 历史运行溯源不足。最终没有原 NPZ、命令、输入指纹及冻结前运行日志。冻结提交早于结果上传，但排在 PDF 生成时间之后，无法证明实际冻结与首次评分先后。 | [frozen_config.json:2](frozen_config.json#L2)，[test.py:13](src/test.py#L13)，[test.py:86](src/test.py#L86)，`d5ac0cb`、`c2d3f68` |
| M3 | 验证口径和缓存绑定分散。三个新版入口分别计算折，`analyze.py` 从文件名挑四个 NPZ，只比对 `va_idx`，未核对标签、日期、输入哈希及选定 alpha。`run_prelim.py` 与 MLP 搜索使用未裁剪 MAE，最终 combined 使用裁剪 MAE。frozen config 中四个 `val_mae` 与 combined 的最终池化值不同。 | [run_prelim.py:21](src/run_prelim.py#L21)，[mlp.py:34](src/mlp.py#L34)，[mlp.py:86](src/mlp.py#L86)，[analyze.py:22](src/analyze.py#L22)，[analyze.py:64](src/analyze.py#L64)，[frozen_config.json:13](frozen_config.json#L13) |
| M4 | 统计推断需要明确估计目标与边界。Bootstrap 合并日期与单随机 seed 波动。七日有 21 个区块，log-B+ 对 log-C+ 的下界近零，且无多重比较校正或等效检验。 | [test.py:88–114](src/test.py#L88)，[test_results.json:261](results/test/test_results.json#L261) |
| M5 | 41% 和 95% 是配置级差距，论文若归因为单独 one-hot 或单独 log 变换，将超出设计支持。A/B 同时改表示与正则化，B+/log-B+ 同时改目标与所选 lambda。 | [test.py:30–41](src/test.py#L30)，[frozen_config.json:5–8](frozen_config.json#L5) |

### Minor — 4

| ID | 发现 | 可核查证据 |
| --- | --- | --- |
| m1 | 历史 README 的文件树、旧折是唯一入口、MLP 尚未实现和测试尚未评估等叙述已过期。新旧结果并存易误读。 | [README.md:25–37](README.md#L25)，[README.md:43–85](README.md#L43)，[README.md:113](README.md#L113) |
| m2 | 新 combined 的负预测比例在裁剪后才统计，全部为零。读者无法由该字段判断裁剪影响。 | [analyze.py:69–71](src/analyze.py#L69)，[analyze.py:138](src/analyze.py#L138)；Test 正确在裁剪之前统计，[test.py:83–85](src/test.py#L83) |
| m3 | PDF 与当前绘图代码存在布局和精度差异。诊断图省略 log-C，验证图还省略 log-C+。论文图注需列清范围，整体图需注明误差条为单日 bootstrap。 | [test.py:143–174](src/test.py#L143)，[analyze.py:144–164](src/analyze.py#L144)，第 5 节矢量核查 |
| m4 | 冻结配置部分字段仅作说明，运行还缺最新版独立环境锁与可执行编排。给定新数据时，CLI 也没有一致验证标签、日期和清洗规则。 | [frozen_config.json:3–20](frozen_config.json#L3)，[test.py:13–28](src/test.py#L13)，[run_prelim.py:16–18](src/run_prelim.py#L16)，[requirements-phase3a.txt:1](requirements-phase3a.txt#L1) |

## 8. Required Fixes

1. **P0，提交签核。** 把最新版正文或可审阅 PDF、表格与视频 draft 固定到提交引用。用本报告第 3、5、6 节逐项核对日期、样本数、八模型及图注。将旧 checkpoint 明确标为历史。
2. **P0，改结论口径。** 写明 41.25%、62.84%、95.25% 对应三种累进配置，log-B+ 落后验证选定的 log-C+ 4.57 bikes/hour。标出日、周差值区间和 bootstrap 的单 seed 抽样设计。去除因果归因与等效断言。说明观测天气的可用条件。
3. **P1，绑定可重现记录。** 固定新版折 manifest 与 train、test、config、预测（或受控存档）的 SHA，保留逐 fold/seed/alpha 验证记录、运行命令、Python/依赖版本及冻结顺序证据。消费缓存时校验输入哈希、日期、小时、标签、种子和配置；把实际用于评分的配置字段集中到一个入口。现有运行支持数值复现，历史证据需要团队提供。
4. **P1，统一指标与图表说明。** 清晰命名未裁剪折均选参分数和裁剪后池化报告值。移到裁剪前计算 `neg_frac` 或更名。保留现有图和结果，记录新图与历史图的生成路径差异与图中模型范围。上述修正均是建议，本轮未实施。

## 9. Final Readiness — 2026-12-04 Paper and Video Draft

**数值结果足以支持草稿的核心描述性结论。完整提交签核为 PARTIAL。** 冻结八模型、四种 MLP 的完整调参网格、五 seed 结果、Test 区间及两张 Test 图的数值已经核验。提交前优先对照实际论文和视频，确认新版 CV、最终 Test、区间口径及配置级归因。当前无法为未见到的正文、视频、实验的历史首次评分顺序签核。
