# 审稿意见回复中文翻译稿

> 对应英文文件：`Response_to_reviewer_orginal.tex`  
> 说明：本文件用于中文核对与内部沟通。审稿人意见、作者回复、章节/表号/图号均按英文回复信保留；数值、表号和实验结论不做改写。正式投稿仍以英文 `.tex/.pdf` 为准。

## 稿件信息

**稿件编号：** COSE-D-26-01825  
**期刊：** Computers & Security  
**决定：** Major Revision  
**论文题目：** NIMBLE: A Modular Self-Supervised GraphSAGE Framework for Deployable Provenance Anomaly Detection

尊敬的编辑和审稿人：

感谢您来信并感谢审稿人对我们稿件的建设性意见。这些意见对于提升本文的清晰度、严谨性和可复现性非常有帮助。我们认真研读了所有意见，并据此对稿件进行了修改。

本文的主要修改和对应回复如下。审稿人意见先列出，作者回复随后给出；英文回复信中的绿色部分表示稿件中的具体修改。全文中，修改位置按论文出现顺序排列，并将 **Title, Abstract, and Introduction** 视为第一处稿件位置。

1. **标题、摘要和引言。** 我们修改了标题、摘要、引言和贡献表述，将 NIMBLE 定位为一个模块化、可审计的 provenance anomaly detection 框架，并明确 BQTS 部署阈值协议，而不是声称其可普遍替代已有图预训练系统。
2. **相关工作、背景和系统设计。** 我们更清楚地区分了 NIMBLE 与 MAGIC 的关系，压缩了 autoencoder 背景介绍，并将 Gaussian corruption、pooling、readout 和 edge reconstruction 表述为可配置或经实验校准的设计选择。
3. **实验。** 我们将 BQTS 放入主实验叙事，给 cited/ours 行添加 Source 标识，用五个训练种子的结果替换原先单次 favorable run，增加 MAGIC-style matched-compute ablation 和组件级消融，报告 iForest 设置及敏感性，并弱化 runtime comparison。
4. **局限、结论、附录、补充图和 artifact。** 我们增加了未解决的 paired baseline test、benchmark saturation 和 harder benchmarks 等局限说明；将结论改为 lessons learned；将 GraphSAGE 示意公式移至附录；重新绘制拥挤的 sensitivity figures；并提供 supplementary artifact 和匿名仓库镜像。

---

# 对 Reviewer 1 的回复

感谢 Reviewer #1 提供了非常细致的技术性审稿意见。这些意见帮助我们更准确地校准论文贡献，并显著提升了实验讨论的透明度。

## Recommendation

**审稿人意见：** Major Revision

**回复：** 我们接受该修改建议，并在下文逐条回应。

## Major Concerns

### R1.2.1 Label leakage / label-free 定位问题

**审稿人意见翻译：**  
超参数选择中的标签泄漏削弱了论文的 “label-free” 定位。第 5.1 节写道：“Attack labels are reserved for final evaluation, and the sensitivity analyses reported below should therefore not be interpreted as a strictly label-free model-selection protocol.” 但第 5.4.1 节又根据数据集特定默认设置改变超参数，Table 10 中不同数据集的最优 λ 明显不同（StreamSpot 为 1.0，DARPA E3 为 5.0，Wget 为 0.1）。pooling 策略也因数据集而异。实际意味着 headline F1 数值隐含依赖 labeled tuning。作者应当二选一：

- (a) 展示真正 label-free 的选择协议，例如基于 benign holdout 的 validation reconstruction loss，并报告对应检测指标；
- 或 (b) 在摘要、cover letter 和引言中大幅弱化 “label-free” 表述。当前摘要承诺的是 (a)，而评估交付的是 (b)。

**回复翻译：**  
我们同意原稿没有把部署协议说清楚。我们从两个方面修改了该问题。第一，修订稿将 benign-quantile threshold selection（BQTS）作为明确的部署式阈值协议：在收集可信 benign logs 后，encoder、下游 detector 和 threshold 均可在不使用 attack examples 或 attack labels 的情况下确定。第二，我们将严格部署协议与 label-aware public-benchmark reporting protocol 区分开来。超参数敏感性分析和 label-tuned PR 阈值只作为 retrospective benchmark analyses 和 upper-bound references 保留，不作为部署规则。

为了使 BQTS 可审计，修订稿以算法形式说明协议：将 benign samples 划分为 train/validation/test；只在 benign training data 上训练 encoder 和 iForest；只根据 held-out benign validation scores 计算 threshold；固定 threshold 后，在 held-out benign test samples 加 attack samples 上一次性评估。最终评估前不使用 attack samples 或 attack labels。

修订稿还说明了 quantile 选择的操作含义：StreamSpot/Wget 使用 q=0.95，对应约 5% benign-alert tolerance；DARPA E3 Trace 是大规模 node-level host monitoring，因此预设更严格的 q=0.9975，对应约 0.25% benign validation alert budget。我们还用更大的 benign detector-fitting subsample 重复了 Trace BQTS 检查，以确认该结果不是单个 subsample artifact。

观察到 Wget 的预设 benign-q0.95 结果不稳定后，我们增加了一个明确标注为 exploratory 的 Wget BQTS stress sweep。该 sweep 中每个 candidate 仍然只用 held-out benign validation scores 选择 threshold，但不同 candidate 之间的最终比较是 post hoc。因此我们将其作为 robustness diagnostic，而不是默认 BQTS deployment result。

**稿件修改位置：**

- **Title, Abstract, and Introduction：** BQTS 和 modularity 已成为主叙事。NIMBLE 在 benign training data 上拟合 representation 和 downstream detector，从 held-out benign validation scores 设置 deployment threshold；label-tuned thresholds 只作为 public-benchmark upper-bound references。
- **Abstract, Section 5.1, BQTS results table：** 明确区分 `benign-q` strict BQTS 和 `label-tuned upper bound`。
- **Section 5.1：** 明确说明 hyperparameter sensitivity analyses 和 label-tuned metrics 使用 labeled evaluation data，因此不是 deployment thresholding protocol。
- **Section 5.1：** 添加 Algorithm BQTS。
- **Section 5.1, Table 5：** BQTS deployment-threshold results 与 label-tuned upper-bound reference rows。
- **Section 5.1, Table 6：** exploratory Wget BQTS stress sweep。
- **Section 5.4：** hyperparameter results 被表述为 representative sensitivity analyses，而不是 validated deployment-time selection rule。

**关键表格说明：**

- 修订稿 **Table 5** 是 strict BQTS deployment-threshold results 和 label-tuned upper-bound reference rows。
- 修订稿 **Table 6** 是 exploratory Wget BQTS stress sweep。

本次修改保留了一个具有操作意义的 claim：representation fitting、detector fitting 和 BQTS threshold selection 可以基于 trusted benign logs 完成，不需要 attack labels；同时删除了更强的暗示，即所有 hyperparameter sensitivity analyses 或 cross-paper benchmark comparisons 都是 label-free。

### R1.2.2 Gaussian noise on one-hot categorical features

**审稿人意见翻译：**  
对 one-hot categorical features 添加 Gaussian noise 的理由不足。核心设计是在 one-hot type vectors 上加入高斯噪声。作者承认这把离散标签当作连续变量处理，但没有和明显的 baseline 进行比较，即 MAGIC 中的 discrete masking。没有这样的 ablation，读者无法判断 Gaussian corruption 是有意设计还是方便实现。请增加 Gaussian noise vs. attribute masking vs. no corruption，在同一架构下比较。

**回复翻译：**  
我们同意需要直接比较 Gaussian noise 和 discrete masking。我们增加了 controlled ablations，在同一个 GraphSAGE+iForest pipeline 下比较 Gaussian corruption、mask-token replacement 和 no corruption。除 StreamSpot/Wget 的 corruption-pooling ablation 外，我们还增加了 DARPA E3 Trace corruption ablation，使用五个训练种子。

修订后的解释不再声称 Gaussian corruption 总是最优，而是将其定位为一种与 one-hot continuous encoding 和 SCE reconstruction objective 兼容的 simple continuous corruption mechanism；mask-token corruption 在某些 pooling settings 下仍然是 competitive alternative。新的 Trace 实验对 Gaussian 有利：Gaussian 在该协议下取得最高 mean F1（79.35 ± 7.34%）和最低 mean FPR（5.95 ± 2.74%）。

**稿件修改位置：**

- **Section 4.2.1：** 明确 Gaussian noise 是加在 continuous one-hot encodings 上，而非离散标签空间本身。
- **Section 4.2.1：** 增加 continuous corruption 与 SCE reconstruction objective 的兼容性说明。
- **Section 5.3, Table 13, Figure 3, Supplementary Figure S4：** 新增 StreamSpot/Wget 的五种子 controlled ablation。
- **Section 5.3, Table 14：** 新增 DARPA E3 Trace corruption-mode ablation。

### R1.2.3 Novelty and delta over MAGIC

**审稿人意见翻译：**  
MAGIC 已经在同样三个 benchmark 上做 self-supervised masked graph representation learning。NIMBLE 的概念差异较小：将 masking 换成 Gaussian noise，增加 edge-reconstruction，用 iForest 替代 MAGIC detector。Related Work 只是高层讨论 MAGIC，没有清楚说明 NIMBLE 学到了 MAGIC 没有学到的东西。请增加 component-wise comparison table（corruption scheme、encoder、auxiliary objective、detector、pooling）和 matched compute empirical ablation。

**回复翻译：**  
我们同意应将贡献定位为 masked/denoising graph-pretraining ideas 的 extension 和 recombination，而不是完全独立的新范式。因此，我们修改了标题和主叙事，将 NIMBLE 强调为用于 deployable provenance anomaly detection 的 modular self-supervised GraphSAGE framework。

NIMBLE 的正向贡献在于分离 representation learning、anomaly scoring、threshold selection 和 component-level diagnosis：它将 configurable feature corruption、GraphSAGE representation learning、optional structure reconstruction、decoupled iForest scoring 和 BQTS deployment thresholding 组合成一个可复现 pipeline。

我们还增加了 matched-compute MAGIC-style ablation。该实验使用代码库中 MAGIC-derived modules：`autoencoder.py`、`gat.py`/GCNII utilities，以及 shared `train.py` training path。MAGIC-style rows 使用 mask-token corruption、GCNII encoder 和 attribute-plus-edge reconstruction；NIMBLE rows 使用 Gaussian feature corruption、GraphSAGE、attribute denoising 加 weighted edge reconstruction。两类 representation 在同一 dataset、split、seed set、hidden dimension、epoch budget、pooling granularity 下训练，并使用相同 detector choices（iForest 和 KNN）评估。

我们将该实验称为 “MAGIC-style matched-compute ablation”，而不是 published MAGIC system 的完整 reproduction，因为我们仍然没有 MAGIC 作者的 exact private run artifacts 或 per-instance predictions。

**主要结果：**

- StreamSpot：两种 representation 接近 saturated。
- Wget：在 matched compute 下 NIMBLE 与 MAGIC-style representation comparable。
- DARPA E3 Trace：NIMBLE+iForest 优于 MAGIC-style+iForest（F1 99.22 ± 0.21% vs. 96.59 ± 2.41%；FPR 0.17 ± 0.05% vs. 0.79 ± 0.58%）。
- MAGIC-style+KNN 在 Trace 上略高于 NIMBLE+KNN，说明 detector choice 仍然重要。

修订稿明确指出 NIMBLE 最强的操作场景：当部署偏好 decoupled iForest scorer、explicit benign-validation thresholding 和 node-level provenance detection 时，NIMBLE 的 GraphSAGE representation 与 lightweight scorer 的兼容性优于 MAGIC-style GCNII representation。

**稿件修改位置：**

- **Title, Abstract, and Introduction：** 标题和贡献表述改为 foreground modularity、deployment thresholding 和 component-level evidence。
- **Related Work：** 更谨慎地定位 NIMBLE 与 MAGIC 的关系。
- **Section 5.1, Table 7：** component-wise comparison between MAGIC and NIMBLE。
- **Section 5.2, Table 9：** matched-compute MAGIC-style ablation。
- **Section 5.3：** 用五个训练种子的 macro-architecture ablation 替代原先 single-run ablation。

### R1.2.4 Weak statistical reporting

**审稿人意见翻译：**  
没有报告 seeds、confidence intervals 或 across-run variance。Wget 只有 25 个 attack batches，DARPA E3 的 FPR = 0.06% 也由少量样本驱动。NIMBLE、MAGIC 和 ThreaTrace 之间小于等于 1% 的差异，如果没有 multi-seed mean ± std 和 ideally significance test，是站不住脚的。

**回复翻译：**  
我们同意。我们删除或弱化了 small-margin claims，并用 five-training-seed means under revised default-configuration check 替代原先 single favorable runs。我们还为 macro-architecture ablation、StreamSpot/Wget corruption-pooling ablation、Trace corruption、edge-reconstruction on/off 和 Wget rescue checks 报告了五种子 mean ± std。

由于 MAGIC 的 per-instance predictions 和 repeated-run outputs 不可得，我们无法基于同一测试实例做 true paired bootstrap。因此，non-paired bootstrap 只作为 limited transparency check，不作为 paired significance test 的替代，也不用于支持 NIMBLE 对 MAGIC 的统计显著优势。

**稿件修改位置：**

- **Section 5.1 and Section 5.2：** 添加 Wget BQTS stress sweep。
- **Section 5.2：** 添加 revised default-configuration table；替换 Wget 先前 single-run 数值；增加 Wget instability 讨论；增加 Wget seed-level bootstrap check；增加 Trace non-paired bootstrap analysis；明确小差异不能支撑 strong conclusions。
- **Section 5.2, Table 11：** five-seed revised default-configuration rows。
- **Section 5.3, Table 12：** five-seed macro-architecture ablation。
- **Section 6：** 说明 paired MAGIC significance test 仍未解决，因为需要 MAGIC per-instance predictions。
- **Reproducibility artifact：** 包含 repeated ablations 的 raw seed-level outputs、summary tables、plotting scripts 和 figure exports。

### R1.2.5 Baselines taken from prior publications

**审稿人意见翻译：**  
baseline 来自既有论文而非重新运行。第 5.5 节承认 baseline runtime 来自不同论文、硬件和软件栈。可以作为背景参考，但应：

- 标记 Table 5 中哪些是 reported-from-paper，哪些是 reproduced；
- 删除或清楚 caveat ShadeWatcher/MAGIC runtime comparison，只作为 indicative，而非 strict speedups。

**回复翻译：**  
我们进一步收窄了 runtime narrative 并删除 speedup-style wording。这里审稿人所说 “Table 5” 指的是原稿中的 main comparison table；在修订稿中，source-labeled main comparison table 是 **Table 8**，而 **Table 5** 现在是 BQTS deployment-threshold table。

**稿件修改位置：**

- **Title, Abstract, and Introduction：** “lightweight” 仅指 frozen-embedding scoring 和 downstream detection，而非 full training pipeline。
- **Section 5.2, Table 8：** 添加 Source column，标记 `Cited` 和 `Ours`。
- **Section 5.5：** cross-paper runtime comparison 只作为 rough contextualization。
- **Section 5.5：** 删除 “51 times faster” 表述。

### R1.2.6 Train/test encoder mismatch

**审稿人意见翻译：**  
训练时使用 cross-layer concatenation，但推理时只使用 final-layer representation。这对 downstream iForest 是分布偏移。请报告 train/test 使用同一 representation 时的性能。

**回复翻译：**  
我们同意该设计引入了 representation mismatch。我们将其澄清为 empirical engineering choice，并增加 matched representation-readout ablation。

**稿件修改位置：**

- **Section 4.2.1：** 明确 pretraining objectives 使用 cross-layer concatenation，而 inference 使用 final-layer embeddings。
- **Section 4.3：** 将该选择表述为 accuracy-efficiency trade-off。
- **Section 5.3：** 增加 representation-readout ablation。

### R1.2.7 Pooling strategy is dataset-conditional

**审稿人意见翻译：**  
StreamSpot 使用 global pooling，Wget 使用 per-type grouping，这实际上是 per-dataset inductive bias。应通过 ablation 量化，而不是当作设计事实。

**回复翻译：**  
我们同意 dataset-conditional pooling 是一种 inductive bias，因此增加了 cross-pooling ablation。

**稿件修改位置：**

- **Section 4.3：** 解释 global pooling 和 per-type pooling 的理由。
- **Section 4.3：** 说明 pooling 压缩 topology，得到 structure-aware 而非 topology-preserving representations。
- **Section 5.3, Table 13, Figure 3, Supplementary Figure S4：** 比较 StreamSpot 和 Wget 上的 global/type-aware pooling。

### R1.2.8 Reproducibility

**审稿人意见翻译：**  
没有 anonymized code、config files、seeds，也没有与 Table 5 对齐的 exact hyperparameter table。对于 Computers & Security full-length article 来说不足。请提供 repository 或 supplementary artifact。

**回复翻译：**  
我们同意 reproducibility details 应更清楚。审稿人所说 “Table 5” 指的是原稿中的 main comparison table；在修订稿中，该 source-labeled main comparison table 是 **Table 8**，而 BQTS deployment-threshold table 是 **Table 5**。

我们准备了 revision reproducibility artifact，而不是只承诺未来开源。artifact 作为 `NIMBLE_reproducibility_artifact.zip` 随修订稿提交；同时提供匿名仓库镜像：  
https://anonymous.4open.science/r/NIMBLE-anonymous-artifact-E1B5/

仓库和 zip bundle 包含 BQTS、Trace BQTS precision sweep、Wget repeated-run validation 和 bootstrap check、Wget BQTS stress sweep、Trace repeated-seed validation、five-seed macro-architecture ablation、MAGIC-style matched-compute ablation、Trace corruption ablation、edge-reconstruction on/off ablation、Wget rescue grid、Wget 10/20-epoch sweep、iForest sensitivity、cyclic-vs-DAG construction 和 bootstrap transparency checks 的脚本、配置、raw seed-level outputs、summary 和 plotting commands。

**稿件修改位置：**

- **Section 5.1：** 添加 detector-level protocol details。
- **Section 5.1：** 明确 final metric reporting 的 threshold selection 使用 PR curve，因此不是 label-free。
- **Section 5.2, Table 8：** revised main comparison table source-labeled，并与 artifact 中 NIMBLE-side configurations 对齐。
- **Code and Data Availability：** 增加 artifact 和匿名仓库说明。
- **Reproducibility artifact：** 添加 README、config、raw outputs、summary metrics、table-generation scripts 和 plotting/export commands。

---

## Technical and Moderate Concerns

### R1.3.1 Uniform negative edge sampling

**审稿人意见翻译：**  
作者承认 uniform negative sampling 可能 under-represent hard negatives，但没有评估 degree-proportional 或 type-aware negative sampling。

**回复翻译：**  
我们同意，并在 **Section 4.2.2** 中说明 uniform negative sampling 是一种 pragmatic approximation，可避免 label leakage，但可能低估 hard negatives。由于修订稿已经将 edge reconstruction 重新定位为 optional auxiliary regularizer，而非 universal performance driver，我们没有新增 hard-negative sampler ablation，而是将其作为 limitation 和 future direction。

### R1.3.2 Cycles in graph construction

**审稿人意见翻译：**  
图构建允许 cycles，因为 GraphSAGE 不依赖拓扑顺序。这可以接受，但请经验验证 cyclic vs. DAG construction 是否产生等价 embeddings。

**回复翻译：**  
我们澄清了该设计，并增加了 cyclic graph vs. DAG approximation experiment。结果不支持等价，因此修订稿保留 cyclic construction 作为实际评估设计，并将 temporal DAG versioning 视为不同 modeling choice。

**稿件修改位置：**

- **Section 3.1：** 解释真实 audit logs 可能包含 cycles。
- **Section 5.3：** 增加 cyclic-original vs. first-seen-DAG ablation。
- **Section 6：** 说明 temporal versioning 不等同于 evaluated cyclic graph construction。

### R1.3.3 Benchmark saturation

**审稿人意见翻译：**  
StreamSpot/DARPA E3 的 F1 接近 99.5–99.7%，headroom 小于 0.5%，因此 “best” claims 对 reporting noise 非常脆弱。建议报告 harder benchmark，或至少讨论 benchmark saturation。

**回复翻译：**  
我们同意并已显式加入讨论。

**稿件修改位置：**

- **Section 5.2：** 避免 broad “best” 或 “state-of-the-art” claims，改为逐数据集讨论。
- **Section 6：** 增加 StreamSpot 和 DARPA E3 benchmark saturation 讨论，并指出需要 OpTC、DARPA TC E5 等 harder datasets。

### R1.3.4 Abstract vs. Conclusion overlap

**审稿人意见翻译：**  
摘要和结论重复相同 F1 数字，结论像是摘要的重复。请合并/精简。

**回复翻译：**  
我们修改了结论。**Section 7** 不再重复三个 headline F1 scores，而是采用 lessons learned 结构：GraphSAGE 是最稳定的 representation contributor；denoising 和 auxiliary edge reconstruction 是 dataset-dependent regularizers；BQTS 在 benign validation pool 足够大时最可靠。结论也明确 NIMBLE 最强的 demonstrated operating regime，并将 Wget 表述为 pooled graph-level supply-chain detection 的 boundary case。

### R1.3.5 Table 5 consistency

**审稿人意见翻译：**  
不同数据集使用不同 baselines 是有意为之，但 “some methods don't fit all datasets” 的理由不足。需要解释哪些 evaluation granularity 阻碍哪些 baseline。

**回复翻译：**  
我们澄清了 dataset-specific baseline selection 的依据。为避免表号歧义，我们说明：审稿人此处的 Table 5 指的是原稿 main comparison table；修订稿中 strict BQTS table 是 **Table 5**，而 source-labeled main comparison table 是 **Table 8**。

**稿件修改位置：**

- **Section 5.1：** 解释 StreamSpot/Wget 是 graph/batch-level tasks，而 DARPA E3 Trace 是 node/entity-level task。
- **Section 5.2, Table 8：** 添加 Source column，标记 `Cited` 和 `Ours`。
- **Section 5.2, Table 8 caption and discussion：** 将措辞从 SOTA ranking 改为 representative prior-system comparison grouped by dataset。

### R1.3.6 Figure 3/5 readability

**审稿人意见翻译：**  
Figure 3/5 可读性差。Y-axis ranges 把 score curves 压缩到顶部，FPR 和 F1 难以区分。可考虑 dual-axis 或 zoomed subplots。

**回复翻译：**  
我们承认可读性问题，并不仅仅是将图移到补充材料，而是直接重新设计了图。loss-balancing figure 将 AUC、F1-score 和 FPR 分成不同 metric panels；noise-rate figure 按 dataset 分离 AUC 和 F1-score，使小变化可读。主文保留 numerical trends 和一个 controlled corruption/pooling ablation figure，Supplementary Figure S4 也提供扩大版。

**稿件修改位置：**

- **Supplementary Figures S2--S3：** redesigned sensitivity panels。
- **Supplementary Figure S2c：** loss-balancing sensitivity 的 AUC/F1/FPR zoomed panels。
- **Supplementary Figures S3a--S3b：** noise-rate AUC/F1 sensitivity。

### R1.3.7 “benign-focused abstraction and structure-preserving compression”

**审稿人意见翻译：**  
该术语未正式定义；后面的三项操作只是 normalization/dedup/filtering。请替换或定义。

**回复翻译：**  
我们同意并修改了措辞。**Section 4.1** 现在直接描述三项具体操作：entity normalization/deduplication、duplicate-edge aggregation 和 security-relevant type filtering。删除了 unsupported abstract phrasing。

### R1.3.8 Equation 2

**审稿人意见翻译：**  
Equation 2 已经被 caveat 为 abstract description，而不是 DGL implementation 的逐字公式。但请将 Eq. 2 移至 appendix，并在正文引用 standard GraphSAGE formulation。

**回复翻译：**  
我们同意并已将 schematic GraphSAGE update 移至 Appendix A；正文引入 encoder 时引用 canonical GraphSAGE formulation。附录也说明该表达式是 high-level message-flow description，而不是 DGL implementation 的逐行表示。

### R1.3.9 Scaled Cosine Error citation

**审稿人意见翻译：**  
Scaled Cosine Error 未给出处，请引用 GraphMAE 或相关来源。

**回复翻译：**  
我们同意，并在介绍 SCE 时引用了 GraphMAE 系列工作。

### R1.3.10 iForest hyperparameters

**审稿人意见翻译：**  
iForest 被称为 simple/model-agnostic，但仍有 contamination、n_estimators 和 max_samples 等超参数。请报告这些设置及敏感性。

**回复翻译：**  
我们同意 iForest 并非 parameter-free。我们报告了具体设置，并增加 detector-level sensitivity grid。

**稿件修改位置：**

- **Section 4.3：** 说明 alternative detectors 也有 detector-specific hyperparameter choices。
- **Section 5.1：** 报告 iForest settings：`n_estimators=100`、`contamination=auto`、`max_samples=auto` 和 random_state。
- **Section 5.3, Table 20：** detector-level iForest sensitivity table。

---

## R1 Minor Comments

**总体回复翻译：**  
我们逐项处理了 minor comments。

- R1.4.1：收窄 “lightweight” claim，将效率归因于 frozen embeddings + downstream detector，而非 GraphSAGE inductiveness。
- R1.4.2：统一使用 “Isolation Forest” 首次出现，之后使用 “iForest”。
- R1.4.3：压缩 Section 3.2 autoencoder 教科书式介绍。
- R1.4.4：说明 duplicate-edge aggregation 会牺牲部分 temporal granularity，并将 temporal versioning 作为 future direction。
- R1.4.5：表格 caption 和 column headers 明确单位（%、seconds、MB）。
- R1.4.6：补充 Gaussian corruption 对 one-hot feature 的解释。
- R1.4.7：补充 BQTS 和 label-tuned upper-bound 的 distinction。
- R1.4.8：准备 blind-review manuscript version，去除作者姓名、单位、acknowledgements 和 biographies。

---

# 对 Reviewer 2 的回复

感谢 Reviewer #2 的认真审阅。这些意见帮助我们改进了实验协议说明、数值一致性、图表可读性和语言表达。

## Recommendation

**审稿人意见：** Major Revision

**回复：** 我们接受该修改建议，并逐条回应如下。

### R2.1 Reproducibility details

**审稿人意见翻译：**  
论文需要更清楚的 reproducibility details：exact train/test splits、threshold-selection procedure、Isolation Forest settings、random seeds、number of repeated runs，以及 tuning 是否使用 attack labels。

**回复翻译：**  
我们增加了 protocol details，并澄清 labels 的作用。

**稿件修改位置：**

- **Section 5.1：** 说明 batch-level detector training 只使用 benign embeddings：StreamSpot 400 benign graphs、Wget 100 benign batches；其余 benign samples 和所有 attack samples 用于 evaluation。
- **Section 5.1：** 报告 iForest settings。
- **Section 5.1：** 明确 final metric reporting 使用 PR curve thresholds，不声称 label-free。
- **Section 5.1 and 5.4：** 说明 sensitivity analyses 是 retrospective，而非 deployment-time label-free tuning protocol。

### R2.2 Metric inconsistency

**审稿人意见翻译：**  
部分 reported metrics 不一致。例如 Table 5 中有些 F1 scores 与 precision/recall 不匹配。

**回复翻译：**  
感谢审稿人指出该问题。这里 reviewer 的 Table 5 指原稿 main comparison table；在修订稿中，BQTS results 是 **Table 5**，main comparison table 是 **Table 8**。我们已修正 revised main comparison table 中与 precision/recall 不一致的 F1 values。

**具体修正：**

- Unicorn on StreamSpot：F1 修正为 94.00%。
- ThreaTrace on Wget：F1 修正为 95.43%。
- ShadeWatcher on DARPA E3：F1 修正为 98.00%。
- NIMBLE on Wget：原 94.11% 不再作为主表估计，替换为 five-training-seed revised configuration：F1 84.96 ± 3.64%，FPR 15.20 ± 16.59%。

### R2.3 Wget inconsistency

**审稿人意见翻译：**  
Wget results 在正文和表格中不一致，请确保所有数值匹配。

**回复翻译：**  
已修正。Wget NIMBLE 结果现在统一为 five-training-seed revised-configuration estimate：F1 84.96 ± 3.64%，FPR 15.20 ± 16.59%。先前 94.11% 被明确说明为 single favorable run，不再作为 main repeated-run estimate。Wget BQTS stress sweep 单独标注为 configuration-sensitivity diagnostic。

### R2.4 Baseline runtime comparison

**审稿人意见翻译：**  
与 baseline 的比较需要更强控制。来自不同论文和硬件平台的 runtime comparisons 应谨慎表述，或用 controlled experiments 替代。

**回复翻译：**  
我们同意，并修改了 runtime section。

**稿件修改位置：**

- **Title, Abstract, and Introduction：** 收窄 efficiency language。
- **Section 5.5：** runtime comparisons 作为 contextual rather than controlled benchmarks。
- **Section 5.5：** 删除 strict speedup claims。

### R2.5 Lightweight claim

**审稿人意见翻译：**  
“lightweight” claim 应收窄。论文展示的是 lightweight downstream scoring，但完整 pipeline 仍依赖 graph encoder computation。

**回复翻译：**  
我们同意并修改了 claim。

**稿件修改位置：**

- **Abstract：** 描述为通过 frozen embeddings 和 simple downstream detector 实现 lightweight inference。
- **Introduction：** 明确 training stage 仍使用 multi-layer GraphSAGE encoder。
- **Section 5.5：** 分别报告 training time、evaluation time 和 memory footprint。

### R2.6 Label-free tuning procedures

**审稿人意见翻译：**  
方法被描述为 label-free，但 hyperparameter 和 threshold tuning procedures 解释不足。这对于评估该 claim 很重要。

**回复翻译：**  
与 R1.2.1 和 R2.1 一并处理。修订稿现在区分两种协议：BQTS 是 deployment-style thresholding protocol，representation learning、detector fitting 和 threshold selection 只使用 benign train/validation data；固定 threshold 后再 blind evaluation。Label-tuned thresholds 仅作为 public-benchmark upper-bound references。我们增加 Algorithm BQTS，并将 benign-validation quantile results 放入主实验叙事。

### R2.7 Edge reconstruction

**审稿人意见翻译：**  
edge reconstruction 的作用应澄清，因为 ablation results 显示其在不同数据集上 mixed benefits。

**回复翻译：**  
我们根据 mixed evidence 修改了讨论，并将原 single-run edge-reconstruction table 替换为 StreamSpot、Wget、DARPA E3 Trace 上的 five-training-seed on/off experiment。

**稿件修改位置：**

- **Section 4.2.2：** 将 edge reconstruction 描述为鼓励 structure-aware embeddings，而非 lossless topology preservation。
- **Section 5.3, Table 17：** five-seed edge-reconstruction on/off table。

### R2.8 Autoencoder anomaly detection background

**审稿人意见翻译：**  
autoencoder anomaly detection 的背景讨论应更好地与实际 inference pipeline 对齐，因为 NIMBLE 使用 embeddings + Isolation Forest，而不是 reconstruction error alone。

**回复翻译：**  
我们澄清了这一点。

**稿件修改位置：**

- **Section 3.2：** 描述 classical autoencoder anomaly-detection paradigm。
- **Section 4.3：** 明确 NIMBLE 将 autoencoder 用于 representation pretraining，并用 iForest 进行 downstream anomaly scoring。

### R2.9 Figures 3-5 crowded

**审稿人意见翻译：**  
Figures 3-5 拥挤且难以阅读，应简化、放大或部分移至 supplementary material。

**回复翻译：**  
我们重新设计了 crowded sensitivity figures：使用 enlarged supplementary panels、clearer metric separation 和 zoomed axes。主稿保留 numerical tables 和 concise textual trend descriptions。主文唯一保留的 ablation figure 是 controlled corruption/pooling figure，其使用 mean/std bars，而不是 crowded overlaid curves。

**稿件修改位置：**

- **Supplementary Figures S2--S4：** corrected enlarged figures。
- S2c：loss-balancing sensitivity。
- S3a--S3b：noise-rate AUC/F1 sensitivity。
- S4：controlled corruption/pooling ablation。

### R2.10 Redundant tables and figures

**审稿人意见翻译：**  
部分表格和图存在冗余，尤其是 sensitivity-analysis plots 及其对应 numerical tables。

**回复翻译：**  
我们减少了 redundancy。crowded sensitivity plots 移至 supplementary figures，主文保留 exact numerical values 所需的 tables，以及一个 controlled ablation figure。我们也缩短了 sensitivity tables 周围重复解释。

### R2.11 Language editing

**审稿人意见翻译：**  
稿件需要仔细语言编辑，包括 grammar、spacing、capitalization 和 terminology consistency。

**回复翻译：**  
我们同意，并进行了全文语言和术语一致性检查。除了 grammar 和 spacing，我们还压缩了 Abstract、Introduction、performance discussion、sensitivity analysis 和 Conclusion 中重复的 caveats，使 calibrated contribution 表述更直接。

**稿件修改位置：**

- 标准化 “Isolation Forest” 首次出现，后续使用 “iForest”。
- 标准化 “GraphSAGE”、“denoising” 和 “autoencoder”。
- 删除或弱化过强比较表述，包括 “state-of-the-art” 和 speedup-style wording。
- 修正 baseline 和 runtime sections 中的 spacing 和 wording。
- 压缩 BQTS vs. label-tuned、Wget instability、matched-compute boundaries 和 sensitivity caveats 的重复段落。
- 修改 Abstract、Introduction、Section 5.2 summary、sensitivity-analysis paragraph 和 Conclusion。

---

# 主要修改汇总（按论文顺序）

| # | 修改内容 | 对应审稿点 | 稿件位置 |
|---|---|---|---|
| 1 | 修改标题、摘要、引言和贡献表述，围绕 modularity、BQTS deployment thresholding 和 calibrated claims 重构 | R1.2.1, R1.2.3, R1.2.5, R2.5, R2.6 | Title, Abstract, and Introduction |
| 2 | 澄清 MAGIC 是最接近的 masked graph-pretraining baseline，并将 NIMBLE 定位为 modular GraphSAGE-based alternative | R1.2.3 | Related Work |
| 3 | 压缩 autoencoder 背景，并与 representation pretraining 对齐 | R1.4.3, R2.8 | Section 3.2 |
| 4 | 澄清 cyclic graph construction、temporal aggregation，以及 cyclic 和 DAG approximation 不等价 | R1.3.2, R1.4.4 | Sections 3.1, 4.1, 5.3, 6 |
| 5 | 澄清 continuous one-hot corruption、SCE citation/rationale、readout mismatch、pooling rationale、detector choices 和 optional edge reconstruction | R1.2.2, R1.2.6, R1.2.7, R1.3.9, R1.3.10, R2.7, R2.8 | Sections 4.2--4.3 |
| 6 | 将 BQTS 作为 main deployment-threshold protocol，添加 Algorithm BQTS、BQTS results、Wget BQTS stress sweep、split details 和 iForest settings | R1.2.1, R2.1, R2.6 | Section 5.1, Tables 5--6 |
| 7 | 添加 MAGIC/NIMBLE component-wise comparison、source-labeled main comparison rows、matched-compute MAGIC-style ablation、five-seed revised default rows、Wget repeated-run validation 和 bootstrap transparency checks | R1.2.3, R1.2.4, R1.2.5, R1.3.3, R1.3.5, R2.2, R2.3 | Section 5.2, Tables 7--11 |
| 8 | 用 five-seed all-dataset macro ablation 替换 single-run macro ablation，并添加 controlled corruption/pooling、Trace corruption、cycle-vs-DAG、readout、edge-reconstruction、Wget rescue、detector-swap 和 iForest sensitivity tables | R1.2.2, R1.2.4, R1.2.6, R1.2.7, R1.3.2, R1.3.10, R2.7 | Section 5.3, Tables 12--20, Figure 3 |
| 9 | 将 hyperparameter 和 noise-rate results 表述为 retrospective sensitivity observations，而非 label-free tuning rules | R1.2.1, R1.3.6, R2.10 | Section 5.4, Tables 22--23 |
| 10 | 将 runtime/resource-overhead 讨论收窄为 contextual training/evaluation time 和 memory reporting | R1.2.5, R2.4, R2.5 | Section 5.5 |
| 11 | 增加 unresolved paired MAGIC significance testing、benchmark saturation、temporal versioning、harder benchmarks 和 fully label-free hyperparameter selection 的局限 | R1.2.4, R1.3.2, R1.3.3, R2.6 | Section 6 |
| 12 | 修改结论，避免重复摘要指标，改为 lessons learned 和 strongest operating regime | R1.3.4, R2.11 | Section 7 |
| 13 | 将 schematic GraphSAGE update 移至 appendix，并在正文引用 canonical GraphSAGE formulation | R1.3.8 | Appendix A |
| 14 | 重新设计 crowded sensitivity figures，作为 enlarged supplementary panels，并在主文保留一个 controlled corruption/pooling figure | R1.3.6, R2.9, R2.10 | Supplementary Figures S2--S4 |
| 15 | 准备 blind-review manuscript version 和 anonymized reproducibility artifact | R1.2.8, R1.4.8 | Blind manuscript and reproducibility artifact |

---

再次感谢审稿人的认真意见。修订稿更加准确地说明了本文贡献范围、当前证据边界以及如何解释报告结果。

谨致敬意，  
作者

