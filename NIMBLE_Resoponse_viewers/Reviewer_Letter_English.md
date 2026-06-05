# 审稿信（英文原版）

**Date:** May 13, 2026

**To:** "Guangcan Yang" yangguangcan@ncut.edu.cn

**From:** "Computers & Security" support@elsevier.com

**Subject:** Your Submission

---

Ms. Ref. No.: COSE-D-26-01825
Title: NIMBLE: Denoising GraphSAGE Autoencoder for Intrusion Detection within Provenance Graphs
*Computers & Security*

---

Dear Assoc. Prof. Yang,

The reviewers have commented on your above paper. They indicated that it is not acceptable for publication in its present form, but it may be acceptable after some significant revision.

If you believe that you can suitably address the reviewers' comments (included below), I invite you to revise and resubmit your manuscript.

If the revised manuscript is not received by Jun 12, 2026, it will be considered withdrawn. If you would like to undertake the suggested revisions but require more time, please email the editorial office at cose@elsevier.com to request an extension. Please note that editorial policy is to limit the number of rounds of major revisions for a submission. Therefore, please carefully consider the reviewer comments and your revisions.

Please carefully address the issues raised in the comments.

If you are submitting a revised manuscript, please also:
a) outline each change made (point by point) as raised in the reviewer comments AND/OR
b) provide a suitable rebuttal to each reviewer comment not addressed

To submit your revision, please do the following:
1. Go to: https://www.editorialmanager.com/cose/
2. Enter your login details. Your username is: ********. If you need to retrieve password details, please go to: ********
3. Click [Author Login]. This takes you to the Author Main Menu.
4. Click [Submissions Needing Revision]

**NOTE:** Upon submitting your revised manuscript, please upload the source files for your article. We cannot accommodate PDF manuscript files for production purposes. We also ask that when submitting your revision, you follow the journal formatting guidelines. For additional details regarding acceptable file formats, please refer to the Guide for Authors at: https://www.elsevier.com/journals/computers-and-security/0167-4048/guide-for-authors

COSE encourages you to share data that supports your research where appropriate, and so we invite you to include/interlink data within your paper. See our Guide for Authors for more information.

*Computers & Security* features the Interactive Plot Viewer, see: http://www.elsevier.com/interactiveplots. Interactive Plots provide easy access to the data behind plots. To include one with your article, please prepare a .csv file with your plot data and test it online at http://authortools.elsevier.com/interactiveplots/verification before submission as supplementary material.

**PLEASE NOTE:** You can enrich your article with interactive data visualizations such as line and scatter charts, MATLAB files, geospatial data in Google Maps, high resolution images, t- and z-stacks, phylogenetic trees and 3D images. For certain data repositories, we can enrich your article with relevant links and information if you include accession numbers in your manuscript. Instructions are available via https://www.elsevier.com/authors/author-services/enrichments

**Research Elements (optional)**
This journal encourages you to share research objects - including your raw data, methods, protocols, software, hardware and more – which support your original research article in a Research Elements journal. Research Elements are open access, multidisciplinary, peer-reviewed journals which make the objects associated with your research more discoverable, trustworthy and promote replicability and reproducibility. As open access journals, there may be an Article Publishing Charge if your paper is accepted for publication. Find out more about the Research Elements journals at https://www.elsevier.com/authors/tools-and-resources/research-elements-journals

I look forward to receiving your revised manuscript.

Yours sincerely,

**Prof. Steven Furnell**
Editor in Chief
*Computers & Security*

---

## Reviewers' comments:

While there are novel aspects of this submission, it would need a major revision to be considered for publication in COSE along the suggestions of both Reviewer #1 and Reviewer #2.

---

## Reviewer #1: Recommendation: Major Revision

The paper addresses a legitimate problem — label-free, lightweight anomaly detection on provenance graphs — and the authors have clearly worked to temper several overclaims in this revision (acknowledged "label-free pretraining with lightweight scoring, not a lossless…"). The empirical numbers are strong. However, methodological and reproducibility weaknesses, together with limited conceptual novelty over MAGIC and similar masked-graph approaches, prevent acceptance in the current form.

### 1. Summary of Contributions (as understood)

1. A self-supervised pretraining framework (NIMBLE) on benign provenance graphs using Gaussian corruption of continuous one-hot node-feature encodings + multi-layer GraphSAGE encoder + auxiliary edge-reconstruction BCE loss + Scaled Cosine Error (SCE) attribute-reconstruction loss.
2. A decoupled inference pipeline: freeze encoder, apply Isolation Forest on pooled (graph-level) or per-node embeddings.
3. Empirical evaluation on StreamSpot, Unicorn Wget, DARPA E3 Trace with ablations on denoising, GraphSAGE, aggregator, edge reconstruction, downstream detector, and hyperparameters (λ, noise rate, layers, hidden dim, epochs).

### 2. Major Concerns

#### 2.1 Label leakage in hyperparameter selection undermines the "label-free" positioning

Section 5.1 states "Attack labels are reserved for final evaluation, and the sensitivity analyses reported below should therefore not be interpreted as a strictly label-free model-selection protocol." Section 5.4.1 then varies hyperparameters against dataset-specific defaults, and Table 10 shows clearly different optimal λ per dataset (StreamSpot → 1.0; DARPA E3 → 5.0; Wget → 0.1). The pooling strategy also differs per dataset (global vs. typed grouping, §4.3). In practice this means the headline F1 numbers implicitly depend on labeled tuning. Either:
- (a) demonstrate a truly label-free selection protocol (e.g., validation reconstruction loss on benign holdout) and report the resulting detection metrics, or
- (b) substantially soften the "label-free" framing in the abstract, cover letter, and introduction.

Right now the abstract promises (a) while the evaluation delivers (b).

#### 2.2 Gaussian noise on one-hot categorical features — insufficient justification

The core design adds $\delta \sim \mathcal{N}(0, \sigma^2 \mathbf{I})$ to one-hot type vectors (Eq. 1). The authors acknowledge this treats discrete labels as continuous but never benchmark against the obvious baseline: discrete masking (as in MAGIC). Without such a comparison, the reader cannot assess whether Gaussian corruption is a deliberate design choice or a convenience. Please add an ablation: Gaussian noise vs. attribute masking vs. no corruption, same architecture.

#### 2.3 Novelty and delta over MAGIC

MAGIC (Jia et al., 2024) already performs self-supervised, masked graph representation learning on the same three benchmarks. The conceptual difference in NIMBLE — swap masking for Gaussian noise, add edge-reconstruction, use iForest instead of MAGIC's detector — is modest. The Related Work discusses MAGIC at a high level but does not clearly isolate what NIMBLE learns that MAGIC does not. Please add a direct, component-wise comparison table (corruption scheme, encoder, auxiliary objective, detector, pooling) and an empirical ablation under matched compute.

#### 2.4 Weak statistical reporting

No seeds, confidence intervals, or variance across runs are reported. On Wget (only 25 attack batches total) and at DARPA E3 FPR = 0.06%, a handful of samples drive the numbers. The reported ≤1% differences between NIMBLE, MAGIC, and ThreaTrace are not defensible without multiple-seed means ± std and ideally a significance test (e.g., paired bootstrap on batch predictions).

#### 2.5 Baselines taken from prior publications, not re-run

Section 5.5 admits "these baseline runtimes are taken from separate publications with different hardware and software stacks." This is acceptable for context but the paper should:
- mark Table 5 values as reported-from-paper vs. reproduced;
- drop or clearly caveat the runtime comparisons with ShadeWatcher/MAGIC as indicative, not strict speedups; current text already does this partially — good — but the cover letter still leans on a strong efficiency narrative.

#### 2.6 Train/test encoder mismatch

§4.2.1 concatenates $\mathbf{h}_v^{(1)}, \dots, \mathbf{h}_v^{(L)}$ for training but uses only $\mathbf{h}_v^{(L)}$ at inference. This is a genuine distribution shift for the downstream iForest, framed as an "empirical efficiency trade-off." Please report the detection performance using the same representation at train and test (both concatenated, or both final-layer) — otherwise the architecture's accuracy contribution is confounded with this choice.

#### 2.7 Pooling strategy is dataset-conditional

Global pool on StreamSpot vs. per-type grouping on Wget is effectively a per-dataset inductive bias. Justify with an ablation (both strategies on both datasets) rather than treating it as a design fact.

#### 2.8 Reproducibility

No anonymized code, no config files, no seeds, no exact hyperparameter table per dataset tying to Table 5. For a *Computers & Security* full-length article this is insufficient. Please provide a repository or supplementary artifact.

### 3. Technical / Moderate Concerns

1. Uniform negative edge sampling (§4.2.2) is acknowledged to under-represent hard negatives, but no evaluation with, e.g., degree-proportional or type-aware negative sampling is done.
2. Cycles in graph construction (§3.1) are allowed because GraphSAGE is non-topological. Fair, but please confirm empirically that cyclic vs. DAG construction yields equivalent embeddings (a small ablation would settle it).
3. Saturation of StreamSpot/DARPA E3 benchmarks. F1 ≈ 99.5-99.7% leaves <0.5% headroom; claims of "best" are fragile to reporting noise. Consider reporting on a harder benchmark (e.g., OpTC, ATLAS, DARPA TC E5) or at least discussing this saturation explicitly.
4. Abstract vs. Conclusion overlap. Both repeat the same F1 numbers; the conclusion reads largely like a re-assertion of the abstract. Consolidate.
5. Table 5 consistency. Different baselines per dataset (intentional, but the rationale "some methods don't fit all datasets" is weak without explanation — which evaluation granularity blocks which baseline?).
6. Figure 3/5 readability. Y-axis ranges compress all score curves into the top; FPR and F1 cannot be visually distinguished. Consider dual-axis or zoomed subplots.
7. "benign-focused abstraction and structure-preserving compression" (§4.1) is used without a formal definition — the three numbered operations that follow describe normalization/dedup/filtering. Replace the term or define it.
8. Equation 2 — the authors already caveat "read as abstract description … rather than a claim that the DGL implementation follows this algebraic form verbatim." Good. But then please move Eq. 2 to an appendix and cite the reference GraphSAGE formulation in the main text.
9. Scaled Cosine Error is introduced without citation; please cite the origin (GraphMAE / related).
10. iForest "simple, model-agnostic" (§4.3.1) — empirically shown (Table 9), but iForest still has contamination, n_estimators, and max_samples hyperparameters; please report those and their sensitivity.

### 4. Minor / Editorial

- Keyword list has an inconsistent separator (semicolon then line break).
- "iForest" vs. "Isolation Forest" used interchangeably — pick one.
- §3.2 describes autoencoders at textbook level; consider compressing by ~50%.
- "sacrifices some temporal granularity" (§4.1) — quantify impact on detectability of short-window attacks.
- Table captions should state units (%, seconds, MB) explicitly in the caption, not only column headers.
- "Advanced Persistent Threat Detection" in keywords — abbreviation (APT) used throughout; normalize.
- References use inconsistent venue names (e.g., "NDSS 2020. 27th Annual Network and Distributed System Security Symposium, NDSS 2020" — duplicated in Wang et al. 2020).
- Ensure author biographies page is stripped for double-blind review if the journal requires it (it was included and identifies affiliations).

### 5. Specific Points Requiring Author Response

1. Provide a label-free hyperparameter selection protocol and report metrics under it.
2. Add a discrete-masking ablation to justify Gaussian noise on one-hots.
3. Report multi-seed mean ± std and a significance test against MAGIC on DARPA E3 Trace and Wget.
4. Evaluate both pooling strategies on both graph-level datasets.
5. Quantify the impact of the train/inference embedding mismatch.
6. Release code and exact per-dataset configs, or commit to doing so on acceptance.
7. Clarify in Table 5 which numbers are reproduced vs. cited from source publications.

### 6. Verdict

The manuscript is a competent engineering combination of existing ideas with strong benchmark numbers and welcome methodological honesty in the revision (self-walked-back claims are appreciated). However, the label-leakage in tuning, limited conceptual novelty vs. MAGIC, absent statistical reporting, and reproducibility gap are each individually addressable but collectively require substantial revision. I recommend Major Revision with a strong expectation of re-review.

---

## Reviewer #2

The manuscript addresses an important problem: self-supervised provenance-graph intrusion detection using benign-only training. The proposed NIMBLE framework is practically relevant, especially its separation of graph representation learning from downstream anomaly scoring. The reported results are strong, particularly on DARPA E3 Trace, where the method reports very high F1-score and low false-positive rate. Overall, the paper is promising and relevant, but it requires major revision to address reproducibility, numerical consistency, and claim calibration before publication which are listed below:

1. The paper needs clearer reproducibility details: exact train/test splits, threshold-selection procedure, isolation Forest settings, random seeds, number of repeated runs, whether attack labels were used during tuning.
2. Some reported metrics appear inconsistent and must be corrected. For example, in Table 5, some F1-scores do not match the listed precision and recall values.
3. The Wget results are reported inconsistently in the text and table; please ensure all numerical values match.
4. The comparison with baselines needs stronger control. Runtime comparisons from different papers and hardware platforms should be presented cautiously or replaced with controlled experiments.
5. The "lightweight" claim should be narrowed. The paper shows lightweight downstream scoring, but the full pipeline still depends on graph-encoder computation.
6. The method is described as label-free, but hyperparameter and threshold tuning procedures are not sufficiently explained. This is important for evaluating the claim.
7. The role of edge reconstruction should be clarified, since the ablation results show mixed benefits across datasets.
8. The background discussion of autoencoder anomaly detection should better align with the actual inference pipeline, which uses embeddings plus Isolation Forest rather than reconstruction error alone.
9. Figures 3-5 are crowded and difficult to read. They should be simplified, enlarged, or moved partly to supplementary material.
10. Some tables and figures are redundant, especially the sensitivity-analysis plots and corresponding numerical tables.
11. The manuscript would benefit from careful language editing for grammar, spacing, capitalization, and terminology consistency.
