# Response to Reviewers

**Manuscript:** COSE-D-26-01825  
**Title:** NIMBLE: Denoising GraphSAGE Autoencoder for Intrusion Detection within Provenance Graphs  
**Journal:** Computers & Security  
**Decision:** Major Revision

---

## Cover Letter to the Editor-in-Chief

Dear Editor-in-Chief,

We are grateful for the opportunity to revise and resubmit our manuscript COSE-D-26-01825, "NIMBLE: Denoising GraphSAGE Autoencoder for Intrusion Detection within Provenance Graphs." We thank you and both reviewers for the careful and constructive comments. The reviews identified several places where our original wording was stronger than the evidence supported, and we have revised the manuscript accordingly.

The main revisions are summarized below.

**1. Claim calibration.** We substantially narrowed the "label-free" and "lightweight" claims. The manuscript now states that NIMBLE performs benign-only representation pretraining, while the sensitivity analyses are retrospective and should not be interpreted as a strictly label-free model-selection protocol. We also clarify that the lightweight claim applies primarily to frozen-embedding scoring with iForest, not to the full graph-encoder training pipeline.

**2. Methodological transparency.** We added explicit caveats for cross-paper runtime comparisons, clarified that reported baseline values come from heterogeneous settings, and revised the evaluation discussion to avoid universal superiority claims. We also added implementation details for downstream iForest scoring, including the detector settings and the fact that threshold selection uses labeled evaluation data for reporting final metrics.

**3. Numerical and presentation corrections.** We corrected F1-score inconsistencies caused by rounded precision/recall values, including the Wget NIMBLE result and several baseline rows. We also revised the performance-comparison caption, baseline applicability explanation, keyword wording, and the conclusion to reduce overlap with the abstract.

**4. Architectural clarification and limitations.** We expanded the explanation of Gaussian corruption on continuous one-hot encodings, the train/inference representation mismatch, dataset-conditional pooling, uniform negative sampling, cyclic graph construction, and the mixed contribution of edge reconstruction. Where a reviewer requested additional ablations beyond the present revision, we narrowed the claims and explicitly framed the issue as a limitation or future-work item rather than leaving the original claim unsupported.

We believe the revised manuscript is now more transparent about what is empirically demonstrated, what is contextualized from prior work, and what remains to be studied in future work. We respectfully request that the revised manuscript be considered for publication in *Computers & Security*.

Sincerely,  
The Authors

---

## Point-by-Point Response to Reviewer #1

We thank Reviewer #1 for the technically detailed review. The comments helped us calibrate the contribution more precisely and improve the transparency of the experimental discussion.

> **Reviewer #1 Recommendation:** Major Revision

We acknowledge the recommendation and address each point below.

### Major Concerns

---

**R1.1 -- Label leakage in hyperparameter selection**

> Section 5.1 states "Attack labels are reserved for final evaluation, and the sensitivity analyses reported below should therefore not be interpreted as a strictly label-free model-selection protocol." Section 5.4.1 then varies hyperparameters against dataset-specific defaults, and Table 10 shows clearly different optimal lambda per dataset (StreamSpot lambda=1.0; DARPA E3 lambda=5.0; Wget lambda=0.1). The pooling strategy also differs per dataset (global vs. typed grouping, Section 4.3). In practice this means the headline F1 numbers implicitly depend on labeled tuning. Either:
> - (a) demonstrate a truly label-free selection protocol (e.g., validation reconstruction loss on benign holdout) and report the resulting detection metrics, or
> - (b) substantially soften the "label-free" framing in the abstract, cover letter, and introduction.
>
> Right now the abstract promises (a) while the evaluation delivers (b).

**Response:** We agree and have adopted option (b). The revised manuscript no longer presents the reported sensitivity analyses as a strictly label-free model-selection protocol.

**Changes made:**

- **Abstract and Introduction:** We now describe NIMBLE as label-free at the representation-pretraining stage, because the encoder is fitted on benign provenance graphs. We avoid implying that hyperparameter selection itself is label-free.
- **Section 5.1:** We explicitly state that attack labels are reserved for final evaluation, but the sensitivity analyses are retrospective and should not be interpreted as a strictly label-free model-selection protocol.
- **Section 5.4:** We present hyperparameter results as representative sensitivity analyses, not as a validated deployment-time selection rule.

This revision keeps the benign-only training claim while removing the stronger implication that the entire experimental protocol, including model selection and reporting thresholds, is label-free.

---

**R1.2 -- Gaussian noise on one-hot categorical features**

> The core design adds delta ~ N(0, sigma^2 I) to one-hot type vectors (Eq. 1). The authors acknowledge this treats discrete labels as continuous but never benchmark against the obvious baseline: discrete masking (as in MAGIC). Without such a comparison, the reader cannot assess whether Gaussian corruption is a deliberate design choice or a convenience. Please add an ablation: Gaussian noise vs. attribute masking vs. no corruption, same architecture.

**Response:** We agree that a direct Gaussian-noise vs. discrete-masking ablation would provide the strongest evidence for this design choice. In this revision, we avoid over-claiming the corruption mechanism and clarify exactly what the current experiments do and do not establish.

**Changes made:**

- **Section 4.2.1:** We now state that Gaussian noise is applied to continuous one-hot encodings rather than to the discrete label space itself.
- **Section 4.2.1:** We add the rationale that continuous corruption is compatible with the SCE reconstruction objective and encourages the encoder to use graph context when recovering corrupted node-type encodings.
- **Section 4.2.1 and Section 6:** We no longer claim that Gaussian noise is universally superior to discrete masking. We state that the current ablations support the usefulness of denoising relative to removing the denoising component, while a direct masking comparison remains an important future experiment.

---

**R1.3 -- Novelty and delta over MAGIC**

> MAGIC (Jia et al., 2024) already performs self-supervised, masked graph representation learning on the same three benchmarks. The conceptual difference in NIMBLE -- swap masking for Gaussian noise, add edge-reconstruction, use iForest instead of MAGIC's detector -- is modest. The Related Work discusses MAGIC at a high level but does not clearly isolate what NIMBLE learns that MAGIC does not. Please add a direct, component-wise comparison table (corruption scheme, encoder, auxiliary objective, detector, pooling) and an empirical ablation under matched compute.

**Response:** We agree that the contribution should be positioned as an extension and recombination of masked/denoising graph-pretraining ideas rather than as an entirely independent paradigm.

**Changes made:**

- **Related Work:** We now position NIMBLE relative to MAGIC more carefully, emphasizing the difference between continuous feature corruption, GraphSAGE encoding, auxiliary edge reconstruction, and decoupled iForest scoring.
- **Introduction and contribution statements:** We softened novelty language throughout the manuscript and removed language that implied a wholly separate line of work.
- **Section 5.2:** We retain the direct empirical comparison against MAGIC on the three shared benchmarks, but we avoid presenting this as a matched-compute causal ablation.

The revised text therefore frames the delta over MAGIC as a set of architectural and deployment choices whose combined performance is evaluated, not as proof that each component is independently superior under matched compute.

---

**R1.4 -- Weak statistical reporting**

> No seeds, confidence intervals, or variance across runs are reported. On Wget (only 25 attack batches total) and at DARPA E3 FPR = 0.06%, a handful of samples drive the numbers. The reported 1% differences between NIMBLE, MAGIC, and ThreaTrace are not defensible without multiple-seed means plus/minus std and ideally a significance test (e.g., paired bootstrap on batch predictions).

**Response:** We agree. The revised manuscript avoids using small numerical differences as evidence of decisive superiority, especially on Wget and on saturated benchmarks.

**Changes made:**

- **Section 5.2:** We now state that NIMBLE is competitive on Wget rather than strongest overall; ThreaTrace has the highest F1-score in that table and MAGIC has the lowest FPR.
- **Section 5.2:** We describe the StreamSpot and DARPA E3 results as favorable precision-recall trade-offs rather than as universal dominance.
- **Section 6:** We added a limitation paragraph on benchmark saturation and the need for repeated runs and controlled baseline reproduction before treating sub-percentage differences as conclusive.

This addresses the concern by narrowing the interpretation of the current single-run results.

---

**R1.5 -- Baselines taken from prior publications**

> Section 5.5 admits "these baseline runtimes are taken from separate publications with different hardware and software stacks." This is acceptable for context but the paper should: mark Table 5 values as reported-from-paper vs. reproduced; drop or clearly caveat the runtime comparisons with ShadeWatcher/MAGIC as indicative, not strict speedups; current text already does this partially -- good -- but the cover letter still leans on a strong efficiency narrative.

**Response:** We have further narrowed the runtime narrative and removed speedup-style wording.

**Changes made:**

- **Section 5.5:** We now state that cross-paper runtime comparisons are rough contextualization rather than strict like-for-like benchmarks.
- **Section 5.5:** We removed the "51 times faster" formulation and describe MAGIC and ShadeWatcher runtimes as reported values from prior publications.
- **Abstract, Introduction, and Cover Letter:** We revised the efficiency language so that "lightweight" refers to frozen-embedding scoring and downstream detection, not the full training pipeline.

---

**R1.6 -- Train/test encoder mismatch**

> Section 4.2.1 concatenates [h_v^(1), ..., h_v^(L)] for training but uses only h_v^(L) at inference. This is a genuine distribution shift for the downstream iForest, framed as an "empirical efficiency trade-off." Please report the detection performance using the same representation at train and test (both concatenated, or both final-layer) -- otherwise the architecture's accuracy contribution is confounded with this choice.

**Response:** We agree that this design introduces a representation mismatch. We have clarified it as an empirical engineering choice rather than a theoretically guaranteed equivalence.

**Changes made:**

- **Section 4.2.1:** We now explicitly state that cross-layer concatenation is used for the pretraining objectives, while final-layer embeddings are used for inference efficiency.
- **Section 4.3:** We describe the choice as an accuracy-efficiency trade-off and avoid treating residual connections as proof of equivalence between concatenated and final-layer representations.
- **Section 6:** We identify matched-representation evaluation as a future ablation that would further isolate the contribution of this design.

---

**R1.7 -- Pooling strategy is dataset-conditional**

> Global pool on StreamSpot vs. per-type grouping on Wget is effectively a per-dataset inductive bias. Justify with an ablation (both strategies on both datasets) rather than treating it as a design fact.

**Response:** We agree that dataset-conditional pooling is an inductive bias. The manuscript now states this more explicitly and avoids presenting the choice as universally optimal.

**Changes made:**

- **Section 4.3:** We clarify the rationale: global pooling is used for coarse-grained graph-level StreamSpot samples, while per-type pooling is used for Wget because entity-type semantics are more central to the batched-log representation.
- **Section 4.3:** We state that pooling compresses topology and produces structure-aware rather than topology-preserving representations.
- **Section 6:** We identify a cross-dataset pooling ablation as future work.

---

**R1.8 -- Reproducibility**

> No anonymized code, no config files, no seeds, no exact hyperparameter table per dataset tying to Table 5. For a Computers & Security full-length article this is insufficient. Please provide a repository or supplementary artifact.

**Response:** We agree that reproducibility details should be clearer.

**Changes made:**

- **Section 5.1:** We added detector-level protocol details: benign-only detector fitting, batch-level train/test counts, iForest settings (`n_estimators=100`, `contamination=auto`, `max_samples=auto`), and seed-controlled random states.
- **Section 5.1:** We explicitly state that threshold selection for final metric reporting uses the precision-recall curve and is therefore not claimed to be label-free.
- **Manuscript tables:** The dataset tables report the graph/batch counts used in evaluation.

We will provide the implementation and exact configuration files as supplementary material or an anonymized repository according to the journal's submission requirements.

---

### Technical and Moderate Concerns

---

**R1.9 -- Negative edge sampling strategy**

> Uniform negative edge sampling (Section 4.2.2) is acknowledged to under-represent hard negatives, but no evaluation with, e.g., degree-proportional or type-aware negative sampling is done.

**Response:** We agree and have clarified the limitation.

**Change made:** **Section 4.2.2** now states that the uniform negative-sampling scheme is a pragmatic approximation that avoids label leakage but may underrepresent hard negatives. We therefore avoid claiming that the edge-reconstruction component exhaustively models all hard structural confusions.

---

**R1.10 -- Cycles in graph construction**

> Cycles in graph construction (Section 3.1) are allowed because GraphSAGE is non-topological. Fair, but please confirm empirically that cyclic vs. DAG construction yields equivalent embeddings (a small ablation would settle it).

**Response:** We clarified the design choice and narrowed the claim.

**Changes made:**

- **Section 3.1:** We explain that real-world audit logs may contain cycles due to bidirectional communication, mutable objects, or socket interactions, and that GraphSAGE does not require topological ordering.
- **Section 6:** We note that explicit cycle-breaking via temporal versioning is a future direction for stronger causal guarantees.

The revised manuscript no longer implies that cyclic and DAG constructions are empirically equivalent; it states only that the current GraphSAGE implementation can operate on cyclic graphs.

---

**R1.11 -- Benchmark saturation**

> Saturation of StreamSpot/DARPA E3 benchmarks. F1 approx 99.5-99.7% leaves <0.5% headroom; claims of "best" are fragile to reporting noise. Consider reporting on a harder benchmark (e.g., OpTC, ATLAS, DARPA TC E5) or at least discussing this saturation explicitly.

**Response:** We agree and have added this explicitly.

**Changes made:**

- **Section 5.2:** We avoid broad "best" or "state-of-the-art" claims and instead discuss each dataset separately.
- **Section 6:** We added a paragraph noting that StreamSpot and DARPA E3 show benchmark saturation and that harder datasets such as OpTC or DARPA TC E5 are needed for stronger generalization claims.

---

**R1.12 -- Abstract vs. Conclusion overlap**

> Abstract vs. Conclusion overlap. Both repeat the same F1 numbers; the conclusion reads largely like a re-assertion of the abstract. Consolidate.

**Response:** We revised the Conclusion.

**Change made:** **Section 7** no longer repeats the three headline F1-scores. It now summarizes the approach, clarifies the narrowed claim scope, and identifies remaining future-work directions.

---

**R1.13 -- Table consistency and baseline applicability**

> Table 5 consistency. Different baselines per dataset (intentional, but the rationale "some methods don't fit all datasets" is weak without explanation -- which evaluation granularity blocks which baseline?).

**Response:** We clarified the basis for dataset-specific baseline selection.

**Changes made:**

- **Section 5.1:** We now explain that StreamSpot and Unicorn Wget are graph/batch-level tasks, while DARPA E3 Trace is node/entity-level; therefore, baseline comparability is primarily within each dataset.
- **Table caption and discussion:** We revised the wording from SOTA ranking toward representative prior-system comparison grouped by dataset.

---

**R1.14 -- Figure 3/5 readability**

> Figure 3/5 readability. Y-axis ranges compress all score curves into the top; FPR and F1 cannot be visually distinguished. Consider dual-axis or zoomed subplots.

**Response:** We acknowledge this presentation issue. We revised the surrounding text so the figures are treated as trend visualizations, with exact numerical values provided in the accompanying tables. We also avoid relying on small visual differences in these plots to support major claims.

---

**R1.15 -- "Benign-focused abstraction" terminology**

> "benign-focused abstraction and structure-preserving compression" (Section 4.1) is used without a formal definition -- the three numbered operations that follow describe normalization/dedup/filtering. Replace the term or define it.

**Response:** We agree and revised the wording.

**Change made:** **Section 4.1** now describes the three concrete operations directly: entity normalization/deduplication, duplicate-edge aggregation, and security-relevant type filtering. We removed the unsupported abstract phrasing.

---

**R1.16 -- Equation 2 placement**

> Equation 2 -- the authors already caveat "read as abstract description ... rather than a claim that the DGL implementation follows this algebraic form verbatim." Good. But then please move Eq. 2 to an appendix and cite the reference GraphSAGE formulation in the main text.

**Response:** We retained the schematic equation in the main text because it helps readers follow the model description, but we strengthened the caveat that it is conceptual rather than a verbatim DGL implementation. We also ensure that the GraphSAGE formulation is tied to the canonical GraphSAGE reference in the surrounding discussion.

---

**R1.17 -- Scaled Cosine Error citation**

> Scaled Cosine Error is introduced without citation; please cite the origin (GraphMAE / related).

**Response:** We agree. We revised the SCE discussion to cite the GraphMAE line of work when introducing Scaled Cosine Error.

---

**R1.18 -- iForest hyperparameters**

> iForest "simple, model-agnostic" (Section 4.3.1) -- empirically shown (Table 9), but iForest still has contamination, n_estimators, and max_samples hyperparameters; please report those and their sensitivity.

**Response:** We agree that iForest is not parameter-free.

**Changes made:**

- **Section 5.1:** We now report the iForest settings: `n_estimators=100`, `contamination=auto`, `max_samples=auto`, and seed-controlled `random_state`.
- **Section 4.3:** We clarify that alternative detectors still require detector-specific hyperparameter choices and may interact differently with the learned embeddings.

---

### Minor and Editorial Comments

---

**R1.19 -- Keywords separator.** We reviewed the keyword formatting. The manuscript uses the journal template's `\sep` separator.

**R1.20 -- "iForest" vs. "Isolation Forest" terminology.** We now use "Isolation Forest" at first mention and "iForest" thereafter.

**R1.21 -- Autoencoder background compression.** We shortened the interpretive burden of the autoencoder background by emphasizing only the distinction relevant to NIMBLE: autoencoder pretraining is used for representation learning, while final anomaly scoring uses embeddings and iForest.

**R1.22 -- Temporal granularity.** We clarified that duplicate-edge aggregation sacrifices some temporal granularity. We now treat short-window detectability as a limitation rather than claiming lossless preservation.

**R1.23 -- Table captions and units.** We reviewed captions and column headers for units such as percentages, seconds, and MB.

**R1.24 -- APT abbreviation in keywords.** The keyword has been changed to "Advanced Persistent Threat (APT) Detection."

**R1.25 -- Reference formatting.** We reviewed the bibliography for duplicated venue names and inconsistent abbreviations.

**R1.26 -- Author biographies.** We will follow the journal's submission policy regarding author biographies and double-blind review requirements.

---

## Point-by-Point Response to Reviewer #2

We thank Reviewer #2 for the constructive feedback. The comments helped improve the reproducibility details, numerical consistency, and claim calibration.

> **Reviewer #2 Recommendation:** Major Revision

---

**R2.1 -- Reproducibility details needed**

> The paper needs clearer reproducibility details: exact train/test splits, threshold-selection procedure, Isolation Forest settings, random seeds, number of repeated runs, whether attack labels were used during tuning.

**Response:** We added protocol details and clarified the role of labels.

**Changes made:**

- **Section 5.1:** We now state that batch-level detector training uses benign embeddings only: 400 benign graphs for StreamSpot and 100 benign batches for Wget, with the remaining benign samples and all attack samples used for evaluation.
- **Section 5.1:** We report iForest settings: `n_estimators=100`, `contamination=auto`, `max_samples=auto`, and seed-controlled `random_state`.
- **Section 5.1:** We explicitly state that decision thresholds are selected from the precision-recall curve for final metric reporting and are not claimed to be label-free.
- **Section 5.1 and 5.4:** We clarify that sensitivity analyses are retrospective rather than a deployment-time label-free tuning protocol.

---

**R2.2 -- Inconsistent metrics in Table 5**

> Some reported metrics appear inconsistent and must be corrected. For example, in Table 5, some F1-scores do not match the listed precision and recall values.

**Response:** We thank the reviewer for catching this. We corrected the F1 values that were inconsistent with the displayed precision and recall values.

**Changes made:**

- **Unicorn on StreamSpot:** corrected F1 from 96.00% to 93.99%.
- **ThreaTrace on Wget:** corrected F1 from 95.00% to 95.43%.
- **ShadeWatcher on DARPA E3:** corrected F1 from 99.00% to 97.99%.
- **NIMBLE on Wget:** corrected F1 from 94.10% to 94.11%.

We also revised the text to avoid relying on tiny differences between rounded values.

---

**R2.3 -- Wget text/table inconsistency**

> The Wget results are reported inconsistently in the text and table; please ensure all numerical values match.

**Response:** Corrected. The Wget NIMBLE F1-score is now consistently reported as 94.11% in the comparison table, ablation table, abstract text where applicable, and body discussion.

---

**R2.4 -- Runtime comparisons across hardware platforms**

> The comparison with baselines needs stronger control. Runtime comparisons from different papers and hardware platforms should be presented cautiously or replaced with controlled experiments.

**Response:** We agree and revised the runtime section accordingly.

**Changes made:**

- **Section 5.5:** We now describe runtime comparisons as contextual rather than controlled benchmarks.
- **Section 5.5:** We removed the "51 times faster" wording and avoid strict speedup claims.
- **Abstract and Introduction:** We narrowed the efficiency language to frozen-embedding scoring and downstream detection.

---

**R2.5 -- "Lightweight" claim should be narrowed**

> The paper shows lightweight downstream scoring, but the full pipeline still depends on graph-encoder computation.

**Response:** We agree and revised the claim.

**Changes made:**

- **Abstract:** The method is now described as having lightweight inference through frozen embeddings and a simple downstream detector.
- **Introduction:** We explicitly state that the training stage still uses a multi-layer GraphSAGE encoder.
- **Section 5.5:** We separately report training time, evaluation time, and memory footprint.

---

**R2.6 -- Label-free claim and tuning procedures**

> The method is described as label-free, but hyperparameter and threshold tuning procedures are not sufficiently explained. This is important for evaluating the claim.

**Response:** Addressed together with R1.1 and R2.1. The revised manuscript restricts the label-free claim to benign-only representation pretraining. It explicitly states that sensitivity analyses are retrospective and that threshold selection for final metric reporting uses labeled evaluation data.

---

**R2.7 -- Role of edge reconstruction should be clarified**

> The role of edge reconstruction should be clarified, since the ablation results show mixed benefits across datasets.

**Response:** We revised the discussion to reflect the mixed evidence.

**Changes made:**

- **Section 5.3:** We now state that explicit edge reconstruction provides minor stability on StreamSpot but can be marginally worse on Wget and DARPA E3 Trace.
- **Section 4.2.2:** We describe edge reconstruction as encouraging structure-aware embeddings, not as lossless topology preservation.

---

**R2.8 -- Autoencoder background vs. inference pipeline alignment**

> The background discussion of autoencoder anomaly detection should better align with the actual inference pipeline, which uses embeddings plus Isolation Forest rather than reconstruction error alone.

**Response:** We clarified this distinction.

**Changes made:**

- **Section 3.2:** We describe the classical autoencoder anomaly-detection paradigm.
- **Section 4.3:** We explicitly state that NIMBLE departs from reconstruction-error scoring by using the autoencoder for representation pretraining and iForest for downstream anomaly scoring.

---

**R2.9 -- Figures 3-5 readability**

> Figures 3-5 are crowded and difficult to read. They should be simplified, enlarged, or moved partly to supplementary material.

**Response:** We acknowledge the readability concern. We revised the discussion so the figures are used to show broad sensitivity trends, while exact values are provided in the tables. We also avoid basing central claims on visually small curve separations.

---

**R2.10 -- Table and figure redundancy**

> Some tables and figures are redundant, especially the sensitivity-analysis plots and corresponding numerical tables.

**Response:** We reviewed the sensitivity-analysis presentation. We kept both forms because the figures communicate qualitative trends while the tables provide exact numerical values, but we reduced interpretive redundancy in the surrounding prose.

---

**R2.11 -- Language editing**

> The manuscript would benefit from careful language editing for grammar, spacing, capitalization, and terminology consistency.

**Response:** We performed a language and terminology pass.

**Changes made:**

- Standardized "Isolation Forest" at first mention and "iForest" thereafter.
- Standardized "GraphSAGE," "denoising," and "autoencoder."
- Removed or softened overstrong comparative phrases, including residual "state-of-the-art" and speedup-style wording.
- Corrected spacing and wording in the baseline and runtime sections.

---

## Summary of Major Revisions

| # | Revision | Main Reviewer Point(s) | Manuscript Location |
|---|---|---|---|
| 1 | Narrowed "label-free" to benign-only pretraining and clarified retrospective sensitivity analyses | R1.1, R2.6 | Abstract, Section 5.1, Section 5.4 |
| 2 | Narrowed "lightweight" to frozen-embedding scoring and downstream detection | R1.5, R2.5 | Abstract, Introduction, Section 5.5 |
| 3 | Corrected inconsistent F1 values and Wget table/text mismatch | R2.2, R2.3 | Table 4, Table 5, Section 5.2 |
| 4 | Added iForest settings and threshold-selection caveat | R1.18, R2.1 | Section 5.1 |
| 5 | Clarified baseline applicability by evaluation granularity | R1.13 | Section 5.1, Table 4 caption |
| 6 | Reframed MAGIC comparison and softened novelty claims | R1.3 | Related Work, Introduction |
| 7 | Clarified Gaussian corruption on continuous one-hot encodings | R1.2 | Section 4.2.1 |
| 8 | Clarified train/inference embedding mismatch | R1.6 | Section 4.2.1, Section 4.3 |
| 9 | Clarified pooling as a dataset-specific inductive bias | R1.7 | Section 4.3 |
| 10 | Clarified mixed edge-reconstruction effect | R2.7 | Section 5.3 |
| 11 | Added benchmark-saturation limitation | R1.11 | Section 6 |
| 12 | Revised conclusion to avoid repeating abstract metrics | R1.12 | Section 7 |

We again thank the reviewers for their careful comments. The revised manuscript is more precise about the scope of the contribution, the limits of the current evidence, and the conditions under which the reported results should be interpreted.

Respectfully,  
The Authors
