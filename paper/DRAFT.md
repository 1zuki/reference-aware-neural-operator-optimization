# When the Solver Is the Label: Reference-Aware Evaluation of Neural Operators for Tsunami Surrogates

**Draft status.** This is a course or workshop report draft built from the frozen local evidence bundle. All new training and optimizer comparisons use train and validation data only. Figure 1 also imports nearest-reference frequencies from an existing parent-project evaluation of 2,500 prior-test scenarios per seed; only its saved JSON summary is used, and the reserved fresh-test pool remains closed. Numeric claims should be checked against [`paper/analysis/evidence_manifest.json`](analysis/evidence_manifest.json) before submission.

## Abstract

Can reference-aware updates improve a neural operator once the numerical target and training budget are fixed? We investigate this question on the existing tsunami-surrogate benchmark, reusing its Hydrostatic, MUSCL-HR, and Boussinesq references rather than introducing a new dataset or solver-conditioning method [P0]. Solver-conditioned Fourier neural operators and equal-reference AdamW provide the experimental baseline. At a four-epoch budget, mean-reference and worst-reference normalized-target validation relative $L_2$ are 0.3139 and 0.3426 across seeds 18, 36, and 67 [E2]. An exploratory Adam-space proposal blend changes worst-reference error by −0.000960 on average (descriptive 95% interval [−0.00400, 0.00208]) [E4]. A separate preregistered replication improves all three new seeds, with mean change −0.001819 and interval [−0.004201, 0.000563], while requiring 5,712 rather than 1,904 backward passes at the same number of optimizer steps [E12]. The remaining local update comparators are mixed or negative; finite-step selection is examined only in a short screen [E3, E5, E8]. A two-reference baseline and a failed synthetic trust-region gate delimit the scope of the investigation [E7, E10]. The contribution is an application-specific, compute-accounted audit of these update rules and their replication uncertainty. It does not establish optimizer equivalence, failure of published multi-objective methods, or physical accuracy. Published baselines such as CAGrad and MAdam have not yet been evaluated here; the reserved fresh-test pool remains closed.

## 1. Introduction

Fourier neural operators learn mappings between input fields and PDE solution fields [R1], and benchmarks such as PDEBench make shared datasets and evaluation metrics available for comparing scientific machine-learning models [R2]. This report asks a narrower optimization question on an existing tsunami benchmark: with reference identities, data, architecture, and optimizer-step budget fixed, do reference-aware update rules improve the mean and worst-reference validation errors enough to justify their additional computation?

We freeze Hydrostatic, MUSCL-HR, and Boussinesq in the primary benchmark. Solver-conditioned AdamW with balanced parent rows is the primary null. Anonymous, shared-trunk, and independent controls describe the model contract. Existing proposal, alignment, robust-loss, finite-step, and gated-gradient experiments are retained as comparators. The reference-conditional trust-region rule is excluded after its synthetic mechanism gate failed. The fresh-test pool remains closed until the tables, figures, and claims are frozen.

### 1.1 Relationship to tsunami-surrogate

The parent manuscript, *Reference-Aware Evaluation of Neural Surrogates for Shallow-Water Flows: A Controlled Multi-Reference Computational-Fluid Benchmark*, already introduces the matched numerical-reference setting, common requested output times, solver-gap and cross-reference evaluation, and anonymous versus solver-conditioned prediction [P0]. Its numerical-accuracy studies, architecture comparisons, and uncertainty analyses are not contributions of this report. The prior-test nearest-reference frequencies in Figure 1 are explicitly reused context [E11]; the current Gate A sharing controls establish the local experimental setup [E1]. Neither is presented as a new discovery that solver identity matters.

| Aspect | Parent tsunami-surrogate work [P0] | Scope of this report |
|---|---|---|
| Numerical data and solver behavior | Matched scenarios, common-time outputs, numerical validation and solver gaps | Reused scientific setting and normalization lineage |
| Conditioning and surrogate evaluation | Anonymous compromise versus solver-conditioned targets; cross-reference and architecture results | Setup controls, not the principal novelty claim |
| Training intervention | Conventional training used to assess surrogates | Matched-step comparisons of specified local gradient, loss, and Adam-space update rules |
| Evidence for an update gain | Not the question answered by the parent manuscript | Exploratory comparisons separated from a preregistered independent-seed replication, with pass counts and wall time |
| Sensitivity | Parent solver diagnostics supply context | A MUSCL-HR/Boussinesq baseline and synthetic gate, without claiming a pair-optimizer result |

The incremental contributions are therefore: (i) a controlled audit of the implemented update rules against equal-reference AdamW, with optimizer steps distinguished from computational work; (ii) an independent-seed replication of the strongest exploratory comparator, whose primary interval still includes zero; and (iii) explicit limits on what the short screens, pair baseline, and failed mechanism gate establish [E2–E10, E12]. This is a companion optimization study on inherited data, not another claim to introduce the parent benchmark. A separate paper must make the overlap and reused evidence visible; broader claims about established optimizer families require direct implementations and comparisons that are currently absent.

## 2. Related work

### 2.1 Operator learning, multiple models, and data acquisition

FNO supplies the architecture [R1], while PDEBench supplies context for benchmark-based evaluation rather than evidence of an optimizer gain [R2]. Multifidelity methods combine models of different accuracy and cost, often retaining a high-fidelity model to control accuracy [R3]. Our three references do not form an established fidelity hierarchy: their gaps combine numerical and equation-set differences. We therefore retain the term *numerical reference* and do not label the MUSCL-HR/Boussinesq pair as physical ground truth. AL4PDE evaluates active acquisition of informative PDE simulations [R12]. It changes which data are obtained, whereas the update audit holds the existing training pool fixed; it is not a drop-in optimizer baseline.

### 2.2 Multi-objective gradients and a strong scalarization baseline

PCGrad projects conflicting task gradients [R4]. CAGrad instead regularizes the average-loss direction using the worst local task improvement; its analysis concerns the specified update and assumptions, not an arbitrary AdamW-transformed direction [R5]. These are relevant published controls because the solver references define multiple supervised objectives. However, the present gated-gradient and proposal rules are local comparators, not reproductions of PCGrad or CAGrad. Kurin et al. show that unitary scalarization with appropriate regularization can match or exceed specialized multi-task optimizers on their benchmarks [R6]. This motivates retaining equal scalarization and measuring overhead; it does not imply that every multi-objective method fails on this tsunami task.

### 2.3 Optimizer-transformed directions and physics-informed training

AdamW separates weight decay from the loss-gradient update [R7]. More directly, MAdam studies how a reconciled multi-objective direction interacts with Adam's adaptive metric and proposes a metric-aware wrapper [R9]. Gradient–Update Alignment (GUA) projects optimizer-transformed proposals and can align internal optimizer state [R10]. Both 2026 works are cited as preprints in the records checked here. They establish close prior-art boundaries: operating after Adam or correcting optimizer geometry is not, by itself, a new contribution of this project. Our bounded alignment and proposal-blend implementations must not be described as exact MAdam or GUA reproductions.

ConFIG addresses multiple PINN losses through conflict-free gradient construction [R8]. Its residual and initial/boundary-condition objectives differ from the supervised solver-reference losses here. Its PDE results motivate a comparison, but they do not establish that this dataset has the same optimization pathology or that the published convergence conditions carry over to this FNO. The present evidence concerns the particular local rules evaluated, not the effectiveness of ConFIG as a whole.

### 2.4 Worst-reference performance and the remaining comparison gap

Group DRO explicitly addresses worst-group loss and the role of regularization in worst-group generalization [R11]. This motivates reporting both mean and worst-reference errors, but the current smooth worst-reference loss is a limited control, not a reproduction of the Group DRO algorithm or its group-shift experiments. More generally, the existing local comparators and three-seed replication cannot rank the published optimizer literature. CAGrad with a stated base optimizer is the first recommended published control; PCGrad supplies a contrasting projection rule, and MAdam requires a separately matched solver–optimizer block. These evaluations are proposed in [PUBLISHED_BASELINE_PLAN.md](PUBLISHED_BASELINE_PLAN.md), not performed in this report. No published baseline is assigned a score from another paper or inferred to fail from our local null results.

## 3. Methods

### 3.1 Benchmark and data contract

The benchmark uses matched scenarios with a common 50-horizon target grid and three numerical references: Hydrostatic, MUSCL-HR, and Boussinesq [E1, E6]. The primary parent-compatible data contain 10,000 train scenarios and 1,000 validation scenarios per reference. Model and optimizer validation metrics are reported in normalized target coordinates: RMSE and MAE are in normalized target units, and relative $L_2$ uses normalized values without restoring the physical target offset. The solver-gap diagnostics report physical units after applying the recorded target denormalization scale. Figure 1's nearest-reference panel is imported from the parent project's saved evaluation JSON for its existing 2,500-scenario prior-test split; the reserved fresh-test pool is not accessed [E1, E6, E7, E11].

The secondary sensitivity objective retains only MUSCL-HR and Boussinesq. The pair adapter filters the pooled rows, remaps the retained reference IDs locally, and samples 21 rows per reference in a batch of 42. The setup diagnostic checked the roster, matched physical inputs, and four balanced batches before the four-epoch pilot [E6].

### 3.2 Models and training protocol

The model is a two-dimensional Fourier neural operator with width 48, six Fourier blocks, modes 14 by 14, padding 6, and grid features. The anonymous model receives only the physical inputs. The conditioned model receives the requested reference identity. Shared-trunk/reference-head and independent controls use the same target roster and training schedule [E1].

Gate A uses seeds 18, 36, and 67 with the recorded early-stopping and checkpoint rules. We report the epoch and validation metrics saved inside each selected `best.pt` checkpoint, which reflects the trainer's configured `min_delta` selection rule; we do not select the absolute minimum from the full history. The primary optimizer comparisons use the parent-compatible row sampler, 476 train batches per epoch, four epochs, batch size 63, and 21 rows per reference. The pair baseline uses 476 batches per epoch with the 42-row pair batch [E2, E7].

### 3.3 Metrics, uncertainty, and cost

For each retained reference $r$, we report normalized-target RMSE, MAE, and relative $L_2$ when the source artifact provides them. We also report the complete per-reference normalized-target relative-$L_2$ vector, its arithmetic mean when available, and the worst-reference value. We do not convert relative $L_2$ to physical space because that requires restoring the target offset as well as scale. Paired seed summaries use two-sided Student-$t$ intervals over the observed training seeds. These intervals describe seed-to-seed variation; they do not quantify split uncertainty or establish equivalence.

Optimizer cost is recorded as optimizer steps, forward passes, backward passes, and training wall time from the saved histories. The proposal blend and post-Adam alignment reconstruct reference-specific AdamW proposals; the gated-gradient comparator changes the applied gradient before AdamW. The corrected finite-step screen evaluates candidate parameters at the proposed finite step. The loss-only robust control is a short ten-batch exploratory pilot, so it is not treated as a matched full-budget confirmation [E3, E4, E5, E8, E9].

### 3.4 Mechanism gate and claim boundary

The reference-conditional trust-region rule was evaluated only on five fixed conflicting anisotropic quadratic objectives. The predeclared gate required at least four of five seed-level worst-objective improvements with no regression. The candidate remained finite but improved only two seeds and regressed on three [E10]. It was not integrated into the tsunami training engine.

## 4. Results

### 4.1 Reference geometry

The current validation sample in Figure 1 shows nonzero physical solver-to-solver target gaps. In the full 1,000-scenario validation diagnostic, the MUSCL-HR/Boussinesq target-gap RMSE is 0.002989 m; the corresponding train value is 0.003034 m [E6]. In the deterministic 512-scenario validation sample, the Hydrostatic/Boussinesq gap has the largest median among the three pairings. The separate nearest-reference panel imports the parent project's `primary_equal_updates.json`: for its prior test split of 2,500 scenarios per seed, the anonymous model's assignment frequencies averaged over seeds 18, 36, and 67 are 55.32% Hydrostatic, 32.89% MUSCL-HR, and 11.79% Boussinesq [E11]. This prior-test summary is contextual evidence from the parent project, not a result on the reserved fresh-test pool. It describes compromise-output geometry, not row imbalance: the current parent-compatible row sampler allocates equal solver rows [E2].

### 4.2 Anonymous and conditioned model contract

Reading the selected checkpoints gives mean global normalized-target validation relative $L_2$ values of 0.298644 for the anonymous model, 0.250376 for the conditioned model, 0.253579 for independent models, and 0.254493 for the shared-trunk/reference-head control. The corresponding mean worst-reference values are 0.324788, 0.261923, 0.268770, and 0.267602 [E1]. The paired conditioned-minus-anonymous global difference is −0.04827 (95% interval [−0.05563, −0.04090]). By comparison, conditioned-minus-independent is −0.00320 ([−0.00783, 0.00142]) and conditioned-minus-shared is −0.00412 ([−0.01303, 0.00479]); both intervals include zero. These are descriptive seed comparisons, not equivalence tests [E1]. Figure 2 retains the complete per-reference error vector rather than reducing the contract to one scalar.

### 4.3 Optimizer quality and cost

The parent-row equal-AdamW baseline has mean-reference normalized-target relative $L_2$ 0.313865 and worst-reference normalized-target relative $L_2$ 0.342569 across seeds 18, 36, and 67, with 1,904 backward passes per seed [E2]. The Adam-space proposal blend improves normalized-target worst-reference relative $L_2$ on two of three seeds; its mean paired change is −0.000960 with interval [−0.00400, 0.00208]. It improves normalized-target mean-reference relative $L_2$ by −0.000902 with interval [−0.00356, 0.00175]. The candidate uses 5,712 rather than 1,904 backward passes per seed, so this remains an exploratory comparator [E4].

Post-Adam alignment has a paired normalized-target worst-reference relative-$L_2$ change of −0.000516 with interval [−0.00188, 0.000845] and the same threefold backward-pass cost [E3]. The corrected gated-gradient screen changes normalized-target worst-reference relative $L_2$ by +0.000348 on average, with interval [−0.00360, 0.00430], and also uses three times as many backward passes [E5]. The corrected finite-step screen improves the baseline on all three short-screen seeds, but its mean paired normalized-target worst-reference relative-$L_2$ change is −0.002481 with interval [−0.00604, 0.00108]; it beats the first-order blend on only one seed and uses five times as many forward passes in that screen [E8].

The preregistered proposal-blend replication is reported separately from these exploratory comparisons. It improved normalized-target worst-reference relative $L_2$ on all three seeds (31,415; 271,828; and 65,537), with a mean paired change of −0.001819 and interval [−0.004201, 0.000563]. It used 5,712 backward passes versus 1,904 for the matched baseline, while both used 1,904 forward passes. The interval includes zero, so the consistent direction across these three seeds does not establish a confirmed gain [E12]. The short loss-only robust pilot regressed by +0.003707 in normalized-target worst-reference relative $L_2$ on seed 18 against its matched equal-scalarization ($\alpha=1$) baseline [E9]. Figure 3 shows the exploratory comparators, preregistered replication, and one-seed robust control with their different evidence scopes.

### 4.4 Pair sensitivity and trust-region failure boundary

The four-epoch MUSCL-HR/Boussinesq pair baseline has mean pair normalized-target relative $L_2$ 0.339114 and worst-reference normalized-target relative $L_2$ 0.343517 across the three seeds. Boussinesq is the worst retained reference for seeds 18, 36, and 67 [E7]. Removing Hydrostatic therefore changes the objective geometry but does not remove a difficult retained reference. Figure 4 keeps this sensitivity result separate from the primary three-reference benchmark.

The trust-region candidate's five synthetic worst-loss improvements are +0.000447, −0.000466, +0.000362, −0.000943, and −0.001694 for seeds 18, 36, 67, 1729, and 2718. All trajectories are finite, but the required 4/5 improvement gate fails at 2/5 improvements and 3/5 regressions [E10]. The rule is therefore excluded from the real benchmark and is not a pair optimizer result.

## 5. Limitations and conclusion

This is one tsunami surrogate benchmark with three numerical references, a finite seed set, and new training/optimizer analyses on train and validation data. Numerical-reference disagreement is not physical truth, and lower error to one reference does not establish solver superiority. Validation RMSE, MAE, and relative $L_2$ remain in normalized target coordinates; physical relative $L_2$ was not reconstructed. The descriptive seed intervals do not measure scenario-level or split-level uncertainty. The nearest-reference frequencies are imported from the parent project's saved prior-test summary, not recomputed here, and are separate from the reserved fresh-test pool. Independent seed 67's model artifact completed at epoch 148; a later resume attempt ended with `KeyboardInterrupt` without writing a later checkpoint or history epoch. The aggregate records both the completed artifact status and the interrupted latest-attempt status [E1, E14]. The fresh-test pool remains closed.

Within these limits, the added result beyond the parent study is the update-rule audit and its compute-accounted independent-seed replication. The results do not yet establish a reliable worst-reference advantage for the tested rules at the declared budget; an interval crossing zero is not evidence of equivalence or proof that optimization cannot help. CAGrad, PCGrad, ConFIG, MAdam, and GUA have not been directly benchmarked here. The four-epoch comparisons describe a bounded training budget, not terminal convergence, and equal optimizer-step counts do not mean equal computational cost. The pair baseline does not show that removing Hydrostatic rescues or defeats an optimizer, because no pair optimizer was run. The defensible course claim is a reproducible application study; a broader conference comparison still needs the published-baseline evidence specified separately.

## Figures

1. [`figure_1_benchmark_geometry.png`](figures/figure_1_benchmark_geometry.png) / [`figure_1_benchmark_geometry.svg`](figures/figure_1_benchmark_geometry.svg): benchmark and reference geometry.
2. [`figure_2_model_contract.png`](figures/figure_2_model_contract.png) / [`figure_2_model_contract.svg`](figures/figure_2_model_contract.svg): anonymous, conditioned, sharing, and independent controls.
3. [`figure_3_optimizer_quality_cost.png`](figures/figure_3_optimizer_quality_cost.png) / [`figure_3_optimizer_quality_cost.svg`](figures/figure_3_optimizer_quality_cost.svg): exploratory and preregistered optimizer quality versus matched update cost, with the one-seed robust-loss comparison shown separately.
4. [`figure_4_pair_sensitivity_trust_region.png`](figures/figure_4_pair_sensitivity_trust_region.png) / [`figure_4_pair_sensitivity_trust_region.svg`](figures/figure_4_pair_sensitivity_trust_region.svg): pair sensitivity and failed trust-region gate.

## Reproducibility

Run the analysis bundle from the repository root with:

```bash
.venv/bin/python scripts/build_paper_analysis.py
```

The command writes [`aggregate_results.json`](analysis/aggregate_results.json), [`aggregate_results.csv`](analysis/aggregate_results.csv), the evidence manifest, and the four figures. It does not train, upload, submit, or read the reserved fresh-test pool.

## References

Literature identifiers below are distinct from experiment evidence IDs `[E1]`–`[E14]`. Bibliographic records and targeted supporting passages were checked against primary sources on 2026-11-18; the source log records access limits and pending human verification. BibTeX entries are in [references.bib](references.bib), and source locators are in [LITERATURE_SOURCES.md](LITERATURE_SOURCES.md).

- **[P0]** Nguyen Tho Binh An, Le Minh Nhut Tan, and Tien-Dung Mai. *Reference-Aware Evaluation of Neural Surrogates for Shallow-Water Flows: A Controlled Multi-Reference Computational-Fluid Benchmark*. Local parent manuscript, inspected 2026-11-18. Publication status and public identifier are not established here; see the source log.
- **[R1]** Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, and Anima Anandkumar. *Fourier Neural Operator for Parametric Partial Differential Equations*. ICLR 2021. [Paper](https://arxiv.org/abs/2010.08895).
- **[R2]** Makoto Takamoto, Timothy Praditia, Raphael Leiteritz, Dan MacKinlay, Francesco Alesiani, Dirk Pflüger, and Mathias Niepert. *PDEBench: An Extensive Benchmark for Scientific Machine Learning*. NeurIPS 2022, Datasets and Benchmarks. [Paper](https://arxiv.org/abs/2210.07182).
- **[R3]** Benjamin Peherstorfer, Karen Willcox, and Max Gunzburger. *Survey of Multifidelity Methods in Uncertainty Propagation, Inference, and Optimization*. SIAM Review 60(3), 550–591, 2018. [Publisher](https://doi.org/10.1137/16M1082469).
- **[R4]** Tianhe Yu, Saurabh Kumar, Abhishek Gupta, Sergey Levine, Karol Hausman, and Chelsea Finn. *Gradient Surgery for Multi-Task Learning*. NeurIPS 2020. [Paper](https://arxiv.org/abs/2001.06782).
- **[R5]** Bo Liu, Xingchao Liu, Xiaojie Jin, Peter Stone, and Qiang Liu. *Conflict-Averse Gradient Descent for Multi-task Learning*. NeurIPS 2021. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html).
- **[R6]** Vitaly Kurin, Alessandro De Palma, Ilya Kostrikov, Shimon Whiteson, and M. Pawan Kumar. *In Defense of the Unitary Scalarization for Deep Multi-Task Learning*. NeurIPS 2022. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4f301ae934f396086bfefd1139039dbd-Abstract-Conference.html).
- **[R7]** Ilya Loshchilov and Frank Hutter. *Decoupled Weight Decay Regularization*. ICLR 2019. [Paper](https://arxiv.org/abs/1711.05101).
- **[R8]** Qiang Liu, Mengyu Chu, and Nils Thuerey. *ConFIG: Towards Conflict-free Training of Physics Informed Neural Networks*. ICLR 2025. [Paper](https://arxiv.org/abs/2408.11104).
- **[R9]** Fengbei Liu, Rachit Saluja, Sunwoo Kwak, Ruibo Wang, Ruining Deng, Heejong Kim, Johannes C. Paetzold, and Mert R. Sabuncu. *MAdam: Metric-Aware Multi-Objective Adam*. arXiv preprint, 2026; v2 checked. [Paper](https://arxiv.org/abs/2606.03904).
- **[R10]** Jing Xiao, Xinhai Chen, Qinglin Wang, Menghan Jia, Zhiquan Lai, Dongsheng Li, Jie Liu, and Tiejun Li. *Gradient–Update Mismatch: Rethinking Conflict-Free Training of Physics-Informed Neural Networks*. arXiv preprint, 2026; v1 checked. [Paper](https://arxiv.org/abs/2609.01558).
- **[R11]** Shiori Sagawa, Pang Wei Koh, Tatsunori B. Hashimoto, and Percy Liang. *Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization*. ICLR 2020. [Paper](https://arxiv.org/abs/1911.08731).
- **[R12]** Daniel Musekamp, Marimuthu Kalimuthu, David Holzmüller, Makoto Takamoto, and Mathias Niepert. *Active Learning for Neural PDE Solvers*. ICLR 2025. [Paper](https://arxiv.org/abs/2408.01536).

[P0]: ../../tsunami-surrogate/paper/main.tex
[R1]: https://arxiv.org/abs/2010.08895
[R2]: https://arxiv.org/abs/2210.07182
[R3]: https://doi.org/10.1137/16M1082469
[R4]: https://arxiv.org/abs/2001.06782
[R5]: https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html
[R6]: https://proceedings.neurips.cc/paper_files/paper/2022/hash/4f301ae934f396086bfefd1139039dbd-Abstract-Conference.html
[R7]: https://arxiv.org/abs/1711.05101
[R8]: https://arxiv.org/abs/2408.11104
[R9]: https://arxiv.org/abs/2606.03904
[R10]: https://arxiv.org/abs/2609.01558
[R11]: https://arxiv.org/abs/1911.08731
[R12]: https://arxiv.org/abs/2408.01536
