# Source verification and contribution boundary

Checked by Codex on 2026-11-18. This is a targeted primary-source check, not an exhaustive novelty review or human-approved submission bibliography. Titles, author lists, identifiers, and the passages listed below were inspected. Human verification and final venue formatting remain pending. Existing reading notes were discovery aids, not the evidence used to certify their own claims.

## Retrieval record

- Queried exact titles for CAGrad, unitary scalarization, ConFIG, MAdam, gradient–update mismatch, AL4PDE, PDEBench, and the multifidelity survey; opened primary proceedings, arXiv records, and full text rather than relying on search snippets.
- The arXiv Atom API batch lookup timed out after 35 seconds with no response. Primary arXiv abstract/HTML pages and existing local author PDFs supplied the fallback. OpenReview forum pages returned a browser-verification challenge; AL4PDE's ICLR 2025 status was instead checked on the first page of its existing v2 PDF and the authors' repository. No challenge was bypassed.
- Existing full-text PDFs read locally: `references-note/papers/fno_2020.pdf`, `pcgrad_2020.pdf`, `cagrad_2021.pdf`, and `al4pde_2025.pdf`. Recent MAdam/GUA versions were checked online; older local notes are not assumed to describe the latest version.
- No raw test data, new simulations, training, or external manuscript upload was involved. Parent-manuscript comparison was local.

## Claim-to-source map

| ID / BibTeX key | Primary record and checked passage | Supported use and boundary |
|---|---|---|
| P0 / `parentTsunamiManuscript` | Local parent `paper/sections/introduction.tex`, contribution list; `abstract.tex`; `discussion.tex`, pooled-reference paragraph; `conclusion.tex` | Dataset, common-time construction, solver gaps, conditioning, and broad surrogate evaluation belong to the parent study. No publication identifier or published status is invented. |
| R1 / `li2021fno` | [arXiv record](https://arxiv.org/abs/2010.08895), v3; existing PDF first page and architecture description | FNO architecture and operator-learning context; not our architectural contribution. |
| R2 / `takamoto2022pdebench` | [arXiv record](https://arxiv.org/abs/2210.07182), abstract and NeurIPS Datasets and Benchmarks comment | Shared PDE datasets, baseline models, and evaluation metrics; no claim that this project supplies a comparably broad benchmark. |
| R3 / `peherstorfer2018multifidelity` | [Publisher DOI](https://doi.org/10.1137/16M1082469); [author-hosted paper](https://kiwi.oden.utexas.edu/papers/multi-fidelity-survey-peherstorfer-willcox-gunzburger.pdf), p. 550 abstract | Multifidelity methods manage accuracy/cost across models; not proof of a fidelity ordering among our three references. |
| R4 / `yu2020pcgrad` | [Full text v4](https://arxiv.org/html/2001.06782v4), §2.3 and Algorithm 1; arXiv author/venue record | Pairwise gradient projection. Our inverse-norm/gated rule is not PCGrad. |
| R5 / `liu2021cagrad` | [NeurIPS record](https://proceedings.neurips.cc/paper_files/paper/2021/hash/9d27fdf2477ffbff837d73ef7ae23db9-Abstract.html); [full text v2](https://arxiv.org/html/2110.14048v2), §3.1, Eq. (3), Algorithm 1 and §3.2 | Average direction constrained by worst local improvement. Its theoretical assumptions must not be extended to an unexamined AdamW composition. |
| R6 / `kurin2022unitary` | [NeurIPS record](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4f301ae934f396086bfefd1139039dbd-Abstract-Conference.html); [published PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/4f301ae934f396086bfefd1139039dbd-Paper-Conference.pdf), abstract, §§4–6 | Motivation for a strong equal-scalarization control and overhead reporting; not a theorem that complex optimizers never help. The published PDF uses M. Pawan Kumar; the proceedings landing page has a different name form. The bibliography follows the PDF. |
| R7 / `loshchilov2019adamw` | [arXiv record](https://arxiv.org/abs/1711.05101), abstract and ICLR 2019 comment | Decoupled weight decay. Adam and AdamW compositions must be distinguished. |
| R8 / `liu2025config` | [arXiv record](https://arxiv.org/abs/2408.11104), ICLR 2025 status; [full text v3](https://arxiv.org/html/2408.11104v3), §§3.1, 3.3, 4.1–4.2 | Conflict-free construction and momentum variant. PINN losses differ from our reference-conditioned supervision. |
| R9 / `liu2026madam` | [arXiv record](https://arxiv.org/abs/2606.03904), v2 revised 2026-10-06; [full text](https://arxiv.org/html/2606.03904v2), §§3.2–3.5 and Algorithm 1; [authors' implementation](https://github.com/lfb-1/MAdam) linked by paper | Metric-aware coupling of a specified MOO reconciler and Adam. Preprint; no peer-reviewed venue verified here. Implementation revision and complex-parameter compatibility remain unchecked. |
| R10 / `xiao2026gua` | [arXiv record](https://arxiv.org/abs/2609.01558), v1; [full text](https://arxiv.org/html/2609.01558v1), §§3.2–3.4 and §5 limitations; [authors' implementation](https://github.com/JingXiao10/GUA) | Update-level projection and state alignment are prior art. Preprint; our bounded correction is not its reproduction. |
| R11 / `sagawa2020groupdro` | [arXiv record](https://arxiv.org/abs/1911.08731), v2; [full text](https://arxiv.org/html/1911.08731v2), §§2, 3, 5; [authors' repository](https://github.com/kohpangwei/group_DRO) | Worst-group training and generalization depend on more than fitting the maximum loss; our smooth control is not an exact implementation. |
| R12 / `musekamp2025al4pde` | [arXiv record](https://arxiv.org/abs/2408.01536), v2; [full text](https://arxiv.org/html/2408.01536v2), §4.1 and Figure 1; existing PDF first page; [authors' repository](https://github.com/dmusekamp/al4pde) | Acquisition and solver-query budget, not parameter-update replacement. Cite ICLR 2025 rather than only the earlier workshop record. |

The canonical machine-readable experiment manifest remains `analysis/evidence_manifest.json`; this log supplies literature support rather than changing experiment evidence IDs or numerical outputs.

## Tooling provenance

The scientific-writing and paper-lookup workflows from Scientific Agent Skills were used for this revision. This tooling is not evidence for a tsunami or optimizer claim. Its verified software/workflow reference is Timothy Kassis, Vinayak Agarwal, Yuhuan He, Darshil Patel, and Aubrey M. Brueckner, *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*, arXiv:2609.00065, 2026 ([record](https://arxiv.org/abs/2609.00065), v2 checked; [DOI](https://doi.org/10.48550/arXiv.2609.00065)). A BibTeX entry is provided for a future tools/disclosure section; the final author disclosure remains for the human authors to approve.
