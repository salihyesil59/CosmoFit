# CosmoFit Examples

Every notebook here is **Colab-ready**: click a badge and
*Runtime → Run all*, no local setup — the first cell installs the
released package. They are also plain notebooks: `pip install
cosmofit` and run them anywhere.

New here? Start with
[`01-getting-started/quickstart.ipynb`](01-getting-started/quickstart.ipynb).

---

## YAML inputs (the 2.0 core)

The same analyses written as inputs for `cosmofit run`, the command
the 2.0 core runs from -- no Python needed. `cosmofit list` names every
theory, likelihood and sampler they can use, and `cosmofit doc NAME`
shows one.

| | |
|---|---|
| [`yaml/lcdm_bao_sn_bbn.yaml`](yaml/lcdm_bao_sn_bbn.yaml) | Flat ΛCDM from DESI DR2 + Pantheon+ + BBN, with the sound horizon computed: adaptive MCMC, getdist-format chains. |
| [`yaml/cpl_bao_sn_cmb.yaml`](yaml/cpl_bao_sn_cmb.yaml) | `w0`–`wa` dark energy against DESI DR2, DES-SN5YR and the Planck distance priors. |
| [`yaml/lcdm_fisher.yaml`](yaml/lcdm_fisher.yaml) | The ΛCDM fit by its Fisher matrix, in a few dozen evaluations, written as a covmat an MCMC can start from. |
| [`yaml/lcdm_post_sh0es.yaml`](yaml/lcdm_post_sh0es.yaml) | The ΛCDM chains reweighted by the SH0ES `H0`, without sampling again. |
| [`yaml/cpl_vs_lcdm/`](yaml/cpl_vs_lcdm/) | ΛCDM and CPL against the full Planck 2018 likelihoods (through the `fastcmb` emulator), DESI DR2, cosmic chronometers and each of Pantheon+, Union3 and DES-SN5YR: six runs, the inputs of `cpl_vs_lcdm_full_cmb.ipynb`; two more on the original DES-SN5YR release, `bestfit.py` (with a CAMB check) and `evidence.py` (nested sampling). |

A `Fitter` from the notebooks becomes such an input with
`fit.to_info()`.

---

## 01 · Getting started

| | |
|---|---|
| [`quickstart.ipynb`](01-getting-started/quickstart.ipynb) | The shortest path from nothing to a real MCMC posterior: flat ΛCDM on CC + DESI, a couple of minutes end to end. |
| [`dataset_zoo.ipynb`](01-getting-started/dataset_zoo.ipynb) | All **21** datasets against one fixed fiducial cosmology — including the three that ship a likelihood *surface* rather than a mean, and the sixteen pairs that must not be combined. |
| [`cmb_from_scratch.ipynb`](01-getting-started/cmb_from_scratch.ipynb) | The CMB **computed** rather than compressed: 613 TT/TE/EE bandpowers against a CAMB spectrum. What it costs (three orders of magnitude), the `tau`–amplitude degeneracy that makes a low-ℓ prior compulsory, and a fit that reproduces Planck 2018 inside 0.7σ — with Fisher error bars in a minute instead of an MCMC in days. |

## 02 · Models

| | |
|---|---|
| [`model_zoo_comparison.ipynb`](02-models/model_zoo_comparison.ipynb) | Six background-expansion models (ΛCDM, wCDM, CPL, JBP, BA, GCG) fit to the same data and compared with AIC/BIC. |
| [`modified_gravity_growth.ipynb`](02-models/modified_gravity_growth.ipynb) | f(Q) / f(R,T) / f(R) end to end: background `E(z)`, `mu(a,k)`, `fσ8`/`S8`, and `f_R0` going from unconstrained to constrained once growth data enter. |
| [`holographic_family.ipynb`](02-models/holographic_family.ipynb) | HDE, ADE and RDE — three models from one idea, differing only in what sets the horizon scale. Two have no closed-form `E(z)`. Includes ADE's *derived* `Omega_m` and a comparison against published constraints. |

## 03 · Building your own model

| | |
|---|---|
| [`custom_models.ipynb`](03-building-models/custom_models.ipynb) | Three routes to a model that isn't in the library: an `E(z)` **string**, an `E(z)` **function**, or a `Cosmology` subclass. Plus `mu(a,k)` for modified gravity. |
| [`models_from_an_action.ipynb`](03-building-models/models_from_an_action.ipynb) | Skip deriving `E(z)` by hand: give an **action** and let `cosmofit.theory` do the variational calculus. Rederives ΛCDM and f(Q) exactly, fits a new f(T) model, and shows the three things it refuses to approximate. |
| [`scalar_field_models.ipynb`](03-building-models/scalar_field_models.ipynb) | Quintessence, k-essence and **scalar-tensor gravity** from the action, where the history must be **integrated**. Validated against both Copeland–Liddle–Wands attractors; explains why the field's initial conditions go early rather than today, and why a field coupled to curvature changes the growth of structure as well as the expansion. |

## 04 · Inference

| | |
|---|---|
| [`evidence_and_model_selection.ipynb`](04-inference/evidence_and_model_selection.ipynb) | AIC/BIC, the likelihood-ratio test, and Bayesian evidence by nested sampling — what each assumes, where they disagree, and why a Bayes factor must be quoted with its prior. |
| [`profile_likelihood_and_fisher.ipynb`](04-inference/profile_likelihood_and_fisher.ipynb) | Three ways to get an error bar. Fisher against MCMC, profile against marginal, and why a parameter on a boundary breaks the usual Δχ² reading. |
| [`tension_statistics.ipynb`](04-inference/tension_statistics.ipynb) | "They disagree at 4σ" needs a definition. Four of them: Gaussian, sample-based, N-dimensional, and suspiciousness — which divides the prior dependence out. |

## 05 · Case studies

Longer analyses, each posing a real research question.

| | |
|---|---|
| [`cpl_mcmc_analysis.ipynb`](05-case-studies/cpl_mcmc_analysis.ipynb) | The deep dive: CPL on CC + DESI + Pantheon+, convergence diagnostics, every `fit.plots` figure, model comparison, an independent Planck cross-check. |
| [`cpl_mcmc_tfd42.ipynb`](05-case-studies/cpl_mcmc_tfd42.ipynb) | Publication-scale variant: all four datasets *jointly* (Planck included, making `rd`/`Omega_b` constrainable), a much longer chain, multi-core MCMC. |
| [`lscdm_mcmc.ipynb`](05-case-studies/lscdm_mcmc.ipynb) | Does Akarsu et al.'s **ΛsCDM** — a cosmological constant that switches sign at z† — still relieve the H₀ tension against 2024–2025 data? Includes the profile likelihood over z† that locates the answer. |
| [`s8_tension_cmb.ipynb`](05-case-studies/s8_tension_cmb.ipynb) | The **S₈ tension from the CMB side**: the full Planck 2018 spectrum computed from scratch, σ₈ *derived* rather than fitted, confronted with KiDS-1000 and DES Y3. |
| [`dark_energy_evidence_audit.ipynb`](05-case-studies/dark_energy_evidence_audit.ipynb) | **How much of the dark-energy evidence is a choice?** The same comparison across 20 combinations of BAO set, supernova compilation, and whether `r_d` is computed or fitted. |
| [`cpl_vs_lcdm_full_cmb.ipynb`](05-case-studies/cpl_vs_lcdm_full_cmb.ipynb) | **CPL against ΛCDM with the CMB computed, not compressed**: all six ΛCDM parameters sampled against Planck TT/TE/EE + lowE + lensing, DESI DR2 and chronometers, with each of three SN compilations. AIC, BIC, the likelihood-ratio test and the Bayes factor (Savage–Dickey and nested sampling), the best fits rechecked with CAMB, DES-SN5YR's original release against Dovekie, which data carry the signal, `w(z)`, `q(z)` and BAO/SN residuals, and the `fastcmb` emulator checked against CAMB. |

[`cpl_mcmc_tfd42.py`](05-case-studies/cpl_mcmc_tfd42.py) is a plain-script
version of the CPL analysis — run it with
`python examples/05-case-studies/cpl_mcmc_tfd42.py` for the full-length run
(`n_processes` gets its proper speedup as a script). Figures go to
`05-case-studies/cpl_mcmc_tfd42_figures/`, chains to
`..._chains/`, and both are reused on a re-run.

---

## Optional extras

Most notebooks need only the base install. Four need an extra, and say so
in their setup cell:

| extra | needed by | for |
|---|---|---|
| `theory` | `models_from_an_action`, `scalar_field_models` | `sympy`, for deriving Friedmann equations |
| `evidence` | `evidence_and_model_selection`, `tension_statistics` | `dynesty`, for nested sampling |
| `cmb` | `cmb_from_scratch`, `dataset_zoo`, `s8_tension_cmb` | `camb`, for the from-scratch CMB spectrum |
| `fast` | `cpl_vs_lcdm_full_cmb` | `camb` with the `fastcmb` emulator in front of it (plus `getdist`, installed separately) |

```bash
pip install "cosmofit[theory,evidence,cmb]"
```

Each notebook's first cell installs the extras it needs on its own,
so this is only for running them locally in one environment.
