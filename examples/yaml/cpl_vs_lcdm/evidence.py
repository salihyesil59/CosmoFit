"""
Bayesian evidence of the cpl_vs_lcdm runs, by nested sampling (dynesty).

For each name (a YAML file in this folder) the run is repeated with the
``nested`` sampler in place of ``mcmc``, and ``ln Z`` is written to
``chains/cpl_vs_lcdm/nested/<name>.evidence.yaml``, where the
cpl_vs_lcdm_full_cmb notebook reads it. Run from the repository root:

    python examples/yaml/cpl_vs_lcdm/evidence.py lcdm_pantheonplus cpl_pantheonplus ...

Options: ``--nlive N`` (default 500) and ``--dlogz X`` (default 0.1).

Priors
------
The evidence depends on the prior volume, so the priors are part of the
result. Two kinds are treated differently:

* ``w0`` and ``wa`` keep the runs' flat priors, w0 in [-3, 1] and
  wa in [-3, 2], as in DESI DR2. These are the priors the Bayes factor
  is a statement about: widening them lowers ln Z(CPL) by the log of
  the widening, with the fit unchanged.
* The six parameters both models share get one common box,
  ``SHARED`` below, far narrower than the MCMC runs' "wide, flat"
  priors (which nested sampling would spend most of its time crossing)
  but about 10 posterior widths or more on each side of every one of
  the six posteriors. The exception is tau's lower edge, 0.01, ~6
  widths below the posteriors: it is the MCMC runs' own prior there. A parameter that is shared, equally constrained in
  both models and well inside its box contributes the same Occam factor
  to both evidences, so the box cancels from the Bayes factor; it only
  has to be the same for the two models and wide enough not to cut
  either posterior. The notebook checks the second condition.

The emulator's training points are copied from the MCMC runs'
(``emu_lcdm``, ``emu_cpl``) into ``nested/`` once, so these runs start
from what the chains learned, and the points the nested runs add (most
of them far out in the prior box) stay out of the MCMC runs' set.

Cost: nested sampling evaluates the likelihood far from the posterior
too, where the emulator is unsure and calls CAMB. Expect several times
the cost of an MCMC run; start with ``--nlive 250`` to see how long one
takes. The error on ln Z goes roughly as sqrt(information / nlive).
"""

import shutil
import sys
import warnings
from pathlib import Path

from cosmofit.core import load_info, run

HERE = Path(__file__).resolve().parent

#: One prior box for the parameters both models share, the same for
#: LCDM and CPL and for every SN set. Posteriors of the six MCMC runs
#: (mean +- sd): omega_b 0.0225 +- 0.00013, omega_cdm 0.118-0.119 +-
#: 0.0009, H0 66.1-68.4 +- 0.3-0.9, tau 0.054-0.060 +- 0.007,
#: ln1e10As 3.04-3.05 +- 0.014, n_s 0.967-0.971 +- 0.0036.
SHARED = {
    "omega_b": (0.0210, 0.0240),
    "omega_cdm": (0.108, 0.130),
    "H0": (58.0, 76.0),
    "tau_reio": (0.01, 0.13),
    "ln1e10As": (2.90, 3.20),
    "n_s": (0.93, 1.01),
}


def nested_info(name, nlive=500, dlogz=0.1):
    """The run ``name`` as a nested-sampling run, with the priors above."""
    info = load_info(str(HERE / f"{name}.yaml"))
    for param, (lo, hi) in SHARED.items():
        info["params"][param]["prior"] = {"min": lo, "max": hi}
    # w0, wa and the Gaussian A_planck prior are kept as they are.

    out_dir = Path(info["output"]).parent / "nested"
    emu = Path(info["theory"]["fastcmb"]["training_file"])        # chains/cpl_vs_lcdm/emu_cpl/cpl
    emu_nested = out_dir / emu.parent.name / emu.name
    info["theory"]["fastcmb"]["training_file"] = str(emu_nested)

    info["sampler"] = {"nested": {"nlive": nlive, "dlogz": dlogz}}
    info["output"] = str(out_dir / name)
    return info, emu.parent, emu_nested.parent


def evidence(name, nlive=500, dlogz=0.1):
    info, emu_from, emu_to = nested_info(name, nlive, dlogz)
    if not emu_to.exists() and emu_from.exists():
        shutil.copytree(emu_from, emu_to)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, sampler = run(info)
    p = sampler.products()
    print(f"{name}: ln Z = {p['log_evidence']:.2f} +- {p['log_evidence_error']:.2f} "
          f"(information {p['information']:.1f} nats, {p['n_evaluations']} evaluations)", flush=True)


if __name__ == "__main__":
    args, options = [], {"nlive": 500, "dlogz": 0.1}
    it = iter(sys.argv[1:])
    for a in it:
        if a in ("--nlive", "--dlogz"):
            options[a[2:]] = type(options[a[2:]])(next(it))
        else:
            args.append(a)
    for name in args:
        evidence(name, **options)
