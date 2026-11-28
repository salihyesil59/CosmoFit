"""
Best fit (maximum likelihood) of finished runs, each started from its
chain's best point. Writes <output>.bestfit.json next to the chain, where
the cpl_vs_lcdm_full_cmb notebook reads it. Run from the repository root:

    python examples/yaml/cpl_vs_lcdm/bestfit.py lcdm_pantheonplus cpl_pantheonplus ...

The names are the YAML files' in this folder.

The minimum is found with the run's own theory, the fastcmb emulator.
Each best point is then evaluated once more with plain CAMB, no
emulator, and that chi2 is stored next to the emulated one as
``chi2_camb`` (total and per likelihood): the model comparison can then
be quoted on CAMB's numbers. ``--camb-only`` adds just that to the
existing .bestfit.json files, without minimizing again:

    python examples/yaml/cpl_vs_lcdm/bestfit.py --camb-only lcdm_pantheonplus ...
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from getdist import loadMCSamples

from cosmofit.core import get_model, load_info, run

HERE = Path(__file__).resolve().parent


def chain_best(prefix, names):
    s = loadMCSamples(str(prefix), settings={"ignore_rows": 0.3})
    chi2 = sum(s[p.name] for p in s.paramNames.names if p.name.startswith("chi2__"))
    i = int(np.argmin(chi2))
    return {n: float(s[n][i]) for n in names}, float(chi2[i])


def best_fit(name):
    info = load_info(str(HERE / f"{name}.yaml"))
    prefix = info.pop("output")
    sampled = [n for n, spec in info["params"].items() if isinstance(spec, dict) and "prior" in spec]
    start, chi2_chain = chain_best(prefix, sampled)
    for n in sampled:
        info["params"][n]["ref"] = {"dist": "norm", "loc": start[n], "scale": 1e-6}
    # Nelder-Mead: the emulated likelihood is smooth only to its tolerance,
    # too rough for finite-difference gradients.
    info["sampler"] = {"minimize": {"ignore_prior": True, "method": "Nelder-Mead", "max_evals": 15000}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, minimizer = run(info)
    out = minimizer.products()
    out["chi2_chain"] = chi2_chain
    out["k"] = len(sampled)
    out["chi2_camb"] = camb_chi2(name, out["point"])
    Path(f"{prefix}.bestfit.json").write_text(json.dumps(out, indent=1))
    print(f"{name}: chi2 chain {chi2_chain:.2f} -> minimum {out['chi2']['total']:.2f} "
          f"({out['n_evaluations']} evaluations); with CAMB {out['chi2_camb']['total']:.2f}", flush=True)


def camb_chi2(name, point):
    """chi2, total and per likelihood, at ``point`` with CAMB in place of the emulator."""
    info = load_info(str(HERE / f"{name}.yaml"))
    for key in ("sampler", "output"):
        info.pop(key)
    info["theory"].pop("fastcmb")
    info["theory"]["camb"] = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = get_model(info)
        result = model.logposterior({n: point[n] for n in model.parameters.sampled})
    parts = {k: -2.0 * float(v) for k, v in result.loglikes.items()}
    return {"total": sum(parts.values()), **parts}


def add_camb(name):
    """Add ``chi2_camb`` to an existing .bestfit.json, without minimizing again."""
    prefix = load_info(str(HERE / f"{name}.yaml"))["output"]
    path = Path(f"{prefix}.bestfit.json")
    out = json.loads(path.read_text())
    out["chi2_camb"] = camb_chi2(name, out["point"])
    path.write_text(json.dumps(out, indent=1))
    print(f"{name}: chi2 emulator {out['chi2']['total']:.3f}, CAMB {out['chi2_camb']['total']:.3f} "
          f"(difference {out['chi2_camb']['total'] - out['chi2']['total']:+.3f})", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    step = best_fit
    if args and args[0] == "--camb-only":
        step, args = add_camb, args[1:]
    for name in args:
        step(name)
