"""
Nested sampling with dynesty: the Bayesian evidence, and posterior
samples on the way.

The tool for comparisons a likelihood-ratio test cannot make --
``LsCDM`` against ``LCDM``, reached only as ``z_dagger -> infinity``,
or ``DGP``, which is not nested at all. Read :mod:`stats.evidence` on
prior sensitivity before quoting a Bayes factor: ``ln Z`` moves with
the prior's width, so every prior here enters the evidence, and a
comparison is only as meaningful as the priors are.

Every prior kind is supported, through its inverse CDF: the unit cube
is mapped parameter by parameter, so a Gaussian prior is a Gaussian
prior here too and not the box around it.

The dead points are written to ``.1.txt`` with their posterior weights
-- getdist reads unequal weights as they are -- and ``ln Z`` with its
error to ``.evidence.yaml``. A run cannot be resumed.

Screening
---------
A new live point only has to beat the lowest ``ln L`` among the live
points, ``L*``. With a theory that can answer approximately -- the
``fastcmb`` theory, from its emulator, where CAMB would otherwise run --
each proposal is first evaluated with approximate answers allowed, and
rejected if its ``ln L``, raised by the margin of the
:mod:`~cosmofit.samplers.mcmc` screening, ``screen_margin * e *
(1 + sqrt(2 g))``, is still below ``L*`` (``e`` the predicted ``ln L``
error, ``g`` how far the point is below the best ``ln L`` found). A
rejected proposal enters nothing but the count of calls; every point
kept is evaluated exactly, so ``ln Z`` is unchanged. It matters most
early on, where the live points are far out in the prior and the
emulator, unsure there, would run CAMB for nearly every proposal.

``run(info, callback=f)`` calls ``f`` after every iteration with the
iteration, the calls, ``ln Z`` so far, the estimated remaining
``delta_logz`` and the stopping ``dlogz``.
"""

from __future__ import annotations

import math

import numpy as np

from .base import Sampler


__all__ = ["Nested"]


#: What a point with no prediction scores. dynesty needs a finite
#: value everywhere inside the prior; this is far below any reachable
#: likelihood, so it changes no result and only keeps the sampler able
#: to move.
_FLOOR = -1.0e300


class Nested(Sampler):
    """
    Options
    -------
    nlive : int
        Live points; the evidence error goes roughly as
        ``sqrt(information / nlive)``. Default 500.
    dlogz : float
        Stop once the estimated remaining evidence is below this.
        Default 0.05.
    bound, sample : str
        dynesty's bounding and sampling methods. Defaults ``"multi"``
        and ``"auto"``.
    max_calls : int, optional
        Likelihood evaluations before stopping.
    screen : bool
        Screen proposals with the approximate answers of the theories
        that give them (see above). Default True.
    screen_margin : float
        Predicted errors the screening allows for. Default 3.
    """

    defaults = {
        "nlive": 500,
        "dlogz": 0.05,
        "bound": "multi",
        "sample": "auto",
        "max_calls": None,
        "screen": True,
        "screen_margin": 3.0,
    }

    def initialize(self) -> None:

        self._set_columns()

        if self.d == 0:
            raise ValueError("Nested sampling needs at least one sampled parameter.")

        self.priors = [self.model.parameters.specs[n].prior for n in self.names]
        self.results = None

        #: Theories that answer approximately while screening.
        self.screeners = [
            t for t in self.model.theories.values() if hasattr(t, "approximate_error")
        ] if self.options["screen"] else []
        #: Proposals screened out, and screened in (then exact).
        self.n_screened = 0
        self.n_screened_in = 0
        #: Best exact ln L so far, for the screening margin.
        self._best = -math.inf
        #: The dynesty sampler, once its live points are drawn.
        self._sampler = None

    # ---------------------------------------------------------

    def _transform(self, unit):
        return np.array([p.ppf(u) for p, u in zip(self.priors, unit)])

    def _threshold(self) -> float | None:
        """``L*``, the ln L a proposal must beat; ``None`` while the live points are drawn."""

        live = None if self._sampler is None else getattr(self._sampler, "live_logl", None)

        return None if live is None or len(live) == 0 else float(np.min(live))

    def _screened_out(self, params: dict, threshold: float) -> bool:
        """Whether the approximate answers put ``params`` clearly below ``threshold``."""

        for theory in self.screeners:
            theory.screening = True
        try:
            result = self.model.logposterior(params, want_derived=False)
        finally:
            for theory in self.screeners:
                theory.screening = False

        errors = [t.approximate_error for t in self.screeners if t.approximate_error is not None]

        if not errors:
            return False

        if result.rejected is None and math.isfinite(result.loglike):
            gap = max(0.0, self._best - result.loglike)
            margin = self.options["screen_margin"] * max(errors) * (1.0 + math.sqrt(2.0 * gap))
            bound = result.loglike + margin
        else:
            bound = -math.inf

        if bound < threshold:
            self.n_screened += 1
            return True

        self.n_screened_in += 1
        return False

    def _loglike(self, x):

        params = dict(zip(self.names, x))

        threshold = self._threshold() if self.screeners else None

        if threshold is not None and self._screened_out(params, threshold):
            # Below L*: dynesty discards it, and only counts the call.
            return _FLOOR, np.full(len(self.columns), np.nan)

        result = self.model.logposterior(params, want_derived=self.want_derived)

        value = result.loglike if result.rejected is None else -math.inf

        if math.isfinite(value):
            self._best = max(self._best, value)

        return (
            value if math.isfinite(value) else _FLOOR,
            self._columns_of(x, result),
        )

    def run(self) -> None:

        try:
            from dynesty import NestedSampler
        except ImportError as error:  # pragma: no cover
            raise ImportError(
                'Nested sampling needs dynesty: pip install "cosmofit[evidence]".'
            ) from error

        self._prepare_output()

        sampler = NestedSampler(
            self._loglike, self._transform, self.d,
            nlive=int(self.options["nlive"]),
            bound=self.options["bound"],
            sample=self.options["sample"],
            rstate=self.rng,
            blob=True,
        )

        # The live points are drawn; from here proposals face L*.
        self._sampler = sampler

        dlogz = float(self.options["dlogz"])

        def progress(itresult, niter, ncall, add_live_it=None, **_):
            self.callback({
                "iteration": int(niter),
                "calls": int(ncall),
                "log_evidence": float(itresult.logz),
                "delta_logz": float(itresult.delta_logz),
                "dlogz": dlogz,
                "adding_live": add_live_it is not None,
                "screened": (self.n_screened, self.n_screened_in),
            })

        sampler.run_nested(
            dlogz=dlogz,
            maxcall=self.options["max_calls"],
            print_progress=self.callback is not None,
            print_func=progress if self.callback is not None else None,
        )

        self._sampler = None

        self.results = sampler.results

        if self.output.enabled:

            products = self.products()

            self.output.write_updated(self.model, self.options)
            self.output.write_getdist_metadata(self.model, self.columns)

            chain = self.output.chain(1, self.columns)
            chain.create()
            chain.append(products["chains"][0])

            self.output.write_yaml(".evidence.yaml", {
                key: products[key] for key in (
                    "log_evidence", "log_evidence_error", "information",
                    "dimensionality", "nlive", "n_evaluations",
                )
            })

    # ---------------------------------------------------------

    def products(self) -> dict:
        """
        ``log_evidence`` and ``log_evidence_error``; the ``information``
        (prior-to-posterior KL divergence, nats) and the Bayesian model
        ``dimensionality`` ``2 Var[ln L]`` (Handley & Lemos 2019); the
        weighted ``samples``, their ``weights`` (largest 1) and the
        same as rows under ``chains`` with their ``columns``;
        ``nlive`` and ``n_evaluations``; the proposals ``screened`` out
        and in.
        """

        if self.results is None:
            raise RuntimeError("Call run() first.")

        r = self.results

        logwt = np.asarray(r.logwt, dtype=float)
        weights = np.exp(logwt - logwt.max())

        log_l = np.asarray(r.logl, dtype=float)

        # Points at the floor carry no weight; dropped before squaring,
        # where (1e300)^2 would overflow and inf * 0 give nan.
        keep = (weights > 0.0) & (log_l > _FLOOR / 10)

        w = weights[keep] / weights[keep].sum()
        mean = float(np.sum(w * log_l[keep]))
        dimensionality = float(2.0 * np.sum(w * (log_l[keep] - mean) ** 2))

        columns = np.array([blob for blob in r.blob])[keep]
        minuslogpost = -(log_l[keep] - columns[:, self.d + len(self.derived_names)])

        rows = np.column_stack([weights[keep], minuslogpost, columns])

        return {
            "log_evidence": float(r.logz[-1]),
            "log_evidence_error": float(r.logzerr[-1]),
            "information": float(r.information[-1]),
            "dimensionality": dimensionality,
            "samples": rows[:, 2: 2 + self.d],
            "weights": rows[:, 0],
            "chains": [rows],
            "columns": ["weight", "minuslogpost", *self.columns],
            "names": list(self.names),
            "nlive": int(self.options["nlive"]),
            "n_evaluations": int(np.sum(r.ncall)),
            "screened": (self.n_screened, self.n_screened_in),
        }
