"""
Which DES-SN5YR release is bundled, and that the citation says so.

The files are the DES-Dovekie recalibration (Popovic et al. 2026),
byte-identical to ``4_DISTANCES_COVMAT/DES-Dovekie_HD.csv`` in
des-science/DES-SN5YR -- 1820 supernovae. Every citation in the
library named the original 2024 release instead (1829 supernovae,
different distances to the same objects, a different w0-wa result).
Nothing in the data was wrong; what a fit with it should be quoted
against was.
"""

from __future__ import annotations

import numpy as np
import pytest

from cosmofit.data.loader import dataset_reference, load_des_sn5yr


def test_bundled_sample_is_the_dovekie_one():

    data = load_des_sn5yr()

    assert data.size == 1820
    assert data.covariance.shape == (1820, 1820)

    # 1623 DES supernovae and 197 low-z anchors, from the IDSURVEY
    # column; checked through the redshift range the two cover.
    assert np.min(data.z_hd) > 0.025
    assert np.max(data.z_hd) < 1.15


def test_citation_names_the_release_that_is_bundled():

    reference = dataset_reference("des_sn5yr")

    assert "2511.07517" in reference
    assert "Dovekie" in reference


def test_the_original_release_is_bundled_too():
    """
    ``des-sn5yr-2024``: the original release (DES Collaboration 2024),
    the "DESY5" sample the DESI DR2 paper used. 1829 SNe, and a
    systematics-only covariance with MUERR_FINAL added on its diagonal.
    """

    data = load_des_sn5yr(version="des-sn5yr-2024")

    assert data.size == 1829
    assert data.covariance.shape == (1829, 1829)

    assert data.covariance.is_positive_definite
    cov = data.covariance.matrix
    assert np.allclose(cov, cov.T)
    # The statistical errors are on the diagonal: it is at least MUERR_FINAL^2.
    assert np.all(np.diag(cov) >= data.mu_err ** 2)

    reference = dataset_reference("des_sn5yr", "des-sn5yr-2024")
    assert "2401.02929" in reference


def test_the_two_releases_give_their_own_omega_m():
    """
    SNe alone, flat LCDM, offset marginalized: the original release
    gives Omega_m = 0.352 +- 0.017 (DES Collaboration 2024); Dovekie
    lower, about one standard deviation.
    """

    from cosmofit.core import get_model

    def best_omega_m(version):
        info = {
            "theory": {"background": {"parameterization": "physical"}},
            "likelihood": {"sn.des_sn5yr": {"version": version}},
            "params": {"omega_b": 0.0224, "omega_cdm": {"prior": {"min": 0.01, "max": 0.5}},
                       "H0": 70.0, "m_nu": 0.06},
        }
        model = get_model(info)
        grid = np.linspace(0.13, 0.16, 61)
        chi2 = [-2 * sum(model.logposterior({"omega_cdm": x}).loglikes.values()) for x in grid]
        return (grid[int(np.argmin(chi2))] + 0.0224 + 0.06 / 93.14) / 0.49

    original = best_omega_m("des-sn5yr-2024")
    dovekie = best_omega_m("des-sn5yr-dovekie")

    assert abs(original - 0.352) < 0.005
    assert 0.010 < original - dovekie < 0.035



def test_the_two_versions_and_the_default():
    """Dovekie is the default, and the first of exactly two versions."""

    from cosmofit.data.loader import available_versions

    assert available_versions("des_sn5yr") == ["des-sn5yr-dovekie", "des-sn5yr-2024"]
    assert np.array_equal(load_des_sn5yr().mu, load_des_sn5yr(version="des-sn5yr-dovekie").mu)


def test_the_name_of_the_default_up_to_2_4_still_loads_it():
    """
    ``des-sn5yr`` was the default's version name up to 2.4.0; an input
    that wrote it loads the same data, with a warning, not an error.
    """

    with pytest.warns(DeprecationWarning, match="des-sn5yr-dovekie"):
        data = load_des_sn5yr(version="des-sn5yr")

    assert np.array_equal(data.mu, load_des_sn5yr().mu)
