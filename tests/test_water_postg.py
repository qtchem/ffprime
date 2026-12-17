"""Tests for XDM calculations on a water molecule."""

from pathlib import Path
import pytest
import numpy as np
from iodata import load_one
from gbasis.wrappers import from_iodata
from grid import GaussChebyshev, BeckeRTransform, MolGrid, BeckeWeights
from denspart.cache import ComputeCache
from denspart.mbis import MBISProModel
from denspart.vh import optimize_reduce_pro_model
from denspart.properties import safe_ratio
from gbasis.evals.density import *

from ffprime.nonbonding.vdw import XDMParameters
from ffprime.nonbonding.utils import compute_volumes

MOLDEN__FILE = Path(__file__).parent / "data" / "water.orca.molden.input"


@pytest.fixture(scope="module")
def ffprime_water():
    """XDMParameters computed with FFprime."""

    # Load the molecule corresponding 1-RDM and basis set
    mol = load_one(MOLDEN__FILE)
    coeffs, occs = mol.mo.coeffs, mol.mo.occs
    rdm = np.dot(coeffs * occs, coeffs.T)
    basis = from_iodata(mol)

    # Construct molecular grid
    oned = GaussChebyshev(npoints=100)
    rgrid = BeckeRTransform(0.0, R=1.5).transform_1d_grid(oned)
    grid = MolGrid.from_size(
        atnums=mol.atnums,
        atcoords=mol.atcoords,
        rgrid=rgrid,
        size=434,
        aim_weights=BeckeWeights(),
        store=True,
    )

    # Get Stockholder weights for XDM calculation
    dens = evaluate_density(rdm, basis, grid.points)
    mbis_model_init = MBISProModel.from_geometry(mol.atnums, mol.atcoords)
    mbis_model, localgrids = optimize_reduce_pro_model(
        mbis_model_init,
        grid,
        dens,
        1e-8,
        1000,
        1e-20,
        ComputeCache(),
    )
    pro = mbis_model.compute_density(grid, localgrids)
    stockholder_weights = []
    for iatom in range(mbis_model.natom):
        pro_atom = mbis_model.compute_proatom(iatom, grid.points)
        weight = safe_ratio(pro_atom, pro)
        stockholder_weights.append(weight)
    stockholder_weights = np.array(stockholder_weights)

    # Compute atomic volumes for XDM calculation
    unique_atnums = sorted(set((mol.atnums).tolist()))
    ref_atvolumes, atvolumes = compute_volumes(
        mol.atnums, unique_atnums, mbis_model, grid, dens, localgrids
    )

    # Create an XDMParameters instance for water
    xdm_test = XDMParameters(
        mol=mol,
        grid=grid,
        part_weights=stockholder_weights,
        atvolumes=atvolumes,
        ref_atvolumes=ref_atvolumes,
        higher_order_terms=True,
    )
    moments, c6s, c8s, c10s, a_eff, volume_ratios = xdm_test.xdm_parameters(
        mol=mol,
        grid=grid,
        part_weights=stockholder_weights,
        atvolumes=atvolumes,
        ref_atvolumes=ref_atvolumes,
        higher_order_terms=True,
    )

    return {
        "M1": moments[:, 0],
        "M2": moments[:, 1],
        "M3": moments[:, 2],
        "c6": c6s,
        "c8": c8s,
        "c10": c10s,
        "ref_atvolumes": ref_atvolumes,
        "atvolumes": atvolumes,
        "a_eff": a_eff,
    }


@pytest.fixture(scope="module")
def postg_water():
    """XDMParameters from PyXDM/PostG."""
    return {
        "c6": np.array(
            [21.05115567, 2.578600571, 2.832048538, 0.3192558388, 0.3510110849, 0.3859665997]
        ),
        "c8": np.array(
            [546.2885021, 50.04899698, 55.99827667, 4.108249511, 4.644545228, 5.247449294]
        ),
        "c10": np.array(
            [13779.45636, 1009.789031, 1156.672599, 66.56662258, 77.53266991, 90.1266692]
        ),
        "M1": np.array([6.4291878706, 0.71388001856, 0.77681399532]),
        "M2": np.array([55.613596185, 3.0621180895, 3.5204186535]),
        "M3": np.array([546.96781273, 23.420604202, 28.596484963]),
        "atvolumes": np.array([27.77429239, 1.6595269, 1.8437556174]),
        "ref_atvolumes": np.array([22.954305454, 8.3489695346, 8.3489695346]),
        "a_eff": np.array([6.5486204764, 0.89442435842, 0.99371690524]),
    }


class TestXDMExtras:
    def test_volumes(self, ffprime_water, postg_water):
        """Test atomic volumes."""
        np.testing.assert_allclose(
            ffprime_water["atvolumes"],
            postg_water["atvolumes"],
            rtol=1e-2,
            err_msg="Atomic volumes deviate from postg reference",
        )

    def test_ref_volumes(self, ffprime_water, postg_water):
        """Test reference atomic volumes."""
        np.testing.assert_allclose(
            ffprime_water["ref_atvolumes"],
            postg_water["ref_atvolumes"],
            rtol=1e-2,
            err_msg="Reference atomic volumes deviate from postg reference",
        )

    def test_atomic_pols(self, ffprime_water, postg_water):
        """Test atomic polarizabilities."""
        np.testing.assert_allclose(
            ffprime_water["a_eff"],
            postg_water["a_eff"],
            rtol=1e-2,
            err_msg="Atomic polarizabilities deviate from postg reference",
        )


class TestXDMMoments:
    def test_m1_moments(self, ffprime_water, postg_water):
        """Test first-order moments."""
        np.testing.assert_allclose(
            ffprime_water["M1"],
            postg_water["M1"],
            rtol=1e-2,
            err_msg="First-order moments deviate from postg reference",
        )

    def test_m2_moments(self, ffprime_water, postg_water):
        """Test second-order moments."""
        np.testing.assert_allclose(
            ffprime_water["M2"],
            postg_water["M2"],
            rtol=1e-2,
            err_msg="Second-order moments deviate from postg reference",
        )

    def test_m3_moments(self, ffprime_water, postg_water):
        """Test third-order moments."""
        np.testing.assert_allclose(
            ffprime_water["M3"],
            postg_water["M3"],
            rtol=1e-2,
            err_msg="Third-order moments deviate from postg reference",
        )


class TestXDMDispersionCoefficients:

    def test_c6_coefficients(self, ffprime_water, postg_water):
        """Test C6 coefficients."""
        np.testing.assert_allclose(
            ffprime_water["c6"],
            postg_water["c6"],
            rtol=1e-2,
            err_msg="C6 coefficients deviate from postg reference",
        )

    def test_c8_coefficients(self, ffprime_water, postg_water):
        """Test C8 coefficients."""
        np.testing.assert_allclose(
            ffprime_water["c8"],
            postg_water["c8"],
            rtol=1e-2,
            err_msg="C8 coefficients deviate from postg reference",
        )

    def test_c10_coefficients(self, ffprime_water, postg_water):
        """Test C10 coefficients."""
        np.testing.assert_allclose(
            ffprime_water["c10"],
            postg_water["c10"],
            rtol=1e-2,
            err_msg="C10 coefficients deviate from postg reference",
        )

    def test_c6_mol(self, ffprime_water, postg_water):
        """Test molecular C6 coefficient."""
        expected_c6_OO = postg_water["c6"][0]
        expected_c6_OH = postg_water["c6"][3]
        expected_c6_HH = postg_water["c6"][5]
        expected_c6_matrix = np.array(
            [
                [expected_c6_OO, expected_c6_OH, expected_c6_OH],
                [expected_c6_OH, expected_c6_HH, expected_c6_HH],
                [expected_c6_OH, expected_c6_HH, expected_c6_HH],
            ]
        )
        expected_c6_mol = expected_c6_matrix.sum()
        computed_c6_OO = ffprime_water["c6"][0]
        computed_c6_OH = ffprime_water["c6"][3]
        computed_c6_HH = ffprime_water["c6"][5]
        computed_c6_matrix = np.array(
            [
                [computed_c6_OO, computed_c6_OH, computed_c6_OH],
                [computed_c6_OH, computed_c6_HH, computed_c6_HH],
                [computed_c6_OH, computed_c6_HH, computed_c6_HH],
            ]
        )
        computed_c6_mol = computed_c6_matrix.sum()
        np.testing.assert_allclose(
            computed_c6_mol,
            expected_c6_mol,
            rtol=1e-2,
            err_msg="Molecular C6 coefficient deviates from postg reference",
        )

    def test_c8_mol(self, ffprime_water, postg_water):
        """Test molecular C8 coefficient."""
        expected_c8_OO = postg_water["c8"][0]
        expected_c8_OH = postg_water["c8"][3]
        expected_c8_HH = postg_water["c8"][5]
        expected_c8_matrix = np.array(
            [
                [expected_c8_OO, expected_c8_OH, expected_c8_OH],
                [expected_c8_OH, expected_c8_HH, expected_c8_HH],
                [expected_c8_OH, expected_c8_HH, expected_c8_HH],
            ]
        )
        expected_c8_mol = expected_c8_matrix.sum()
        computed_c8_OO = ffprime_water["c8"][0]
        computed_c8_OH = ffprime_water["c8"][3]
        computed_c8_HH = ffprime_water["c8"][5]
        computed_c8_matrix = np.array(
            [
                [computed_c8_OO, computed_c8_OH, computed_c8_OH],
                [computed_c8_OH, computed_c8_HH, computed_c8_HH],
                [computed_c8_OH, computed_c8_HH, computed_c8_HH],
            ]
        )
        computed_c8_mol = computed_c8_matrix.sum()
        np.testing.assert_allclose(
            computed_c8_mol,
            expected_c8_mol,
            rtol=1e-2,
            err_msg="Molecular C8 coefficient deviates from postg reference",
        )

    def test_c10_mol(self, ffprime_water, postg_water):
        """Test molecular C10 coefficient."""
        expected_c10_OO = postg_water["c10"][0]
        expected_c10_OH = postg_water["c10"][3]
        expected_c10_HH = postg_water["c10"][5]
        expected_c10_matrix = np.array(
            [
                [expected_c10_OO, expected_c10_OH, expected_c10_OH],
                [expected_c10_OH, expected_c10_HH, expected_c10_HH],
                [expected_c10_OH, expected_c10_HH, expected_c10_HH],
            ]
        )
        expected_c10_mol = expected_c10_matrix.sum()
        computed_c10_OO = ffprime_water["c10"][0]
        computed_c10_OH = ffprime_water["c10"][3]
        computed_c10_HH = ffprime_water["c10"][5]
        computed_c10_matrix = np.array(
            [
                [computed_c10_OO, computed_c10_OH, computed_c10_OH],
                [computed_c10_OH, computed_c10_HH, computed_c10_HH],
                [computed_c10_OH, computed_c10_HH, computed_c10_HH],
            ]
        )
        computed_c10_mol = computed_c10_matrix.sum()
        np.testing.assert_allclose(
            computed_c10_mol,
            expected_c10_mol,
            rtol=1e-2,
            err_msg="Molecular C10 coefficient deviates from postg reference",
        )
