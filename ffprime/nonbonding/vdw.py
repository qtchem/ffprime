from atomdb import Element
from gbasis.wrappers import from_iodata
import numpy as np
from gbasis.evals.density import (
    evaluate_density,
    evaluate_density_gradient,
    evaluate_density_laplacian,
    evaluate_posdef_kinetic_energy_density,
)


class TSParameters:
    def __init__(self, atnums, atvolumes, ref_atvolumes, database="chu"):
        """Initialize Tkatchenko-Scheffler class.

        Parameters
        ----------
        atnums : array_like of int
            Atomic numbers of the atoms, shaped ``(n_atoms,)``.
        atvolumes : array_like of float
            Effective atomic volumes in the molecular environment, shaped ``(n_atoms,)``.
        ref_atvolumes : array_like of float
            Reference free-atom volumes, shaped ``(n_atoms,)``.
        database : str, optional
            The database to use for the free-atom dispersion coefficients and atomic polarizabilities. Default is 'chu'.
        """
        self.atnums, self.atvolumes, self.ref_atvolumes, self.database = self._validate_inputs(
            atnums, atvolumes, ref_atvolumes, database
        )

    @staticmethod
    def _validate_inputs(atnums, atvolumes, ref_atvolumes, database):
        """Check that inputs are valid."""
        atnums = np.asarray(atnums)
        atvolumes = np.asarray(atvolumes, dtype=float)
        ref_atvolumes = np.asarray(ref_atvolumes, dtype=float)

        if not (atnums.shape == atvolumes.shape == ref_atvolumes.shape):
            raise ValueError(
                "Input arrays must have the same shape: "
                f"atnums.shape={atnums.shape}, "
                f"atvolumes.shape={atvolumes.shape}, "
                f"ref_atvolumes.shape={ref_atvolumes.shape}"
            )
        if atnums.size == 0:
            raise ValueError("Input arrays must not be empty.")
        if database not in ("chu", "crc"):
            raise ValueError("Invalid database specified. Supported databases are 'chu' and 'crc'.")

        return atnums, atvolumes, ref_atvolumes, database

    @staticmethod
    def compute_TS_parameters(atnums, atvolumes, ref_atvolumes, database="chu"):
        """Compute Tkatchenko-Scheffler dispersion parameters for a set of atoms.
        .. math::
            C6_eff = (V_eff / V_ref)^2 * C6_free
            a_eff = (V_eff / V_ref) * a_free

        Parameters
        ----------
        atnums : array_like of int
            Atomic numbers of the atoms, shaped ``(n_atoms,)``.
        atvolumes : array_like of float
            Effective atomic volumes in the molecular environment, shaped ``(n_atoms,)``.
        ref_atvolumes : array_like of float
            Reference free-atom volumes, shaped ``(n_atoms,)``.
        database : str, optional
            The database to use for the free-atom dispersion coefficients and atomic polarizabilities. Default

        Returns
        -------
        c6s_eff : np.ndarray
            Environment-dependent atomic C6 dispersion coefficients,
            shaped ``(n_atoms,)``.
        c8s_eff : None
        c10s_eff : None
        a_eff : np.ndarray
            Environment-dependent atomic static polarizabilities,
            shaped ``(n_atoms,)``.
        volume_ratios : np.ndarray
            Ratios of effective to reference atomic volumes,
            shaped ``(n_atoms,)``.

        Notes
        -----
        The Tkatchenko-Scheffler method rescales free-atom properties
        according to the ratio of effective to reference atomic volumes.
        The C6 coefficients scale quadratically with the volume ratio,
        while static polarizabilities scale linearly.
        """
        atnums, atvolumes, ref_atvolumes, database = TSParameters._validate_inputs(
            atnums, atvolumes, ref_atvolumes, database
        )

        volume_ratios = atvolumes / ref_atvolumes
        elements = [Element(atnum) for atnum in atnums]
        c6_free = np.array([element.c6[database] for element in elements])
        a_free = np.array([element.pold[database] for element in elements])

        c6s_eff = volume_ratios**2 * c6_free
        a_eff = volume_ratios * a_free

        return c6s_eff, None, None, a_eff, volume_ratios

    def apply_TS_parameters(self):
        """Apply Tkatchenko-Scheffler dispersion parameters to self."""
        self.c6s_eff, self.c8s_eff, self.c10s_eff, self.a_eff, self.volume_ratios = (
            self.compute_TS_parameters(
                self.atnums, self.atvolumes, self.ref_atvolumes, self.database
            )
        )


class XDMParameters:
    def __init__(
        self,
        mol,
        grid,
        part_weights,
        atvolumes,
        ref_atvolumes,
        higher_order_terms=False,
    ):
        self.mol = mol
        self.grid = grid
        self.part_weights = part_weights
        self.atvolumes = atvolumes
        self.ref_atvolumes = ref_atvolumes
        self.higher_order_terms = higher_order_terms

    def _compute_hole_dipole_magnitude(
        self,
        density,
        gradient,
        laplacian,
        posdef_kin,
        max_iter=100,
        tol=1e-10,
    ):
        """Solve for the exchange-hole dipole magnitude using the Becke-Roussel approximation.

        Parameters
        ----------
        density : np.ndarray
            Electron density at grid points, shaped ``(n_points,)``.
        gradient : np.ndarray
            Gradient of the electron density at grid points, shaped ``(n_points, 3)``.
        laplacian : np.ndarray
            Laplacian of the electron density at grid points, shaped ``(n_points,)``
        posdef_kin : np.ndarray
            Positive-definite kinetic energy density at grid points, shaped ``(n_points,)``.
        x0 : float, optional
            Pre-initial guess for computing Newton-Raphson initial values, by default 2.0.
        step : float, optional
            Initial step size computing Newton-Raphson initial values, by default 1.0.
        max_iter : int, optional
            Maximum number of iterations for the Newton-Raphson method, by default 100.
        tol : float, optional
            Tolerance for convergence in the Newton-Raphson method, by default 1e-10.

        Returns
        -------
        dipole : np.ndarray
            Exchange-hole dipole magnitude at grid points, shaped ``(n_points,)``.
        """

        if np.min(density) <= 0.0:
            print(
                f"Warning: Density has non-positive values, np.min(density) = {np.min(density)} points will be clipped to avoid division by zero or unphysical negative values."
            )

        # Mask 'active' so only points with non-zero and non-negative density are considered for the Newton-Raphson iteration
        density_cutoff = 1e-10
        active = density > density_cutoff
        dipole = np.zeros_like(density, dtype=float)

        if not active.any():
            return dipole

        dens = np.clip(density, 1e-10, None)
        grad2 = np.sum(gradient**2, axis=1)
        # Positive-definite kinetic energy density is definied as tau = 1/2 sum_i |grad phi_i|^2
        Q = (1.0 / 6.0) * (laplacian - (4.0 * posdef_kin) + ((1.0 / 2.0) * grad2 / dens))

        # Catch if Q is zero or NaN, rhs is the right-hand side of the equation to solve for the dipole
        with np.errstate(divide="ignore", invalid="ignore"):
            rhs = (2.0 / 3.0) * (np.pi * dens) ** (2.0 / 3.0) * dens / Q

        # Ensure that only valid points are used for the Newton-Raphson iteration
        zero_q = active & (Q == 0.0)
        dipole[zero_q] = np.exp(-2.0 / 3.0) / np.cbrt(np.pi * dens[zero_q])
        valid = active & np.isfinite(rhs) & (rhs != 0.0)

        if not valid.any():
            print("Warning: No valid points for Newton-Raphson iteration.")
            return dipole

        d = dens[valid]
        r_valid = np.asarray(rhs[valid], dtype=float)
        x = np.full(r_valid.shape, np.nan)
        conv = np.zeros(r_valid.shape, dtype=bool)
        ok = np.isfinite(r_valid) & (r_valid != 0.0)
        r = r_valid[ok]
        if r.size == 0:
            print("Warning: No valid points for Newton-Raphson iteration after filtering.")
            return dipole

        # Define nonlinear equation and its derivative for Newton-Raphson iteration
        f = lambda x: x * np.exp((-2.0 * x / 3.0)) - r * (x - 2.0)
        df = lambda x: np.exp(-2.0 * x / 3.0) * (1.0 - 2.0 * x / 3.0) - r

        # Create search intervals for root-finding based on sign of rhs
        neg = r < 0.0
        step = np.where(neg, -1.0, 1.0)  # handles both positive and negative rhs values
        low = np.where(neg, 0.0, 2.0)  # lower bound on root search interval
        high = np.where(neg, 2.0, 4.0)  # upper bound on root search interval

        # Root of positive branch can be far from x=2.0, expand search interval until f(high) <= 0.0
        for _ in range(80):
            need = ~neg & (f(high) > 0.0)
            if not need.any():
                break
            high = np.where(need, high * 2.0, high)

        # Shrink search interval and take safe Newton-Raphson steps
        xi = 0.5 * (low + high)
        active = np.ones(r.shape, dtype=bool)
        for _ in range(max_iter):
            fx = f(xi)
            left = step * fx > 0.0  # update bracketing interval
            low = np.where(left, xi, low)
            high = np.where(left, high, xi)
            with np.errstate(divide="ignore", invalid="ignore"):
                xn = xi - fx / df(xi)  # Newton-Raphson step
            done = np.abs(xn - xi) <= tol * (
                1.0 + np.abs(xn)
            )  # mix of absolute and relative tolerance
            bad = ~np.isfinite(xn) | (xn <= low) | (xn >= high)
            xn = np.where(bad & ~done, 0.5 * (low + high), xn)
            xi = np.where(active, xn, xi)
            active &= ~done
            if not active.any():
                break

        # Check convergence
        resid = np.abs(f(xi))
        converged = ~active & np.isfinite(resid) & (resid <= tol * (1.0 + np.abs(r)))
        x[ok] = xi
        conv[ok] = converged
        not_conv = ~converged
        if not_conv.any():
            raise RuntimeError(
                f"Newthon-Raphson failed to converge after a maximum of {max_iter} iteration: {tol}"
            )

        # Compute the exchange-hole dipole
        a = np.cbrt(8.0 * np.pi * d) * np.exp(x / 3.0)
        b = x / a
        dipole[valid] = b
        return dipole

    def _compute_hole_expectation_moments_for_atom(
        self, atcoord, grid, part_weights, density, dipole, max_order
    ):
        """Compute the expectation values of the exchange-hole
        multipole moments for each atom up to a specified order.

        Parameters
        ----------
        atcoord : np.ndarray
            Atomic coordinates of the atom, shaped ``(n_atoms, 3)``.
        grid : MolGrid
            Full molecular integration grid with n_points.
        part_weights : np.ndarray
            Partition/Stockholder weights for each grid point, shaped ``(n_atoms, n_points)``.
        density : np.ndarray
            Electron density at each grid point, shaped ``(n_points,)``.
        dipole : np.ndarray
            Exchange-hole dipole magnitude at each grid point, shaped ``(n_points,)``.
        max_order : int
            Maximum order of the multipole moments to compute.

        Returns
        -------
        moments : np.ndarray
            Expectation values of the exchange-hole multipole moments
            up to the specified order, shaped ``(n_atoms, max_order)``.
        """
        r_vec = atcoord - grid.points
        r_mag = np.linalg.norm(r_vec, axis=1)

        # Ensure that the dipole does not exceed distance to the atom
        dipole = np.minimum(dipole, r_mag)

        # Compute the expectation values of the exchange-hole multipole moments up to a specified order
        moments = np.zeros((max_order))
        for order in range(1, max_order + 1):
            Ml = r_mag**order - (r_mag - dipole) ** order
            integrand = part_weights * density * (Ml**2)
            moments[order - 1] = grid.integrate(integrand)

        return moments

    @staticmethod
    def compute_c6(M1_i, M1_j, a_i, a_j):
        """Compute the C6 dispersion coefficient between two atoms.
        ..math::
            C6 = alpha_i * alpha_j * M1_i * M1_j / (alpha_i * M1_j + alpha_j * M1_i)

        Returns
        -------
        c6 : np.ndarray
            C6 dispersion coefficient, shaped ``(n_atoms, n_atoms)``
        """
        # (N, 1) * (1, N) * (N, 1) * (1, N) / ((N, 1) * (1, N) + (N, 1) * (1, N)) = (N, N)
        return (M1_i * M1_j * a_i * a_j) / (M1_i * a_j + M1_j * a_i)

    @staticmethod
    def compute_c8(M1_i, M1_j, M2_i, M2_j, a_i, a_j):
        """Compute the C8 dispersion coefficient between two atoms.
        ..math::
            C8 =  (3 / 2) * alpha_i * alpha_j * (M1_i * M2_j + M2_i * M1_j)
            / (alpha_i * M1_j + alpha_j * M1_i)

        Returns
        -------
        c8 : np.ndarray
            C8 dispersion coefficient, shaped ``(n_atoms, n_atoms)``
        """
        return ((3.0 / 2.0) * (M1_i * M2_j + M2_i * M1_j) * a_i * a_j) / (M1_i * a_j + M1_j * a_i)

    @staticmethod
    def compute_c10(M1_i, M1_j, M2_i, M2_j, M3_i, M3_j, a_i, a_j):
        """Compute the C10 dispersion coefficient between two atoms.
        ..math::
            C10 = 2 * (M1_i * M3_j + M3_i * M1_j) * alpha_i * alpha_j
            / (alpha_i * M1_j + alpha_j * M1_i) +
            (21 / 5) * (M2_i * M2_j * alpha_i * alpha_j) / (alpha_i * M1_j + alpha_j * M1_i)

        Returns
        -------
        c10 : np.ndarray
            C10 dispersion coefficient, shaped ``(n_atoms, n_atoms)``
        """
        return 2.0 * ((M1_i * M3_j + M3_i * M1_j) * a_i * a_j) / (M1_i * a_j + M1_j * a_i) + (
            (21.0 / 5.0) * (M2_i * M2_j * a_i * a_j) / (M1_i * a_j + M1_j * a_i)
        )

    def xdm_parameters(
        self,
        mol,
        grid,
        part_weights,
        atvolumes,
        ref_atvolumes,
        higher_order_terms,
    ):
        """Compute XDM dispersion parameters for a set of atoms.

        Parameters
        ----------
        mol : IOData
            Molecule object containing atomic coordinates and numbers.
        grid : MolGrid
            Full molecular integration grid with n_points.
        part_weights : np.ndarray
            Partition/Stockholder weights for each grid point, shaped ``(3, n_points)``.
        atvolumes : np.ndarray
            Effective atomic volumes in the molecular environment, shaped ``(n_atoms,)``.
        ref_atvolumes : np.ndarray
            Reference free-atom volumes, shaped ``(n_atoms,)``.
        higher_order_terms : bool
            Whether to compute higher-order multipole moments (C8, C10) in addition to C6,
            by default False during instance initialization.

        Returns
        -------
        c6s : np.ndarray
            C6 dispersion coefficients for each atom, shaped ``(n_atoms,)``
        c8s : np.ndarray
            C8 dispersion coefficients for each atom, shaped ``(n_atoms,)``
        c10s : np.ndarray
            C10 dispersion coefficients for each atom, shaped ``(n_atoms,)``
        a_eff : np.ndarray
            Environment-dependent atomic static polarizabilities, shaped ``(n_atoms,)``.
        volume_ratios : np.ndarray
            Ratios of effective to reference atomic volumes, shaped ``(n_atoms,)``.
        """

        rdm_a = (mol.mo.coeffsa * mol.mo.occsa) @ mol.mo.coeffsa.conj().T
        rdm_b = (mol.mo.coeffsb * mol.mo.occsb) @ mol.mo.coeffsb.conj().T
        basis = from_iodata(mol)

        atcoords = mol.atcoords
        atnums = mol.atnums

        density_a = evaluate_density(rdm_a, basis, grid.points)
        density_b = evaluate_density(rdm_b, basis, grid.points)
        gradient_a = evaluate_density_gradient(rdm_a, basis, grid.points)
        gradient_b = evaluate_density_gradient(rdm_b, basis, grid.points)
        laplacian_a = evaluate_density_laplacian(rdm_a, basis, grid.points)
        laplacian_b = evaluate_density_laplacian(rdm_b, basis, grid.points)
        posdef_kin_a = evaluate_posdef_kinetic_energy_density(rdm_a, basis, grid.points)
        posdef_kin_b = evaluate_posdef_kinetic_energy_density(rdm_b, basis, grid.points)

        volume_ratios = atvolumes / ref_atvolumes
        a_eff = np.array(
            [(volume_ratios[i]) * Element(atnum).pold["crc"] for i, atnum in enumerate(atnums)]
        )

        dipole_a = self._compute_hole_dipole_magnitude(
            density_a, gradient_a, laplacian_a, posdef_kin_a
        )
        dipole_b = self._compute_hole_dipole_magnitude(
            density_b, gradient_b, laplacian_b, posdef_kin_b
        )

        # Store the exchange-hole multipole moments up to the specified order for each atom in a 2D array
        if higher_order_terms:
            max_order = 3
        else:
            max_order = 1

        moments_a = np.zeros((len(atnums), max_order), dtype=float)
        for i in range(len(atnums)):
            moments_a[i, :] = self._compute_hole_expectation_moments_for_atom(
                atcoords[i], grid, part_weights[i], density_a, dipole_a, max_order
            )

        moments_b = np.zeros((len(atnums), max_order), dtype=float)
        for i in range(len(atnums)):
            moments_b[i, :] = self._compute_hole_expectation_moments_for_atom(
                atcoords[i], grid, part_weights[i], density_b, dipole_b, max_order
            )

        # Compute the C6, C8, and C10 dispersion coefficients for each atom pair avoiding for loops
        M1 = moments_a[:, 0] + moments_b[:, 0]  # Sum of first-order moments for each atom
        c6s = self.compute_c6(M1[:, None], M1[None, :], a_eff[:, None], a_eff[None, :])
        # We don't need for the moment the full pair matrix so C6 is returned as the atomic C6 coefficients,
        # not the pairwise matrix. The pairwise matrix can be computed later if needed.
        c6s = c6s[np.triu_indices_from(c6s)]
        # Extract the diagonal elements to get atomic C6 coefficients

        if higher_order_terms:
            M2 = moments_a[:, 1] + moments_b[:, 1]
            M3 = moments_a[:, 2] + moments_b[:, 2]
            c8s = self.compute_c8(
                M1[:, None],
                M1[None, :],
                M2[:, None],
                M2[None, :],
                a_eff[:, None],
                a_eff[None, :],
            )
            c8s = c8s[np.triu_indices_from(c8s)]
            # Extract the diagonal elements to get atomic C8 coefficients
            c10s = self.compute_c10(
                M1[:, None],
                M1[None, :],
                M2[:, None],
                M2[None, :],
                M3[:, None],
                M3[None, :],
                a_eff[:, None],
                a_eff[None, :],
            )
            c10s = c10s[np.triu_indices_from(c10s)]
            # Extract the diagonal elements to get atomic C10 coefficients
        else:
            # If higher_order_terms is False, set c8s and c10s to None
            c8s = None
            c10s = None

        return moments_a + moments_b, c6s, c8s, c10s, a_eff, volume_ratios
