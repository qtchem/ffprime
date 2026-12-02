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
    def __init__(self, atnums, atvolumes, ref_atvolumes):
        self.atnums = atnums
        self.atvolumes = atvolumes
        self.ref_atvolumes = ref_atvolumes
        self.c6s_eff, self.a_eff, self.volume_ratios = TSParameters.ts_parameters(
            atnums, atvolumes, ref_atvolumes
        )

    @staticmethod
    def ts_parameters(atnums, atvolumes, ref_atvolumes):
        """Compute Tkatchenko-Scheffler dispersion parameters for a set of atoms.
        ..math::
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

        Returns
        -------
        c6s_eff : np.ndarray
            Environment-dependent atomic C6 dispersion coefficients,
            shaped ``(n_atoms,)``.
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
        volume_ratios = np.array(
            [atvolumes[i] / ref_atvolumes[i] for i in range(len(atnums))]
        )
        c6s_eff = np.array(
            [
                (volume_ratios[i]) ** 2 * Element(atnum).c6["chu"]
                for i, atnum in enumerate(atnums)
            ]
        )
        a_eff = np.array(
            [
                (volume_ratios[i]) * Element(atnum).pold["chu"]
                for i, atnum in enumerate(atnums)
            ]
        )

        return c6s_eff, a_eff, volume_ratios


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
        x0=2.0,
        step=1.0,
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

        # Define nonlinear equation and its derivative for Newton-Raphson iteration
        def f(x):
            """Nonlinear equation used to solve for the exchange-hole parameters."""
            return x * np.exp((-2.0 * x / 3.0)) / (x - 2.0)

        def df(x):
            """Derivative of the nonlinear equation."""
            return (
                (2.0 / 3.0) * (-(x**2.0) + 2.0 * x - 3.0) * np.exp(-2.0 * x / 3.0)
            ) / ((x - 2.0) ** 2.0)

        if np.min(density) <= 0.0:
            print(
                f"Warning: Density has non-positive values, np.min(density) = {np.min(density)} points will be clipped to avoid division by zero or unphysical negative values."
            )

        # this active mask ensures that we only compute the dipole for points where the density is above a certain threshold
        density_cutoff = 1e-10
        active = density > density_cutoff
        dipole = np.zeros_like(density, dtype=float)

        if not active.any():
            return dipole

        dens = np.clip(density, 1e-10, None)
        grad2 = np.sum(gradient**2, axis=1)
        Q = (1.0 / 6.0) * (
            laplacian - (4.0 * posdef_kin) + ((1.0 / 2.0) * grad2 / dens)
        )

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

        r = rhs[valid]
        d = dens[valid]
        direction = np.sign(r)

        # Initial guess for Newton-Raphson iteration
        x = np.full(r.shape, x0)
        found = np.zeros(r.shape, dtype=bool)
        for _ in range(16):
            trial = x0 + (direction * step)
            # Trial point lies between pole and root and not already found
            ok = (direction * (f(trial) - r) > 0.0) & (~found)
            # Points that passed store trial value and mark as found
            x[ok] = trial[ok]
            found |= ok
            step *= 0.1
        if not found.all():
            raise RuntimeError(f"No initial guess for {(~found).sum()} grid points")

        # Newton-Raphson iteration
        from scipy.optimize import newton

        x, converged, zero_der = newton(
            lambda x, rhs: f(x) - rhs,
            x0=x,
            fprime=lambda x, rhs: df(x),
            args=(r,),
            tol=tol,
            maxiter=max_iter,
            full_output=True,
            disp=False,  # don't raise if some points fail
        )

        not_converged = ~converged
        if not_converged.any():
            print(
                f"Warning: {not_converged.sum()} of {r.size} points did not converge."
            )

        # Compute the exchange-hole dipole for valid points
        a = ((8.0 * np.pi * d) / np.exp(-x)) ** (1.0 / 3.0)

        # In order to
        # dipole = np.full(dens.shape, 1e-10)
        b_valid = x / a
        b_valid[not_converged] = 1e-10  # assign small value to non-converged points
        dipole[valid] = b_valid  # assign computed values to valid points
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
            Partition/Stockholder weights for each grid point, shaped ``(3, n_points)``.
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

        # Ensure that the dipole does not exceed distance to the closest nucleus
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
        return ((3.0 / 2.0) * (M1_i * M2_j + M2_i * M1_j) * a_i * a_j) / (
            M1_i * a_j + M1_j * a_i
        )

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
        return 2.0 * ((M1_i * M3_j + M3_i * M1_j) * a_i * a_j) / (
            M1_i * a_j + M1_j * a_i
        ) + ((21.0 / 5.0) * (M2_i * M2_j * a_i * a_j) / (M1_i * a_j + M1_j * a_i))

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
            [
                (volume_ratios[i]) * Element(atnum).pold["crc"]
                for i, atnum in enumerate(atnums)
            ]
        )

        dipole_a = self._compute_hole_dipole_magnitude(
            density_a, gradient_a, laplacian_a, posdef_kin_a
        )
        dipole_b = self._compute_hole_dipole_magnitude(
            density_b, gradient_b, laplacian_b, posdef_kin_b
        )
        print(dipole_a.shape, "dipole_a.shape")
        print(dipole_b.shape, "dipole_b.shape")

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
        M1 = (
            moments_a[:, 0] + moments_b[:, 0]
        )  # Sum of first-order moments for each atom
        c6s = self.compute_c6(M1[:, None], M1[None, :], a_eff[:, None], a_eff[None, :])
        # We don't need for the moment the full pair matrix so C6 is returned as the atomic C6 coefficients,
        # not the pairwise matrix. The pairwise matrix can be computed later if needed.
        c6s = np.diag(
            c6s
        )  # Extract the diagonal elements to get atomic C6 coefficients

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
            c8s = np.diag(
                c8s
            )  # Extract the diagonal elements to get atomic C8 coefficients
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
            c10s = np.diag(
                c10s
            )  # Extract the diagonal elements to get atomic C10 coefficients
        else:
            # If higher_order_terms is False, set c8s and c10s to None
            c8s = None
            c10s = None

        return c6s, c8s, c10s, a_eff, volume_ratios
