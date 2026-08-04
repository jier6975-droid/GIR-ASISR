"""Non-differentiable SciPy least-squares Beltrami mesh solver."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Union

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import lsqr

from .beltrami import channels_to_complex, project_mu


@lru_cache(maxsize=2)
def _derivative_matrices(
    height: int,
    width: int,
    lower: float,
    upper: float,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    count = height * width
    dx = (upper - lower) / (width - 1)
    dy = (lower - upper) / (height - 1)
    derivative_x = sparse.lil_matrix((count, count), dtype=np.float64)
    derivative_y = sparse.lil_matrix((count, count), dtype=np.float64)

    for row in range(height):
        for col in range(width):
            index = row * width + col
            if col == 0:
                derivative_x[index, index] = -1.0 / dx
                derivative_x[index, index + 1] = 1.0 / dx
            elif col == width - 1:
                derivative_x[index, index - 1] = -1.0 / dx
                derivative_x[index, index] = 1.0 / dx
            else:
                derivative_x[index, index - 1] = -0.5 / dx
                derivative_x[index, index + 1] = 0.5 / dx

            if row == 0:
                derivative_y[index, index] = -1.0 / dy
                derivative_y[index, index + width] = 1.0 / dy
            elif row == height - 1:
                derivative_y[index, index - width] = -1.0 / dy
                derivative_y[index, index] = 1.0 / dy
            else:
                derivative_y[index, index - width] = -0.5 / dy
                derivative_y[index, index + width] = 0.5 / dy
    return derivative_x.tocsr(), derivative_y.tocsr()


def _parse_mu(mu: torch.Tensor) -> tuple[torch.Tensor, bool, torch.device, torch.dtype]:
    if not isinstance(mu, torch.Tensor):
        raise TypeError(f"mu must be a torch tensor, got {type(mu).__name__}")
    device = mu.device
    if torch.is_complex(mu):
        if mu.ndim == 2:
            return mu.unsqueeze(0), True, device, mu.real.dtype
        if mu.ndim == 3:
            return mu, False, device, mu.real.dtype
        raise ValueError("complex mu must have shape (H,W) or (B,H,W)")
    if not torch.is_floating_point(mu):
        raise TypeError("real-imaginary mu channels must be floating point")
    if mu.ndim == 3 and mu.shape[0] == 2:
        return channels_to_complex(mu).unsqueeze(0), True, device, mu.dtype
    if mu.ndim == 4 and mu.shape[1] == 2:
        return channels_to_complex(mu), False, device, mu.dtype
    raise ValueError(
        "real-imaginary mu must have shape (2,H,W) or (B,2,H,W)"
    )


def _reference_numpy(
    height: int,
    width: int,
    lower: float,
    upper: float,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(lower, upper, width, dtype=np.float64)
    y = np.linspace(upper, lower, height, dtype=np.float64)
    return np.meshgrid(x, y, indexing="xy")


def _solve_one(
    mu: np.ndarray,
    lower: float,
    upper: float,
    boundary: str,
    atol: float,
    btol: float,
    iter_lim: int | None,
) -> np.ndarray:
    height, width = mu.shape
    count = height * width
    derivative_x, derivative_y = _derivative_matrices(
        height, width, lower, upper
    )
    rho = mu.real.reshape(-1)
    tau = mu.imag.reshape(-1)
    one_minus_rho = sparse.diags(1.0 - rho)
    one_plus_rho = sparse.diags(1.0 + rho)
    tau_diagonal = sparse.diags(tau)

    # f_zbar = mu*f_z, split into two real first-order equations.
    equation_1_u = one_minus_rho @ derivative_x - tau_diagonal @ derivative_y
    equation_1_v = tau_diagonal @ derivative_x - one_plus_rho @ derivative_y
    equation_2_u = -tau_diagonal @ derivative_x + one_plus_rho @ derivative_y
    equation_2_v = one_minus_rho @ derivative_x - tau_diagonal @ derivative_y
    system = sparse.bmat(
        [[equation_1_u, equation_1_v], [equation_2_u, equation_2_v]],
        format="csr",
    )

    rows, cols = np.indices((height, width))
    perimeter_mask = (
        (rows == 0) | (rows == height - 1) | (cols == 0) | (cols == width - 1)
    ).reshape(-1)
    ref_x, ref_y = _reference_numpy(height, width, lower, upper)
    reference = np.concatenate((ref_x.reshape(-1), ref_y.reshape(-1)))
    if boundary == "identity":
        x_known_mask = perimeter_mask
        y_known_mask = perimeter_mask
    else:
        # Match the original rectangular QC solve: constrain only the normal
        # coordinate on each side, while allowing tangential boundary motion.
        x_known_mask = ((cols == 0) | (cols == width - 1)).reshape(-1)
        y_known_mask = ((rows == 0) | (rows == height - 1)).reshape(-1)
    known = np.concatenate(
        (
            np.flatnonzero(x_known_mask),
            np.flatnonzero(y_known_mask) + count,
        )
    )
    unknown = np.concatenate(
        (
            np.flatnonzero(~x_known_mask),
            np.flatnonzero(~y_known_mask) + count,
        )
    )
    if unknown.size == 0:
        return np.stack((ref_x, ref_y), axis=0)
    right_hand_side = -(system[:, known] @ reference[known])
    reduced_system = system[:, unknown]
    solution = lsqr(
        reduced_system,
        right_hand_side,
        atol=atol,
        btol=btol,
        iter_lim=iter_lim,
    )
    if solution[1] not in (0, 1, 2, 4, 5):
        raise RuntimeError(
            "Beltrami least-squares solver did not converge "
            f"(istop={solution[1]}, iterations={solution[2]})"
        )

    coordinates = reference.copy()
    coordinates[unknown] = solution[0]
    output = np.stack(
        (
            coordinates[:count].reshape(height, width),
            coordinates[count:].reshape(height, width),
        ),
        axis=0,
    )
    if not np.isfinite(output).all():
        raise RuntimeError("Beltrami least-squares solver produced non-finite values")
    return output


def solve_mesh_from_mu(
    mu: torch.Tensor,
    grid_range: tuple[float, float] = (-5.0, 5.0),
    boundary: str = "square",
    *,
    project: bool = False,
    eps: float = 1e-6,
    atol: float = 1e-10,
    btol: float = 1e-10,
    iter_lim: int | None = None,
) -> torch.Tensor:
    """Solve meshes from vertex μ using CPU/SciPy sparse least squares.

    Complex ``(H,W)/(B,H,W)`` and interleaved ``(2,H,W)/(B,2,H,W)``
    inputs are accepted. Boundary vertices are fixed exactly to the reference
    grid. ``boundary='square'`` fixes each side's normal coordinate while
    allowing tangential motion; ``'identity'`` fixes the full perimeter.
    Set ``project=True`` to radially repair coefficients with ``|μ|>=1``.
    """
    complex_mu, unbatched, output_device, output_dtype = _parse_mu(mu)
    if complex_mu.shape[-2] < 2 or complex_mu.shape[-1] < 2:
        raise ValueError("mu height and width must be at least 2")
    if not torch.isfinite(complex_mu).all():
        raise ValueError("mu contains non-finite values")
    if boundary not in {"square", "identity"}:
        raise ValueError("boundary must be 'square' or 'identity'")
    if not isinstance(project, bool):
        raise TypeError("project must be a bool")
    if not math.isfinite(float(eps)) or not 0 < eps < 1:
        raise ValueError("eps must be finite and lie strictly between 0 and 1")
    if len(grid_range) != 2:
        raise ValueError("grid_range must contain exactly (minimum, maximum)")
    lower, upper = map(float, grid_range)
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
        raise ValueError("grid_range must be finite and strictly increasing")
    for name, value in {"atol": atol, "btol": btol}.items():
        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if iter_lim is not None and (not isinstance(iter_lim, int) or iter_lim <= 0):
        raise ValueError("iter_lim must be a positive integer or None")

    max_magnitude = float(complex_mu.abs().max())
    if max_magnitude >= 1.0:
        if not project:
            raise ValueError(
                f"Beltrami coefficient must satisfy |mu| < 1; got {max_magnitude:.6g}. "
                "Pass project=True to repair it."
            )
        complex_mu = project_mu(complex_mu, eps=eps)

    mu_numpy = complex_mu.detach().to("cpu", torch.complex128).numpy()
    solved = np.stack(
        [
            _solve_one(
                sample,
                lower,
                upper,
                boundary,
                float(atol),
                float(btol),
                iter_lim,
            )
            for sample in mu_numpy
        ],
        axis=0,
    )
    output = torch.from_numpy(solved).to(device=output_device, dtype=output_dtype)
    return output.squeeze(0) if unbatched else output


def solve_rgb_meshes_from_mu6(
    mu6: torch.Tensor,
    grid_range: tuple[float, float] = (-5.0, 5.0),
    boundary: str = "square",
    *,
    project: bool = False,
    eps: float = 1e-6,
    atol: float = 1e-10,
    btol: float = 1e-10,
    iter_lim: int | None = None,
) -> torch.Tensor:
    """Solve RGB meshes from interleaved ``(B,6,H,W)`` μ channels."""
    if (
        not isinstance(mu6, torch.Tensor)
        or mu6.ndim != 4
        or mu6.shape[1] != 6
        or torch.is_complex(mu6)
        or not torch.is_floating_point(mu6)
    ):
        raise ValueError("mu6 must be a real floating tensor of shape (B,6,H,W)")
    if not torch.isfinite(mu6).all():
        raise ValueError("mu6 contains non-finite values")
    batch, _, height, width = mu6.shape
    complex_rgb = channels_to_complex(mu6)
    solved = solve_mesh_from_mu(
        complex_rgb.reshape(batch * 3, height, width),
        grid_range=grid_range,
        boundary=boundary,
        project=project,
        eps=eps,
        atol=atol,
        btol=btol,
        iter_lim=iter_lim,
    )
    return solved.reshape(batch, 3, 2, height, width)
