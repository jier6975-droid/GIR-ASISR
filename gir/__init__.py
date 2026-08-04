"""Public API for RGB per-channel GIR μ-domain encoding and recovery."""

from .beltrami import (
    channels_to_complex,
    complex_to_channels,
    compute_face_beltrami,
    compute_vertex_beltrami,
    create_reference_grid,
    project_mu,
)
from .codec import GIRCodec
from .fno import FNO2d, SpectralConv2d, load_fno_checkpoint
from .measure import to_target_measure
from .recovery import (
    recover_grayscale_from_mesh_batch,
    recover_rgb_from_mesh_batch,
)
from .solver import solve_mesh_from_mu, solve_rgb_meshes_from_mu6

__all__ = [
    "FNO2d",
    "GIRCodec",
    "SpectralConv2d",
    "channels_to_complex",
    "complex_to_channels",
    "compute_face_beltrami",
    "compute_vertex_beltrami",
    "create_reference_grid",
    "load_fno_checkpoint",
    "project_mu",
    "recover_grayscale_from_mesh_batch",
    "recover_rgb_from_mesh_batch",
    "solve_mesh_from_mu",
    "solve_rgb_meshes_from_mu6",
    "to_target_measure",
]
