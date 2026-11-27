"""
Module for the parkipy.CellList class.
"""

import math
import warnings
import numpy as np
import pykokkos as pk

from .utils import get_execution_space, get_array_module
from ._pk_kernels._celllist import (
    count_particles_fp32,
    count_particles_fp64,
    reshuffle_particles_fp32,
    reshuffle_particles_fp64,
    reshuffle_forces_fp32,
    reshuffle_forces_fp64,
    get_nonempty_neighbors,
)


class CellList:
    """
    A class to generate cell lists given
    particle coordinates, a cutoff radius,
    and a computational box.

    This class automaticaly generates a CellList
    upon instantiation as well as relevant counters
    and mappings.

    Cell lists are performance portable, with
    target devices specified by a PyKokkos
    execution space object.
    """

    def __init__(
        self,
        particles,
        cutoff,
        box,
        execution_space=None,
        forces=None,
        padding_factor=None,
        skip_empty_cells=True,
        periodicity=0,
        build_nonempty_neighbors=True,
        variable_cell_size=True,
    ):
        """
        Creates a new CellList object.

        Input:
            - `particles`. Particle coordinates. Expected to be of shape
              `(d, n)`, where `n` is the number of particles and `d`
              is the dimension.
            - `cutoff`: Cell cutoff radius. Radius must satisfy
              `cutoff < min(box)`.
            - `box`: Side lengths of the computational box.
              We expect `0 <= particles[d] <= box[d]` for all d,
              but we do not explicitly enforce this assumption.
            - `execution_space`: PyKokkos execution space See
              https://kokkos.org/kokkos-core-wiki/API/core/execution_spaces.html
              for available execution spaces. Input is either a string
              (e.g., 'OpenMP') or a PyKokkos object (e.g., pk.OpenMP).
              Defaults to `pk.get_default_space()`
            - `forces`: Optional force, or tuple of forces, ascribed to
              a particle, such that each force array is of *either* shape `(k,n)`,
              where the dimension `k` is specific to the force,
              *or* shape `(r,k,n)` where `r` is some batched dimension.
            - `padding_factor`: Positive integer alignment in particle slots.
              Defaults to the GPU warp size (32 on CUDA, 64 on HIP) or 1 on CPU.
            - `skip_empty_cells`: If false, every cell is treated as nonempty.
            - `periodicity`: Integer 0–3 specifying periodic boundary conditions.
              0 = no periodicity, 1 = periodic in x only, 2 = periodic in x and y,
              3 = periodic in x, y, and z. Defaults to 0.
            - `build_nonempty_neighbors`: Boolean flag to build nonempty neighbor list
            - `variable_cell_size`: Pad each cell separately (default). If false,
              give every stored cell the capacity of the largest padded cell.

        For stored cell `i`, use `cell_offsets[i:i+2]` to find its range
        in the flat particle and force lists.
        """
        # parse inputs
        self._dtype = particles.dtype
        self._execution_space = get_execution_space(execution_space)
        self._am = get_array_module(execution_space)
        self._particles = particles
        if not isinstance(self.particles, self.am.ndarray):
            raise ValueError(
                f"particles expected to be {self.am.ndarray} "
                f"but are type {type(self.particles)}"
            )
        self._box = self.am.asarray(box, dtype=self.dtype)
        if self.box.size != 3:
            raise ValueError(f"expected box of shape (3,), got {box.shape}")
        self._cutoff = cutoff
        if not isinstance(self.cutoff, float) or not (
            0 <= self.cutoff <= self.box.min()
        ):
            raise ValueError(
                f"cutoff expected to be a float between {(0, self.box.min())}, "
                f"got {self.cutoff} of type {type(cutoff)}"
            )

        # check that particles are in-bounds
        if self.particles.min() < 0:
            raise ValueError(
                "particle array expected to lie in non-negative quadrant; negative entries where found"
            )
        if self.am.any(self.particles >= self.box[:, None]):
            raise ValueError(
                f"particle coordinates exceed box lengths {self.box}, "
                f"got maximum coordinates {self.particles.max(axis=1)}."
            )
        self._forces = forces
        self._skip_empty_cells = skip_empty_cells
        if periodicity not in (0, 1, 2, 3):
            raise ValueError(f"periodicity must be 0, 1, 2, or 3, got {periodicity}")
        self._periodicity = periodicity

        # get local variables and check for value errors
        if self.dtype is float and self.particles.min() < 1e-8:
            raise ValueError(
                "smallest particle coordinate {self.particles.min()} is less than machine precision 1e-8."
            )
        if self.particles.ndim != 2:
            raise ValueError(
                f"particles expected to have shape (d,n), got shape f{particles.shape}"
            )
        d, n = self.particles.shape
        if d != 3:
            raise ValueError(
                "CellList only supported for particles in dimension 3," f" got {d}."
            )
        if self.particles.dtype == self.am.float32:
            counter_workunit = count_particles_fp32
            reshuffle_particles_workunit = reshuffle_particles_fp32
            reshuffle_forces_workunit = reshuffle_forces_fp32
        elif self.particles.dtype == self.am.float64:
            counter_workunit = count_particles_fp64
            reshuffle_particles_workunit = reshuffle_particles_fp64
            reshuffle_forces_workunit = reshuffle_forces_fp64
        else:
            raise TypeError(
                "particles dtype must be `float32` or `float64`,"
                f" got {self.particles.dtype}."
            )
        if padding_factor is None:
            padding_factor = (
                1
                if pk.is_host_execution_space(self.execution_space)
                else int(self.am.cuda.Device().attributes["WarpSize"])
            )
        if not isinstance(padding_factor, int) or padding_factor < 1:
            raise ValueError(
                "Expected `padding_factor` to be a positive integer,"
                f" got {padding_factor}."
            )

        # count particles in cells
        self._cell_grid_shape = (self.box / self.cutoff).astype(self.am.int32)
        self._num_cells = int(self.cell_grid_shape.prod())
        cell_shape = self.box / self.cell_grid_shape
        cell_x, cell_y, cell_z = particles // cell_shape[:, None]
        cell = (
            cell_x * self.cell_grid_shape[1:].prod()
            + cell_y * self.cell_grid_shape[2]
            + cell_z
        ).astype(self.am.int32)

        # bincount
        self._counter = self.am.bincount(cell, minlength=self.num_cells).astype(
            self.am.int32
        )
        # Create the offsets in stored-cell order.
        max_cell_size = self.counter.max().item()
        self._cell_size = math.ceil(max_cell_size / padding_factor) * padding_factor
        if self.skip_empty_cells:
            self._nonempty_cells = self.am.nonzero(self.counter)[0].astype(
                self.am.int32
            )
        else:
            self._nonempty_cells = self.am.arange(self.num_cells, dtype=self.am.int32)
        self._num_nonempty_cells = len(self.nonempty_cells)
        self._nonempty_cell_index = self.am.full(
            self.num_cells, -1, dtype=self.am.int32
        )
        self._nonempty_cell_index[self.nonempty_cells] = self.am.arange(
            self.num_nonempty_cells
        )
        self._cell_offsets = self.am.empty(
            self.num_nonempty_cells + 1, dtype=self.am.int32
        )
        self._cell_offsets[0] = 0
        if variable_cell_size:
            counts = self.counter[self.nonempty_cells].astype(self.am.int64)
            sizes = ((counts + padding_factor - 1) // padding_factor) * padding_factor
            ends = sizes.cumsum()
            list_len = int(ends[-1])
        else:
            list_len = self.num_nonempty_cells * self.cell_size
        if list_len > np.iinfo(np.int32).max:
            raise OverflowError("Cell list exceeds the 32-bit particle indexing limit.")
        if not variable_cell_size:
            ends = self.am.arange(1, self.num_nonempty_cells + 1) * self.cell_size
        self._cell_offsets[1:] = ends
        self._particle_list = self.am.full(
            shape=(d, list_len), fill_value=-1, dtype=self.particles.dtype
        )
        self._particle_index = self.am.full(
            shape=list_len, fill_value=-1, dtype=self.am.int32
        )

        # reshuffle particles
        self._counter[:] = 0
        pk.parallel_for(
            "reshuffle particles into cells",
            pk.RangePolicy(self.execution_space, 0, n),
            reshuffle_particles_workunit,
            p_list=self._particle_list,
            counter=self._counter,
            l2g=self._particle_index,
            p=self.particles,
            cell2nz=self.nonempty_cell_index,
            particle_cells=cell,
            cell_offsets=self.cell_offsets,
            dp=d,
        )
        mask = self.particle_index >= 0
        if (
            not pk.is_host_execution_space(self.execution_space)
            and self.am.cuda.runtime.is_hip
        ):
            warnings.warn(
                "AMD ROCm (gfx942) detected. Falling back to CPU for 'unique' operation "
                "to avoid GPU Scan kernel compilation errors (64-bit mask bug). "
                "This may result in a slight performance overhead during setup.",
                RuntimeWarning,
                stacklevel=2,
            )
            loc = np.nonzero(mask.get())[0]
        else:
            loc = self.am.nonzero(mask)[0]
        glb = self.particle_index[loc]

        def _get_force_list(forces):
            if forces.ndim == 1:
                # shape (N,) → treat as a single scalar-per-particle force
                forces = forces.reshape(1, -1)
                df, nf = forces.shape
                if nf != n:
                    raise ValueError(
                        "force expected to have the same `n` dimension as"
                        f" particles {n}, got {nf}"
                    )
                force_list = self.am.zeros(shape=(df, list_len), dtype=forces.dtype)
                force_list[:, loc] = forces[:, glb]
                force_list = force_list
            elif forces.ndim == 2:
                # shape (k, N) — original non-batched behaviour
                df, nf = forces.shape
                if nf != n:
                    raise ValueError(
                        "force expected to have the same `n` dimension as"
                        f" particles {n}, got {nf}"
                    )
                force_list = self.am.zeros(shape=(df, list_len), dtype=forces.dtype)
                force_list[:, loc] = forces[:, glb]
                force_list = force_list
            elif forces.ndim == 3:
                # shape (r, k, N) — batched forces
                r_batch, k_dim, nf = forces.shape
                if nf != n:
                    raise ValueError(
                        "batched force expected to have the same `n` dimension as"
                        f" particles {n}, got {nf}"
                    )
                force_list = self.am.zeros(
                    shape=(r_batch, k_dim, list_len), dtype=forces.dtype
                )
                force_list[:, :, loc] = forces[:, :, glb]
                force_list = force_list
            else:
                raise ValueError(
                    "forces ndarray must have 1, 2, or 3 dimensions"
                    f" (shapes (N,), (k,N), or (r,k,N)), got ndim={forces.ndim}"
                )
            return force_list

        if isinstance(self.forces, tuple):
            out = []
            for force in forces:
                force_list = _get_force_list(force)
                out.append(force_list)
            self._force_list = tuple(out)
        elif isinstance(self.forces, self.am.ndarray):
            self._force_list = _get_force_list(self.forces)
        elif self.forces is not None:
            raise ValueError(
                "forces expected to be a tuple of `ndarray`s"
                f" or an `ndarray`, got {type(forces)}"
            )

        self._nonempty_neighbors = None
        if build_nonempty_neighbors:
            # nonempty neighbors
            self._create_nonempty_neighbors()

    @property
    def dtype(self):
        """
        floating point data dtype,
        same as particles.dtype.
        Read-only.
        """
        return self._dtype

    @property
    def force_list(self):
        """
        If `self.forces` is a tuple,
        `self.force_list` is a tuple
        containg a cell list for each force
        in the tuple. Else, `self.force_list`
        is just a single force list. In either case,
        forces associated to "ghost" particles
        are set to 0.

        When `self.forces` is an `ndarray` of shape `(r, k, N)`
        (batched forces), `self.force_list` has shape
        `(r, k, cell_offsets[-1])` and can be
        indexed as `force_list[:, :, jj]` to retrieve all
        batch/channel values for the particle at list position `jj`.

        Read-only.
        """
        return self._force_list

    @property
    def particle_index(self):
        """
        Integer array such that the value of index `i` is the
        index of the particle at `self.particle_list[i]` in the
        origional array. If `-1`, then `self.particle_list[i]` is
        a 'ghost particle' and should be ignored. Read-only.
        """
        return self._particle_index

    @property
    def skip_empty_cells(self):
        """
        Boolean flag to skip empty cells in particle (and force) cell list.
        Read-only.
        """
        return self._skip_empty_cells

    @property
    def periodicity(self):
        """
        Integer 0–3 specifying which axes have periodic boundary conditions.
        0 = none, 1 = x, 2 = x+y, 3 = x+y+z. Read-only.
        """
        return self._periodicity

    @property
    def particle_list(self):
        """
        Particle cell list. Read-only.
        """
        return self._particle_list

    @property
    def nonempty_cell_index(self):
        """
        Array of size `num_cells` whoes value at
        index `i`, if nonnegative, corresponds to
        the nonempty cell index. If the value at
        index `i` is negative, cell `i` is empty.
        If `self.skip_empty_cells==False`, then
        every cell is treated as nonempty hence
        `self.nonempty_cell_index==self.am.arange(self.num_cells)`.
        Read-only.
        """
        return self._nonempty_cell_index

    @property
    def num_nonempty_cells(self):
        """
        The number of nonempty cells.
        If `self.skip_empty_cells==False`,
        then `self.num_nonempty_cells=self.num_cells`.
        Read-only.
        """
        return self._num_nonempty_cells

    @property
    def nonempty_cells(self):
        """
        Array of the nonzero indices of `self.counter`.
        Given an nonempty cell index `j`,
        `self.nonempty_cells[j]` returns `i`, the global
        cell index.
        If `self.skip_empty_cells==False`,
        then `self.num_nonempty_cells=np.arange(self.num_cells)`,
        i.e., nonempty and global cell indices are the same.
        Read-only.
        """
        return self._nonempty_cells

    @property
    def nonempty_neighbors(self):
        """
        Return an array of shape `(self.num_cells, 27)`
        such that given a (global) cell index `i`,
        return the (nonempty) cell indices of it's 27
        neighboring cells.
        Read-only
        """
        if self._nonempty_neighbors is None:
            raise ValueError(
                f"Nonempty neighbor list not built, please set `build_nonempty_neighbors=True` in `CellList` constructor."
            )
        return self._nonempty_neighbors

    @property
    def cell_size(self):
        """
        Maximum padded cell capacity. Read-only.
        """
        return self._cell_size

    @property
    def cell_offsets(self):
        """Starts of stored cells, followed by the total padded length."""
        return self._cell_offsets

    def team_chunks(self, chunk_size):
        """
        Partition each stored cell into chunks of padded particle slots.

        Parameters
        ----------
        chunk_size : int
            Positive maximum number of particle slots assigned to a team.

        Returns
        -------
        team_cells : ndarray
            Integer array mapping each team index to a stored cell index.
        cell_teams : ndarray
            Integer array of length ``num_nonempty_cells + 1``. For stored
            cell ``i``, teams in ``[cell_teams[i], cell_teams[i + 1])``
            process its slots, beginning at ``cell_offsets[i]``. The final
            chunk may be shorter than ``chunk_size``. Empty stored cells
            have no teams. Both arrays use the cell list's array module.

        Slots include padding, which has a particle index of -1. Kernel
        implementations should ignore these slots and bound accesses by the
        end offset of their cell.
        """
        if (
            not isinstance(chunk_size, (int, np.integer))
            or isinstance(chunk_size, bool)
            or chunk_size < 1
        ):
            raise ValueError("chunk_size must be a positive integer")
        sizes = self.cell_offsets[1:] - self.cell_offsets[:-1]
        counts = (sizes - 1) // chunk_size + 1
        starts = self.am.empty_like(self.cell_offsets)
        starts[0] = 0
        starts[1:] = counts.cumsum(dtype=self.am.int32)
        ranks = self.am.arange(int(starts[-1]), dtype=self.am.int32)
        cells = self.am.searchsorted(starts[1:], ranks, side="right")
        return cells.astype(self.am.int32, copy=False), starts

    @property
    def counter(self):
        """
        Number of particles in each global cell, excluding padding.
        Read-only.
        """
        return self._counter

    @property
    def cell_grid_shape(self):
        """
        The shape of the cell grid, i.e.,
        the total number of cells in each
        direction. Read-only.
        """
        return self._cell_grid_shape

    @property
    def num_cells(self):
        """
        The total number of cells. Read-only.
        """
        return self._num_cells

    @property
    def particles(self):
        """
        The particle array used by this module. Read-only.
        """
        return self._particles

    @property
    def cutoff(self):
        """
        The cell list cutoff radius. Read-only.
        """
        return self._cutoff

    @property
    def box(self):
        """
        The computational box side lengths. Read-only.
        """
        return self._box

    @property
    def forces(self):
        """
        List of forces for each particle. Read-only.
        """
        return self._forces

    @property
    def execution_space(self):
        """
        PyKokkos execution space. Read-only.
        """
        return self._execution_space

    @property
    def am(self):
        """
        Array module (NumPy/CuPu). Determined via `self.execution_space`. Read-only.
        """
        return self._am

    def _create_nonempty_neighbors(self):
        """
        For each (global) cell index, create a list of the
        nonempty cell index of the 27 3d neighbors.

        Axes with periodic boundary conditions (governed by `self.periodicity`)
        wrap neighbor coordinates with modulo arithmetic instead of discarding
        out-of-bounds neighbors.  Axes without periodicity still discard
        neighbors that fall outside the grid (value stays -1).

        periodicity=0: no wrapping (original behaviour)
        periodicity=1: wrap x axis only
        periodicity=2: wrap x and y axes
        periodicity=3: wrap x, y, and z axes
        """
        # periodic_axes[i] is True when axis i wraps
        periodic_axes = [self.periodicity >= (i + 1) for i in range(3)]  # [x, y, z]

        neighbors = self.am.full((self.num_cells, 3, 3, 3), -1, dtype=self.am.int32)
        nx, ny, nz = self.cell_grid_shape
        cell = self.am.arange(self.num_cells)
        cell_x = cell // (ny * nz)
        cell_y = (cell // nz) % ny
        cell_z = cell % nz
        offsets = self.am.array([-1, 0, 1])
        dx, dy, dz = self.am.meshgrid(offsets, offsets, offsets, indexing="ij")

        # Raw (possibly out-of-bounds) neighbor coordinates
        nx_ = cell_x[:, None, None, None] + dx
        ny_ = cell_y[:, None, None, None] + dy
        nz_ = cell_z[:, None, None, None] + dz

        # Apply periodic wrapping per axis, or check in-bounds for non-periodic axes
        if periodic_axes[0]:
            nx_ = nx_ % nx
            valid_x = self.am.ones(nx_.shape, dtype=bool)
        else:
            valid_x = (0 <= nx_) & (nx_ < nx)

        if periodic_axes[1]:
            ny_ = ny_ % ny
            valid_y = self.am.ones(ny_.shape, dtype=bool)
        else:
            valid_y = (0 <= ny_) & (ny_ < ny)

        if periodic_axes[2]:
            nz_ = nz_ % nz
            valid_z = self.am.ones(nz_.shape, dtype=bool)
        else:
            valid_z = (0 <= nz_) & (nz_ < nz)

        valid = valid_x & valid_y & valid_z
        neighbor_linear = nx_ * (ny * nz) + ny_ * nz + nz_

        if (
            not pk.is_host_execution_space(self.execution_space)
            and self.am.cuda.runtime.is_hip
        ):
            warnings.warn(
                "AMD ROCm (gfx942) detected. Falling back to CPU for 'unique' operation "
                "to avoid GPU Scan kernel compilation errors (64-bit mask bug). "
                "This may result in a slight performance overhead during setup.",
                RuntimeWarning,
                stacklevel=2,
            )
            valid = valid.get()
            neighbor_linear = neighbor_linear.get()
            neighbors = neighbors.get()

            neighbors[valid] = self.nonempty_cell_index[neighbor_linear[valid]].get()

            neighbors = self.am.asarray(neighbors)
        else:
            neighbors[valid] = self.nonempty_cell_index[neighbor_linear[valid]]
        self._nonempty_neighbors = neighbors.reshape(self.num_cells, 27)
