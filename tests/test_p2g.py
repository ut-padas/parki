from types import SimpleNamespace

import numpy as np
import pykokkos as pk
import pytest

from parkipy.ewald._pk_kernels import _p2g_workunits as workunits


@pytest.mark.parametrize("dtype", ["fp32", "fp64"])
@pytest.mark.parametrize("with_normals", [False, True])
def test_hybrid_p2g_loads_only_valid_sources_in_last_chunk(
    monkeypatch, dtype, with_normals
):
    # Run the source-loading phase of the final team with bounds-checked arrays.
    # Its cell holds five slots, so only slot four belongs to this team.
    def load_sources(indices, callback):
        if callback.__name__ == "source_loop":
            for index in indices:
                callback(index)

    monkeypatch.setattr(pk, "TeamThreadRange", lambda team, count: range(int(count)))
    monkeypatch.setattr(pk, "parallel_for", load_sources)
    monkeypatch.setattr(pk, "ScratchView2D", lambda _, *shape: np.zeros(shape))
    monkeypatch.setattr(pk, "ScratchView3D", lambda _, *shape: np.zeros(shape))

    columns = []

    class SourceRow:
        def __getitem__(self, column):
            columns.append(column)
            return np.ones(5)[column]

    team = SimpleNamespace(
        league_rank=lambda: 1,
        team_scratch=lambda _: None,
        team_barrier=lambda: None,
    )
    name = "p2g_hybrid" if with_normals else "p2g_hybrid_sans_normals"
    workunit = getattr(workunits, f"{name}_{dtype}")
    kwargs = {"nj": np.ones((3, 5))} if with_normals else {}
    workunit(
        team_member=team,
        yj=[SourceRow() for _ in range(3)],
        qj=np.ones((6 if with_normals else 3, 5)),
        H=None,
        H_shape=[4, 4, 4],
        window_P=2,
        periodicity=0,
        cell_size=5,
        num_cells=[4, 4, 4],
        nonempty_cell_index=None,
        cell_index=[21],
        threads=1,
        dim_f=6 if with_normals else 3,
        dim_H=12,
        cell_chunk_size=4,
        chunks_per_cell=2,
        **kwargs,
    )

    assert columns == [4, 4, 4]
