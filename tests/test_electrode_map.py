import numpy as np
import pytest

from litkeio.electrode_map import (
    RING1_CUTOFF,
    export_electrode_map,
    get_adjacent_electrodes,
    get_disconnected_electrodes,
    get_electrode_coordinates,
)
from litkeio.layout import get_array_geometry
from test_header import make_header_obj

DISCONNECTED_519 = frozenset({1, 130, 259, 260, 389, 390, 519})

# (array_id, n_electrodes, pitch_um)
BOARDS = [(504, 512, 60), (1501, 519, 30), (1601, 519, 120), (3501, 519, 120)]


@pytest.mark.parametrize('array_id, n_electrodes, pitch_um', BOARDS)
def test_coordinate_shape(array_id, n_electrodes, pitch_um):
    coords = get_electrode_coordinates(array_id)
    assert coords.shape == (n_electrodes, 2)


@pytest.mark.parametrize('array_id', [1601, 3501])
def test_120um_map_is_4x_30um(array_id):
    np.testing.assert_array_equal(
        get_electrode_coordinates(array_id),
        4 * get_electrode_coordinates(1501),
    )


@pytest.mark.parametrize('array_id, n_electrodes, pitch_um', BOARDS)
def test_nearest_neighbour_is_pitch(array_id, n_electrodes, pitch_um):
    coords = get_electrode_coordinates(array_id)
    dist = np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    np.testing.assert_allclose(dist.min(axis=1), pitch_um)


@pytest.mark.parametrize('array_id', [504, 1501, 3501])
def test_coordinates_read_only(array_id):
    coords = get_electrode_coordinates(array_id)
    assert not coords.flags.writeable
    with pytest.raises(ValueError):
        coords[0, 0] = 0.0


@pytest.mark.parametrize(
    'array_id, expected',
    [
        (504, frozenset()),
        (1501, DISCONNECTED_519),  # ARSP returns set() here (bug, fixed)
        (1601, DISCONNECTED_519),
        (3501, DISCONNECTED_519),
    ],
)
def test_disconnected_electrodes(array_id, expected):
    result = get_disconnected_electrodes(array_id)
    assert isinstance(result, frozenset)
    assert result == expected


@pytest.mark.parametrize('array_id', [100, 3000, 9999])
@pytest.mark.parametrize(
    'call',
    [
        lambda array_id, tmp_path: get_electrode_coordinates(array_id),
        lambda array_id, tmp_path: get_disconnected_electrodes(array_id),
        lambda array_id, tmp_path: get_adjacent_electrodes(array_id),
        lambda array_id, tmp_path: export_electrode_map(
            array_id, tmp_path / 'map.npy'
        ),
    ],
)
def test_unknown_array_id_raises(tmp_path, array_id, call):
    with pytest.raises(ValueError, match='Unrecognized array ID'):
        call(array_id, tmp_path)
    assert not (tmp_path / 'map.npy').exists()


@pytest.mark.parametrize('array_id, wrong_n', [(504, 519), (1501, 512), (3501, 512)])
@pytest.mark.parametrize(
    'func',
    [get_electrode_coordinates, get_disconnected_electrodes, get_adjacent_electrodes],
)
def test_num_electrodes_mismatch_raises(array_id, wrong_n, func):
    with pytest.raises(ValueError, match='num_electrodes'):
        func(array_id, num_electrodes=wrong_n)


@pytest.mark.parametrize(
    'array_id, num_channels',
    [(504, 513), (1501, 520), (3501, 520)],
)
def test_num_electrodes_from_geometry_passes(array_id, num_channels):
    # The reader-side value (TTL excluded) is what callers pass.
    geometry = get_array_geometry(make_header_obj(array_id, num_channels))
    coords = get_electrode_coordinates(
        array_id, num_electrodes=geometry.num_electrodes
    )
    assert len(coords) == geometry.num_electrodes


def _distances(array_id):
    coords = get_electrode_coordinates(array_id)
    return np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))


@pytest.mark.parametrize('array_id, n_electrodes, pitch_um', BOARDS)
def test_ring1_shells_and_counts(array_id, n_electrodes, pitch_um):
    adj = get_adjacent_electrodes(array_id)
    dist = _distances(array_id)
    assert len(adj) == n_electrodes

    shells = set()
    for row_index, row in enumerate(adj):
        for neighbour in row:
            shells.add(round(dist[row_index, neighbour - 1] / pitch_um, 3))
    assert shells == {1.0, 1.118}

    counts = np.array([len(row) for row in adj])
    assert counts.max() == 6
    assert counts.min() >= 2


@pytest.mark.parametrize('array_id', [504, 1501])
@pytest.mark.parametrize('radius', [1, 2, 3])
def test_adjacency_symmetric_no_self_sorted(array_id, radius):
    adj = get_adjacent_electrodes(array_id, radius=radius)
    for electrode, row in enumerate(adj, start=1):
        assert electrode not in row
        assert row == sorted(row)
        assert len(set(row)) == len(row)
        for neighbour in row:
            assert electrode in adj[neighbour - 1]


@pytest.mark.parametrize('array_id', [504, 1501])
@pytest.mark.parametrize('radius', [2, 3])
def test_radius_is_hops(array_id, radius):
    # k hops = (k-1)-hop reach plus the ring 1 of everything in it, minus self.
    prev = get_adjacent_electrodes(array_id, radius=radius - 1)
    ring1 = get_adjacent_electrodes(array_id, radius=1)
    current = get_adjacent_electrodes(array_id, radius=radius)
    for electrode in range(1, len(ring1) + 1):
        expected = set(prev[electrode - 1])
        for neighbour in prev[electrode - 1]:
            expected |= set(ring1[neighbour - 1])
        expected.discard(electrode)
        assert set(current[electrode - 1]) == expected


def test_radius2_interior_count():
    # Interior electrode of a 6-neighbour lattice: 6 + 12 within two hops.
    adj1 = get_adjacent_electrodes(1501, radius=1)
    adj2 = get_adjacent_electrodes(1501, radius=2)
    interior = [
        electrode for electrode in range(1, 520)
        if len(adj1[electrode - 1]) == 6
        and all(len(adj1[neighbour - 1]) == 6 for neighbour in adj1[electrode - 1])
    ]
    assert interior
    for electrode in interior:
        assert len(adj2[electrode - 1]) == 18


def test_adjacency_scale_invariant():
    # Same lattice at 30 and 120 um: identical neighbour lists.
    assert get_adjacent_electrodes(1501, radius=2) == get_adjacent_electrodes(
        3501, radius=2
    )


@pytest.mark.parametrize('array_id', [504, 1501])
def test_subset_matches_full_rows(array_id):
    full = get_adjacent_electrodes(array_id, radius=2)
    targets = [7, 2, 300, 2, 1, len(full)]
    subset = get_adjacent_electrodes(array_id, targets, radius=2)
    assert subset == [full[electrode - 1] for electrode in targets]


def test_subset_accepts_numpy_and_integral_floats():
    full = get_adjacent_electrodes(1501)
    assert get_adjacent_electrodes(1501, np.array([5, 10])) == [full[4], full[9]]
    assert get_adjacent_electrodes(1501, [5.0]) == [full[4]]


@pytest.mark.parametrize('bad', [0, 520, -1, 2.5, True, 'a'])
def test_bad_electrode_raises(bad):
    with pytest.raises(ValueError):
        get_adjacent_electrodes(1501, [1, bad])


@pytest.mark.parametrize('bad', [0, -1, 1.0, 1.5, True, None])
def test_bad_radius_raises(bad):
    with pytest.raises(ValueError, match='radius'):
        get_adjacent_electrodes(1501, radius=bad)


def test_ring1_cutoff_between_shells():
    # Guards the constant: it must separate the 1.118 and 1.80 shells.
    assert 1.118 < RING1_CUTOFF < 1.802


@pytest.mark.parametrize('array_id', [504, 1501, 3501])
def test_export_round_trip(tmp_path, array_id):
    out = export_electrode_map(array_id, tmp_path / 'map.npy')
    assert out == tmp_path / 'map.npy'
    np.testing.assert_array_equal(np.load(out), get_electrode_coordinates(array_id))


def test_export_appends_suffix(tmp_path):
    out = export_electrode_map(1501, tmp_path / 'map')
    assert out == tmp_path / 'map.npy'
    assert out.exists()


def test_export_overwrite(tmp_path):
    path = tmp_path / 'map.npy'
    export_electrode_map(504, path)
    with pytest.raises(FileExistsError):
        export_electrode_map(1501, path)
    np.testing.assert_array_equal(np.load(path), get_electrode_coordinates(504))
    export_electrode_map(1501, path, overwrite=True)
    np.testing.assert_array_equal(np.load(path), get_electrode_coordinates(1501))


def test_export_num_electrodes_mismatch_writes_nothing(tmp_path):
    with pytest.raises(ValueError):
        export_electrode_map(504, tmp_path / 'map.npy', num_electrodes=519)
    assert not (tmp_path / 'map.npy').exists()


def test_top_level_exports():
    import litkeio
    from litkeio import electrode_map

    for name in [
        'get_electrode_coordinates',
        'get_adjacent_electrodes',
        'get_disconnected_electrodes',
        'export_electrode_map',
    ]:
        assert name in litkeio.__all__
        assert getattr(litkeio, name) is getattr(electrode_map, name)
