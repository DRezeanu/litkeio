import numpy as np
import pytest

from litkeio.electrode_map import (
    export_electrode_map,
    get_adjacent_electrodes,
    get_disconnected_electrodes,
    get_electrode_coordinates,
)

DISCONNECTED_519 = frozenset({1, 130, 259, 260, 389, 390, 519})


def _distances(array_id):
    coords = get_electrode_coordinates(array_id)
    return np.sqrt(((coords[:, None] - coords[None]) ** 2).sum(-1))


@pytest.mark.parametrize(
    'array_id, n_electrodes, pitch_um',
    [(504, 512, 60), (1501, 519, 30), (3501, 519, 120)],
)
def test_coordinates_shape_and_pitch(array_id, n_electrodes, pitch_um):
    coords = get_electrode_coordinates(array_id)
    assert coords.shape == (n_electrodes, 2)

    dist = _distances(array_id)
    np.fill_diagonal(dist, np.inf)
    np.testing.assert_allclose(dist.min(axis=1), pitch_um)


def test_120um_map_is_4x_30um():
    np.testing.assert_array_equal(
        get_electrode_coordinates(3501),
        4 * get_electrode_coordinates(1501),
    )


def test_coordinates_read_only():
    coords = get_electrode_coordinates(504)
    assert not coords.flags.writeable
    with pytest.raises(ValueError):
        coords[0, 0] = 0.0


@pytest.mark.parametrize(
    'array_id, expected',
    [
        (504, frozenset()),
        (1501, DISCONNECTED_519),  # ARSP returns set() here (bug, fixed)
    ],
)
def test_disconnected_electrodes(array_id, expected):
    result = get_disconnected_electrodes(array_id)
    assert isinstance(result, frozenset)
    assert result == expected


def test_unknown_array_id_raises():
    with pytest.raises(ValueError, match='Unrecognized array ID'):
        get_electrode_coordinates(9999)


def test_num_electrodes_mismatch_raises():
    with pytest.raises(ValueError, match='num_electrodes'):
        get_electrode_coordinates(504, num_electrodes=519)


@pytest.mark.parametrize(
    'array_id, n_electrodes, pitch_um', [(504, 512, 60), (1501, 519, 30)]
)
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


def test_adjacency_symmetric_no_self_sorted():
    adj = get_adjacent_electrodes(504, radius=2)
    for electrode, row in enumerate(adj, start=1):
        assert electrode not in row
        assert row == sorted(row)
        assert len(set(row)) == len(row)
        for neighbour in row:
            assert electrode in adj[neighbour - 1]


def test_radius_is_hops():
    # 2 hops = ring 1 plus the ring 1 of everything in it, minus self.
    ring1 = get_adjacent_electrodes(504, radius=1)
    current = get_adjacent_electrodes(504, radius=2)
    for electrode in range(1, len(ring1) + 1):
        expected = set(ring1[electrode - 1])
        for neighbour in ring1[electrode - 1]:
            expected |= set(ring1[neighbour - 1])
        expected.discard(electrode)
        assert set(current[electrode - 1]) == expected


def test_adjacency_scale_invariant():
    # Same lattice at 30 and 120 um: identical neighbour lists.
    assert get_adjacent_electrodes(1501, radius=2) == get_adjacent_electrodes(
        3501, radius=2
    )


def test_subset_matches_full_rows():
    full = get_adjacent_electrodes(504, radius=2)
    targets = [7, 2, 300, 2, 1, len(full)]
    subset = get_adjacent_electrodes(504, targets, radius=2)
    assert subset == [full[electrode - 1] for electrode in targets]


def test_export_round_trip(tmp_path):
    out = export_electrode_map(504, tmp_path / 'map.npy')
    assert out == tmp_path / 'map.npy'
    np.testing.assert_array_equal(np.load(out), get_electrode_coordinates(504))


def test_export_overwrite(tmp_path):
    path = tmp_path / 'map.npy'
    export_electrode_map(504, path)
    with pytest.raises(FileExistsError):
        export_electrode_map(1501, path)
    np.testing.assert_array_equal(np.load(path), get_electrode_coordinates(504))
    export_electrode_map(1501, path, overwrite=True)
    np.testing.assert_array_equal(np.load(path), get_electrode_coordinates(1501))
