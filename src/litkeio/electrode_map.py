"""Litke electrode maps: coordinates, disconnected electrodes, adjacency.

Electrodes are numbered 1..N, the same as reader channels (electrode n is
channel n; TTL channel 0 has no coordinate). Boards are classified from the
array ID (see layout._classify_array): 60 um -> 512 map, 30 um -> 519 map,
120 um -> 4 x 519 map.

Every function takes an optional keyword num_electrodes (TTL excluded, as in
reader.num_electrodes). When given, it must match the board implied by the
array ID; when omitted, no check is made.
"""

from numbers import Integral, Real
from pathlib import Path

import numpy as np

from litkeio._maps import DISCONNECTED_519, MAP_512, MAP_519
from litkeio.layout import _classify_array

MAP_519_120UM = 4 * MAP_519
MAP_519_120UM.flags.writeable = False

_MAPS = {60: MAP_512, 30: MAP_519, 120: MAP_519_120UM}

# Ring-1 cutoff, in units of pitch. Rows of the maps are offset by pitch / 2
# and spaced one pitch apart, so adjacent electrodes fall in 'distance shells'
# at 1, 1.118, 1.80, 2.0, and 2.24 x pitch. 1.2 sits between the 1.118 and 1.80
# shells, and reproduces ARSP's hardcoded adjacency tables on every row of both
# electrode maps.
RING1_CUTOFF = 1.2


def _resolve_map(
    array_id: int,
    num_electrodes: int | None,
) -> tuple[np.ndarray, int]:
    """Return (coordinates, pitch_um) for an array ID, validating the board."""
    pitch_um = _classify_array(array_id)
    if pitch_um is None:
        raise ValueError(
            f'Unrecognized array ID {array_id}: no Litke electrode map.'
        )

    coords = _MAPS[pitch_um]
    if num_electrodes is not None and num_electrodes != len(coords):
        raise ValueError(
            f'Array ID {array_id} is a {len(coords)}-electrode board '
            f'({pitch_um} um), but num_electrodes is {num_electrodes}.'
        )

    return coords, pitch_um


def get_electrode_coordinates(
    array_id: int,
    *,
    num_electrodes: int | None = None,
) -> np.ndarray:
    """Electrode coordinates for an array.

    Args:
        array_id: Array ID from the header.
        num_electrodes: Optional electrode count (TTL excluded) to check
            against the board implied by array_id.

    Returns:
        np.ndarray: Read-only (N, 2) float array of (x, y) in um; row i is
            electrode i + 1.

    Raises:
        ValueError: If array_id is unrecognized, or num_electrodes does not
            match its board.
    """
    coords, _ = _resolve_map(array_id, num_electrodes)
    return coords


def get_disconnected_electrodes(
    array_id: int,
    *,
    num_electrodes: int | None = None,
) -> frozenset[int]:
    """Electrodes with no physical connection on this array type.

    519 boards (30 and 120 um) share one set; the 512 board has none.

    Args:
        array_id: Array ID from the header.
        num_electrodes: Optional electrode count (TTL excluded) to check
            against the board implied by array_id.

    Returns:
        frozenset[int]: Electrode numbers.

    Raises:
        ValueError: If array_id is unrecognized, or num_electrodes does not
            match its board.
    """
    _, pitch_um = _resolve_map(array_id, num_electrodes)
    if pitch_um == 60:
        return frozenset()
    return DISCONNECTED_519


def get_adjacent_electrodes(
    array_id: int,
    electrodes=None,
    radius: int = 1,
    *,
    num_electrodes: int | None = None,
) -> list[list[int]]:
    """Neighbouring electrodes, computed from the coordinates.

    Ring 1 is every electrode within RING1_CUTOFF x pitch (the 6 nearest in
    the interior). radius=k returns every electrode within k hops on the
    ring-1 graph. Adjacency is purely geometric: disconnected electrodes are
    included.

    Args:
        array_id: Array ID from the header.
        electrodes: Electrode numbers (1..N) to look up, in any order,
            repeats allowed. None means all electrodes, 1..N.
        radius: Number of hops, an integer >= 1.
        num_electrodes: Optional electrode count (TTL excluded) to check
            against the board implied by array_id.

    Returns:
        list[list[int]]: One list per requested electrode, in input order;
            each holds its neighbours' electrode numbers in ascending order,
            excluding the electrode itself.

    Raises:
        ValueError: If array_id is unrecognized, num_electrodes does not
            match its board, radius is not an integer >= 1, or an electrode
            is out of range.
    """
    coords, pitch_um = _resolve_map(array_id, num_electrodes)
    n_electrodes = len(coords)

    if (
        isinstance(radius, bool)
        or not isinstance(radius, Integral)
        or radius < 1
    ):
        raise ValueError(f'radius must be an integer >= 1. Got {radius!r}.')

    if electrodes is None:
        targets = list(range(1, n_electrodes + 1))
    else:
        targets = [
            _validate_electrode(electrode, n_electrodes) for electrode in electrodes
        ]

    # (n, n) pairwise distances by broadcasting (n, 1, 2) against (1, n, 2).
    diff = coords[:, None, :] - coords[None, :, :]
    # Essentially sqrt(xdiff**2 + ydiff**2) to get the euclidian distance
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    # Mask out the target electrode (>0) and all electrodes further than ring1 *pitch.
    ring1 = (dist > 0) & (dist <= RING1_CUTOFF * pitch_um)

    # reachable[a, b] is True when electrode b + 1 can be reached from
    # electrode a + 1 in at most the current number of hops. One hop: ring 1.
    reachable = ring1.copy()

    # Each extra hop: b becomes reachable from a if some electrode m is
    # already reachable from a and b is in m's ring 1. The matrix product
    # counts those intermediate electrodes:
    #     n_paths[a, b] = sum over m of reachable[a, m] * ring1[m, b]
    # so n_paths > 0 means at least one path exists. float32, not int: NumPy's
    # integer matmul skips BLAS (~240x slower at 519 x 519). The counts are
    # whole numbers <= n_electrodes, which float32 holds exactly (to 2**24).
    ring1_counts = ring1.astype(np.float32)
    for hop in range(2, radius + 1):
        n_paths = reachable.astype(np.float32) @ ring1_counts
        reachable_in_one_more_hop = n_paths > 0
        reachable = reachable | reachable_in_one_more_hop

    # Hops can go out and come back (a -> m -> a), so remove each electrode
    # from its own neighbour list.
    is_self = np.eye(n_electrodes, dtype=bool)
    reachable = reachable & ~is_self

    # Turn each target's True/False row into electrode numbers. Row and
    # column index = electrode number - 1.
    electrode_numbers = np.arange(1, n_electrodes + 1)
    neighbours = []
    for electrode in targets:
        row = reachable[electrode - 1]
        neighbours.append(electrode_numbers[row].tolist())

    return neighbours


def _validate_electrode(electrode, n_electrodes: int) -> int:
    """Check one electrode number is an integer in 1..n_electrodes; return it."""
    if (
        isinstance(electrode, bool)
        or not isinstance(electrode, Real)
        or not float(electrode).is_integer()
    ):
        raise ValueError(f'Electrode must be an integer. Got {electrode!r}.')
    # Via float: the checks above guarantee an integral value, and float()
    # accepts any Real (int() alone does not type-check for Real).
    electrode = int(float(electrode))
    if not 1 <= electrode <= n_electrodes:
        raise ValueError(
            f'Electrode must be between 1 and {n_electrodes}. Got {electrode}.'
        )
    return electrode


def export_electrode_map(
    array_id: int,
    out_path,
    *,
    num_electrodes: int | None = None,
    overwrite: bool = False,
) -> Path:
    """Write the (N, 2) coordinate array to a .npy file.

    Args:
        array_id: Array ID from the header.
        out_path: Destination; '.npy' is appended if missing (np.save).
        num_electrodes: Optional electrode count (TTL excluded) to check
            against the board implied by array_id.
        overwrite: Replace an existing file if True.

    Returns:
        Path: The file written.

    Raises:
        ValueError: If array_id is unrecognized, or num_electrodes does not
            match its board.
        FileExistsError: If the file exists and overwrite is False.
    """
    coords, _ = _resolve_map(array_id, num_electrodes)

    out_path = Path(out_path)
    if out_path.suffix != '.npy':
        out_path = out_path.with_name(out_path.name + '.npy')
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f'{out_path} already exists; pass overwrite=True to replace it.'
        )

    np.save(out_path, coords)
    return out_path
