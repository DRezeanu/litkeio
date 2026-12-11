from pathlib import Path
import warnings
from litkeio.reader import LitkeReader
from litkeio.header import encode_entry, _validate_scalar
from litkeio.layout import ArrayGeometry, get_array_geometry
from litkeio.writer import LitkeWriter
from test_header import make_header, make_header_obj
from test_unpack import (
    pack_frame,
    unpack_frames,
    create_groups,
    geometry_even,
    geometry_odd,
)
import pytest
import numpy as np
import random

DEFAULT_LENGTHS = (250, 100, 37)
DEFAULT_SECONDS = (100, 3700, 7300)


def edge_channels(n_channels):
    """TTL, first electrodes, a middle one, and the last two channels."""
    return [0, 1, 2, 100, n_channels - 2, n_channels - 1]

file_indices = [0,1,2]
n_samples = [100, 82, 33]
seams = list(np.cumsum(n_samples))[:-1]


@pytest.fixture
def odd_dataset(tmp_path):
    return _build_dataset(tmp_path, 'data001', geometry_odd)



@pytest.fixture
def odd_dataset_short(tmp_path):
    return _build_dataset(tmp_path, 'data003', geometry_odd, 400)



def make_bin_file(
    file_idx: int,
    n_samples: int,
    geometry: ArrayGeometry,
    header_n_samples: int | None = None,
):
    n_groups = geometry.n_groups
    groups = [create_groups(n_groups, i) for i in range(n_samples)]
    frame_bytes = b''.join(
        [pack_frame(groups[i], 10, geometry.raw_ttl_channel) for i in range(n_samples)]
    )

    if file_idx == 0:
        header = make_header_obj(geometry.array_id, geometry.num_channels)
        time_base = _validate_scalar(header.time_base)
        seconds = _validate_scalar(header.seconds)
        comment = _validate_scalar(header.comment)
        format = _validate_scalar(header.format)
        dataset_id = _validate_scalar(header.dataset_id)

        t1 = time_base.to_bytes(4, 'big') + seconds.to_bytes(8, 'big')
        if len(comment) % 2 == 0:
            t2 = comment.encode('utf-8')
        else:
            t2 = f'{comment} '.encode('utf-8')

        t3 = format.to_bytes(4, 'big')
        t4 = header.num_electrodes.to_bytes(4, 'big')\
            + header.array_id.to_bytes(4,'big')
        t5 = header.sample_rate.to_bytes(4, 'big')
        t6 = int(0).to_bytes(8, 'big')
        t7 = dataset_id.encode('utf-8')
        t8 = header.trigger_v2
        if header_n_samples is None:
            t499 = n_samples.to_bytes(4, 'big')
        else:
            t499 = header_n_samples.to_bytes(4, 'big')

        tp = [
            (1, t1),
            (2, t2),
            (3, t3),
            (4, t4),
            (5, t5),
            (6, t6),
            (7, t7),
            (8, t8),
            (499, t499),
        ]
        entries = [encode_entry(tag, payload) for tag, payload in tp]
        header_bytes = make_header(*entries)
        file_bytes = header_bytes + frame_bytes
    else:
        file_bytes = frame_bytes

    return file_bytes, frame_bytes


def _build_dataset(tmp_path, name, geometry, header_n_samples: int | None = None):

    tmp_path = tmp_path / name
    tmp_path.mkdir()
    if header_n_samples is None:
        header_n_samples = sum(n_samples)
    all_frame_bytes = []
    for i in file_indices:
        file_bytes, frame_bytes = make_bin_file(
            i,
            n_samples[i],
            geometry,
            header_n_samples if i == 0 else None,
        )
        all_frame_bytes.append(frame_bytes)
        datafile_name = f'{name}{i:03}.bin'
        datafile_path = tmp_path / datafile_name
        with open(datafile_path, 'wb') as f:
            f.write(file_bytes)

    return tmp_path, all_frame_bytes


def _build_folders(
    tmp_path: Path,
    geometry: ArrayGeometry,
    seconds_list: tuple[int, ...] = DEFAULT_SECONDS,
    lengths: tuple[int, ...] = DEFAULT_LENGTHS,
    bin_file_n_samples: int = 100,
):

    assert len(seconds_list) == len(lengths)

    rng = np.random.default_rng(seed=0)
    folders = []
    data_arrays = []
    for k in range(len(lengths)):
        folder_path = tmp_path / f'data00{k}'
        folders.append(folder_path)

        header = make_header_obj(
            geometry.array_id,
            geometry.num_channels,
            seconds=seconds_list[k],
            dataset_id=f'data00{k}',
        )

        data = rng.integers(
            low = -2048,
            high = 2048,
            size = (lengths[k], geometry.num_channels),
            dtype=np.int16,
        )
        data_arrays.append(data)

        with LitkeWriter(
            header,
            tmp_path,
            f'data00{k}',
            bin_file_n_samples=bin_file_n_samples,
        ) as lw:
            lw.write_samples(data)

    return folders, data_arrays


BOARDS = pytest.mark.parametrize(
    'geometry', [geometry_odd, geometry_even], ids=['512_board', '519_board']
)


def test_real_dataset_full_and_subset(real_bin_dir):
    reader = LitkeReader(Path(real_bin_dir))
    samples = min(reader.length, 100_000)
    subset = edge_channels(reader.num_channels)

    assert reader.length == sum([h.stat().st_size for h in reader.handles])\
                            // reader.geometry.frame_bytes
    assert reader.array_id == reader.header.array_id
    assert reader.num_channels == reader.header.num_electrodes
    assert reader.num_electrodes == reader.num_channels - 1
    assert reader.raw_ttl_channel == (reader.num_channels == 513)

    full = reader.get_data(0, samples)
    partial = reader.get_data(0, samples, channels=subset)
    assert (partial == full[:, subset]).all()

    chunked = LitkeReader(Path(real_bin_dir), chunk_samples = 997).get_data(0, samples)
    assert (chunked == full).all()


def test_real_dataset_seam_reads(real_bin_dir):
    reader = LitkeReader(Path(real_bin_dir))
    seams = reader.sample_number_list[:-1]
    subset = edge_channels(reader.num_channels)

    for seam in seams:
        start = seam - 1000
        n = 5_000
        full_data = reader.get_data(start, n)
        partial_data = reader.get_data(start, n, subset)

        assert full_data.shape == (n, reader.num_channels)
        assert partial_data.shape == (n, len(subset))
        assert (partial_data == full_data[:, subset]).all()


def test_interrupted_write(odd_dataset_short):
    # Header n_samples disagrees with the files; length comes from file sizes.
    odd_path, odd_frame_bytes = odd_dataset_short
    odd_reader = LitkeReader(odd_path)
    assert odd_reader.length\
            == sum(len(f) // geometry_odd.frame_bytes for f in odd_frame_bytes)


@BOARDS
def test_normal_write(tmp_path, geometry):
    path, frame_bytes = _build_dataset(tmp_path, 'data001', geometry)
    reader = LitkeReader(path)
    expected = unpack_frames(b''.join(frame_bytes), geometry)

    assert reader.length\
            == sum(len(f) // geometry.frame_bytes for f in frame_bytes)
    assert reader.array_id == geometry.array_id
    assert reader.num_electrodes == geometry.num_electrodes
    assert reader.raw_ttl_channel == geometry.raw_ttl_channel
    assert (reader.get_data(0, sum(n_samples)) == expected).all()
    for seam in seams:
        start = seam-20
        assert (reader.get_data(start, 30) == expected[start:start+30]).all()


def test_chunked_read(odd_dataset):
    odd_path, odd_frame_bytes = odd_dataset
    chunked_reader = LitkeReader(odd_path, chunk_samples = 7)
    expected = unpack_frames(b''.join(odd_frame_bytes), geometry_odd)
    subset = edge_channels(chunked_reader.num_channels)

    assert (chunked_reader.get_data(0, sum(n_samples)) == expected).all()
    assert (
        chunked_reader.get_data(0, sum(n_samples), channels=subset)\
        == expected[:, subset]
    ).all()


def test_single_file_read(odd_dataset):
    odd_path, odd_frame_bytes =  odd_dataset
    files = sorted([f for f in odd_path.iterdir()])

    for idx, file in enumerate(files):
        if file.is_file() and file.name.endswith('.bin'):
            reader = LitkeReader(file)
            assert reader.length == n_samples[idx]
            assert reader.array_id == 504
            assert reader.num_electrodes == 512
            assert reader.raw_ttl_channel
            assert (
                reader.get_data(0, n_samples[idx])\
                == unpack_frames(odd_frame_bytes[idx], geometry_odd)
            ).all()


def test_row_major(odd_dataset):
    path, _ = odd_dataset
    reader = LitkeReader(path)

    assert (
        LitkeReader(path, is_row_major=True).get_data(0, 50)\
        == reader.get_data(0,50).T
    ).all() 



@BOARDS
def test_channel_subset(tmp_path, geometry):
    # edge_channels covers TTL, a shared 3-byte group and the last channel.
    path, _ = _build_dataset(tmp_path, 'data001', geometry)
    reader = LitkeReader(path)
    subset = edge_channels(reader.num_channels)
    shuffled_subset = subset.copy()
    random.shuffle(shuffled_subset)

    # In order
    assert (
        reader.get_data(0, sum(n_samples), channels=subset)\
        == reader.get_data(0, sum(n_samples))[:, subset]
    ).all()

    # Out of order returns sorted
    assert (
        reader.get_data(0, sum(n_samples), channels=shuffled_subset)\
        == reader.get_data(0, sum(n_samples))[:, subset]
    ).all()


def test_channel_subset_over_seam(odd_dataset):
    path, _ = odd_dataset
    reader = LitkeReader(path)
    subset = edge_channels(reader.num_channels)

    for seam in seams:
        start = seam - 20
        assert (
            reader.get_data(start, 30, channels=subset)\
            == reader.get_data(0, sum(n_samples))[start:start+30, subset]
        ).all()


def test_get_data_for_electrode(odd_dataset):
    path, _ = odd_dataset
    col_major_reader = LitkeReader(path)
    row_major_reader = LitkeReader(path, is_row_major=True)
    electrode = 1

    assert (
        col_major_reader.get_data_for_electrode(electrode, 0, sum(n_samples))\
        == col_major_reader.get_data(0, sum(n_samples))[:, electrode]
    ).all()
    assert (
        row_major_reader.get_data_for_electrode(electrode, 0, sum(n_samples))\
        == row_major_reader.get_data(0, sum(n_samples))[electrode, :]
    ).all()
    assert (
        col_major_reader.get_data_for_electrode(electrode, 0, sum(n_samples)).T\
        == row_major_reader.get_data(0, sum(n_samples))[electrode, :]
    ).all()
    assert (
        row_major_reader.get_data_for_electrode(electrode, 0, sum(n_samples)).T\
        == col_major_reader.get_data(0, sum(n_samples))[:, electrode]
    ).all()


def test_channel_out_of_range(odd_dataset):

    path, _ = odd_dataset
    reader = LitkeReader(path)

    with pytest.raises(ValueError, match='Channel must be between'):
        reader.get_data(0, sum(n_samples), channels=[1,2,geometry_odd.num_channels])


def test_multi_folder_read(tmp_path):
    folders, data_arrays = _build_folders(tmp_path, geometry_odd)
    reader = LitkeReader(folders)
    channels = edge_channels(geometry_odd.num_channels)
    expected = np.vstack(data_arrays)

    assert reader.length == sum(DEFAULT_LENGTHS)
    assert (reader.get_data(0, reader.length) == expected).all()

    seams = reader.sample_number_list[:-1]
    folder_seams = np.cumsum(DEFAULT_LENGTHS)[:-1]
    assert all(s in seams for s in folder_seams)
    assert reader.segment_starts == [0, *folder_seams]

    n_read = 20

    for seam in seams:
        start = seam - n_read//2
        assert (reader.get_data(start, n_read)\
                == expected[start:start+n_read, :]).all()
        assert (reader.get_data(start, n_read, channels = channels)\
                == expected[start:start+n_read, channels]).all()


def test_list_of_one(tmp_path: Path):
    seconds = (200,)
    lengths = (1000,)
    folders, _ = _build_folders(
        tmp_path,
        geometry_odd,
        seconds_list = seconds,
        lengths = lengths,
    )

    list_reader = LitkeReader(folders)
    single_reader = LitkeReader(folders[0])

    assert list_reader.header == single_reader.header
    assert (list_reader.get_data(0, lengths[0])\
            == single_reader.get_data(0, lengths[0])).all()


def test_reverse_folder_order(tmp_path: Path):
    folders, data_arrays = _build_folders(tmp_path, geometry_odd)

    reverse_folders = folders[::-1]
    reverse_arrays = data_arrays[::-1]

    with pytest.warns(UserWarning, match = 'starts before folder'):
        reader = LitkeReader(reverse_folders)

    assert (
        reader.get_data(0, sum(DEFAULT_LENGTHS))\
        == np.vstack(reverse_arrays)
    ).all()


def test_strict_mode_passthrough(tmp_path: Path):
    folders, _ = _build_folders(
        tmp_path,
        geometry_odd,
        seconds_list = (100, 100, 200),
    )

    with pytest.warns(UserWarning, match = 'same start time'):
        LitkeReader(folders)

    with pytest.raises(ValueError, match = 'same start time'):
         LitkeReader(folders, strict = True)

    clean_path = tmp_path / 'clean'
    good_folders, data_arrays = _build_folders(clean_path, geometry_odd)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        reader = LitkeReader(good_folders, strict = True)
        assert reader.length == sum(DEFAULT_LENGTHS)
        assert (
            reader.get_data(0, sum(DEFAULT_LENGTHS))\
            == np.vstack(data_arrays)
        ).all()


@pytest.mark.parametrize(
    'array_id, num_channels, pitch_um',
    [(504, 513, 60), (9999, 513, None)],
)
def test_reader_pitch_um(tmp_path, array_id, num_channels, pitch_um):
    # Unknown array ids must still open (0.1.0 behavior); pitch_um is None.
    geometry = get_array_geometry(make_header_obj(array_id, num_channels))
    folder, _ = _build_dataset(tmp_path, 'data000', geometry)
    with LitkeReader(folder) as reader:
        assert reader.pitch_um == pitch_um
        assert reader.array_id == array_id
