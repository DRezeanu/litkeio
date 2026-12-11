import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from litkeio import (
    LitkeReader,
    get_disconnected_electrodes,
    get_electrode_coordinates,
)
from litkeio.export import (
    export_raw,
    write_kilosort_chanmap,
    write_kilosort_probe,
)
from litkeio.layout import get_array_geometry
from test_header import make_header_obj
from test_reader import _build_dataset, _build_folders
from test_unpack import geometry_even, geometry_odd

geometry_unknown_id = get_array_geometry(make_header_obj(9999, 520))
SIDECAR_NAMES = [
    'export.json', 'export_probe.json', 'export_chanMap.mat', 'export_ttl.npy'
]

GEOMETRIES = pytest.mark.parametrize(
    'geometry', [geometry_odd, geometry_even], ids=['512_board', '519_board']
)


def _make_reader(tmp_path: Path, geometry) -> LitkeReader:
    folder, _ = _build_dataset(tmp_path, 'data000', geometry)
    return LitkeReader(folder)


def _electrodes(reader: LitkeReader) -> list[int]:
    return list(range(1, reader.num_electrodes + 1))


def _read_export(out_path: Path, shape: tuple[int, int]) -> np.ndarray:
    if out_path.suffix == '.npy':
        return np.load(out_path)
    return np.fromfile(out_path, dtype='<i2').reshape(shape)


@GEOMETRIES
@pytest.mark.parametrize('suffix', ['.bin', '.dat', '.npy'])
@pytest.mark.parametrize('order', ['samples_first', 'channels_first'])
@pytest.mark.parametrize('chunk_samples', [7, 10_000])  # uneven last chunk; one chunk
def test_round_trip(tmp_path, geometry, suffix, order, chunk_samples):
    reader = _make_reader(tmp_path, geometry)
    expected = reader.get_data(0, reader.length, channels=_electrodes(reader))
    if order == 'channels_first':
        expected = expected.T

    out_path = tmp_path / f'export{suffix}'
    export_raw(reader, out_path, order=order, chunk_samples=chunk_samples)

    exported = _read_export(out_path, expected.shape)
    assert exported.shape == expected.shape
    np.testing.assert_array_equal(exported, expected)


@GEOMETRIES
def test_raw_file_is_headerless_little_endian(tmp_path, geometry):
    reader = _make_reader(tmp_path, geometry)
    expected = reader.get_data(0, reader.length, channels=_electrodes(reader))

    out_path = tmp_path / 'export.bin'
    export_raw(reader, out_path)

    raw_bytes = out_path.read_bytes()
    assert len(raw_bytes) == reader.length * reader.num_electrodes * 2
    assert raw_bytes == expected.astype('<i2').tobytes(order='C')


def test_npy_header_dtype_and_shape(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    out_path = tmp_path / 'export.npy'
    export_raw(reader, out_path, order='channels_first')

    exported = np.load(out_path, mmap_mode='r')
    assert exported.dtype.str == '<i2'
    assert exported.shape == (reader.num_electrodes, reader.length)


def test_dat_and_bin_are_identical(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    export_raw(reader, tmp_path / 'export.bin')
    # Same stem, so the sidecars would collide.
    export_raw(reader, tmp_path / 'export.dat', write_sidecars=False)
    assert (tmp_path / 'export.bin').read_bytes() == (
        tmp_path / 'export.dat'
    ).read_bytes()


@GEOMETRIES
def test_ttl_dropped_by_default(tmp_path, geometry):
    reader = _make_reader(tmp_path, geometry)
    out_path = tmp_path / 'export.npy'
    export_raw(reader, out_path)

    exported = np.load(out_path)
    assert exported.shape == (reader.length, reader.num_electrodes)
    np.testing.assert_array_equal(
        exported, reader.get_data(0, reader.length, channels=_electrodes(reader))
    )


@GEOMETRIES
def test_ttl_kept_when_drop_ttl_false(tmp_path, geometry):
    reader = _make_reader(tmp_path, geometry)
    out_path = tmp_path / 'export.npy'
    export_raw(reader, out_path, drop_ttl=False)

    exported = np.load(out_path)
    assert exported.shape == (reader.length, reader.num_channels)
    np.testing.assert_array_equal(exported, reader.get_data(0, reader.length))


def test_explicit_channels_override_drop_ttl(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    out_path = tmp_path / 'export.npy'
    export_raw(reader, out_path, channels=[0, 5], drop_ttl=True)

    np.testing.assert_array_equal(
        np.load(out_path), reader.get_data(0, reader.length, channels=[0, 5])
    )


def test_explicit_channels_come_out_sorted(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    out_path = tmp_path / 'export.npy'
    export_raw(reader, out_path, channels=[9, 3, 5])

    np.testing.assert_array_equal(
        np.load(out_path), reader.get_data(0, reader.length, channels=[3, 5, 9])
    )


def test_single_channel_as_int(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    out_path = tmp_path / 'export.npy'
    export_raw(reader, out_path, channels=4)

    exported = np.load(out_path)
    assert exported.shape == (reader.length, 1)
    np.testing.assert_array_equal(
        exported, reader.get_data(0, reader.length, channels=[4])
    )


@GEOMETRIES
@pytest.mark.parametrize('order', ['samples_first', 'channels_first'])
def test_multi_folder_export_matches_concatenated_reads(tmp_path, geometry, order):
    folders, _ = _build_folders(tmp_path, geometry)

    per_folder = []
    for folder in folders:
        folder_reader = LitkeReader(folder)
        per_folder.append(
            folder_reader.get_data(
                0, folder_reader.length, channels=_electrodes(folder_reader)
            )
        )
    expected = np.concatenate(per_folder, axis=0)
    if order == 'channels_first':
        expected = expected.T

    out_path = tmp_path / 'export.bin'
    export_raw(folders, out_path, order=order, chunk_samples=64)

    np.testing.assert_array_equal(_read_export(out_path, expected.shape), expected)


def test_path_source_matches_reader_source(tmp_path):
    folder, _ = _build_dataset(tmp_path, 'data000', geometry_even)
    export_raw(folder, tmp_path / 'from_path.bin')
    export_raw(LitkeReader(folder), tmp_path / 'from_reader.bin')
    assert (tmp_path / 'from_path.bin').read_bytes() == (
        tmp_path / 'from_reader.bin'
    ).read_bytes()


def test_reader_source_left_usable(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    export_raw(reader, tmp_path / 'export.bin')
    # export_raw must not close a reader it was given.
    assert reader.get_data(0, 1).shape == (1, reader.num_channels)


def test_existing_file_without_overwrite_raises(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    out_path = tmp_path / 'export.bin'
    out_path.write_bytes(b'keep me')

    with pytest.raises(FileExistsError):
        export_raw(reader, out_path)
    assert out_path.read_bytes() == b'keep me'


def test_overwrite_replaces_file(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    out_path = tmp_path / 'export.bin'
    export_raw(reader, out_path)

    # A smaller export over a larger file must leave only the new data.
    export_raw(reader, out_path, channels=[1], overwrite=True)
    expected = reader.get_data(0, reader.length, channels=[1])
    assert out_path.read_bytes() == expected.astype('<i2').tobytes()


@pytest.mark.parametrize('file_name', ['export.txt', 'export', 'export.bin.gz'])
def test_bad_suffix_raises(tmp_path, file_name):
    reader = _make_reader(tmp_path, geometry_even)
    with pytest.raises(ValueError, match='must end in'):
        export_raw(reader, tmp_path / file_name)
    assert not (tmp_path / file_name).exists()


def test_directory_out_path_raises(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    directory = tmp_path / 'looks_like_a_file.bin'
    directory.mkdir()
    with pytest.raises(ValueError, match='must be a file'):
        export_raw(reader, directory)


def test_invalid_order_raises(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    out_path = tmp_path / 'export.bin'
    with pytest.raises(ValueError, match='Order must be'):
        export_raw(reader, out_path, order='electrodes_first')
    assert not out_path.exists()


@GEOMETRIES
@pytest.mark.parametrize('bad_channel', ['too_high', -1])
def test_out_of_range_channel_raises_before_file_created(
    tmp_path, geometry, bad_channel
):
    reader = _make_reader(tmp_path, geometry)
    if bad_channel == 'too_high':
        bad_channel = reader.num_channels  # one past the last channel
    out_path = tmp_path / 'export.bin'
    with pytest.raises(ValueError, match='Channels must be between'):
        export_raw(reader, out_path, channels=[1, bad_channel])
    assert not out_path.exists()


def test_row_major_reader_raises(tmp_path):
    folder, _ = _build_dataset(tmp_path, 'data000', geometry_even)
    reader = LitkeReader(folder, is_row_major=True)
    out_path = tmp_path / 'export.bin'
    with pytest.raises(ValueError, match='column_major'):
        export_raw(reader, out_path)
    assert not out_path.exists()


# ---- Sidecars ---------------------------------------------------------------


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def test_sidecars_written_by_default(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    export_raw(reader, tmp_path / 'export.bin')
    for name in SIDECAR_NAMES:
        assert (tmp_path / name).is_file()


def test_no_sidecars_when_disabled(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    export_raw(reader, tmp_path / 'export.bin', write_sidecars=False)
    for name in SIDECAR_NAMES:
        assert not (tmp_path / name).exists()


def test_existing_sidecar_without_overwrite_raises_before_export(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    (tmp_path / 'export_probe.json').write_text('keep me')
    with pytest.raises(FileExistsError, match='export_probe.json'):
        export_raw(reader, tmp_path / 'export.bin')
    assert not (tmp_path / 'export.bin').exists()
    assert (tmp_path / 'export_probe.json').read_text() == 'keep me'


def test_overwrite_replaces_sidecars(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    export_raw(reader, tmp_path / 'export.bin')
    export_raw(reader, tmp_path / 'export.bin', channels=[2, 3], overwrite=True)
    metadata = _load_json(tmp_path / 'export.json')
    assert metadata['channels'] == [2, 3]


@GEOMETRIES
@pytest.mark.parametrize('chunk_samples', [7, 10_000])
@pytest.mark.parametrize(
    'channels, drop_ttl',
    [(None, True), (None, False), ([3, 5], True), ([0, 3], True)],
    ids=['electrodes', 'with_ttl', 'subset', 'subset_with_ttl'],
)
def test_ttl_sidecar_is_channel_zero(
    tmp_path, geometry, chunk_samples, channels, drop_ttl
):
    reader = _make_reader(tmp_path, geometry)
    export_raw(
        reader, tmp_path / 'export.bin', channels=channels,
        drop_ttl=drop_ttl, chunk_samples=chunk_samples,
    )
    ttl = np.load(tmp_path / 'export_ttl.npy')
    assert ttl.dtype.str == '<i2'
    expected = reader.get_data(0, reader.length, channels=[0])[:, 0]
    np.testing.assert_array_equal(ttl, expected)


def test_export_unchanged_by_ttl_read_alongside(tmp_path):
    # With TTL dropped, channel 0 is read for the sidecar but must not
    # appear in the export.
    reader = _make_reader(tmp_path, geometry_even)
    export_raw(reader, tmp_path / 'with.bin')
    export_raw(reader, tmp_path / 'without.bin', write_sidecars=False)
    assert (tmp_path / 'with.bin').read_bytes() == (
        tmp_path / 'without.bin'
    ).read_bytes()


@pytest.mark.parametrize('suffix', ['.bin', '.npy'])
@pytest.mark.parametrize('order', ['samples_first', 'channels_first'])
def test_metadata_loads_the_export(tmp_path, suffix, order):
    # The SpikeInterface keys alone must be enough to read the file back.
    reader = _make_reader(tmp_path, geometry_even)
    out_path = tmp_path / f'export{suffix}'
    export_raw(reader, out_path, order=order)
    metadata = _load_json(tmp_path / 'export.json')

    flat = np.fromfile(
        out_path, dtype=metadata['dtype'], offset=metadata['file_offset']
    )
    num_channels = metadata['num_channels']
    if metadata['time_axis'] == 0:
        loaded = flat.reshape(-1, num_channels)
    else:
        loaded = flat.reshape(num_channels, -1).T
    expected = reader.get_data(0, reader.length, channels=_electrodes(reader))
    np.testing.assert_array_equal(loaded, expected)


def test_metadata_fields(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    export_raw(reader, tmp_path / 'export.bin', channels=[0, 4, 2])
    metadata = _load_json(tmp_path / 'export.json')
    assert metadata['sampling_frequency'] == float(reader.header.sample_rate)
    assert metadata['num_channels'] == 3
    assert metadata['dtype'] == '<i2'
    assert metadata['channels'] == [0, 2, 4]
    assert metadata['num_samples'] == reader.length
    assert metadata['array_id'] == reader.array_id
    assert metadata['segment_starts'] == [0]
    assert metadata['dataset_names'] == ['data000']
    assert metadata['dataset_ids'] == [reader.header.dataset_id]
    assert len(metadata['start_times_utc']) == 1


def test_metadata_multi_folder(tmp_path):
    folders, _ = _build_folders(tmp_path, geometry_even)
    reader = LitkeReader(folders)
    export_raw(folders, tmp_path / 'export.bin')
    metadata = _load_json(tmp_path / 'export.json')
    assert metadata['segment_starts'] == list(reader.segment_starts)
    assert metadata['dataset_names'] == [folder.name for folder in folders]
    assert metadata['dataset_ids'] == list(reader.header.dataset_id)
    start_times = [
        datetime.fromisoformat(stamp) for stamp in metadata['start_times_utc']
    ]
    assert start_times == sorted(start_times)
    assert len(start_times) == len(folders)


def test_start_time_matches_header_seconds(tmp_path):
    reader = _make_reader(tmp_path, geometry_even)
    export_raw(reader, tmp_path / 'export.bin')
    stamp = _load_json(tmp_path / 'export.json')['start_times_utc'][0]
    reference = datetime(reader.header.time_base, 1, 1, tzinfo=timezone.utc)
    elapsed = datetime.fromisoformat(stamp) - reference
    assert elapsed.total_seconds() == reader.header.seconds


# ---- Probe files ------------------------------------------------------------

ARRAY_IDS = pytest.mark.parametrize(
    'array_id, num_electrodes',
    [(504, 512), (1501, 519), (3501, 519)],
    ids=['60um', '30um', '120um'],
)


@ARRAY_IDS
@pytest.mark.parametrize('with_ttl', [False, True])
def test_probe_json_matches_electrode_map(
    tmp_path, array_id, num_electrodes, with_ttl
):
    first = 0 if with_ttl else 1
    channels = list(range(first, num_electrodes + 1))
    probe_path = tmp_path / 'probe.json'
    write_kilosort_probe(
        probe_path, array_id=array_id, num_electrodes=num_electrodes,
        channels=channels,
    )
    probe = _load_json(probe_path)
    disconnected = get_disconnected_electrodes(array_id)
    coordinates = get_electrode_coordinates(array_id)

    assert probe['n_chan'] == len(channels)  # every column of the file
    electrodes_in_probe = [channels[column] for column in probe['chanMap']]
    assert electrodes_in_probe == [
        electrode for electrode in range(1, num_electrodes + 1)
        if electrode not in disconnected
    ]
    expected_xy = coordinates[np.array(electrodes_in_probe) - 1]
    np.testing.assert_array_equal(probe['xc'], expected_xy[:, 0])
    np.testing.assert_array_equal(probe['yc'], expected_xy[:, 1])
    assert len(probe['kcoords']) == len(probe['chanMap'])


def test_probe_json_subset_indexes_export_columns(tmp_path):
    # Electrode 1 is disconnected on 519 boards, so only 5 and 9 remain,
    # at export columns 2 and 3.
    probe_path = tmp_path / 'probe.json'
    write_kilosort_probe(
        probe_path, array_id=1501, num_electrodes=519, channels=[0, 1, 5, 9]
    )
    probe = _load_json(probe_path)
    assert probe['chanMap'] == [2, 3]
    assert probe['n_chan'] == 4


@ARRAY_IDS
@pytest.mark.parametrize('with_ttl', [False, True])
def test_chanmap_mat_fields(tmp_path, array_id, num_electrodes, with_ttl):
    first = 0 if with_ttl else 1
    channels = list(range(first, num_electrodes + 1))
    mat_path = tmp_path / 'chanMap.mat'
    write_kilosort_chanmap(
        mat_path, array_id=array_id, num_electrodes=num_electrodes,
        channels=channels, sampling_frequency=20_000,
    )
    chanmap = loadmat(mat_path, squeeze_me=True)
    n_columns = len(channels)
    disconnected = get_disconnected_electrodes(array_id)

    np.testing.assert_array_equal(chanmap['chanMap'], np.arange(1, n_columns + 1))
    np.testing.assert_array_equal(chanmap['chanMap0ind'], np.arange(n_columns))
    assert chanmap['n_chan'] == n_columns
    assert chanmap['fs'] == 20_000
    expected_connected = [
        channel != 0 and channel not in disconnected for channel in channels
    ]
    np.testing.assert_array_equal(
        chanmap['connected'].astype(bool), expected_connected
    )
    electrode_columns = np.array(channels) > 0
    coordinates = get_electrode_coordinates(array_id)
    np.testing.assert_array_equal(
        chanmap['xc'][electrode_columns], coordinates[:, 0]
    )
    np.testing.assert_array_equal(chanmap['ycoords'], chanmap['yc'])
    if with_ttl:
        assert np.isnan(chanmap['xc'][0]) and np.isnan(chanmap['yc'][0])


def test_probe_writers_respect_overwrite(tmp_path):
    for writer, name in [
        (write_kilosort_probe, 'probe.json'),
        (write_kilosort_chanmap, 'chanMap.mat'),
    ]:
        path = tmp_path / name
        path.write_text('keep me')
        extra = {'sampling_frequency': 20_000} if name.endswith('.mat') else {}
        with pytest.raises(FileExistsError):
            writer(
                path, array_id=1501, num_electrodes=519, channels=[1, 2], **extra
            )
        assert path.read_text() == 'keep me'


def test_probe_writers_reject_unknown_array(tmp_path):
    with pytest.raises(ValueError):
        write_kilosort_probe(
            tmp_path / 'probe.json', array_id=9999, num_electrodes=519,
            channels=[1],
        )


def test_unknown_array_skips_probe_files_with_warning(tmp_path):
    folder, _ = _build_dataset(tmp_path, 'data000', geometry_unknown_id)
    with pytest.warns(UserWarning, match='Skipping the Kilosort probe files'):
        export_raw(folder, tmp_path / 'export.bin')
    assert (tmp_path / 'export.bin').is_file()
    assert (tmp_path / 'export.json').is_file()
    assert (tmp_path / 'export_ttl.npy').is_file()
    assert not (tmp_path / 'export_probe.json').exists()
    assert not (tmp_path / 'export_chanMap.mat').exists()


@GEOMETRIES
def test_known_array_export_raises_no_warning(tmp_path, geometry):
    reader = _make_reader(tmp_path, geometry)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        export_raw(reader, tmp_path / 'export.bin')
