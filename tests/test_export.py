import json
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
from test_unpack import geometry_odd

# Export logic does not depend on the board (test_reader covers both), so
# these tests use the 512 board, the lab's usual one.
geometry_unknown_id = get_array_geometry(make_header_obj(9999, 520))


def _make_reader(tmp_path: Path) -> LitkeReader:
    folder, _ = _build_dataset(tmp_path, 'data000', geometry_odd)
    return LitkeReader(folder)


def _electrodes(reader: LitkeReader) -> list[int]:
    return list(range(1, reader.num_electrodes + 1))


def _read_export(out_path: Path, shape: tuple[int, int]) -> np.ndarray:
    if out_path.suffix == '.npy':
        return np.load(out_path)
    return np.fromfile(out_path, dtype='<i2').reshape(shape)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


@pytest.mark.parametrize('suffix', ['.bin', '.npy'])
@pytest.mark.parametrize('order', ['samples_first', 'channels_first'])
def test_round_trip(tmp_path, suffix, order):
    reader = _make_reader(tmp_path)
    expected = reader.get_data(0, reader.length, channels=_electrodes(reader))
    if order == 'channels_first':
        expected = expected.T

    out_path = tmp_path / f'export{suffix}'
    # 215 samples in chunks of 7: several chunks and an uneven last one.
    export_raw(reader, out_path, order=order, chunk_samples=7)

    exported = _read_export(out_path, expected.shape)
    assert exported.shape == expected.shape
    np.testing.assert_array_equal(exported, expected)


@pytest.mark.parametrize('show_progress', [None, False, True])
def test_export_progress(tmp_path, capsys, show_progress):
    reader = _make_reader(tmp_path)
    out_path = tmp_path / 'export.npy'
    export_raw(reader, out_path, chunk_samples=7, show_progress=show_progress)

    captured = capsys.readouterr()
    assert captured.out == ''
    if show_progress:
        assert 'Exporting export' in captured.err
        assert 'Flushing to disk' in captured.err
        assert 'Exported export' in captured.err
        assert f'{reader.length}/{reader.length}' in captured.err
        expected = reader.get_data(0, reader.length, channels=_electrodes(reader))
        np.testing.assert_array_equal(np.load(out_path), expected)
    else:
        assert captured.err == ''


@pytest.mark.parametrize('drop_ttl', [True, False])
def test_drop_ttl(tmp_path, drop_ttl):
    reader = _make_reader(tmp_path)
    out_path = tmp_path / 'export.npy'
    export_raw(reader, out_path, drop_ttl=drop_ttl)

    first_channel = 1 if drop_ttl else 0
    expected = reader.get_data(
        0, reader.length, channels=list(range(first_channel, reader.num_channels))
    )
    np.testing.assert_array_equal(np.load(out_path), expected)


def test_multi_folder_export_matches_concatenated_reads(tmp_path):
    folders, _ = _build_folders(tmp_path, geometry_odd)

    per_folder = []
    for folder in folders:
        folder_reader = LitkeReader(folder)
        per_folder.append(
            folder_reader.get_data(
                0, folder_reader.length, channels=_electrodes(folder_reader)
            )
        )
    expected = np.concatenate(per_folder, axis=0)

    out_path = tmp_path / 'export.bin'
    # Folders of 250, 100 and 37 samples: chunks of 64 cross both seams.
    export_raw(folders, out_path, chunk_samples=64)

    np.testing.assert_array_equal(_read_export(out_path, expected.shape), expected)


@pytest.mark.parametrize('existing_name', ['export.bin', 'export_probe.json'])
def test_existing_file_without_overwrite_raises(tmp_path, existing_name):
    reader = _make_reader(tmp_path)
    existing = tmp_path / existing_name
    existing.write_text('keep me')

    with pytest.raises(FileExistsError, match=existing_name):
        export_raw(reader, tmp_path / 'export.bin')
    assert existing.read_text() == 'keep me'
    if existing_name != 'export.bin':
        # Every output path is checked before any file is created.
        assert not (tmp_path / 'export.bin').exists()


# ---- Sidecars ---------------------------------------------------------------


@pytest.mark.parametrize(
    'drop_ttl', [True, False], ids=['ttl_read_alongside', 'ttl_in_export']
)
def test_ttl_sidecar_is_channel_zero(tmp_path, drop_ttl):
    reader = _make_reader(tmp_path)
    export_raw(
        reader, tmp_path / 'export.bin', drop_ttl=drop_ttl, chunk_samples=7
    )
    ttl = np.load(tmp_path / 'export_ttl.npy')
    assert ttl.dtype.str == '<i2'
    expected = reader.get_data(0, reader.length, channels=[0])[:, 0]
    np.testing.assert_array_equal(ttl, expected)


@pytest.mark.parametrize(
    'suffix, order',
    [('.bin', 'samples_first'), ('.npy', 'channels_first')],
)
def test_metadata_loads_the_export(tmp_path, suffix, order):
    # The SpikeInterface keys alone must be enough to read the file back.
    reader = _make_reader(tmp_path)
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


def test_metadata_multi_folder(tmp_path):
    folders, _ = _build_folders(tmp_path, geometry_odd)
    reader = LitkeReader(folders)
    export_raw(folders, tmp_path / 'export.bin')
    metadata = _load_json(tmp_path / 'export.json')

    assert metadata['segment_starts'] == list(reader.segment_starts)
    assert metadata['dataset_names'] == [folder.name for folder in folders]
    assert metadata['dataset_ids'] == list(reader.header.dataset_id)

    # Start times are the TIME tag: seconds since 1 Jan of time_base, UTC.
    reference = datetime(reader.header.time_base, 1, 1, tzinfo=timezone.utc)
    elapsed_seconds = [
        (datetime.fromisoformat(stamp) - reference).total_seconds()
        for stamp in metadata['start_times_utc']
    ]
    assert elapsed_seconds == list(reader.header.seconds)


# ---- Probe files ------------------------------------------------------------

# 504 has no disconnected electrodes; 1501 covers their exclusion and the
# column shift a leading TTL column causes.
PROBE_CASES = pytest.mark.parametrize(
    'array_id, num_electrodes, with_ttl',
    [(504, 512, False), (1501, 519, True)],
    ids=['504_no_ttl', '1501_with_ttl'],
)


@PROBE_CASES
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


@PROBE_CASES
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


def test_unknown_array_skips_probe_files_with_warning(tmp_path):
    folder, _ = _build_dataset(tmp_path, 'data000', geometry_unknown_id)
    with pytest.warns(UserWarning, match='Skipping the Kilosort probe files'):
        export_raw(folder, tmp_path / 'export.bin')
    assert (tmp_path / 'export.bin').is_file()
    assert (tmp_path / 'export.json').is_file()
    assert (tmp_path / 'export_ttl.npy').is_file()
    assert not (tmp_path / 'export_probe.json').exists()
    assert not (tmp_path / 'export_chanMap.mat').exists()
