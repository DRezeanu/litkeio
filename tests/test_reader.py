from pathlib import Path
import warnings
from litkeio.reader import LitkeReader, validate_and_sort_channels
from litkeio.header import encode_entry, _validate_scalar, SHARED_FIELDS
from litkeio.layout import ArrayGeometry, get_array_geometry
from litkeio.writer import LitkeWriter
from test_header import parse_header, make_header, make_header_obj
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
def even_dataset(tmp_path):
    return _build_dataset(tmp_path, 'data002', geometry_even)


@pytest.fixture
def odd_dataset_short(tmp_path):
    return _build_dataset(tmp_path, 'data003', geometry_odd, 400)


@pytest.fixture
def even_dataset_short(tmp_path):
    return _build_dataset(tmp_path, 'data004', geometry_even, 400)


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


def test_real_dataset_overflow(real_bin_dir):
    reader = LitkeReader(real_bin_dir)
    eof = reader.sample_number_list[-1]

    n = 10_000
    start = eof - (n-1)

    with pytest.raises(IndexError, match='out of range'):
        reader.get_data(start, n)


def test_real_dataset_bad_electrode(real_bin_dir):
    reader = LitkeReader(real_bin_dir)

    n = min(reader.length, 100_000)
    with pytest.raises(ValueError, match='Channel must be between'):
        reader.get_data(0, n, channels=reader.num_channels)


def test_interrupted_write_odd(odd_dataset_short):
    odd_path, odd_frame_bytes = odd_dataset_short
    odd_reader = LitkeReader(odd_path)
    assert odd_reader.length\
            == sum(len(f) // geometry_odd.frame_bytes for f in odd_frame_bytes)


def test_interrupted_write_even(even_dataset_short):
    even_path, even_frame_bytes = even_dataset_short
    even_reader = LitkeReader(even_path)
    assert even_reader.length\
            == sum(len(f) // geometry_even.frame_bytes for f in even_frame_bytes)


def test_normal_write_odd(odd_dataset):
    odd_path, odd_frame_bytes = odd_dataset
    odd_reader = LitkeReader(odd_path)

    assert odd_reader.length\
            == sum(len(f) // geometry_odd.frame_bytes for f in odd_frame_bytes)
    assert odd_reader.array_id == 504
    assert odd_reader.num_electrodes == 512
    assert odd_reader.raw_ttl_channel
    assert (
        odd_reader.get_data(0, sum(n_samples))\
        == unpack_frames(b''.join(odd_frame_bytes), geometry_odd)
    ).all()
    for seam in seams:
        start = seam-20
        assert (
            odd_reader.get_data(start, 30)\
            == unpack_frames(b''.join(odd_frame_bytes), geometry_odd)[start:start+30]
        ).all()


def test_normal_write_even(even_dataset):
    even_path, even_frame_bytes = even_dataset
    even_reader = LitkeReader(even_path)

    assert even_reader.length\
            == sum(len(f) // geometry_even.frame_bytes for f in even_frame_bytes)
    assert even_reader.array_id == 1501
    assert even_reader.num_electrodes == 519
    assert not even_reader.raw_ttl_channel
    assert (
        even_reader.get_data(0, sum(n_samples))\
        == unpack_frames(b''.join(even_frame_bytes), geometry_even)
    ).all()
    for seam in seams:
        start = seam-20
        assert (
            even_reader.get_data(start, 30)\
            == unpack_frames(b''.join(even_frame_bytes), geometry_even)[start:start+30]
        ).all()


def test_chunked_read_odd(odd_dataset):
    odd_path, odd_frame_bytes = odd_dataset
    odd_reader = LitkeReader(odd_path, chunk_samples = 7)

    assert (
        odd_reader.get_data(0, sum(n_samples))\
        == unpack_frames(b''.join(odd_frame_bytes), geometry_odd)
    ).all()


def test_chunked_read_even(even_dataset):
    even_path, even_frame_bytes = even_dataset
    even_reader = LitkeReader(even_path, chunk_samples = 7)
    assert (
        even_reader.get_data(0, sum(n_samples))\
        == unpack_frames(b''.join(even_frame_bytes), geometry_even)
    ).all()


def test_single_file_read_odd(odd_dataset):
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


def test_single_file_read_even(even_dataset):
    even_path, even_frame_bytes =  even_dataset
    files = sorted([f for f in even_path.iterdir()])

    for idx, file in enumerate(files):
        if file.is_file() and file.name.endswith('.bin'):
            reader = LitkeReader(file)
            assert reader.length == n_samples[idx]
            assert reader.array_id == 1501
            assert reader.num_electrodes == 519
            assert not reader.raw_ttl_channel
            assert (
                reader.get_data(0, n_samples[idx])\
                == unpack_frames(even_frame_bytes[idx], geometry_even)
            ).all()


def test_overflow(odd_dataset):
    path, _ = odd_dataset
    reader = LitkeReader(path)

    with pytest.raises(IndexError, match = 'Samples out of range'):
        reader.get_data(sum(n_samples)-2, 10)


def test_negative_start(odd_dataset):
    path, _ = odd_dataset
    reader = LitkeReader(path)

    with pytest.raises(IndexError, match = 'negative sample'):
        reader.get_data(-1, 10)


def test_row_major(odd_dataset):
    path, _ = odd_dataset
    reader = LitkeReader(path)

    assert (
        LitkeReader(path, is_row_major=True).get_data(0, 50)\
        == reader.get_data(0,50).T
    ).all() 


def test_channel_subset(odd_dataset):
    path, _ = odd_dataset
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


def test_channel_subset_chunked(odd_dataset):
    path, _ = odd_dataset
    chunked_reader = LitkeReader(path, chunk_samples = 7)
    full_reader = LitkeReader(path)
    subset = edge_channels(full_reader.num_channels)

    assert (
        chunked_reader.get_data(0, sum(n_samples), channels=subset)\
        == full_reader.get_data(0, sum(n_samples), channels=subset)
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


def test_ttl_output(odd_dataset):
    path, _ = odd_dataset
    expected_value = 10
    reader = LitkeReader(path)

    assert (reader.get_data(0, sum(n_samples), channels=0) == expected_value).all()
    assert (
        reader.get_data_for_electrode(0, 0, sum(n_samples)) == expected_value
    ).all()


def test_shared_pair_odd(odd_dataset):
    path, _ = odd_dataset
    reader = LitkeReader(path)

    assert (
        reader.get_data(0, sum(n_samples), channels=[1,2])\
        == reader.get_data(0, sum(n_samples))[:, [1,2]]
    ).all()


def test_shared_pair_even(even_dataset):
    path, _ = even_dataset
    reader = LitkeReader(path)

    assert (
        reader.get_data(0, sum(n_samples), channels=[0,1])\
        == reader.get_data(0, sum(n_samples))[:, [0,1]]
    ).all()


def test_last_channel_odd(odd_dataset):
    path, _ = odd_dataset
    reader = LitkeReader(path)

    assert (
        reader.get_data(0, sum(n_samples), channels = geometry_odd.num_channels-1)
        .squeeze() == reader.get_data(0, sum(n_samples))[:, -1]
    ).all()


def test_last_channel_even(even_dataset):
    path, _ = even_dataset
    reader = LitkeReader(path)

    assert (
        reader.get_data(0, sum(n_samples), channels = geometry_even.num_channels-1)
        .squeeze() == reader.get_data(0, sum(n_samples))[:, -1]
    ).all()


def test_float_channel_okay():

    scalar = validate_and_sort_channels(channels = 7)
    integer_floats = validate_and_sort_channels(channels = [1.0, 2.0])
    numpy_integer = validate_and_sort_channels(channels = np.int64(7))

    assert all(isinstance(v, int) for v in scalar)
    assert all(isinstance(v, int) for v in integer_floats)
    assert all(isinstance(v, int) for v in numpy_integer)


def test_wrong_channel_type(odd_dataset):
    path, _ = odd_dataset
    reader = LitkeReader(path)

    with pytest.raises(TypeError, match = 'must be a number'):
        reader.get_data(0, sum(n_samples), channels = [1, 'e', 2])


def test_bad_channel_value(odd_dataset):
    path, _ = odd_dataset
    reader = LitkeReader(path)

    with pytest.raises(ValueError, match = 'must be integers'):
        reader.get_data(0, sum(n_samples), channels = [1, 3.2, 2])


def test_duplication_warning(odd_dataset):
    path, _ = odd_dataset
    reader = LitkeReader(path)

    with pytest.warns(UserWarning, match='duplicate channels'):
        output = reader.get_data(0, sum(n_samples), channels=[1,1,2,3])

    assert output.shape[1] == 3


def test_channel_out_of_range_odd(odd_dataset):

    path, _ = odd_dataset
    reader = LitkeReader(path)
    
    with pytest.raises(ValueError, match='Channel must be between'):
        reader.get_data(0, sum(n_samples), channels=[1,2,geometry_odd.num_channels])


def test_channel_out_of_range_even(even_dataset):

    path, _ = even_dataset
    reader = LitkeReader(path)

    with pytest.raises(ValueError, match='Channel must be between'):
        reader.get_data(0, sum(n_samples), channels=[1,2,geometry_even.num_channels])


def test_with_block(odd_dataset, even_dataset):
    odd_path, odd_frame_bytes = odd_dataset
    even_path, even_frame_bytes = even_dataset

    for path, frame_bytes, geom in [
        (odd_path, odd_frame_bytes, geometry_odd),
        (even_path, even_frame_bytes, geometry_even),
    ]:
        with LitkeReader(path) as reader:
            assert reader.length == sum(len(f) // geom.frame_bytes for f in frame_bytes)
            assert reader.array_id == geom.array_id
            assert reader.num_electrodes == geom.num_electrodes
            assert reader.raw_ttl_channel == geom.raw_ttl_channel
            assert (
                reader.get_data(0, sum(n_samples))\
                == unpack_frames(b''.join(frame_bytes), geom)
            ).all()
            for seam in seams:
                start = seam-20
                assert (
                    reader.get_data(start, 30)\
                    == unpack_frames(b''.join(frame_bytes), geom)[start:start+30]
                ).all()

def test_close(odd_dataset, even_dataset):

    odd_path, _ = odd_dataset
    even_path, _ = even_dataset

    for path in (odd_path, even_path):
        reader = LitkeReader(path)
        reader.close()
        with pytest.raises(ValueError, match='closed'):
            reader.get_data(0, sum(n_samples))


@pytest.mark.parametrize(
    'geometry',
    [geometry_odd, geometry_even],
)
def test_multi_concat(tmp_path, geometry):
    folders, data_arrays = _build_folders(tmp_path, geometry)
    reader = LitkeReader(folders)

    assert reader.length == sum(DEFAULT_LENGTHS)
    assert (reader.get_data(0, reader.length) == np.vstack(data_arrays)).all()


@pytest.mark.parametrize(
    'geometry',
    [geometry_odd, geometry_even],
)
def test_multi_seam_read(tmp_path: Path, geometry: ArrayGeometry):
    folders, data_arrays = _build_folders(tmp_path, geometry)
    reader = LitkeReader(folders)
    channels = edge_channels(geometry.num_channels)
    expected = np.vstack(data_arrays)

    seams = reader.sample_number_list[:-1]
    folder_seams = np.cumsum(DEFAULT_LENGTHS)[:-1]
    assert all(s in seams for s in folder_seams)
    assert reader.segment_starts == [0, *folder_seams]

    n_samples = 20

    for seam in seams:
        start = seam - n_samples//2
        assert (reader.get_data(start, n_samples)\
                == expected[start:start+n_samples, :]).all()
        assert (reader.get_data(start, n_samples, channels = channels)\
                == expected[start:start+n_samples, channels]).all()

@pytest.mark.parametrize(
    'geometry',
    [geometry_odd, geometry_even],
)
def test_data_offset_values(tmp_path: Path, geometry: ArrayGeometry):
    folders, _ = _build_folders(tmp_path, geometry)
    reader = LitkeReader(folders)

    expected_offsets = []
    for folder in folders:
        files = sorted(f for f in folder.iterdir())
        for file in files:
            if file.name.endswith('000.bin'):
                with open(file, 'rb') as f:
                    expected_offsets.append(parse_header(f).header_length)
            else:
                expected_offsets.append(0)
    assert expected_offsets == reader.data_offsets


@pytest.mark.parametrize(
    'geometry',
    [geometry_odd, geometry_even],
)
def test_multi_header(tmp_path: Path, geometry: ArrayGeometry):
    folders, _ = _build_folders(tmp_path, geometry)
    reader = LitkeReader(folders)

    assert reader.header.seconds == DEFAULT_SECONDS

    expected_dataset_ids = tuple(f'data00{k}' for k in range(len(DEFAULT_SECONDS)))
    assert reader.header.dataset_id == expected_dataset_ids

    for fld in SHARED_FIELDS:
        assert np.isscalar(getattr(reader.header, fld))


@pytest.mark.parametrize(
    'geometry',
    [geometry_odd, geometry_even],
)
def test_list_of_one(tmp_path: Path, geometry: ArrayGeometry):
    seconds = (200,)
    lengths = (1000,)
    folders, _ = _build_folders(
        tmp_path,
        geometry,
        seconds_list = seconds,
        lengths = lengths,
    )

    list_reader = LitkeReader(folders)
    single_reader = LitkeReader(folders[0])

    assert list_reader.header == single_reader.header
    assert (list_reader.get_data(0, lengths[0])\
            == single_reader.get_data(0, lengths[0])).all()


@pytest.mark.parametrize(
    'geometry',
    [geometry_odd, geometry_even],
)
def test_reverse_folder_order(tmp_path: Path, geometry: ArrayGeometry):
    folders, data_arrays = _build_folders(tmp_path, geometry)

    reverse_folders = folders[::-1]
    reverse_arrays = data_arrays[::-1]

    with pytest.warns(UserWarning, match = 'starts before folder'):
        reader = LitkeReader(reverse_folders)

    assert (
        reader.get_data(0, sum(DEFAULT_LENGTHS))\
        == np.vstack(reverse_arrays)
    ).all()


def test_reader_error_on_empty_list():

    with pytest.raises(ValueError, match = 'an empty list'):
        LitkeReader([])


def test_file_path_in_folder_list(tmp_path: Path):
    folders, _ = _build_folders(tmp_path, geometry_odd)

    filename = folders[0] / 'data000000.bin'
    assert filename.is_file()
    folders.insert(2, filename)

    with pytest.raises(ValueError, match = 'point to a directory'):
        LitkeReader(folders)


def test_empty_folder(tmp_path: Path):

    with pytest.raises(IOError, match = f'Folder {tmp_path.name} is empty.'):
        LitkeReader(tmp_path)


def test_mixed_array_ids(tmp_path: Path):
    dir1 = tmp_path / 'dataset_504'
    dir2 = tmp_path / 'dataset_1501'

    folders1, _ = _build_folders(dir1, geometry_odd)
    folders2, _ = _build_folders(dir2, geometry_even)

    folders = folders1+folders2

    with pytest.raises(ValueError, match = 'array_id is different across datasets'):
        LitkeReader(folders)


def test_str_input_to_reader(tmp_path: Path):
    folders, _ = _build_folders(tmp_path, geometry_odd)
    folder_str = str(folders[0])
    ls_folders_str = [str(f) for f in folders]

    reader_str = LitkeReader(folder_str) 
    reader_path = LitkeReader(folders[0])
    ls_reader_str = LitkeReader(ls_folders_str)
    ls_reader_path = LitkeReader(folders)

    assert reader_str.header == reader_path.header
    assert (
        reader_str.get_data(0, DEFAULT_LENGTHS[0])\
        == reader_path.get_data(0, DEFAULT_LENGTHS[0])
    ).all()

    assert ls_reader_str.header == ls_reader_path.header
    assert (
        ls_reader_str.get_data(0, sum(DEFAULT_LENGTHS))\
        == ls_reader_path.get_data(0, sum(DEFAULT_LENGTHS))
    ).all()


@pytest.mark.parametrize(
    'geometry',
    [geometry_odd, geometry_even],
)
def test_strict_mode_passthrough(tmp_path: Path, geometry: ArrayGeometry):
    folders, _ = _build_folders(
        tmp_path,
        geometry,
        seconds_list = (100, 100, 200),
    )

    with pytest.warns(UserWarning, match = 'same start time'):
        LitkeReader(folders)

    with pytest.raises(ValueError, match = 'same start time'):
         LitkeReader(folders, strict = True)

    clean_path = tmp_path / 'clean'
    good_folders, data_arrays = _build_folders(clean_path, geometry)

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
    [(504, 513, 60), (1501, 520, 30), (100, 520, None), (9999, 513, None)],
)
def test_reader_pitch_um(tmp_path, array_id, num_channels, pitch_um):
    # Unknown array ids must still open (0.1.0 behavior); pitch_um is None.
    geometry = get_array_geometry(make_header_obj(array_id, num_channels))
    folder, _ = _build_dataset(tmp_path, 'data000', geometry)
    with LitkeReader(folder) as reader:
        assert reader.pitch_um == pitch_um
        assert reader.array_id == array_id
