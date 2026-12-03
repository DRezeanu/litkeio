from litkeio.reader import LitkeReader
from litkeio.header import encode_entry
from litkeio.layout import ArrayGeometry
from test_header import make_header
from test_unpack import (
    pack_frame,
    unpack_frames,
    create_groups,
    geometry_even,
    geometry_odd,
    make_header_obj,
)
import pytest
import numpy as np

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
    frame_bytes = b''.join([pack_frame(groups[i], 10, geometry.has_ttl_channel) for i in range(n_samples)])

    if file_idx == 0:
        header = make_header_obj(geometry.array_id, geometry.num_channels)
        t1 = header.time_base.to_bytes(4, 'big') + header.seconds.to_bytes(8, 'big')
        if len(header.comment) % 2 == 0:
            t2 = header.comment.encode('utf-8')
        else:
            t2 = f'{header.comment} '.encode('utf-8')

        t3 = header.format.to_bytes(4, 'big')
        t4 = header.num_electrodes.to_bytes(4, 'big') + header.array_id.to_bytes(4,'big')
        t5 = header.sample_rate.to_bytes(4, 'big')
        t6 = int(0).to_bytes(8, 'big')
        t7 = header.dataset_id.encode('utf-8')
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
        file_bytes, frame_bytes = make_bin_file(i, n_samples[i], geometry, header_n_samples if i == 0 else None)
        all_frame_bytes.append(frame_bytes)
        datafile_name = f'{name}{i:03}.bin'
        datafile_path = tmp_path / datafile_name
        with open(datafile_path, 'wb') as f:
            f.write(file_bytes)

    return tmp_path, all_frame_bytes

def test_interrupted_write_odd(odd_dataset_short):
    odd_path, odd_frame_bytes = odd_dataset_short
    odd_reader = LitkeReader(odd_path)
    assert odd_reader.length == sum(len(f) // geometry_odd.frame_bytes for f in odd_frame_bytes)

def test_interrupted_write_even(even_dataset_short):
    even_path, even_frame_bytes = even_dataset_short
    even_reader = LitkeReader(even_path)
    assert even_reader.length == sum(len(f) // geometry_even.frame_bytes for f in even_frame_bytes)

def test_normal_write_odd(odd_dataset):
    odd_path, odd_frame_bytes = odd_dataset
    odd_reader = LitkeReader(odd_path)

    assert odd_reader.length == sum(len(f) // geometry_odd.frame_bytes for f in odd_frame_bytes)
    assert odd_reader.array_id == 504
    assert odd_reader.num_electrodes == 512
    assert odd_reader.has_ttl_channel
    assert (odd_reader.get_data(0, sum(n_samples)) == unpack_frames(b''.join(odd_frame_bytes), geometry_odd)).all()
    for seam in seams:
        print(seam)
        start = seam-20
        assert (odd_reader.get_data(start, 30) == unpack_frames(b''.join(odd_frame_bytes), geometry_odd)[start:start+30]).all()

def test_normal_write_even(even_dataset):
    even_path, even_frame_bytes = even_dataset
    even_reader = LitkeReader(even_path)

    assert even_reader.length == sum(len(f) // geometry_even.frame_bytes for f in even_frame_bytes)
    assert even_reader.array_id == 1501
    assert even_reader.num_electrodes == 520
    assert not even_reader.has_ttl_channel
    assert (even_reader.get_data(0, sum(n_samples)) == unpack_frames(b''.join(even_frame_bytes), geometry_even)).all()
    for seam in seams:
        start = seam-20
        assert (even_reader.get_data(start, 30) == unpack_frames(b''.join(even_frame_bytes), geometry_even)[start:start+30]).all()

def test_chunked_read_odd(odd_dataset):
    odd_path, odd_frame_bytes = odd_dataset
    odd_reader = LitkeReader(odd_path, chunk_samples = 7)

    assert (odd_reader.get_data(0, sum(n_samples)) == unpack_frames(b''.join(odd_frame_bytes), geometry_odd)).all()

def test_chunked_read_even(even_dataset):
    even_path, even_frame_bytes = even_dataset
    even_reader = LitkeReader(even_path, chunk_samples = 7)
    assert (even_reader.get_data(0, sum(n_samples)) == unpack_frames(b''.join(even_frame_bytes), geometry_even)).all()


def test_single_file_read_odd(odd_dataset):
    odd_path, odd_frame_bytes =  odd_dataset
    files = sorted([f for f in odd_path.iterdir()])

    for idx, file in enumerate(files):
        if file.is_file() and file.name.endswith('.bin'):
            reader = LitkeReader(file)
            assert reader.length == n_samples[idx]
            assert reader.array_id == 504
            assert reader.num_electrodes == 512
            assert reader.has_ttl_channel
            assert (reader.get_data(0, n_samples[idx]) == unpack_frames(odd_frame_bytes[idx], geometry_odd)).all()

def test_single_file_read_even(even_dataset):
    even_path, even_frame_bytes =  even_dataset
    files = sorted([f for f in even_path.iterdir()])

    for idx, file in enumerate(files):
        if file.is_file() and file.name.endswith('.bin'):
            reader = LitkeReader(file)
            assert reader.length == n_samples[idx]
            assert reader.array_id == 1501
            assert reader.num_electrodes == 520
            assert not reader.has_ttl_channel
            assert (reader.get_data(0, n_samples[idx]) == unpack_frames(even_frame_bytes[idx], geometry_even)).all()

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

    assert (LitkeReader(path, is_row_major=True).get_data(0, 50) == reader.get_data(0,50).T).all() 


