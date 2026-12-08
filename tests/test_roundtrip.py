from litkeio.reader import LitkeReader
from litkeio.header import parse_header, header_to_bytes, merge_headers
from litkeio.writer import LitkeWriter
from litkeio.unpack import unpack_frames
from litkeio.pack import pack_frames
from test_unpack import geometry_even, geometry_odd, pack_frame, create_groups
from test_header import make_header_obj
import pytest
from dataclasses import replace
import numpy as np

def test_pack_unpack():

    n_samples = 10_000
    rng = np.random.default_rng(seed = 0)

    for geom in (geometry_odd, geometry_even):
        dataset = rng.integers(
            low=-2048,
            high=2048,
            size=(n_samples, geom.num_channels),
            dtype=np.int16,
        )
        assert (unpack_frames(pack_frames(dataset, geom), geom) == dataset).all()

    int16_range = np.iinfo(np.int16)
    odd_dataset = rng.integers(
        low=-2048,
        high=2048,
        size=(n_samples, geometry_odd.num_channels),
        dtype=np.int16,
    )
    for v in [
        int16_range.min,
        int16_range.min // 2,
        int16_range.max // 2,
        int16_range.max
    ]:
        odd_dataset[:,0] = v
        assert (
            unpack_frames(pack_frames(odd_dataset, geometry_odd), geometry_odd)\
            == odd_dataset
        ).all()

def test_unpack_pack():

    n_frames = 10
    for geom in (geometry_odd, geometry_even):
        frames = b''
        for i in range(n_frames):
            groups = create_groups(geom.n_groups, seed = i)
            frames += pack_frame(groups, ttl = 10, raw_ttl = geom.raw_ttl_channel)
            assert pack_frames(unpack_frames(frames, geom), geom) == frames

def test_slot_extremes():
    n_samples = 10_000

    for geom in (geometry_odd, geometry_even):
        dataset = np.ones((n_samples, geom.num_channels), dtype = np.int16)

        if geom.raw_ttl_channel:
            dataset[:, 1:None:2] = -2048
            dataset[:, 2:None:2] = 2047
        else:
            dataset[:, 0:None:2] = -2048
            dataset[:, 1:None:2] = 2047

        assert (unpack_frames(pack_frames(dataset, geom), geom) == dataset).all()

        if geom.raw_ttl_channel:
            dataset[:, 1:None:2] = 2047
            dataset[:, 2:None:2] = -2048
        else:
            dataset[:, 0:None:2] = 2047
            dataset[:, 1:None:2] = -2048

        assert (unpack_frames(pack_frames(dataset, geom), geom) == dataset).all()

        min_val = b''.join([b'\x00' for _ in range(geom.frame_bytes)])
        max_val = b''.join([b'\xFF' for _ in range(geom.frame_bytes)])

        assert pack_frames(unpack_frames(min_val, geom), geom) == min_val
        assert pack_frames(unpack_frames(max_val, geom), geom) == max_val


def test_ttl_round_trip():

    ttl = -256
    groups = create_groups(geometry_odd.n_groups)
    frame = pack_frame(groups, ttl=ttl, raw_ttl=geometry_odd.raw_ttl_channel)

    assert frame[0] == 0xFF
    assert frame[1] == 0x00

    ttl_vals = [-1, -32768, 32767]
    for ttl in ttl_vals:
        groups = create_groups(geometry_odd.n_groups)
        frame = pack_frame(groups, ttl=ttl, raw_ttl=geometry_odd.raw_ttl_channel)

        assert pack_frames(unpack_frames(frame, geometry_odd), geometry_odd) == frame

def test_wrong_shape_even():
    n_samples = 1_000
    rng = np.random.default_rng(seed = 0)

    for geom in (geometry_odd, geometry_even):
        dataset = rng.integers(low=-2048, high=2048, size=(n_samples,), dtype=np.int16)
        with pytest.raises(ValueError, match='must be in the shape'):
            pack_frames(dataset, geom)

def test_wrong_dtype():

    n_samples = 1_000
    rng = np.random.default_rng(seed = 0)

    for geom in (geometry_odd, geometry_even):
        dataset = rng.integers(
            low=-2048,
            high=2048,
            size=(n_samples, geom.num_channels),
            dtype=np.int32,
        )
        with pytest.raises(TypeError, match='must be type'):
            pack_frames(dataset, geom)


def test_single_frame_pack_unpack():

    n_samples = 1
    rng = np.random.default_rng(seed = 0)

    for geom in (geometry_odd, geometry_even):
        dataset = rng.integers(
            low=-2048,
            high=2048,
            size=(n_samples, geom.num_channels),
            dtype=np.int16,
        )
        assert (unpack_frames(pack_frames(dataset, geom), geom) == dataset).all()


def test_wrong_channel_num():

    n_samples = 1000
    rng = np.random.default_rng(seed = 0)
    for geom in (geometry_odd, geometry_even):
        dataset = rng.integers(
            low=-2048,
            high=2048,
            size=(n_samples, geom.num_channels-1),
            dtype=np.int16,
        )

        with pytest.raises(ValueError, match='must be shaped'):
            pack_frames(dataset, geom)

def test_writer_reader_roundtrip(tmp_path):

    rng = np.random.default_rng(seed = 0)
    for geom, dataset in [(geometry_odd, 'data001'), (geometry_even, 'data002')]:
        channels = [0, 1, 2, 100, geom.num_channels-2, geom.num_channels-1]
        n_samples = 25
        samples_per_chunk = 10
        n_files = np.ceil(n_samples / samples_per_chunk).astype(int)


        header = make_header_obj(geom.array_id, geom.num_channels)
        writer = LitkeWriter(
            header,
            tmp_path,
            dataset,
            bin_file_n_samples=samples_per_chunk,
        )
        data = rng.integers(
            low=-2048,
            high=2048,
            size=(n_samples, geom.num_channels),
            dtype = np.int16,
        )
        writer.write_samples(data)

        expected_files = sorted([f'{dataset}{i:03d}.bin' for i in range(n_files)])
        actual_files = sorted([f.name for f in (tmp_path / dataset).iterdir()])  

        assert expected_files == actual_files
        assert len(actual_files) == n_files

        reader = LitkeReader(tmp_path/dataset)
        assert (reader.get_data(0, n_samples) == data).all()

        seams = reader.sample_number_list[:-1]
        samples_per_file = np.diff(np.insert(reader.sample_number_list, 0, [0]))

        for seam in seams:
            start = seam - 2
            n = 4
            assert (
                reader.get_data(start, n, channels = channels)\
                == data[start:start+n, channels]
            ).all()


        for i, handle in enumerate(reader.handles):
            header_size = header.header_length if i == 0 else 0
            expected_size = header_size + samples_per_file[i] * geom.frame_bytes
            actual_size = handle.stat().st_size
            assert expected_size == actual_size

def test_header_write(tmp_path):

    rng = np.random.default_rng(seed=0)
    for geom, dataset in [(geometry_odd, 'data001'), (geometry_even, 'data002')]:
        n_samples = 25
        samples_per_chunk = 10
        header = make_header_obj(geom.array_id, geom.num_channels)

        writer = LitkeWriter(
            header,
            tmp_path,
            dataset,
            bin_file_n_samples = samples_per_chunk,
        )
        data = rng.integers(
            low=-2048,
            high=2048,
            size=(n_samples, geom.num_channels),
            dtype = np.int16,
        )
        writer.write_samples(data)

        header_file = tmp_path / dataset / f'{dataset}000.bin'
        with open(header_file, 'rb') as f:
            read_header = parse_header(f)
            f.seek(0)
            header_bytes = f.read(read_header.header_length)

        assert header.header_length == read_header.header_length
        assert header.time_base == read_header.time_base
        assert header.seconds == read_header.seconds
        assert header.comment == read_header.comment
        assert header.format == read_header.format
        assert header.num_electrodes == read_header.num_electrodes
        assert header.array_id == read_header.array_id
        assert header.trigger_v2 == read_header.trigger_v2
        assert header.dataset_id == read_header.dataset_id
        assert read_header.n_samples == n_samples
        assert header.n_samples == 999

        assert header_bytes == header_to_bytes(replace(header, n_samples=n_samples))


def test_overwrite_denied(tmp_path):

    rng = np.random.default_rng(seed=0)
    for geom, dataset in [(geometry_odd, 'data001'), (geometry_even, 'data002')]:
        n_samples = 25
        samples_per_chunk = 10
        header = make_header_obj(geom.array_id, geom.num_channels)

        writer = LitkeWriter(
            header,
            tmp_path,
            dataset,
            bin_file_n_samples = samples_per_chunk,
        )
        data = rng.integers(
            low=-2048,
            high=2048,
            size=(n_samples, geom.num_channels),
            dtype=np.int16,
        )
        writer.write_samples(data)

        with pytest.raises(FileExistsError, match='already exists'):
            writer.write_samples(data)

def test_with_block(tmp_path):

    n_samples = 25
    rng = np.random.default_rng(seed=0)
    for geom, dataset in [(geometry_odd, 'data001'), (geometry_even, 'data002')]:
        header = make_header_obj(geom.array_id, geom.num_channels)
        datapath = tmp_path / dataset

        data = rng.integers(
            low=-2048,
            high=2048,
            size=(n_samples, geom.num_channels),
            dtype=np.int16,
        )

        with LitkeWriter(header, tmp_path, dataset, bin_file_n_samples=10) as lw:
            lw.write_samples(data)

        with LitkeReader(datapath) as reader:
            assert reader.array_id == geom.array_id
            assert reader.num_electrodes == geom.num_electrodes
            assert reader.raw_ttl_channel == geom.raw_ttl_channel
            assert (reader.get_data(0, n_samples) == data).all()
            seams = reader.sample_number_list[:-1]

            for seam in seams:
                start = seam-2
                assert (reader.get_data(start, 4) == data[start:start+4]).all()

        with pytest.raises(ValueError, match='closed'):
            lw.write_samples(data)

        with pytest.raises(ValueError, match='closed'):
            reader.get_data(0, n_samples)

def test_close(tmp_path):

    n_samples = 25
    rng = np.random.default_rng(seed=0)
    for geom, dataset in [(geometry_odd, 'data001'), (geometry_even, 'data002')]:
        header = make_header_obj(geom.array_id, geom.num_channels)
        datapath = tmp_path / dataset

        data = rng.integers(
            low=-2048,
            high=2048,
            size=(n_samples, geom.num_channels),
            dtype=np.int16,
        )

        writer = LitkeWriter(header, tmp_path, dataset, bin_file_n_samples=10)
        writer.write_samples(data)

        reader = LitkeReader(datapath)

        writer.close()
        reader.close()

        assert writer._closed
        assert reader._closed


        with pytest.raises(ValueError, match='closed'):
            writer.write_samples(data)

        with pytest.raises(ValueError, match='closed'):
            reader.get_data(0, n_samples)


def test_writer_rejects_merged(tmp_path):

    seconds = (100, 200)
    headers = [
        make_header_obj(
            504,
            513,
            seconds = s
        ) for s in seconds
    ]
    header = merge_headers(headers)

    with pytest.raises(ValueError, match='one dataset at a time'):
        LitkeWriter(header, tmp_path, 'data000')

    assert not any(tmp_path.iterdir())
