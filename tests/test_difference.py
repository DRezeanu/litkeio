from pathlib import Path
import pytest
import numpy as np
from litkeio.reader import LitkeReader
bin2py = pytest.importorskip('bin2py') # noqa: E402
from bin2py import PyBinFileReader # noqa: E402

electrodes = {512: [0, 1, 2, 100, 511, 512],
              519: [0, 1, 2, 100, 518, 519]}

def test_metadata_parity(real_bin_dir):
    b2p_reader = PyBinFileReader(str(real_bin_dir))
    litke_reader = LitkeReader(Path(real_bin_dir))

    assert b2p_reader.array_id == litke_reader.array_id
    assert b2p_reader.num_electrodes == litke_reader.num_electrodes
    assert b2p_reader.length == litke_reader.length
    assert b2p_reader.header.header_length == litke_reader.header.header_length
    assert b2p_reader.header.comment == litke_reader.header.comment
    assert b2p_reader.header.frequency == litke_reader.header.sample_rate
    assert b2p_reader.header.format == litke_reader.header.format
    assert b2p_reader.header.n_samples == litke_reader.header.n_samples
    assert b2p_reader.header.dataset_identifier == litke_reader.header.dataset_id
    assert b2p_reader.get_data(0,1).shape[1] == litke_reader.num_channels

    
def test_full_read_start(real_bin_dir):
    b2p_reader = PyBinFileReader(str(real_bin_dir))
    litke_reader = LitkeReader(Path(real_bin_dir))

    samples = min(litke_reader.length, 10_000)
    b2p_data = b2p_reader.get_data(0, samples)
    litke_data = litke_reader.get_data(0, samples)
    
    assert (b2p_data == litke_data).all()
    assert b2p_data.dtype == np.int16
    assert litke_data.dtype == np.int16


def test_full_read_seams_and_end(real_bin_dir):
    b2p_reader = PyBinFileReader(str(real_bin_dir))
    litke_reader = LitkeReader(Path(real_bin_dir))

    seams = litke_reader.sample_number_list[:-1]
    samples = 5_000
    for seam in seams:
        start = seam - 1_000
        assert (
            b2p_reader.get_data(start, samples) == litke_reader.get_data(start, samples)
        ).all()

    assert litke_reader.length == b2p_reader.length

    start = litke_reader.length - samples
    assert (
        b2p_reader.get_data(start, samples) == litke_reader.get_data(start, samples)
    ).all()


def test_row_major_parity(real_bin_dir):
    b2p_reader_rm = PyBinFileReader(str(real_bin_dir), is_row_major = True)
    b2p_reader_cm = PyBinFileReader(str(real_bin_dir))
    litke_reader = LitkeReader(Path(real_bin_dir), is_row_major = True)

    samples = min(litke_reader.length, 10_000)
    assert (
        b2p_reader_rm.get_data(0, samples) == litke_reader.get_data(0, samples)
    ).all()
    assert (
        b2p_reader_cm.get_data(0, samples).T == litke_reader.get_data(0, samples)
    ).all()


def test_electrode_parity(real_bin_dir):
    b2p_reader = PyBinFileReader(real_bin_dir)
    litke_reader = LitkeReader(real_bin_dir)

    samples = min(litke_reader.length, 10_000)
    for e in electrodes[b2p_reader.num_electrodes]:
        assert (
            litke_reader.get_data_for_electrode(e, 0, samples)\
            == b2p_reader.get_data_for_electrode(e, 0, samples)
        ).all()
        assert (
            b2p_reader.get_data_for_electrode(e, 0, samples)\
            == litke_reader.get_data(0, samples, channels=[e])[:,0]
        ).all()


def test_subset_vs_electrode_stack(real_bin_dir):
    b2p_reader = PyBinFileReader(real_bin_dir)
    litke_reader = LitkeReader(real_bin_dir)

    samples = min(litke_reader.length, 10_000)

    b2p_subset = b2p_reader.get_data(
        0,
        samples,
    )[:, electrodes[b2p_reader.num_electrodes]]

    litke_subset = litke_reader.get_data(
        0,
        samples,
        channels = electrodes[b2p_reader.num_electrodes],
    )

    b2p_stack = np.empty(
        (samples, len(electrodes[b2p_reader.num_electrodes])),
        dtype=np.int16,
    )
    for i, e in enumerate(electrodes[b2p_reader.num_electrodes]):
        b2p_stack[:, i] = b2p_reader.get_data_for_electrode(e, 0, samples)

    assert (b2p_subset == litke_subset).all()
    assert (litke_subset == b2p_stack).all()


def test_chunk_size_invariance(real_bin_dir):
    b2p_reader_small = PyBinFileReader(real_bin_dir, chunk_samples = 7)
    litke_reader_small = LitkeReader(real_bin_dir, chunk_samples = 7)
    b2p_reader_large = PyBinFileReader(real_bin_dir, chunk_samples = 10_000)
    litke_reader_large = LitkeReader(real_bin_dir, chunk_samples = 10_000)
    

    seams = litke_reader_large.sample_number_list[:-1]
    samples = 20_000
    for seam in seams:
        start = seam - 5000

        b2p_data_large = b2p_reader_large.get_data(start, samples)
        litke_data_large = litke_reader_large.get_data(start, samples)
        b2p_data_small = b2p_reader_small.get_data(start, samples)
        litke_data_small = litke_reader_small.get_data(start, samples)

        assert (b2p_data_large == litke_data_large).all()
        assert (b2p_data_small == litke_data_small).all()
        assert (b2p_data_large == litke_data_small).all()
        assert (b2p_data_small == litke_data_large).all()
