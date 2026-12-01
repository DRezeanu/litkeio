from litkeio.layout import get_array_geometry, get_channel_span
from litkeio.header import Header
import pytest

def make_header_obj(
    array_id: int,
    num_electrodes: int,
):

    return Header(
        time_base=1,
        seconds=59,
        format = 128,
        comment = 'test_comment',
        num_electrodes=num_electrodes,
        array_id=array_id,
        sample_rate=20_000,
        dataset_id='test_dataset',
        n_samples=999,
        header_length=0,
        trigger_v2=b'\x00'*16,
    )


def test_504_geometry():
    header = make_header_obj(504, 513)
    geometry = get_array_geometry(header)

    assert geometry.array_id == 504
    assert geometry.frame_bytes == 770
    assert geometry.n_groups == 256
    assert geometry.num_channels == 513
    assert geometry.num_electrodes == 512
    assert geometry.has_ttl_channel


def test_1501_geometry():
    header = make_header_obj(1501, 520)
    geometry = get_array_geometry(header)

    assert geometry.array_id == 1501
    assert geometry.frame_bytes == 780
    assert geometry.n_groups == 260
    assert geometry.num_channels == 520
    assert geometry.num_electrodes == 520
    assert not geometry.has_ttl_channel


def test_1601_geometry():
    header = make_header_obj(1601, 520)
    geometry = get_array_geometry(header)

    assert geometry.array_id == 1601
    assert geometry.frame_bytes == 780
    assert geometry.n_groups == 260
    assert geometry.num_channels == 520
    assert geometry.num_electrodes == 520
    assert not geometry.has_ttl_channel


def test_id_electrode_mismatch():
    header = make_header_obj(504, 520)

    with pytest.raises(ValueError, match='channels for array id'):
        get_array_geometry(header)


def test_unknown_array_id():
    header = make_header_obj(500, 513)

    with pytest.raises(ValueError, match='Unrecognized array ID'):
        get_array_geometry(header)


def test_bad_channel_odd_board():
    header = make_header_obj(504, 513)
    geometry = get_array_geometry(header)

    for bad_channel in (-1, 513, -1000, 1000):
        with pytest.raises(ValueError, match = 'Channel must'):
            get_channel_span(geometry, bad_channel)


def test_bad_channel_even_board():
    header = make_header_obj(1501, 520)
    geometry = get_array_geometry(header)

    for bad_channel in (-1, 520, -1000, 1000):
        with pytest.raises(ValueError, match = 'Channel must'):
            get_channel_span(geometry, bad_channel)


@pytest.mark.parametrize(
    'channel, expected', 
    [
        (0, (0, 2, 'RAW16')),
        (1, (2, 4, 'FIRST12')),
        (2, (3, 5, 'SECOND12')),
        (511, (767, 769, 'FIRST12')),
        (512, (768, 770, 'SECOND12')),
    ]
)
def test_channel_span_odd_board(channel, expected):
    header = make_header_obj(504, 513)
    geometry = get_array_geometry(header)

    assert get_channel_span(geometry, channel) == expected
    

@pytest.mark.parametrize(
    'channel, expected', 
    [
        (0, (0, 2, 'FIRST12')),
        (1, (1, 3, 'SECOND12')),
        (2, (3, 5, 'FIRST12')),
        (3, (4, 6, 'SECOND12')),
        (518, (777, 779, 'FIRST12')),
        (519, (778, 780, 'SECOND12')),
    ]
)
def test_channel_span_even_board(channel, expected):
    header = make_header_obj(1501, 520)
    geometry = get_array_geometry(header)

    assert get_channel_span(geometry, channel) == expected
