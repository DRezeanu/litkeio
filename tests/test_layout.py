from litkeio.layout import get_array_geometry, get_channel_span
import pytest
from test_header import make_header_obj


def test_513_channel_geometry():
    header = make_header_obj(504, 513)
    geometry = get_array_geometry(header)

    assert geometry.array_id == 504
    assert geometry.frame_bytes == 770
    assert geometry.n_groups == 256
    assert geometry.num_channels == 513
    assert geometry.num_electrodes == 512
    assert geometry.raw_ttl_channel


def test_520_channel_geometry():
    header = make_header_obj(1501, 520)
    geometry = get_array_geometry(header)

    assert geometry.array_id == 1501
    assert geometry.frame_bytes == 780
    assert geometry.n_groups == 260
    assert geometry.num_channels == 520
    assert geometry.num_electrodes == 519
    assert not geometry.raw_ttl_channel


@pytest.mark.parametrize(
    'array_id, num_channels, frame_bytes, n_groups, num_electrodes, raw_ttl_channel', 
    [
        (504, 520, 780, 260, 519, False),
        (1501, 513, 770, 256, 512, True),
        (1505, 513, 770, 256, 512, True),
        (3501, 520, 780, 260, 519, False),
    ]
)
def test_id_board_mismatch(
    array_id,
    num_channels,
    frame_bytes,
    n_groups,
    num_electrodes,
    raw_ttl_channel,
):
    header = make_header_obj(array_id, num_channels)
    geometry = get_array_geometry(header)
    assert geometry.array_id == array_id
    assert geometry.frame_bytes == frame_bytes
    assert geometry.n_groups == n_groups
    assert geometry.num_channels == num_channels
    assert geometry.num_electrodes == num_electrodes
    assert geometry.raw_ttl_channel == raw_ttl_channel

@pytest.mark.parametrize(
    'array_id, n_channels',
    [
        (504, 1000),
        (1501, 1000),
    ]
)
def test_unknown_channel_count(array_id, n_channels):
    header = make_header_obj(array_id, n_channels)
    with pytest.raises(ValueError, match ='Unrecognized channel'):
        get_array_geometry(header)


@pytest.mark.parametrize(
    'array_id, n_channels',
    [
        (504, 513),
        (1501, 520),
    ]
)
def test_bad_channel(array_id, n_channels):
    header = make_header_obj(array_id, n_channels)
    geometry = get_array_geometry(header)

    for bad_channel in (-1, n_channels, -1000, 1000):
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
