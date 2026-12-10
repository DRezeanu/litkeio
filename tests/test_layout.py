from litkeio.layout import get_array_geometry, get_channel_span, _classify_array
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


@pytest.mark.parametrize(
    'array_id, expected',
    [
        (504, 60),
        (1501, 30),
        (1505, 120),  # 120 um carve-out inside the 30 um range
        (1506, 120),
        (1510, 120),
        (1601, 120),
        (3501, 120),
        (1500, 30),   # range edges are half-open
        (2499, 30),
        (2500, None),
        (499, None),
        (3999, 120),
        (4000, None),
        (100, None),
        (3000, None),
        (9999, None),  # Vision's 1-electrode map; not a Litke array
        (1501 | 0x1000, None),  # bit 12 set: kept by 0xFFFF (ARSP's 0xFFF -> 30)
    ],
)
def test_classify_array(array_id, expected):
    assert _classify_array(array_id) == expected


@pytest.mark.parametrize(
    'type_id, expected',
    [(504, 60), (1501, 30), (1601, 120), (3501, 120)],
)
def test_classify_array_strips_partition_bits(type_id, expected):
    # Vision layout: bits 16-23 = part, bits 24-31 = nParts
    raw_id = (4 << 24) | (2 << 16) | type_id
    assert _classify_array(raw_id) == expected


@pytest.mark.parametrize(
    'array_id, num_channels, pitch_um',
    [
        (504, 513, 60),
        (1501, 520, 30),
        (1601, 520, 120),
        (3501, 520, 120),
        (100, 520, None),
        (9999, 513, None),
    ],
)
def test_geometry_pitch_um(array_id, num_channels, pitch_um):
    geometry = get_array_geometry(make_header_obj(array_id, num_channels))
    assert geometry.pitch_um == pitch_um
