from litkeio.layout import get_array_geometry, get_channel_span
import pytest
from test_header import make_header_obj


@pytest.mark.parametrize(
    'array_id, num_channels, frame_bytes, n_groups, num_electrodes, raw_ttl_channel',
    [
        (504, 513, 770, 256, 512, True),
        (1501, 520, 780, 260, 519, False),
        # Id and channel count disagree: decoding follows the channel count.
        (504, 520, 780, 260, 519, False),
        (1501, 513, 770, 256, 512, True),
    ]
)
def test_geometry_from_channel_count(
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
    'array_id, num_channels, channel, expected',
    [
        (504, 513, 0, (0, 2, 'RAW16')),
        (504, 513, 1, (2, 4, 'FIRST12')),
        (504, 513, 2, (3, 5, 'SECOND12')),
        (504, 513, 511, (767, 769, 'FIRST12')),
        (504, 513, 512, (768, 770, 'SECOND12')),
        (1501, 520, 0, (0, 2, 'FIRST12')),
        (1501, 520, 1, (1, 3, 'SECOND12')),
        (1501, 520, 2, (3, 5, 'FIRST12')),
        (1501, 520, 3, (4, 6, 'SECOND12')),
        (1501, 520, 518, (777, 779, 'FIRST12')),
        (1501, 520, 519, (778, 780, 'SECOND12')),
    ]
)
def test_channel_span(array_id, num_channels, channel, expected):
    header = make_header_obj(array_id, num_channels)
    geometry = get_array_geometry(header)

    assert get_channel_span(geometry, channel) == expected


@pytest.mark.parametrize(
    'array_id, num_channels, pitch_um',
    [
        (504, 513, 60),
        (1501, 520, 30),
        (1505, 520, 120),  # 120 um carve-out inside the 30 um range
        (3501, 520, 120),
        (9999, 513, None),  # Vision's 1-electrode map; not a Litke array
        # Vision layout: bits 16-23 = part, bits 24-31 = nParts; masked off.
        ((4 << 24) | (2 << 16) | 1501, 520, 30),
    ],
)
def test_geometry_pitch_um(array_id, num_channels, pitch_um):
    geometry = get_array_geometry(make_header_obj(array_id, num_channels))
    assert geometry.pitch_um == pitch_um
