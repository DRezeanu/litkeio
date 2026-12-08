from io import BytesIO
from pathlib import Path
from litkeio.header import (
    encode_entry,
    parse_header,
    merge_headers,
    header_to_bytes,
    _single_header_to_bytes,
    SHARED_FIELDS,
    PER_FOLDER_FIELDS,
)
import pytest
import numpy as np
import random
import warnings
from dataclasses import replace


def make_header_obj(
    array_id: int,
    num_electrodes: int,
    **overrides,
):

    entries = make_header_entries(
        array_id = array_id,
        num_electrodes = num_electrodes,
        trigger_v1 = None,
        **overrides
    )

    header_bytes = make_header(*entries)
    return parse_header(BytesIO(header_bytes))


def make_header_entries(
    time_base: int = 1,
    seconds: int = 59,
    comment: str = 'test_comment',
    format: int = 128,
    array_id: int = 504,
    num_electrodes: int = 513,
    sample_rate: int = 20_000,
    trigger_v1: int | None = 2,
    trigger_v2: int = 0,
    dataset_id: str = 'test_dataset',
    n_samples: int = 999,
) -> list[bytes]:

    if not len(comment) % 2 == 0:
        comment += ' '

    time_payload = time_base.to_bytes(4, 'big') + seconds.to_bytes(8, 'big')
    comment_payload = comment.encode('utf-8')
    format_payload = format.to_bytes(4, 'big')
    array_payload = num_electrodes.to_bytes(4, 'big') + array_id.to_bytes(4, 'big')
    sample_rate_payload = sample_rate.to_bytes(4, 'big')
    dataset_payload = dataset_id.encode('utf-8')
    trigger_v2_payload = trigger_v2.to_bytes(16, 'big')
    n_samples_payload = n_samples.to_bytes(4, 'big')
    entries = [
        encode_entry(1, time_payload),
        encode_entry(2, comment_payload),
        encode_entry(3, format_payload),
        encode_entry(4, array_payload),
        encode_entry(5, sample_rate_payload),
        encode_entry(8, trigger_v2_payload),
        encode_entry(7, dataset_payload),
        encode_entry(499, n_samples_payload),

    ]

    if trigger_v1 is not None:
        trigger_v1_payload = trigger_v1.to_bytes(8, 'big')
        entries.insert(5, encode_entry(6, trigger_v1_payload))

    return entries


def make_header(*entries) -> bytes:
    body = b''.join(entries)
    header_length = 12+len(body)
    t0 = encode_entry(0, header_length.to_bytes(4, 'big'))

    return t0 + body


def test_scrambled_order():
    entries = make_header_entries()

    entry_499 = entries.pop()
    random.shuffle(entries)
    entries.append(entry_499)

    header_bytes = make_header(*entries)
    byte_stream = BytesIO(header_bytes)
    header = parse_header(byte_stream)


    assert header.array_id == 504
    assert header.num_electrodes == 513
    assert header.time_base == 1
    assert header.seconds == 59
    assert header.sample_rate == 20_000
    assert header.dataset_id == 'test_dataset'
    assert header.comment == 'test_comment'
    assert header.header_length == byte_stream.tell()
    assert header.n_samples == 999
    assert header.format == 128
    assert header.trigger_v2 == int(0).to_bytes(16, 'big')


def test_trigger_v1_mismatch():

    trigger_v1 = 1
    trigger_v1_payload = trigger_v1.to_bytes(8, 'big')

    entries = make_header_entries()
    entries[5] = int(6).to_bytes(4, 'big')\
                + int(4).to_bytes(4, 'big')\
                + trigger_v1_payload

    header_bytes = make_header(*entries)
    byte_stream = BytesIO(header_bytes)

    with pytest.warns(UserWarning, match='Trigger'):
        header = parse_header(byte_stream)

    assert header.array_id == 504


def test_skip_unknown():

    entries = make_header_entries()
    entries.insert(3, encode_entry(12, int(2).to_bytes(4, 'big')))

    header_bytes = make_header(*entries)
    byte_stream = BytesIO(header_bytes)

    with pytest.warns(UserWarning, match='Unknown tag'):
        header = parse_header(byte_stream)

    assert header.array_id == 504


def test_truncated():
    entries = make_header_entries()
    header_bytes = make_header(*entries)

    partial_stream = BytesIO(header_bytes[:20])

    with pytest.raises(EOFError):
        parse_header(partial_stream)


def test_wrong_size():
    entries = make_header_entries()
    entries[4] = encode_entry(5, int(20_000).to_bytes(8, 'big'))

    header_bytes = make_header(*entries)
    byte_stream = BytesIO(header_bytes)

    with pytest.raises(ValueError, match='Wrong size for sample_rate'):
        parse_header(byte_stream)


def test_wrong_first_tag():

    entries = make_header_entries()
    header_bytes = make_header(*entries)

    t_wrong = encode_entry(12, int(0).to_bytes(12, 'big'))
    wrong_first_tag = t_wrong + header_bytes
    byte_stream = BytesIO(wrong_first_tag)

    with pytest.raises(ValueError, match='first tag'):
        parse_header(byte_stream)

def test_real_subfile0(real_bin_dir):
    bin_dir = Path(real_bin_dir)
    names = sorted([str(f) for f in bin_dir.iterdir() if str(f).endswith('.bin')])
    with open(bin_dir / names[0], 'rb') as f:
        header = parse_header(f)

    assert header.num_electrodes in (513, 520)
    assert header.sample_rate == 20_000


def test_merge_single():
    header = [make_header_obj(504, 513, seconds=100)]
    merged = merge_headers(header)

    assert header[0] is merged

@pytest.mark.parametrize(
    'array_ids, num_electrodes, sample_rates, expected_fld',
    [
        ([504, 1501], [513, 513], [20_000, 20_000], 'array_id'),
        ([504, 504], [513, 520], [20_000, 20_000], 'num_electrodes'),
        ([504, 504], [513, 513], [10_000, 20_000], 'sample_rate'),
    ]
)
def test_shared_mismatch_failure(
    array_ids,
    num_electrodes,
    sample_rates,
    expected_fld,
):

    headers = [
        make_header_obj(
            array_ids[i],
            num_electrodes[i],
            sample_rate = sample_rates[i]
        ) for i in range(2)
    ]

    with pytest.raises(ValueError, match = f'{expected_fld} is different'):
        merge_headers(headers)

@pytest.mark.parametrize(
    'array_id, num_electrodes, sample_rate, seconds',
    [
        (504, 513, 20_000, [100, 200]),
        (1501, 520, 20_000, [100, 200]),
    ]
)
def test_shared_fields_return_scalar(
    array_id,
    num_electrodes,
    sample_rate,
    seconds,
):

    headers = [
        make_header_obj(
            array_id,
            num_electrodes,
            sample_rate = sample_rate,
            seconds = seconds[i],
        ) for i in range(2)
    ]

    merged = merge_headers(headers)

    for fld in SHARED_FIELDS:
        assert np.isscalar(getattr(merged, fld))
        assert getattr(merged, fld) == getattr(headers[0], fld)


def test_identical_fields_collapse():

    seconds = (100, 200)

    headers = [
        make_header_obj(
            504,
            513,
            seconds = seconds[i]
        ) for i in range(2)
    ]
    merged = merge_headers(headers)

    for fld in PER_FOLDER_FIELDS:
        if fld == 'seconds':
            assert len(getattr(merged, fld)) == 2
        else:
            assert np.isscalar(getattr(merged, fld))

def test_differing_fields_tuple():

    seconds = (100, 200)
    n_samples = (1000, 2000)
    dataset_id = ('test_1', 'test_2')

    headers = [
        make_header_obj(
            504,
            513,
            n_samples = n_samples[i],
            dataset_id = dataset_id[i],
            seconds = seconds[i],
        ) for i in range(2)
    ]

    merged = merge_headers(headers)

    assert merged.dataset_id == dataset_id
    assert merged.n_samples == n_samples
    assert merged.seconds == seconds

@pytest.mark.parametrize(
    'seconds',
    [
        (100, 100),
        (100, 100, 100),
    ]
)
def test_seconds_always_tuple(seconds):

    headers = [
        make_header_obj(
            504,
            513,
            seconds = seconds[i],
        ) for i in range(len(seconds))
    ]

    with pytest.warns(UserWarning, match='same start time'):
        merged = merge_headers(headers)

    assert merged.seconds == seconds

@pytest.mark.parametrize(
    'seconds, expected',
    [
        ((200, 100), 'Folder 2 starts before folder 1'),
        ((100, 100), 'Folder 2 has the same start time as folder 1'),
        ((100, 100+86401), 'Folder 2 starts more than 24 hours after folder 1'),
        ((100, 200, 100), 'Folder 3 starts before folder 2'),
        ((100, 200, 200), 'Folder 3 has the same start time as folder 2'),
        ((100, 200, 200+86401), 'Folder 3 starts more than 24 hours after folder 2'),

    ]
)
def test_seconds_warnings(seconds, expected):

    headers = [
        make_header_obj(
            504,
            513,
            seconds = seconds[i],
        ) for i in range(len(seconds))
    ]

    with pytest.warns(UserWarning, match=expected):
        merged = merge_headers(headers)

    assert merged.seconds == seconds

@pytest.mark.parametrize(
    'seconds, expected',
    [
        ((200, 100), 'starts before'),
        ((100, 100), 'same start time'),
        ((100, 100+86401), 'more than 24 hours'),
    ]
)
def test_seconds_strict(seconds, expected):
    headers = [
        make_header_obj(
            504,
            513,
            seconds = seconds[i],
        ) for i in range(len(seconds))
    ]

    with pytest.raises(ValueError, match=expected):
        merge_headers(headers, strict=True)


@pytest.mark.parametrize(
    'seconds',
    [
        (100, 100+3601),
        (86399, 86399+1800),
    ]
)
def test_normal_seconds_merge(seconds):

    headers = [
        make_header_obj(
            504,
            513,
            seconds = seconds[i],
        ) for i in range(len(seconds))
    ]

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        merged = merge_headers(headers)

    assert merged.seconds == seconds

def test_single_header_bytes_unchanged():
    header_obj = make_header_obj(504, 513)
    obj_to_bytes = header_to_bytes(header_obj)
    entries = make_header_entries(
        array_id = 504,
        num_electrodes=513,
        trigger_v1 = None,
    )
    header_bytes = make_header(*entries)

    assert obj_to_bytes == header_bytes

@pytest.mark.parametrize(
    'seconds, n_samples, dataset_id, comment',
    [
        (
            (100, 200),
            (1000, 1000),
            ('test_dataset', 'test_dataset'),
            ('test_comment', 'test_comment'),
        ),

        (
            (100, 200),
            (1000, 2000),
            ('test_dataset', 'test_dataset_longer'),
            ('test_comment', 'test_comment_longer'),
        ),
    ]
)
def test_merged_header_roundtrip(
    seconds,
    n_samples,
    dataset_id,
    comment,
):
    headers = [
        make_header_obj(
            504,
            513,
            seconds=seconds[i],
            n_samples = n_samples[i],
            dataset_id = dataset_id[i],
            comment = comment[i],
        ) for i in range(len(seconds))
    ]
    merged = merge_headers(headers)
    to_bytes = header_to_bytes(merged)

    # Check we got a list back
    assert isinstance(to_bytes, list)
    assert len(to_bytes) == len(seconds)

    for h_idx, single_header in enumerate(to_bytes):
        h = parse_header(BytesIO(single_header))
        assert h == headers[h_idx]


def test_tuple_length_mismatch():

    seconds = (100, 200)
    headers = [
        make_header_obj(
            504,
            513,
            seconds = seconds[i],
        ) for i in range(len(seconds))
    ]
    header = merge_headers(headers)

    for fld in PER_FOLDER_FIELDS:
        if fld == 'seconds':
            # We cue off seconds to determine n_dataset
            continue
        current_val = getattr(header, fld)
        new_val = (current_val, current_val, current_val)
        broken_header = replace(
            header, **{fld : new_val},
        )

        with pytest.raises(ValueError, match = 'Expected 2'):
            header_to_bytes(broken_header)

def test_invalid_tuple_in_header():

    header = make_header_obj(
        504,
        513,
        seconds=100,
    )

    for fld in PER_FOLDER_FIELDS:
        if fld == 'seconds':
            continue
        current_val = getattr(header, fld)
        new_val = (current_val, current_val)
        broken_header = replace(
            header, **{fld : new_val},
        )

        with pytest.raises(ValueError, match = 'The seconds field should'):
            header_to_bytes(broken_header)

def test_validate_scalar_helper():

    seconds = (100, 200)
    headers = [
        make_header_obj(
            504,
            513,
            seconds = seconds[i],
        ) for i in range(len(seconds))
    ]
    header = merge_headers(headers)

    with pytest.raises(TypeError, match = "Expected a single folder"):
        _single_header_to_bytes(header)


