from io import BytesIO
from pathlib import Path
from litkeio.header import (
    encode_entry,
    parse_header,
    merge_headers,
    header_to_bytes,
    SHARED_FIELDS,
    PER_FOLDER_FIELDS,
)
import pytest
import numpy as np
import random
import warnings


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


def test_real_subfile0(real_bin_dir):
    bin_dir = Path(real_bin_dir)
    names = sorted([str(f) for f in bin_dir.iterdir() if str(f).endswith('.bin')])
    with open(bin_dir / names[0], 'rb') as f:
        header = parse_header(f)

    assert header.num_electrodes in (513, 520)
    assert header.sample_rate == 20_000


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


def test_merge_fields():
    # Shared fields stay scalar; per-folder fields collapse to one value when
    # every folder agrees and become a tuple when they differ.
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

    for fld in SHARED_FIELDS:
        assert np.isscalar(getattr(merged, fld))
        assert getattr(merged, fld) == getattr(headers[0], fld)

    assert merged.dataset_id == dataset_id
    assert merged.n_samples == n_samples
    assert merged.seconds == seconds

    differing = {'seconds', 'n_samples', 'dataset_id'}
    for fld in PER_FOLDER_FIELDS:
        if fld not in differing:
            assert getattr(merged, fld) == getattr(headers[0], fld)


@pytest.mark.parametrize(
    'seconds, expected',
    [
        ((200, 100), 'Folder 2 starts before folder 1'),
        ((100, 100), 'Folder 2 has the same start time as folder 1'),
        ((100, 100+86401), 'Folder 2 starts more than 24 hours after folder 1'),
        ((100, 200, 100), 'Folder 3 starts before folder 2'),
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


def test_evening_merge_across_utc_midnight():
    # A 30 min gap that crosses UTC midnight must not warn.
    seconds = (86399, 86399+1800)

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
