from io import BytesIO
from pathlib import Path
from litkeio.header import encode_entry, parse_header
import io
import pytest
import random

time_base = 1
seconds = 59
comment = 'test_comment'
if len(comment) % 2 != 0:
    comment += ' '
format = 128
array_id = 504
n_electrodes = 513
sample_rate = 20_000
trigger_v1 = 2
trigger_v2 = 4
dataset_id = 'test_dataset'
n_samples = 999


time_payload = time_base.to_bytes(4, 'big') + seconds.to_bytes(8, 'big')
comment_payload = comment.encode('utf-8')
format_payload = format.to_bytes(4, 'big')
array_payload = n_electrodes.to_bytes(4, 'big') + array_id.to_bytes(4, 'big')
sample_rate_payload = sample_rate.to_bytes(4, 'big')
trigger_v1_payload = trigger_v1.to_bytes(8, 'big')
dataset_payload = dataset_id.encode('utf-8')
trigger_v2_payload = trigger_v2.to_bytes(16, 'big')
n_samples_payload = n_samples.to_bytes(4, 'big')

def make_header_obj(
    array_id: int,
    num_electrodes: int,
):
    time_base = 1
    seconds = 59
    format = 129
    comment = 'test_comment'
    if len(comment) % 2 != 0:
        comment += ' '
    sample_rate = 20_000
    dataset_id = 'test_dataset'
    n_samples = 999
    trigger_v2 = b'\x00'*16

    entries = [
        encode_entry(1, time_base.to_bytes(4, 'big')+seconds.to_bytes(8, 'big')),
        encode_entry(2, comment.encode('utf-8')),
        encode_entry(3, format.to_bytes(4, 'big')),
        encode_entry(
            4, num_electrodes.to_bytes(4, 'big') + array_id.to_bytes(4, 'big')
        ),
        encode_entry(5, sample_rate.to_bytes(4, 'big')),
        encode_entry(8, trigger_v2),
        encode_entry(7, dataset_id.encode('utf-8')),
        encode_entry(499, n_samples.to_bytes(4, 'big')),
    ]

    header_bytes = make_header(*entries)
    return parse_header(io.BytesIO(header_bytes))


def make_standard_entries() -> list[bytes]:

    entries = [
        encode_entry(1, time_payload),
        encode_entry(2, comment_payload),
        encode_entry(3, format_payload),
        encode_entry(4, array_payload),
        encode_entry(5, sample_rate_payload),
        encode_entry(6, trigger_v1_payload),
        encode_entry(7, dataset_payload),
        encode_entry(8, trigger_v2_payload),
        encode_entry(499, n_samples_payload),

    ]

    return entries


def make_header(*entries) -> bytes:
    body = b''.join(entries)
    header_length = 12+len(body)
    t0 = encode_entry(0, header_length.to_bytes(4, 'big'))

    return t0 + body


def test_scrambled_order():
    entries = make_standard_entries()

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
    assert header.trigger_v2 == int(4).to_bytes(16, 'big')


def test_trigger_v1_mismatch():

    entries = make_standard_entries()
    entries[5] = int(6).to_bytes(4, 'big')\
                + int(4).to_bytes(4, 'big')\
                + trigger_v1_payload

    header_bytes = make_header(*entries)
    byte_stream = BytesIO(header_bytes)

    with pytest.warns(UserWarning, match='Trigger'):
        header = parse_header(byte_stream)

    assert header.array_id == 504


def test_skip_unknown():

    entries = make_standard_entries()
    entries.insert(3, encode_entry(12, int(2).to_bytes(4, 'big')))

    header_bytes = make_header(*entries)
    byte_stream = BytesIO(header_bytes)

    with pytest.warns(UserWarning, match='Unknown tag'):
        header = parse_header(byte_stream)

    assert header.array_id == 504


def test_truncated():
    entries = make_standard_entries()
    header_bytes = make_header(*entries)

    partial_stream = BytesIO(header_bytes[:20])

    with pytest.raises(EOFError):
        parse_header(partial_stream)


def test_wrong_size():
    entries = make_standard_entries()
    entries[4] = encode_entry(5, int(20_000).to_bytes(8, 'big'))

    header_bytes = make_header(*entries)
    byte_stream = BytesIO(header_bytes)

    with pytest.raises(ValueError, match='Wrong size for sample_rate'):
        parse_header(byte_stream)


def test_wrong_first_tag():

    entries = make_standard_entries()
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
