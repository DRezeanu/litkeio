"""Parse and serialize the tag-length-value header at the start of subfile 0."""

from typing import BinaryIO
from warnings import warn
from dataclasses import dataclass

# Mirrors bin2py, but we can handle any header order
# as long as tag 0 is first and 499 is last
tag_order = [0, 1, 2, 3, 4, 5, 8, 7, 499]

@dataclass(slots=True, frozen=True)
class Header:
    """Parsed .bin header fields.

    Attributes:
        time_base: Time base from the TIME tag (1).
        seconds: Seconds from the TIME tag (1).
        format: Format code (tag 3).
        comment: UTF-8 comment (tag 2).
        num_electrodes: Channel count as stored in the header, TTL channel included
            (513 or 520).
        array_id: Array ID (tag 4). Informational; layout depends on num_electrodes.
        sample_rate: Sampling frequency in Hz (tag 5).
        dataset_id: Dataset identifier (tag 7).
        n_samples: Sample count (tag 499). Can exceed the true count on
            interrupted recordings.
        header_length: Header length in bytes; frames start here in subfile 0.
        trigger_v2: Raw trigger v2 payload (tag 8), carried through unparsed.
    """
    time_base: int
    seconds: int
    format: int
    comment: str
    num_electrodes: int
    array_id: int
    sample_rate: int
    dataset_id: str
    n_samples: int
    header_length: int
    trigger_v2: bytes


def read_bytes(stream: BinaryIO, n_bytes: int) -> bytes:
    """Read exactly n_bytes or raise EOFError."""
    data = stream.read(n_bytes)
    if len(data) != n_bytes:
        raise EOFError(f'Expected {n_bytes} bytes, but got {len(data)}')

    return data

def read_u32(stream: BinaryIO) -> int:
    """Read a big-endian uint32."""
    return int.from_bytes(read_bytes(stream, 4), 'big')

def read_u64(stream: BinaryIO) -> int:
    """Read a big-endian uint64."""
    return int.from_bytes(read_bytes(stream, 8), 'big')

def encode_entry(tag: int, payload: bytes) -> bytes:
    """Encode one TLV entry: uint32 tag, uint32 size, payload."""
    return tag.to_bytes(4, 'big') + len(payload).to_bytes(4, 'big') + payload

def parse_header(stream: BinaryIO) -> Header:
    """Parse a header from the start of subfile 0.

    Tags may appear in any order after tag 0; parsing stops at tag 499.

    Args:
        stream: Binary stream positioned at byte 0 of subfile 0.

    Returns:
        Header: The parsed fields.

    Raises:
        ValueError: If the first tag is not 0 or a fixed-size tag has the wrong size.
        EOFError: If the stream ends mid-header.
    """
    tag = read_u32(stream)
    size = read_u32(stream)
    
    if tag != 0:
        raise ValueError(
            'Expected first tag value from Litke bin file to be 0'
        )

    _check_size('header_length', size, 4)
    header_length = read_u32(stream)

    time_base = 0
    seconds = 0
    format = 0
    comment = ''
    n = 0
    trigger_v2 = n.to_bytes(16, 'big')
    num_electrodes = 0
    array_id = 0
    sample_rate = 0
    dataset_id = ''
    n_samples = 0

    while tag != 499:
        tag = read_u32(stream)
        size = read_u32(stream)

        match tag:
            case 1:
                _check_size('time base and seconds', size, 4+8)
                time_base = read_u32(stream)
                seconds = read_u64(stream)
            case 2:
                b = read_bytes(stream, size)
                comment = b.decode('utf-8')
            case 3:
                _check_size('format', size, 4)
                format = read_u32(stream)
            case 4:
                _check_size('n_electrodes and array_id', size, 4+4)
                num_electrodes = read_u32(stream)
                array_id = read_u32(stream)
            case 5:
                _check_size('sample_rate', size, 4)
                sample_rate = read_u32(stream)
            case 6:
                pos = stream.tell()
                if size != 8:
                    warn(
                        'Trigger size disagrees (happens on old data), '
                        'skipping 8 bytes no matter what'
                    )
                stream.seek(pos+8)
            case 8:
                _check_size('trigger_v2', size, 16)
                trigger_v2 = read_bytes(stream, size)
            case 7:
                b = read_bytes(stream, size)
                dataset_id = b.decode('utf-8')
            case 499:
                _check_size('n_samples', size, 4)
                n_samples = read_u32(stream)
            case _:
                warn(
                    f'Unknown tag, skipping {size} bytes per size field.'
                )
                pos = stream.tell()
                stream.seek(pos+size)
                


    return Header(
        time_base=time_base,
        seconds=seconds,
        format=format,
        comment=comment,
        num_electrodes=num_electrodes,
        array_id=array_id,
        sample_rate=sample_rate,
        dataset_id=dataset_id,
        n_samples=n_samples,
        header_length=header_length,
        trigger_v2=trigger_v2,
    )

def header_to_bytes(header: Header) -> bytes:
    """Serialize a Header to bytes, recomputing header_length.

    Args:
        header: Header to encode. The stored header_length is ignored.

    Returns:
        bytes: The full header, tag 0 through tag 499.
    """
    t1_payload = header.time_base.to_bytes(4, 'big') + header.seconds.to_bytes(8, 'big')
    if len(header.comment) % 2 == 0:
        t2_payload = header.comment.encode('utf-8')
    else:
        t2_payload = f'{header.comment} '.encode('utf-8')

    t3_payload = header.format.to_bytes(4, 'big')
    t4_payload = header.num_electrodes.to_bytes(4, 'big')\
                 + header.array_id.to_bytes(4, 'big')
    t5_payload = header.sample_rate.to_bytes(4, 'big')
    t7_payload = header.dataset_id.encode('utf-8')
    t499_payload = header.n_samples.to_bytes(4, 'big')

    entries = [
        encode_entry(1, t1_payload),
        encode_entry(2, t2_payload),
        encode_entry(3, t3_payload),
        encode_entry(4, t4_payload),
        encode_entry(5, t5_payload),
    ]

    if header.trigger_v2:
        entries.append(encode_entry(8, header.trigger_v2))

    entries += [
        encode_entry(7, t7_payload),
        encode_entry(499, t499_payload),
    ]

    body = b''.join(entries)
    header_length = 12 + len(body)
    t0_payload = header_length.to_bytes(4, 'big')
    t0 = encode_entry(0, t0_payload)

    return t0 + body


def _check_size(
    name: str,
    size: int,
    expected_size: int,
) -> None:
    """Raise ValueError if a tag's size field differs from expected_size."""
    if size != expected_size:
        raise ValueError(
            f'Wrong size for {name} data. Expected {expected_size} but got {size}'
        )
