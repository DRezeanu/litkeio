from typing import BinaryIO
from warnings import warn
from dataclasses import dataclass

@dataclass(slots=True, frozen=True)
class Header:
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
    data = stream.read(n_bytes)
    if len(data) != n_bytes:
        raise EOFError(f'Expected {n_bytes} bytes, but got {len(data)}')

    return data

def read_u32(stream: BinaryIO) -> int:
    return int.from_bytes(read_bytes(stream, 4), 'big')

def read_u64(stream: BinaryIO) -> int:
    return int.from_bytes(read_bytes(stream, 8), 'big')

def encode_entry(tag: int, payload: bytes) -> bytes:
    return tag.to_bytes(4, 'big') + len(payload).to_bytes(4, 'big') + payload

def parse_header(stream: BinaryIO) -> Header:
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


def _check_size(
    name: str,
    size: int,
    expected_size: int,
) -> None:
    if size != expected_size:
        raise ValueError(
            f'Wrong size for {name} data. Expected {expected_size} but got {size}'
        )
