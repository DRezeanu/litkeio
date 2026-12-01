from dataclasses import dataclass
from litkeio.header import Header
from typing import Literal

@dataclass(slots=True, frozen=True)
class ArrayGeometry:
    array_id: int
    num_channels: int
    num_electrodes: int
    frame_bytes: int
    n_groups: int
    has_ttl_channel: bool

def get_array_geometry(header: Header) -> ArrayGeometry:
    array_id = header.array_id
    num_channels = header.num_electrodes

    if array_id == 504:
        if num_channels != 513:
            raise ValueError(
                f'Expected 513 channels for array id {array_id}. '
                f'Got {num_channels}.'
            )
        num_electrodes = num_channels-1
        frame_bytes = 770
        n_groups = 256
        has_ttl_channel = True
    elif array_id == 1501 or array_id == 1601:
        if num_channels != 520:
            raise ValueError(
                f'Expected 520 channels for array id {array_id}. '
                f'Got {num_channels}.'
            )
        num_electrodes = num_channels
        frame_bytes = 780
        n_groups = 260
        has_ttl_channel = False
    else:
        raise ValueError(
            'Unrecognized array ID. '
            f'Must be either 504, 1501 or 1601. Got {array_id}'
        )


    return ArrayGeometry(
        array_id = array_id,
        num_channels=num_channels,
        num_electrodes=num_electrodes,
        frame_bytes=frame_bytes,
        n_groups=n_groups,
        has_ttl_channel=has_ttl_channel,
    )


def get_channel_span(
    geometry: ArrayGeometry,
    channel: int,
) -> tuple[int, int, Literal['RAW16', 'FIRST12', 'SECOND12']]:


    if not 0 <= channel < geometry.num_channels:
        raise ValueError(
            f'Channel must be between 0 and {geometry.num_channels}. '
            f'Got {channel}.'
        )

    if geometry.has_ttl_channel:
        group = (channel-1)//2
        k = 2 + 3*group
        if channel == 0:
            start = 0
            end = 2
            kind = 'RAW16'
        elif channel % 2 == 0:
            start = k+1
            end = k+3
            kind = 'SECOND12'
        else:
            start = k
            end = k+2
            kind = 'FIRST12'

    else:
        group = channel // 2
        k = 3*group

        if channel % 2 == 0:
            start = k 
            end = k+2
            kind = 'FIRST12'
        else:
            start = k+1
            end = k+3
            kind = 'SECOND12'


    return start, end, kind


def frame_count(
    file_size: int,
    geometry: ArrayGeometry,
    header_size: int = 0,
) -> int:

    return (file_size - header_size) // geometry.frame_bytes



