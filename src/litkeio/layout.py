"""Frame layout for each supported board, chosen by channel count."""

from dataclasses import dataclass
from litkeio.header import Header
from litkeio._maps import CARVEOUT_120UM
from typing import Literal

# Vision packs three fields into array_id: bits 0-15 = array type id,
# bits 16-23 = part, bits 24-31 = nParts (partitioned recordings). Vision's
# ElectrodeMapFactory masks with 0xFFFF; ARSP narrowed this to 0xFFF. The two
# agree on every type id below 4096 (all lab data); 0xFFFF follows Vision.
ARRAY_TYPE_MASK = 0xFFFF

@dataclass(slots=True, frozen=True)
class ArrayGeometry:
    """Frame layout for one recording.

    Channel 0 is always the TTL channel.

    Attributes:
        array_id: Array ID from the header. Informational only.
        num_channels: Channels per frame, TTL included (513 or 520).
        num_electrodes: Electrode channels, TTL excluded (512 or 519).
        frame_bytes: Bytes per frame (770 or 780).
        n_groups: 3-byte groups per frame, two 12-bit channels each.
        raw_ttl_channel: True if channel 0 is a raw int16 (512 board); False if
            it is 12-bit packed like the other channels (519 board).
        pitch_um: Electrode pitch in um (60, 30 or 120), classified from
            array_id; None if the id is not a recognized Litke array.
    """
    array_id: int
    num_channels: int
    num_electrodes: int
    frame_bytes: int
    n_groups: int
    raw_ttl_channel: bool
    pitch_um: int | None


def _classify_array(array_id: int) -> int | None:
    """Classify an array ID by electrode pitch.

    Ranges follow Vision's ElectrodeMapFactory, applied to the type id
    (array_id & 0xFFFF): 500-1499 -> 512 array, 60 um; 1500-2499 -> 519
    array, 30 um, except the 120 um carve-out ids (1505, 1506, 1510, 1601,
    from ARSP); 3500-3999 -> 519 array, 120 um.

    Args:
        array_id: Array ID from the header.

    Returns:
        int | None: Pitch in um (60, 30 or 120), or None if unrecognized.
            Never raises.
    """
    type_id = array_id & ARRAY_TYPE_MASK

    if 500 <= type_id < 1500:
        return 60
    elif 1500 <= type_id < 2500:
        if type_id in CARVEOUT_120UM:
            return 120
        return 30
    elif 3500 <= type_id < 4000:
        return 120
    return None


def get_array_geometry(header: Header) -> ArrayGeometry:
    """Build the frame layout from a header's channel count.

    Args:
        header: Parsed header.

    Returns:
        ArrayGeometry: Layout for 513 channels (512 board) or 520 channels (519 board).

    Raises:
        ValueError: If the channel count is neither 513 nor 520.
    """
    array_id = header.array_id
    num_channels = header.num_electrodes
    num_electrodes = num_channels-1

    if num_channels == 513:
        frame_bytes = 770
        n_groups = 256
        raw_ttl_channel = True
    elif num_channels == 520:
        frame_bytes = 780
        n_groups = 260
        raw_ttl_channel = False
    else:
        raise ValueError(
            'Unrecognized channel count. '
            f'Must be either 513 or 520. Got {num_channels}'
        )

    return ArrayGeometry(
        array_id = array_id,
        num_channels=num_channels,
        num_electrodes=num_electrodes,
        frame_bytes=frame_bytes,
        n_groups=n_groups,
        raw_ttl_channel=raw_ttl_channel,
        pitch_um=_classify_array(array_id),
    )


def get_channel_span(
    geometry: ArrayGeometry,
    channel: int,
) -> tuple[int, int, Literal['RAW16', 'FIRST12', 'SECOND12']]:
    """Locate one channel's bytes within a frame.

    Args:
        geometry: Frame layout.
        channel: Channel index, 0 to num_channels - 1.

    Returns:
        tuple: (start, end, kind). Frame bytes [start, end) hold the value; kind
        is 'RAW16' (raw int16), 'FIRST12' or 'SECOND12' (slot within a 3-byte group).

    Raises:
        ValueError: If channel is out of range.
    """
    if not 0 <= channel < geometry.num_channels:
        raise ValueError(
            f'Channel must be between 0 and {geometry.num_channels}. '
            f'Got {channel}.'
        )

    if geometry.raw_ttl_channel:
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
    """Count whole frames in a subfile.

    Args:
        file_size: Subfile size in bytes.
        geometry: Frame layout.
        header_size: Header bytes to skip (nonzero only for subfile 0).

    Returns:
        int: Number of complete frames; a trailing partial frame is dropped.
    """
    return (file_size - header_size) // geometry.frame_bytes



