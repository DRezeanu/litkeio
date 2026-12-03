import numbers
from warnings import warn
import numpy as np
from litkeio.layout import ArrayGeometry, get_channel_span

def unpack_frames(
    raw_bytes: bytes | bytearray | memoryview,
    geometry: ArrayGeometry,
) -> np.ndarray:
    """Decode whole frames into int16 samples, output shape (n_frames, geometry.num_channels).

    Requires len(raw_bytes) modulo geometry.frame_bytes to == 0.
    Empty input returns shape (0, geometry.num_channels).
    Odd geometry arrays have TTL data at channel 0 (ttl channel has no -2048 offset).

    Args:
        raw_bytes (bytes | bytearray | memoryview): byte data from whole frames only (no header).
            This means one subfile's frame region or concatenated frame regions across files.

        geometry (ArrayGeometry): dataclass instance holding info about the array's byte order,
            derived based on array_id.

    Returns:
        np.ndarray: Array of np.int16 values arranged as (n_frames, num_channels). On arrays with
            a TTL channel, out[:, 0] is the ttl output. On arrays with no TTL channel, all channels
            map to an electrode.

    Raises:
        ValueError: if geometry.frame_bytes doesn't divide evenly into raw_bytes
    """

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8) # the buffer is made up of 8-bit integers

    _check_buffer(buffer, geometry.frame_bytes)

    n_frames = buffer.size // geometry.frame_bytes
    byte_matrix = buffer.reshape(n_frames, geometry.frame_bytes)

    out = np.empty((n_frames, geometry.num_channels), dtype=np.int16)
    if geometry.has_ttl_channel:
        ttl = ((byte_matrix[:,0].astype(np.int32) << 8) | byte_matrix[:,1]).astype(np.int16)
        out[:,0] = ttl
        groups = byte_matrix[:, 2:].reshape(n_frames, geometry.n_groups, 3)
    else:
        groups = byte_matrix.reshape(n_frames, geometry.n_groups, 3)


    byte_1 = groups[:, :, 0]
    byte_2 = groups[:, :, 1]
    byte_3 = groups[:, :, 2]

    # Cast to int16 FIRST before bit shifting. If you shift a uint8 << 4, it stays uint8 and wraps
    # Using bitshift and bitwise or operations, we create create the two 12-bit components out of the three
    # bytes.

    # byte_1 : 10101011 -> cast to 16-bit = 00000000 10101011 -> shifted left by 4 = 00001010 10110000
    # byte_2 : 11110011 -> shifted right by 4 = 00001111
    # bitwise OR: byte_2 is 0-padded automatically to 00000000 00001111
    # b1 = 00001010 10110000, b2 = 00000000 00001111, b1 | b2 = 0000101010111111
    first12 = (byte_1.astype(np.int16) << 4) | (byte_2 >> 4)

    # byte_2 = 10101011
    # bitwise AND with 0xF mask (00001111) = 00001011 -> cast to int16 = 00000000 00001011 
    # shifted 8 bits left = 00001011 00000000
    # byte_3 = 10110011
    # bitwise OR: byte_2 is zero_padded automatically to 00000000 10110011
    # b2 = 00001011 00000000, b3 = 00000000 10110011, b2 | b3 = 00001011 10110011
    second12 = ((byte_2 & 0xF).astype(np.int16) << 8) | byte_3

    # 2048 offset allows us to map -2047 - 2048 in the 12-bit slot, since electrode signals are bipolar around 0
    if geometry.has_ttl_channel:
        out[:, 1:None:2] = first12 - 2048
        out[:, 2:None:2] = second12 - 2048
    else:
        out[:, 0:None:2] = first12 - 2048
        out[:, 1:None:2] = second12 - 2048

    return out

def unpack_channels(
    raw_bytes: bytes | bytearray | memoryview,
    geometry: ArrayGeometry,
    channels: int | list[int],
):
    channels = _validate_channels(channels)

    if len(set(channels)) < len(channels):
        warn(
            f'Found duplicate channels in channel list: {channels}. '
            'Only pulling each channel once.'
        )
        channels = sorted(list(set(channels)))
    else:
        channels = sorted(channels)

    spans = [get_channel_span(geometry, channel) for channel in channels]

    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)

    _check_buffer(buffer, geometry.frame_bytes)

    n_frames = buffer.size // geometry.frame_bytes
    byte_matrix = np.reshape(buffer, (n_frames, geometry.frame_bytes))

    out = np.empty((n_frames, len(channels)), dtype=np.int16)
    for idx, (s, _, kind) in enumerate(spans):
        column_0 = byte_matrix[:, s]
        column_1 = byte_matrix[:, s+1]

        if kind == 'RAW16':
            vals = (column_0.astype(np.int32) << 8 | column_1).astype(np.int16)
            out[:, idx] = vals
        elif kind == 'FIRST12':
            vals = (column_0.astype(np.int16) << 4) | (column_1 >> 4)
            out[:, idx] = vals - 2048
        elif kind == 'SECOND12':
            vals = ((column_0 & 0xF).astype(np.int16) << 8) | column_1
            out[:, idx] = vals - 2048
        else:
            raise ValueError(
                'Decoded kind must be either RAW16, FIRST12, or SECOND12. '
                f'Got {kind} for channel {channels[idx]}.'
            )

    return out


def _check_buffer(
    buffer: np.ndarray,
    frame_bytes: int,
) -> None:

    if buffer.size % frame_bytes != 0:
        raise ValueError(
            f"Geometry and raw_bytes don't match. Expected {frame_bytes} per frame, "
            f"but buffer.size / frame_bytes = {buffer.size / frame_bytes:.2f}"
        )


def _validate_channels(
    channels
) -> list[int]:

    if isinstance(channels, numbers.Real):
        channels = [float(channels)]

    output = []
    for c in channels:
        if not c.is_integer():
            raise ValueError(
                f'All channels must be integers. Got {c} in {channels}.'
            )

        output.append(int(c))
        
    return output


