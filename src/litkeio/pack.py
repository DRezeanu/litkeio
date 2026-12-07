"""Encode int16 samples into packed frame bytes."""

import numpy as np
from litkeio.layout import ArrayGeometry

def pack_frames(
    data: np.ndarray,
    geometry: ArrayGeometry
) -> bytes:
    """Pack samples into frames, the inverse of unpack_frames.

    Args:
        data: int16 array of shape (n_samples, num_channels).
        geometry: Frame layout.

    Returns:
        bytes: n_samples * geometry.frame_bytes bytes of frame data (no header).

    Raises:
        ValueError: If data is not 2-D or has the wrong channel count.
        TypeError: If data is not int16.
    """
    if data.ndim != 2:
        raise ValueError(
            'Data must be in the shape (n_samples, n_channels). '
            f'Got {data.shape}.'
        )

    if data.shape[1] != geometry.num_channels:
        raise ValueError(
            'Input data must be shaped (n_samples, n_channels). '
            f'Expected {geometry.num_channels} channels but got {data.shape[1]}'

        )

    if data.dtype != np.int16:
        raise TypeError(
            f'Data must be type int16. Got {data.dtype}'
        )

    n_frames = data.shape[0]
    byte_matrix = np.empty((n_frames, geometry.frame_bytes), dtype=np.uint8)
    packed = data.copy() + 2048
    if geometry.raw_ttl_channel:
        # TTL is a raw 16 bit value packed into two bytes
        # Start with the 16-bir value and shift it over 8 for the first byte
        # Then mask out the first 8 for the second byte.
        # Cast both to uint8 to match the byte_matrix
        byte_matrix[:,0] = (data[:,0] >> 8).astype(np.uint8)
        byte_matrix[:,1] = (data[:,0] & 0xFF).astype(np.uint8)

        # Add 2048 back to each value to get it back into unsigned 12-bit territory

        # Shift bytes into place. Start with a 12-bit value held in 16-bits per channel
        # and put it into the appropriate 1.5 bytes... 
        # Odd channels take up byte 1 and the first half of 2
        # Even channels take up the second half of 2 and byte 3
        byte_matrix[:, 2:None:3] = (packed[:, 1:None:2] >> 4).astype(np.uint8)
        byte_matrix[:, 3:None:3] = ((packed[:, 1:None:2] & 0xF) << 4).astype(np.uint8)\
                                    | (packed[:, 2:None:2]>> 8).astype(np.uint8)

        byte_matrix[:, 4:None:3] = (packed[:, 2:None:2] & 0xFF).astype(np.uint8)
    else:
        # TTL (channel 0) is 12-bit packed like every other channel.
        # Even channels take up byte 1 and the first half of 2
        # Odd channels take up the second half of 2 and byte 3
        byte_matrix[:, 0:None:3] = (packed[:, 0:None:2] >> 4).astype(np.uint8)
        byte_matrix[:, 1:None:3] = ((packed[:, 0:None:2] & 0xF) << 4).astype(np.uint8)\
                                    | (packed[:, 1:None:2] >> 8).astype(np.uint8)
        byte_matrix[:, 2:None:3] = (packed[:, 1:None:2] & 0xFF).astype(np.uint8)

    return byte_matrix.tobytes()









