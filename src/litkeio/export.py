"""Convert Litke recordings to headerless int16 binaries for spike sorters."""

from pathlib import Path
from typing import Literal

import numpy as np

from litkeio.reader import LitkeReader, validate_and_sort_channels


def export_raw(
    source: str | Path | list[str] | list[Path] | LitkeReader,
    out_path: str | Path,
    channels: int | list[int] | None = None,
    drop_ttl: bool = True,
    order: Literal['samples_first', 'channels_first'] = 'samples_first',
    chunk_samples: int = 10_000,
    overwrite: bool = False,
) -> None:
    """Export a recording to an int16 binary that spike sorters read directly.

    Streams the recording in chunks, so memory use stays at one chunk no matter
    how long the recording is. Output is little-endian int16 ('<i2') on every
    platform.

    Args:
        source: A .bin file, a dataset folder, a list of dataset folders (read
            as one contiguous recording, in list order), or an existing
            LitkeReader. A reader is used as-is and is not closed afterwards.
        out_path: Destination. The suffix picks the format: .bin or .dat for
            raw headerless bytes, .npy for a NumPy array file with a header.
        channels: Channel index or list of indices to export (0 = TTL,
            1..num_electrodes = electrodes). Columns come out in sorted order
            with duplicates removed, whatever order is given. None exports
            every electrode, plus the TTL channel if drop_ttl is False.
        drop_ttl: Leave out TTL channel 0 when channels is None. Ignored when
            channels is given: an explicit list is exported exactly.
        order: 'samples_first' writes shape (n_samples, n_channels), C order:
            all channels of sample 0, then sample 1, and so on. This is what
            Kilosort reads. 'channels_first' writes (n_channels, n_samples):
            each channel's whole trace in turn.
        chunk_samples: Samples per read and write. 10,000 samples (0.5 s at
            20 kHz) is about 10 MB for 519 channels.
        overwrite: Replace an existing file at out_path if True.

    Raises:
        ValueError: If order is invalid, out_path is a directory or has an
            unsupported suffix, the reader is row-major, or a channel is out
            of range.
        FileExistsError: If out_path exists and overwrite is False.

    Note:
        The output file is created at full size before any data is read. If
        reading fails partway, the file stays on disk with zeros after the last
        chunk written.
    """
    # Check arguments before touching the disk.
    if order not in ['samples_first', 'channels_first']:
        raise ValueError(
            f"Order must be 'samples_first' or 'channels_first'. Got {order!r}"
        )

    out_path = Path(out_path)
    _validate_outpath(out_path)

    if not overwrite and out_path.is_file():
        raise FileExistsError(
            f'{out_path} already exists and overwrite = False'
        )

    extension = out_path.suffix

    # Use a given reader as-is, otherwise open one. A row-major reader would
    # return (channels, samples) chunks and break the slicing below.
    reader = source if isinstance(source, LitkeReader) else LitkeReader(source)

    if reader.is_row_major:
        raise ValueError(
            'Export requires that the reader object be column_major. '
            'To use a reader as source, creat it with is_row_major = False.'
        )
    n_samples = reader.length

    # Default channels are all electrodes, plus TTL channel 0 only if asked.
    # An explicit list wins over drop_ttl.
    if channels is None:
        if drop_ttl:
            channels = list(range(1, reader.num_electrodes+1))
        else:
            channels = list(range(0, reader.num_electrodes+1))
    else:
        channels = validate_and_sort_channels(channels)

    # Range-check now, so a bad channel fails before the output file exists.
    out_of_range = [
        channel for channel in channels
        if not 0 <= channel < reader.num_channels
    ]
    if out_of_range:
        raise ValueError(
            f'Channels must be between 0 and {reader.num_channels - 1}. '
            f'Got {out_of_range}.'
        )

    if order == 'channels_first':
        shape = (len(channels), n_samples)
    else:
        shape = (n_samples, len(channels))

    # Create the full-size output as a memory map. .npy needs open_memmap,
    # which writes the .npy header first; .bin/.dat are raw bytes only.
    if extension == '.npy':
        out_file = np.lib.format.open_memmap(
            out_path,
            mode='w+',
            dtype='<i2',
            shape=shape,
        )

    else:
        out_file = np.memmap(
            out_path,
            mode='w+',
            dtype='<i2',
            shape=shape,
        )


    # Read one chunk at a time and copy it into place. get_data always returns
    # (samples, channels), so channels_first writes the transpose.
    for start_sample in range(0, n_samples, chunk_samples):
        n_in_chunk = min(chunk_samples, n_samples-start_sample)
        end_sample = start_sample + n_in_chunk

        data = reader.get_data(
            start_sample,
            n_in_chunk,
            channels=channels,
        )
        if order == 'channels_first':
            out_file[:, start_sample:end_sample] = data.T
        else:
            out_file[start_sample:end_sample, :] = data

    # Push everything to disk and release the map (Windows locks mapped files).
    out_file.flush()
    del out_file


def _validate_outpath(out_path: Path) -> None:
    """Reject a directory or a suffix other than .bin, .dat or .npy."""

    if out_path.is_dir():
        raise ValueError(
            f'out_path must be a file. Got: {out_path}' 
        )

    if out_path.suffix not in ['.bin', '.dat', '.npy']:
        raise ValueError(
            f'out_path must end in .bin, .dat, or .npy. Got: {out_path}'
        )
