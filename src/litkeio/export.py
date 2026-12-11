"""Convert Litke recordings to headerless int16 binaries for spike sorters."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal
from warnings import warn

import numpy as np
from scipy.io import savemat

from litkeio.electrode_map import (
    get_disconnected_electrodes,
    get_electrode_coordinates,
)
from litkeio.reader import LitkeReader, validate_and_sort_channels

OUTPUT_DTYPE = '<i2'


def export_raw(
    source: str | Path | list[str] | list[Path] | LitkeReader,
    out_path: str | Path,
    channels: int | list[int] | None = None,
    drop_ttl: bool = True,
    order: Literal['samples_first', 'channels_first'] = 'samples_first',
    chunk_samples: int = 10_000,
    write_sidecars: bool = True,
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
        write_sidecars: Also write four small files next to the export,
            named from out_path's stem (export.bin -> export.json, ...):
            <stem>.json (metadata; keys match SpikeInterface read_binary),
            <stem>_probe.json (Kilosort 4 probe), <stem>_chanMap.mat
            (Kilosort 2.5 channel map) and <stem>_ttl.npy (the raw TTL trace,
            channel 0, int16, one value per sample). If the array_id has no
            known electrode map, the two probe files are skipped with a
            warning; the export and the other sidecars are still written.
        overwrite: Replace existing files (export and sidecars) if True.

    Raises:
        ValueError: If order is invalid, out_path is a directory or has an
            unsupported suffix, the reader is row-major, or a channel is out
            of range.
        FileExistsError: If out_path or a sidecar exists and overwrite is
            False.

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

    sidecars = _sidecar_paths(out_path) if write_sidecars else {}
    if not overwrite:
        for path in [out_path, *sidecars.values()]:
            if path.is_file():
                raise FileExistsError(
                    f'{path} already exists and overwrite = False'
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

    # The probe files need an electrode map. Check now, so a missing map
    # costs a warning instead of an error after a long export.
    write_probe = write_sidecars
    if write_sidecars:
        try:
            get_electrode_coordinates(
                reader.array_id, num_electrodes=reader.num_electrodes
            )
        except ValueError as error:
            warn(f'Skipping the Kilosort probe files: {error}', stacklevel=2)
            write_probe = False

    # The TTL sidecar needs channel 0 in every chunk. Read it alongside the
    # export channels when they leave it out; it is then column 0 of each
    # chunk (channels are sorted) and is not written to the export.
    if write_sidecars and 0 not in channels:
        read_channels = [0, *channels]
        export_columns = slice(1, None)
    else:
        read_channels = channels
        export_columns = slice(None)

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
            dtype=OUTPUT_DTYPE,
            shape=shape,
        )

    else:
        out_file = np.memmap(
            out_path,
            mode='w+',
            dtype=OUTPUT_DTYPE,
            shape=shape,
        )

    ttl_file = None
    if write_sidecars:
        ttl_file = np.lib.format.open_memmap(
            sidecars['ttl'],
            mode='w+',
            dtype=OUTPUT_DTYPE,
            shape=(n_samples,),
        )

    # Read one chunk at a time and copy it into place. get_data always returns
    # (samples, channels), so channels_first writes the transpose.
    for start_sample in range(0, n_samples, chunk_samples):
        n_in_chunk = min(chunk_samples, n_samples-start_sample)
        end_sample = start_sample + n_in_chunk

        chunk = reader.get_data(
            start_sample,
            n_in_chunk,
            channels=read_channels,
        )
        data = chunk[:, export_columns]
        if ttl_file is not None:
            ttl_file[start_sample:end_sample] = chunk[:, 0]
        if order == 'channels_first':
            out_file[:, start_sample:end_sample] = data.T
        else:
            out_file[start_sample:end_sample, :] = data

    # Push everything to disk and release the map (Windows locks mapped files).
    # .npy data starts after its header; offset is 0 for raw files.
    file_offset = int(out_file.offset)
    out_file.flush()
    del out_file
    if ttl_file is None:
        return
    ttl_file.flush()
    del ttl_file

    _write_sidecars(
        reader, sidecars, channels, order, file_offset, write_probe, overwrite
    )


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


def write_metadata_json(
    json_path: str | Path,
    *,
    sampling_frequency: float,
    num_channels: int,
    time_axis: int,
    file_offset: int,
    num_samples: int,
    channels: list[int],
    array_id: int,
    segment_starts: list[int],
    source_folders: list[str],
    dataset_ids: list[str],
    start_times_utc: list[str],
    overwrite: bool = False,
) -> None:
    """Write the metadata sidecar for an exported binary.

    The first five keys are named after the arguments of SpikeInterface's
    read_binary, so a recording loads with
    read_binary(file_paths, **{key: meta[key] for key in SI_KEYS}).

    Args:
        json_path: Destination .json file.
        sampling_frequency: Samples per second (Hz).
        num_channels: Number of channels (columns) in the export.
        time_axis: 0 if samples run along the first axis (samples_first),
            1 if along the second (channels_first).
        file_offset: Bytes before the data starts (the .npy header length;
            0 for .bin and .dat).
        num_samples: Samples per channel in the export.
        channels: Litke channel number of each column, in file order
            (0 = TTL, 1..N = electrodes).
        array_id: Array ID from the .bin header.
        segment_starts: First sample of each source folder in the export.
        source_folders: Source dataset folders, in export order.
        dataset_ids: Header dataset_id of each folder. Kept alongside the
            folder names because the two can differ (e.g. 'tmp-data007').
        start_times_utc: Recording start of each folder, ISO 8601 UTC.
        overwrite: Replace an existing file if True.

    Raises:
        FileExistsError: If json_path exists and overwrite is False.
    """
    json_path = Path(json_path)
    _check_overwrite(json_path, overwrite)
    metadata = {
        # SpikeInterface read_binary arguments.
        'sampling_frequency': float(sampling_frequency),
        'num_channels': int(num_channels),
        'dtype': OUTPUT_DTYPE,
        'time_axis': int(time_axis),
        'file_offset': int(file_offset),
        # Litke provenance.
        'num_samples': int(num_samples),
        'channels': [int(channel) for channel in channels],
        'array_id': int(array_id),
        'segment_starts': [int(start) for start in segment_starts],
        'source_folders': [str(folder) for folder in source_folders],
        'dataset_names': [Path(folder).name for folder in source_folders],
        'dataset_ids': list(dataset_ids),
        'start_times_utc': list(start_times_utc),
    }
    json_path.write_text(json.dumps(metadata, indent=2))


def write_kilosort_probe(
    json_path: str | Path,
    *,
    array_id: int,
    num_electrodes: int,
    channels: list[int],
    overwrite: bool = False,
) -> None:
    """Write a Kilosort 4 probe file for an exported binary.

    Same layout as kilosort.io.save_probe. chanMap holds 0-based column
    indices into the export, so it stays right whatever channels were
    exported. Disconnected electrodes and the TTL channel are left out of the
    probe; n_chan is still the export's full column count, which is what
    Kilosort 4 expects.

    Args:
        json_path: Destination .json file.
        array_id: Array ID from the .bin header.
        num_electrodes: Electrode count, TTL excluded (512 or 519).
        channels: Litke channel number of each export column, in file order.
        overwrite: Replace an existing file if True.

    Raises:
        ValueError: If array_id has no known map or num_electrodes does not
            match it.
        FileExistsError: If json_path exists and overwrite is False.
    """
    json_path = Path(json_path)
    _check_overwrite(json_path, overwrite)
    x_um, y_um, connected = _probe_columns(array_id, num_electrodes, channels)
    columns = np.flatnonzero(connected)
    probe = {
        'chanMap': columns.tolist(),
        'xc': x_um[columns].tolist(),
        'yc': y_um[columns].tolist(),
        'kcoords': np.zeros(columns.size).tolist(),
        'n_chan': len(channels),
    }
    json_path.write_text(json.dumps(probe))


def write_kilosort_chanmap(
    mat_path: str | Path,
    *,
    array_id: int,
    num_electrodes: int,
    channels: list[int],
    sampling_frequency: float,
    overwrite: bool = False,
) -> None:
    """Write a Kilosort 2.5 channel map (.mat) for an exported binary.

    One entry per export column, in file order. Disconnected electrodes and
    the TTL channel are marked connected = 0 (the TTL column has NaN
    coordinates). Fields match the lab's LITKE_*_ARRAY.mat files; numbers are
    saved as doubles, MATLAB's default.

    Warning:
        Kilosort 2.5 sets its default NchanTOT to the number of connected
        channels. Set ops.NchanTOT to the export's column count (n_chan),
        otherwise Kilosort 2.5 misreads the file.

    Args:
        mat_path: Destination .mat file.
        array_id: Array ID from the .bin header.
        num_electrodes: Electrode count, TTL excluded (512 or 519).
        channels: Litke channel number of each export column, in file order.
        sampling_frequency: Samples per second (Hz).
        overwrite: Replace an existing file if True.

    Raises:
        ValueError: If array_id has no known map or num_electrodes does not
            match it.
        FileExistsError: If mat_path exists and overwrite is False.
    """
    mat_path = Path(mat_path)
    _check_overwrite(mat_path, overwrite)
    x_um, y_um, connected = _probe_columns(array_id, num_electrodes, channels)
    n_columns = len(channels)
    chanmap = {
        'chanMap': np.arange(1, n_columns + 1, dtype=np.float64),
        'chanMap0ind': np.arange(n_columns, dtype=np.float64),
        'connected': connected,
        'xc': x_um,
        'yc': y_um,
        'xcoords': x_um,
        'ycoords': y_um,
        'kcoords': np.ones(n_columns),
        'fs': float(sampling_frequency),
        'n_chan': float(n_columns),
    }
    savemat(mat_path, chanmap)



def _write_sidecars(
    reader: LitkeReader,
    sidecars: dict[str, Path],
    channels: list[int],
    order: str,
    file_offset: int,
    write_probe: bool,
    overwrite: bool,
) -> None:
    """Write the metadata JSON and, if write_probe, both probe files."""
    header = reader.header
    n_folders = len(reader.folders)
    write_metadata_json(
        sidecars['metadata'],
        sampling_frequency=header.sample_rate,
        num_channels=len(channels),
        time_axis=1 if order == 'channels_first' else 0,
        file_offset=file_offset,
        num_samples=reader.length,
        channels=channels,
        array_id=reader.array_id,
        segment_starts=list(reader.segment_starts),
        source_folders=[str(folder) for folder in reader.folders],
        dataset_ids=_per_folder(header.dataset_id, n_folders),
        start_times_utc=[
            _start_time_utc(time_base, seconds)
            for time_base, seconds in zip(
                _per_folder(header.time_base, n_folders),
                _per_folder(header.seconds, n_folders),
            )
        ],
        overwrite=overwrite,
    )
    if write_probe:
        write_kilosort_probe(
            sidecars['probe'],
            array_id=reader.array_id,
            num_electrodes=reader.num_electrodes,
            channels=channels,
            overwrite=overwrite,
        )
        write_kilosort_chanmap(
            sidecars['chanmap'],
            array_id=reader.array_id,
            num_electrodes=reader.num_electrodes,
            channels=channels,
            sampling_frequency=header.sample_rate,
            overwrite=overwrite,
        )

def _probe_columns(
    array_id: int, num_electrodes: int, channels: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coordinates and connected flag for each export column.

    Returns x and y in µm (NaN for the TTL column) and a bool array that is
    False for the TTL column and for disconnected electrodes.
    """
    coordinates = get_electrode_coordinates(
        array_id, num_electrodes=num_electrodes
    )
    disconnected = get_disconnected_electrodes(
        array_id, num_electrodes=num_electrodes
    )
    x_um = np.full(len(channels), np.nan)
    y_um = np.full(len(channels), np.nan)
    connected = np.zeros(len(channels), dtype=bool)
    for column, channel in enumerate(channels):
        if channel == 0:  # TTL channel: no position on the array
            continue
        x_um[column], y_um[column] = coordinates[channel - 1]
        connected[column] = channel not in disconnected
    return x_um, y_um, connected


def _sidecar_paths(out_path: Path) -> dict[str, Path]:
    """Sidecar file paths, named from the export's stem."""
    stem = out_path.with_suffix('')
    return {
        'metadata': stem.with_name(stem.name + '.json'),
        'probe': stem.with_name(stem.name + '_probe.json'),
        'chanmap': stem.with_name(stem.name + '_chanMap.mat'),
        'ttl': stem.with_name(stem.name + '_ttl.npy'),
    }


def _check_overwrite(path: Path, overwrite: bool) -> None:
    if not overwrite and path.is_file():
        raise FileExistsError(f'{path} already exists and overwrite = False')


def _per_folder(value, n_folders: int) -> list:
    """Expand a merged header field to one value per folder.

    merge_headers keeps a single value when every folder agrees, and a tuple
    otherwise.
    """
    if isinstance(value, tuple):
        return list(value)
    return [value] * n_folders


def _start_time_utc(time_base: int, seconds: int) -> str:
    """Header TIME tag (reference year, seconds since its 1 Jan UTC) as ISO."""
    start = datetime(time_base, 1, 1, tzinfo=timezone.utc)
    return (start + timedelta(seconds=seconds)).isoformat()
