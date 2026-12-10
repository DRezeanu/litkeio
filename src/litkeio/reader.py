"""Read samples from a Litke .bin recording split across subfiles."""

from pathlib import Path
from litkeio.header import parse_header, merge_headers
from litkeio.layout import get_array_geometry, frame_count
from litkeio.unpack import unpack_frames, unpack_channels, validate_and_sort_channels
import numpy as np

class LitkeReader:
    """Reader for a Litke .bin recording: one dataset folder of subfiles, or
    several folders read as one contiguous recording.

    Channel 0 is always the TTL channel: raw int16 on the 512 board, 12-bit
    minus 2048 on the 519 board. Electrodes are channels 1 to num_electrodes.

    Args:
        bin_file_path: Dataset folder, one subfile within it, or a list of
            dataset folders. A single file restricts reads to that subfile. A
            list is concatenated in the order given, never sorted.
        bin_file_ext: Subfile extension.
        chunk_samples: Samples decoded per read call.
        is_row_major: If True, returned arrays are (channels, samples).
        strict: If True, folder start-time problems (identical, out of order,
            or more than 24 h apart) raise ValueError instead of warning.

    Attributes:
        header: Header merged across folders (see merge_headers). For one
            folder, identical to the parsed header of its first subfile.
        geometry: Frame layout.
        folders: Dataset folders in read order.
        handles: Subfile paths in read order, across all folders.
        data_offsets: Byte offset where frames start in each handle: the
            folder's header_length for its first subfile, 0 otherwise.
        sample_number_list: Cumulative sample count at the end of each subfile.
        segment_starts: Global sample index where each folder begins.

    Raises:
        ValueError: If a single file lacks bin_file_ext, a list is empty or
            holds a non-directory, or folders differ in array_id,
            num_electrodes, or sample_rate (or start times, if strict).
        IOError: If a folder holds no subfiles.
    """

    def __init__(
        self,
        bin_file_path: str | Path | list[str] | list[Path],
        bin_file_ext: str = '.bin',
        chunk_samples: int = 10_000,
        is_row_major: bool = False,
        strict: bool = False,
    ):
        self.chunk_samples = chunk_samples
        self.is_row_major = is_row_major
        self.folders, single_file = self._normalize_input_dir(bin_file_path)


        if single_file is not None:
            if not single_file.name.endswith(bin_file_ext):
                raise ValueError(
                    f'{single_file.name} does not end in {bin_file_ext}.'
                )

        headers = []
        handles = []
        data_offsets = []
        sample_number_list = []
        segment_starts = []
        total = 0

        subfiles = []
        for folder in self.folders:
            folder_files = sorted(
                [
                    sf for sf in folder.iterdir()
                    if sf.name.endswith(bin_file_ext) and sf.is_file()
                ]
            )
            if not folder_files:
                raise IOError(
                    f'Folder {folder.name} is empty.'
                )

            subfiles.append(folder_files)
            with open(folder_files[0], 'rb') as sf:
                h = parse_header(sf)
            headers.append(h)

        self.header = merge_headers(headers, strict)
        self.geometry = get_array_geometry(self.header)

        for k, folder in enumerate(self.folders):
            segment_starts.append(total)
            files_to_read = [single_file] if single_file else subfiles[k]
            for f in files_to_read:
                offset = headers[k].header_length if f == subfiles[k][0] else 0
                total += frame_count(f.stat().st_size, self.geometry, offset)
                handles.append(f)
                data_offsets.append(offset)
                sample_number_list.append(total)

        self.segment_starts = segment_starts
        self.handles = handles
        self.data_offsets = data_offsets
        self.sample_number_list = sample_number_list
        self._closed = False

    @property
    def num_electrodes(self) -> int:
        """Electrode count, TTL excluded."""
        return self.geometry.num_electrodes

    @property
    def num_channels(self) -> int:
        """Channel count, TTL included."""
        return self.geometry.num_channels

    @property
    def raw_ttl_channel(self) -> bool:
        """True if the TTL channel is raw int16 (512 board)."""
        return self.geometry.raw_ttl_channel

    @property
    def array_id(self) -> int:
        """Array ID from the header."""
        return self.geometry.array_id

    @property
    def pitch_um(self) -> int | None:
        """Electrode pitch in um (60, 30 or 120); None if array_id is unknown."""
        return self.geometry.pitch_um

    @property
    def length(self) -> int:
        """Total samples, from file sizes rather than header n_samples."""
        return self.sample_number_list[-1]

    def get_data(
        self,
        start_sample_num: int,
        num_samples: int,
        channels=None,
    ) -> np.ndarray:
        """Read a block of samples, spanning subfiles as needed.

        Args:
            start_sample_num: First sample to read.
            num_samples: Number of samples.
            channels: Channel index or list of indices; None reads all channels.
                A list is deduplicated and sorted.

        Returns:
            np.ndarray: int16 array of shape (num_samples, n_channels), transposed
            if is_row_major.

        Raises:
            ValueError: If the reader is closed or channels are invalid.
            IndexError: If the range falls outside the recording.
            EOFError: If a subfile is shorter than expected.
        """

        if self._closed:
            raise ValueError(
                'This instance of LitkeReader has been closed. Cannot read data.'
            )

        # Check bounds
        end_sample_num = start_sample_num + num_samples
        if end_sample_num-1 >= self.length:
            raise IndexError(
                'Samples out of range. start_sample_num + '
                'num_samples extends beyond the end of the recording.'
            )

        if start_sample_num < 0:
            raise IndexError(
                'Cannot start at a negative sample number.'
            )

        if channels is not None:
            channels = validate_and_sort_channels(channels)
            
        n_cols = self.num_channels if channels is None else len(channels)
        output = np.empty((num_samples, n_cols), dtype=np.int16)
        start_file_idx = np.searchsorted(
            self.sample_number_list,
            start_sample_num,
            side='right',
        )
        end_file_idx = np.searchsorted(
            self.sample_number_list,
            end_sample_num-1,
            side='right',
        )

        for i in range(start_file_idx, end_file_idx+1):
            header_length = self.data_offsets[i]
            file_start = self.sample_number_list[i-1] if i > 0 else 0
            file_end = self.sample_number_list[i]

            read_start_sample = max(start_sample_num, file_start)
            read_end_sample = min(start_sample_num + num_samples, file_end)
            read_total_samples = read_end_sample - read_start_sample

            offset = read_start_sample - file_start
            start_byte = header_length + offset * self.geometry.frame_bytes

            with open(self.handles[i], 'rb') as stream:
                # Find the proper offset, should be 0 for everything but the first file
                stream.seek(start_byte)

                for j in range(0, read_total_samples, self.chunk_samples):
                    # Calculate how many samples to read
                    samples_remaining = read_total_samples - j
                    to_read = min(self.chunk_samples, samples_remaining)

                    # Read bytes
                    raw_bytes = stream.read(to_read * self.geometry.frame_bytes)

                    if len(raw_bytes) != to_read * self.geometry.frame_bytes:
                        raise EOFError(
                            'File read produced fewer bytes than expected. '
                            f'{self.handles[i].name} may be truncated unexpectedly.'
                        )

                    row = read_start_sample - start_sample_num + j
                    if channels is None:
                        output[row : row+to_read] = unpack_frames(
                            raw_bytes,
                            self.geometry,
                        )
                    else:
                        output[row: row+to_read] = unpack_channels(
                            raw_bytes,
                            self.geometry,
                            channels
                        )


        if self.is_row_major:
            return output.T
        else:
            return output

    
    def get_data_for_electrode(
        self,
        electrode_num: int,
        start_sample_num: int,
        num_samples: int,
    ) -> np.ndarray:
        """Read one channel as a 1-D array.

        Args:
            electrode_num: Channel index (0 is TTL).
            start_sample_num: First sample to read.
            num_samples: Number of samples.

        Returns:
            np.ndarray: int16 array of shape (num_samples,).
        """
        if self._closed:
            raise ValueError(
                'This instance of LitkeReader has been closed. Cannot read data.'
            )

        if self.is_row_major:
            output = self.get_data(
                start_sample_num,
                num_samples,
                channels = [electrode_num],
            )[0,:]
        else:
            output = self.get_data(
                start_sample_num,
                num_samples,
                channels = [electrode_num],
            )[:,0]

        return output

    def _normalize_input_dir(
        self,
        bin_file_dir: str | Path | list[str] | list[Path],
    ) -> tuple[list[Path], Path | None]:
        """Turn the bin_file_path argument into a list of dataset folders.

        Args:
            bin_file_dir: Folder, subfile, or list of folders.

        Returns:
            tuple: (folders, single_file). single_file is the subfile path in
            single-file mode, otherwise None.

        Raises:
            ValueError: If a list is empty or holds a non-directory.
        """
        if isinstance(bin_file_dir, str):
            bin_file_dir = Path(bin_file_dir)

        single_file = None
        if isinstance(bin_file_dir, Path):
            if bin_file_dir.is_file():
                folders = [bin_file_dir.parent]
                single_file = bin_file_dir
            else:
                folders = [bin_file_dir]
        else:
            if not bin_file_dir:
                raise ValueError(
                    'bin_file_path is an empty list.'
                )
            folders = [Path(p) for p in bin_file_dir]
            if any(not p.is_dir() for p in folders):
                raise ValueError(
                    'When providing a list of values to LitkeReader, all '
                    'values must point to a directory.'
                )

        return (folders, single_file)


    def close(self):
        """Mark the reader closed; later reads raise ValueError."""
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

