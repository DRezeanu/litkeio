from pathlib import Path
from litkeio.header import parse_header
from litkeio.layout import get_array_geometry, frame_count
from litkeio.unpack import unpack_frames, unpack_channels, validate_and_sort_channels
import numpy as np

class LitkeReader:
    
    def __init__(
        self,
        bin_file_path: str | Path,
        bin_file_ext: str = '.bin',
        chunk_samples: int = 10_000,
        is_row_major: bool = False,
    ):

        self.chunk_samples = chunk_samples
        self.is_row_major = is_row_major

        if isinstance(bin_file_path, str):
            bin_file_path = Path(bin_file_path)

        bin_dir = bin_file_path.parent if bin_file_path.is_file() else bin_file_path
        bin_files = sorted([f for f in bin_dir.iterdir() if f.is_file() and f.name.endswith(bin_file_ext)])

        if not bin_files:
            raise IOError(
                'No files in bin file directory.'
            )

        self.header_file = bin_files[0]
        with open(self.header_file, 'rb') as h_file:
            self.header = parse_header(h_file)
            self.geometry = get_array_geometry(self.header)

        if bin_file_path.is_file():
            self.handles = [bin_file_path]
            if not bin_file_path.name.endswith(bin_file_ext):
                raise ValueError(
                    f'{bin_file_path.name} does not end in {bin_file_ext}.'
                )
            header_length = self.header.header_length if bin_file_path == self.header_file else 0
            self.sample_number_list = [frame_count(bin_file_path.stat().st_size, self.geometry, header_length)]

        else:
            self.handles = bin_files
            self.sample_number_list = []
            for i in range(len(self.handles)):
                if i == 0:
                    self.sample_number_list.append(frame_count(self.handles[i].stat().st_size, self.geometry, self.header.header_length))
                else:
                    self.sample_number_list.append(self.sample_number_list[i-1] + frame_count(self.handles[i].stat().st_size, self.geometry))

        self._closed = False


    @property
    def num_electrodes(self) -> int:
        return self.geometry.num_electrodes

    @property
    def num_channels(self) -> int:
        return self.geometry.num_channels

    @property
    def has_ttl_channel(self) -> bool:
        return self.geometry.has_ttl_channel

    @property
    def array_id(self) -> int:
        return self.geometry.array_id

    @property
    def length(self) -> int:
        return self.sample_number_list[-1]

    def get_data(
        self,
        start_sample_num: int,
        num_samples: int,
        channels=None,
    ) -> np.ndarray:

        if self._closed:
            raise ValueError(
                'This instance of LitkeReader has been closed. Cannot read data.'
            )

        # Check bounds
        end_sample_num = start_sample_num + num_samples
        if end_sample_num-1 >= self.length:
            raise IndexError(
                'Samples out of range. start_sample_num + num_samples extends beyond the end of the recording.'
            )

        if start_sample_num < 0:
            raise IndexError(
                'Cannot start at a negative sample number.'
            )

        if channels is not None:
            channels = validate_and_sort_channels(channels)
            
        n_cols = self.num_channels if channels is None else len(channels)
        output = np.empty((num_samples, n_cols), dtype=np.int16)
        start_file_idx = np.searchsorted(self.sample_number_list, start_sample_num, side='right')
        end_file_idx = np.searchsorted(self.sample_number_list, end_sample_num-1, side='right')

        for i in range(start_file_idx, end_file_idx+1):
            header_length = self.header.header_length if self.handles[i] == self.header_file else 0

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
                        output[row : row+to_read] = unpack_frames(raw_bytes, self.geometry)
                    else:
                        output[row: row+to_read] = unpack_channels(raw_bytes, self.geometry, channels)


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

        if self._closed:
            raise ValueError(
                'This instance of LitkeReader has been closed. Cannot read data.'
            )

        if self.is_row_major:
            output = self.get_data(start_sample_num, num_samples, channels = [electrode_num])[0,:]
        else:
            output = self.get_data(start_sample_num, num_samples, channels = [electrode_num])[:,0]

        return output


    def close(self):
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

