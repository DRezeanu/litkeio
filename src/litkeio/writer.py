"""Write samples as a Litke .bin recording."""

from pathlib import Path
import numpy as np
from litkeio.layout import get_array_geometry
from litkeio.header import Header, _single_header_to_bytes, PER_FOLDER_FIELDS
from litkeio.pack import pack_frames
from dataclasses import replace

class LitkeWriter:
    """Writer for a Litke .bin recording.

    Writes path_to_write/dataset_name/dataset_name000.bin, 001.bin, ...; the
    header goes in the first subfile only. Existing files are never overwritten.

    Args:
        header: Header to write; n_samples is replaced from the data.
        path_to_write: Parent directory for the dataset folder.
        dataset_name: Dataset folder name and subfile prefix.
        bin_ext: Subfile extension.
        bin_file_n_samples: Samples per subfile.

    Raises:
        NotADirectoryError: If path_to_write is a file.
        ValueError: If the header's channel count is not 513 or 520.
    """

    def __init__(
        self,
        header: Header,
        path_to_write: str | Path,
        dataset_name: str,
        bin_ext: str = '.bin',
        bin_file_n_samples: int = 2_400_000,
    ):
        for f in PER_FOLDER_FIELDS:
            value = getattr(header, f)
            if isinstance(value, tuple):
                n_datasets = len(value)
                raise ValueError(
                    'LitkeWriter can only write one dataset at a time. '
                    f'The provided header is from {n_datasets} datasets.'
                )
        self.header = header
        self.geometry = get_array_geometry(self.header)
        self.dataset_name = dataset_name
        self.path_to_write = Path(path_to_write)
        self.output_path = self.path_to_write / dataset_name
        self.bin_ext = bin_ext
        self.bin_file_n_samples = bin_file_n_samples

        if self.path_to_write.is_file():
            raise NotADirectoryError(
                'path_to_write is a file, expected a directory.'
            )

        if not self.output_path.is_dir():
            self.output_path.mkdir(parents=True, exist_ok = True)

        self._closed = False

    def write_samples(self, data_array: np.ndarray) -> None:
        """Write a full recording, split into subfiles.

        Args:
            data_array: int16 array of shape (n_samples, num_channels).

        Raises:
            ValueError: If the writer is closed or data has the wrong shape.
            TypeError: If data is not int16.
            FileExistsError: If a target subfile already exists.
        """
        if self._closed:
            raise ValueError(
                'This instance of LitkeWriter is closed, cannot write samples.'
            )


        n_samples = data_array.shape[0]
        out_header = replace(self.header, n_samples=n_samples)

        n_files = np.ceil(n_samples / self.bin_file_n_samples).astype(int)

        starts = np.arange(0, n_samples, self.bin_file_n_samples)
        ends = np.minimum(starts + self.bin_file_n_samples, n_samples)

        for f_num in range(n_files):
            subfile_name = f'{self.dataset_name}{f_num:03d}{self.bin_ext}'
            file_path = self.output_path / subfile_name

            if file_path.is_file():
                raise FileExistsError(
                    f'{file_path} already exists. Overwrite not permitted.'
                )

            header_bytes = _single_header_to_bytes(out_header) if f_num == 0 else b''
            frame_bytes = pack_frames(
                data_array[starts[f_num]:ends[f_num]],
                self.geometry,
            )

            file_bytes = header_bytes+frame_bytes
            with open(self.output_path / subfile_name, 'wb') as f:
                f.write(file_bytes)


    def close(self) -> None:
        """Mark the writer closed; later writes raise ValueError."""
        self._closed = True

    def __enter__(self):
        return self 

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
