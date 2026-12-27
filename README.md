# litkeio

Read and write raw `.bin` recordings from Litke multi-electrode arrays in pure Python + NumPy. No Cython, no compiled extensions, no build toolchain.

## Install

```bash
pip install litkeio
```

Requires Python 3.10+, NumPy, SciPy and tqdm.

## Supported arrays

The frame layout is chosen from the channel count in the file header:

| Board | Channels | Electrodes | Channel 0 (TTL) |
|-------|----------|------------|-----------------|
| 512   | 513      | 512        | raw int16       |
| 519   | 520      | 519        | 12-bit, like the electrodes |

Channel 0 is always the TTL channel; electrodes are channels 1 to `num_electrodes`.

## Reading

```python
from litkeio import LitkeReader

with LitkeReader('/path/to/data000') as reader:
    print(reader.num_electrodes, reader.length)

    # All channels: int16 array, shape (num_samples, num_channels)
    block = reader.get_data(start_sample_num=0, num_samples=20_000)

    # Any subset of channels, decoded without unpacking the rest
    subset = reader.get_data(0, 20_000, channels=[0, 2, 4, 6])

    # One channel as a 1-D array
    ttl = reader.get_data_for_electrode(0, 0, 20_000)
```

Pass a dataset folder to read across all its subfiles, or a single subfile to restrict reads to it. Set `is_row_major=True` for `(channels, samples)` arrays.

## Exporting for spike sorting

```python
from litkeio import export_raw

export_raw('/path/to/data000', 'export.bin')
```

By default, exports show a progress bar when stderr is an interactive terminal.
The bar counts samples across all input folders and shows when the export is
flushing to disk. Pass `show_progress=True` to force display even when stderr
is redirected, or `show_progress=False` to suppress the bar.

## Writing

```python
from litkeio import LitkeWriter

with LitkeWriter(reader.header, '/path/to/output', 'data000') as writer:
    writer.write_samples(data)  # int16, shape (n_samples, num_channels)
```

Output is split into subfiles (`data000000.bin`, `data000001.bin`, ...) with the header in the first. Existing files are never overwritten.

## Development

```bash
uv sync
uv run pytest
uv run pytest --real-bin-dir /path/to/dataset   # tests against a real recording
```

## License

MIT
