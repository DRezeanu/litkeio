from litkeio.unpack import unpack_frames
import random
import numpy as np
from litkeio.layout import ArrayGeometry, get_array_geometry
from litkeio.header import Header, parse_header
import pytest
from test_layout import make_header_obj

geometry_odd = get_array_geometry(make_header_obj(504, 513))
geometry_even = get_array_geometry(make_header_obj(1501, 520))

array_combinations = [(True, geometry_odd), (False, geometry_even)]

def pack_group(first_12: int, second_12: int):

    # Add 2048 to bring them back into unsigned 12-bit land
    first_12 += 2048
    second_12 += 2048

    byte_1 = (first_12 >> 4).to_bytes(1, 'big')
    byte_2 = (((first_12 & 0xF) << 4) | (second_12 >> 8)).to_bytes(1, 'big')
    byte_3 = (second_12 & 0xFF).to_bytes(1, 'big')

    group = byte_1 + byte_2 + byte_3

    return group

def create_groups(n_groups: int, seed: int = 0) -> list[tuple]:

    random.seed(seed)
    data = [
        (random.randint(-2048,2047), random.randint(-2048, 2047)) for _ in range(n_groups)
    ]

    return data


def pack_frame(groups: list[tuple[int, int]], ttl: int, has_ttl: bool) -> bytes | bytearray:

    byte_groups = [pack_group(s1, s2) for s1, s2 in groups]
    raw_bytes = b''.join(byte_groups)

    if has_ttl:
        ttl_bytes = int(ttl).to_bytes(2, 'big', signed=True)
        frame = ttl_bytes + raw_bytes
    else:
        frame = raw_bytes

    return frame

def test_worked_example():

    assert pack_group(700, 1519) == b'\xAB\xCD\xEF'


def test_wrong_length_raw_bytes():

    g0 = b'\x0F'
    
    for has_ttl, geom in array_combinations:
        groups = create_groups(geom.n_groups)
        frame = pack_frame(groups, ttl=10, has_ttl=has_ttl)
        bad_frame = g0 + frame

        with pytest.raises(ValueError, match='Geometry and raw_bytes'):
            unpack_frames(bad_frame, geom)

def test_single_frame():

    for has_ttl, geom in array_combinations:

        groups = create_groups(geom.n_groups)
        first = [f12 for f12, _ in groups]
        second = [s12 for _, s12 in groups]

        frame = pack_frame(groups, ttl = 10, has_ttl=has_ttl)
        output = unpack_frames(frame, geom)

        if has_ttl:
            assert output[:, 0] == 10
            assert (output[:, 1:None:2] == np.array(first)[None, :]).all()
            assert (output[:, 2:None:2] == np.array(second)[None, :]).all()
        else:
            assert (output[:, 0:None:2] == np.array(first)[None, :]).all()
            assert (output[:, 1:None:2] == np.array(second)[None,:]).all()


def test_multi_frame():

    n_frames = 10

    for has_ttl, geom in array_combinations:

        frames = b''
        first = []
        second = []
        for frame in range(n_frames):
            groups = create_groups(geom.n_groups, seed = frame)
            first.append([f12 for f12, _ in groups])
            second.append([s12 for _, s12 in groups])

            current_frame = pack_frame(groups, ttl=10, has_ttl=has_ttl)
            if frame == 0:
                frames = current_frame
            else:
                frames += current_frame



        first = np.asarray(first)
        second = np.asarray(second)

        output = unpack_frames(frames, geom)

        if has_ttl:
            ttl = np.array([10 for _ in range(n_frames)])
            assert (output[:, 0] == np.array(ttl)[:, None]).all()
            assert (output[:, 1:None:2] == np.array(first)).all()
            assert (output[:, 2:None:2] == np.array(second)).all()
        else:
            assert (output[:, 0:None:2] == np.array(first)).all()
            assert (output[:, 1:None:2] == np.array(second)).all()


def test_literal_frame_odd_board():
    frame = bytes([0xFF, 0x00, 0xAB, 0xCD, 0xEF]) + bytes(geometry_odd.frame_bytes - 8) + bytes([0xAB, 0xCD, 0xEF])
    out = unpack_frames(frame, geometry_odd)

    assert out.shape == (1,geometry_odd.num_channels) and out.dtype == np.int16
    assert out[0,0] == -256 # TTL
    assert out[0,1] == 700 # First slot, odd channel
    assert out[0,2] == 1519 # Second slot, even channel
    assert (out[0, 3:geometry_odd.num_channels-2] == -2048).all()
    assert out[0,geometry_odd.num_channels-2] == 700 
    assert out[0,geometry_odd.num_channels-1] == 1519 


def test_literal_frame_even_board():
    frame = bytes([0xAB, 0xCD, 0xEF]) + bytes(geometry_even.frame_bytes - 6) + bytes([0xAB, 0xCD, 0xEF])
    out = unpack_frames(frame, geometry_even)

    assert out.shape == (1,geometry_even.num_channels) and out.dtype == np.int16
    assert out[0,0] == 700 # First slot, even channel
    assert out[0,1] == 1519 # Second slot, odd channel
    assert (out[0, 2:geometry_even.num_channels-2] == -2048).all()
    assert out[0, geometry_even.num_channels-2] == 700
    assert out[0, geometry_even.num_channels-1] == 1519


def test_all_literal():
    for geom in [geometry_odd, geometry_even]:
        all_zeros = bytes(geom.frame_bytes)
        all_ones = b'\xFF' * geom.frame_bytes

        zeros_out = unpack_frames(all_zeros, geom)
        ones_out = unpack_frames(all_ones, geom)

        if geom.has_ttl_channel:
            assert zeros_out.shape == (1,513) and zeros_out.dtype == np.int16
            assert ones_out.shape == (1,513) and ones_out.dtype == np.int16
            assert zeros_out[:,0] == 0 # TTL sign bit
            assert (zeros_out[:,1:] == -2048).all() # pinned to min
            assert ones_out[:,0] == -1 # TTL sign bit
            assert (ones_out[:, 1:] == 2047).all() # pinned to max
        else:
            assert zeros_out.shape == (1,520) and zeros_out.dtype == np.int16
            assert ones_out.shape == (1,520) and ones_out.dtype == np.int16
            assert (zeros_out == -2048).all() # pinned to min
            assert (ones_out == 2047).all() # pinned to max


def test_empty_input():
    for geom in [geometry_odd, geometry_even]:
        out = unpack_frames(b'', geom)
        assert out.shape == (0, geom.num_channels)
        assert out.dtype == np.int16



