# Copyright (C) 2026 Advanced Micro Devices, Inc.
#
# SPDX-License-Identifier: BSD-3-Clause

from .mock_device import MockIPDevice, MockRegisterIP
import numpy as np
import pynq
from pynq_composable import libs
import pytest

__author__ = "Mario Ruiz"
__copyright__ = "Copyright 2026, Advanced Micro Devices, Inc."
__email__ = "pynq_support@xilinx.com"

desc = {"phys_addr": 0x0, "addr_range": 0x1000, "parameters": {}}


@pytest.fixture
def ipdevice():
    ip = MockRegisterIP(desc["phys_addr"], desc["addr_range"])
    device = MockIPDevice(ip, "ipdevice")
    pynq.Device.active_device = device
    yield device
    pynq.Device.active_device = None


def _int16(value):
    return value - 0x10000 if value & 0x8000 else value


def _filter2d_coefficients(memory):
    """Unpack the 3x3 kernel: two int16 per register from offset 0x40"""
    words = [memory[str(0x40 + 4 * i)] for i in range(5)]
    coefficients = [_int16((w >> s) & 0xFFFF) for w in words for s in (0, 16)]
    return coefficients[:9]


def _bytes(memory, offset, count):
    """Unpack `count` uint8, four per register, starting at `offset`"""
    words = [memory[str(offset + 4 * i)] for i in range((count + 3) // 4)]
    return [(w >> (8 * b)) & 0xFF for w in words for b in range(4)][:count]


def test_filter2d_default_kernel(ipdevice):
    f2d = libs.Filter2d(desc)
    assert f2d._kernel.tolist() == [[0, 0, 0], [0, 1, 0], [0, 0, 0]]


@pytest.mark.parametrize('kernel_type', list(libs.XvF2d))
def test_filter2d_coefficients(ipdevice, kernel_type):
    f2d = libs.Filter2d(desc)
    f2d.kernel_type = kernel_type
    assert _filter2d_coefficients(ipdevice.ip.memory) == \
        f2d._kernel.flatten().tolist()


def test_filter2d_invalid_kernel(ipdevice):
    f2d = libs.Filter2d(desc)
    with pytest.raises(ValueError):
        f2d.kernel_type = 3


@pytest.mark.parametrize('kernel_type', list(libs.XvLut))
def test_lut_packing(ipdevice, kernel_type):
    lut = libs.PixelLut(desc)
    lut.kernel_type = kernel_type
    assert _bytes(ipdevice.ip.memory, 0x400, 768) == \
        lut.lut.flatten().tolist()


def test_lut_invalid_kernel(ipdevice):
    lut = libs.PixelLut(desc)
    with pytest.raises(ValueError):
        lut.kernel_type = 1


def test_morphological_packing(ipdevice):
    morph = libs.Morphological(desc)
    morph.kernel = np.full((3, 3), 0xFF, dtype=np.uint8)
    morph.populateKernel()
    assert _bytes(ipdevice.ip.memory, 0x40, 9) == [0xFF] * 9


def test_color_threshold_packing(ipdevice):
    ct = libs.ColorThreshold(desc)
    lower = np.arange(9, dtype=np.uint8).reshape(3, 3)
    upper = np.full((3, 3), 0xFF, dtype=np.uint8)
    ct.lower_thr = lower
    ct.upper_thr = upper
    assert _bytes(ipdevice.ip.memory, 0x20, 9) == lower.flatten().tolist()
    assert _bytes(ipdevice.ip.memory, 0x60, 9) == [0xFF] * 9
