# Copyright (C) 2021 Xilinx, Inc
#
# SPDX-License-Identifier: BSD-3-Clause


import hashlib
import pickle as pkl
from pynq_composable import parser
import pytest
import shutil

__author__ = "Mario Ruiz"
__copyright__ = "Copyright 2021, Xilinx"
__email__ = "pynq_support@xilinx.com"


hwhfilename = "tests/files/cv_dfx_2pipes.hwh"
pklfile0 = "tests/files/cv_dfx_2pipes_pipeline0.pkl"
pklfile1 = "tests/files/cv_dfx_2pipes_pipeline1.pkl"


@pytest.fixture
def temporary_path(tmp_path):
    dir = tmp_path / 'hwh'
    shutil.copytree('tests/files/', dir)
    yield dir, dir / "cv_dfx_2pipes.hwh"


def _get_hwh_digest(filename):
    with open(filename, 'rb') as file:
        hwhdigest = hashlib.md5(file.read()).hexdigest()
    return hwhdigest


def _get_pickled_dict(filename):
    with open(filename, "rb") as file:
        return pkl.load(file)


_hwhdigest = _get_hwh_digest(hwhfilename)
_cached_digest0, _c_dict0, _dfx_dict0 = _get_pickled_dict(pklfile0)
_cached_digest1, _c_dict1, _dfx_dict1 = _get_pickled_dict(pklfile1)


def test_file():
    filename = 'nofile.hwh'
    with pytest.raises(FileNotFoundError) as fileinfo:
        parser.HWHComposable(filename, 'noswitch', False)
    assert str(fileinfo.value) == \
        "[Errno 2] No such file or directory: 'nofile.hwh'"


def test_bad_switch(temporary_path):
    switch = "badswitch"
    with pytest.raises(AttributeError) as attrinfo:
        parser.HWHComposable(temporary_path[1], switch, False)
    assert str(attrinfo.value) == \
        "AXI4-Switch {} does not exist in the hwh file".format(switch)


def test_switch0(temporary_path):
    switch = "pipeline0/axis_switch"
    hwhparser = parser.HWHComposable(temporary_path[1], switch, False)
    assert _c_dict0 == hwhparser.c_dict
    assert _dfx_dict0 == hwhparser.dfx_dict
    assert _hwhdigest == _cached_digest0


def test_switch1(temporary_path):
    switch = "pipeline1/axis_switch"
    hwhparser = parser.HWHComposable(temporary_path[1], switch, False, True)
    assert _c_dict1 == hwhparser.c_dict
    assert _dfx_dict1 == hwhparser.dfx_dict
    assert _hwhdigest == _cached_digest1


def test_dfx(temporary_path):
    filename = temporary_path[0] / "cv_dfx_3_pr.hwh"
    pklfile_composable = temporary_path[0] / "cv_dfx_3_pr_composable.pkl"
    switch = "composable/axis_switch"
    _, c_dict, dfx_dict = _get_pickled_dict(pklfile_composable)
    hwhparser = parser.HWHComposable(filename, switch, False, True)

    from deepdiff import DeepDiff
    excludedRegex = [r"root\[\'.*'\]\['bitstream'\]"]
    diff = DeepDiff(c_dict, hwhparser.c_dict,
                    exclude_regex_paths=excludedRegex)
    assert not diff
    excludedRegex = [
        r"root\[\'.*'\]\['rm'\]\[\'.*'\]\[\'.*'\]\['bitstream'\]"
    ]
    diff = DeepDiff(dfx_dict, hwhparser.dfx_dict,
                    exclude_regex_paths=excludedRegex)

    assert not diff


@pytest.mark.parametrize('region, filename, expected', [
    ('pr_0', 'cv_dfx_3_pr_composable_pr_0_dilate_erode_partial.bit', True),
    ('pr_1', 'cv_dfx_3_pr_composable_pr_10_add_partial.bit', False),
    ('pr_1', 'cv_dfx_3_pr_composable_xpr_1_add_partial.bit', False),
    ('pr', 'pr_f8.bit', True),
    ('pr_2', 'base_composable_pr_2.bit', True),
    ('hier/pr_0', 'base_composable_hier_pr_0_rm.bit', True),
])
def test_region_in_filename(region, filename, expected):
    assert parser._region_in_filename(region, filename) == expected


def _dfx_ip(c_dict):
    return sorted(k for k, v in c_dict.items() if v['dfx'])


def test_cache_invalidation(temporary_path):
    """The cache is rebuilt when partial bitstreams change"""
    path = temporary_path[0]
    hwh = path / "cv_dfx_3_pr.hwh"
    pklfile = path / "cv_dfx_3_pr_composable.pkl"
    switch = "composable/axis_switch"

    # The copied fixture cache has an outdated key and must not be trusted
    assert _get_pickled_dict(pklfile)[0] != parser._cache_digest(str(hwh))
    full = parser.HWHComposable(str(hwh), switch)
    assert _get_pickled_dict(pklfile)[0] == parser._cache_digest(str(hwh))
    assert 'pr_1/cornerHarris_accel' in _dfx_ip(full.c_dict)

    for f in path.glob("cv_dfx_3_pr_composable_pr_1_*"):
        f.unlink()
    reduced = parser.HWHComposable(str(hwh), switch)
    assert not [k for k in _dfx_ip(reduced.c_dict) if k.startswith('pr_1/')]
    assert 'pr_1' not in reduced.dfx_dict or \
        not reduced.dfx_dict['pr_1'].get('rm')
    assert _dfx_ip(reduced.c_dict) == \
        [k for k in _dfx_ip(full.c_dict) if not k.startswith('pr_1/')]


_slice_hwh = """<EDKSYSTEM><MODULES>
<MODULE VLNV="xilinx.com:ip:xlslice:1.0"><PARAMETERS>
<PARAMETER NAME="DIN_FROM" VALUE="{}"/><PARAMETER NAME="DIN_TO" VALUE="{}"/>
</PARAMETERS><PORTS><PORT NAME="Dout" SIGNAME="decouple_0"/></PORTS></MODULE>
</MODULES></EDKSYSTEM>"""


@pytest.mark.parametrize('din_from, din_to', [(2, 2), (2, 1)])
def test_decouple_slice_width(tmp_path, din_from, din_to):
    filename = tmp_path / 'slice.hwh'
    filename.write_text(_slice_hwh.format(din_from, din_to))
    tree = parser.ElementTree.parse(filename)
    if din_from == din_to:
        assert parser._get_dfx_decouple_gpio_pin('decouple_0', tree) == 2
    else:
        with pytest.raises(ValueError) as excinfo:
            parser._get_dfx_decouple_gpio_pin('decouple_0', tree)
        assert "cannot be more than 1-bit wide" in str(excinfo.value)


def test_cache_not_writable(temporary_path):
    """An unwritable cache warns and still returns the discovered data"""
    path = temporary_path[0]
    hwh = str(path / "cv_dfx_3_pr.hwh")
    pklfile = path / "cv_dfx_3_pr_composable.pkl"
    switch = "composable/axis_switch"
    reference = parser.HWHComposable(hwh, switch)

    pklfile.unlink()
    pklfile.mkdir()  # opening it for writing fails, even as root
    with pytest.warns(UserWarning, match="could not be written"):
        hwhparser = parser.HWHComposable(hwh, switch)
    assert hwhparser.c_dict == reference.c_dict
    assert hwhparser.dfx_dict == reference.dfx_dict


def test_cache_partial_write_removed(temporary_path, monkeypatch):
    """A cache write that fails half way does not leave a truncated file"""
    path = temporary_path[0]
    pklfile = path / "cv_dfx_3_pr_composable.pkl"

    def failing_dump(obj, file):
        file.write(b'truncated')
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(parser.pkl, "dump", failing_dump)
    with pytest.warns(UserWarning, match="could not be written"):
        parser.HWHComposable(str(path / "cv_dfx_3_pr.hwh"),
                             "composable/axis_switch")
    assert not pklfile.exists()
