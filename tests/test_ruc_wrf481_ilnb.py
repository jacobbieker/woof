"""WRF 4.8.1 change P12: RUC's thin-snow ``ilnb``, word for word.

WRF 4.6.1 to 4.8.0 never initialise SFCTMP's local ``ilnb``
(``module_sf_ruclsm.F:1385``) and assign it only when the pack clears
``snth``, so a thin pack (0 < snhei < snth) reads the previous column's layer
count at ``if(ilnb.gt.1)`` and picks the tsnav form from it.  WRF 4.8.1 sets
``ilnb=1`` before the snow-layer branch in SNOWSEAICE and SNOWTEMP.

``tests/data/oracles/ruc481`` holds one fixture per release, written by the
byte-unmodified module (``tools/ruc_wrf461_oracle/build_wrf481.sh``):
``run_lsmruc_ilnb.F90`` is the ``lsmruc.csv`` driver with a thin pack on a
sea-ice column and the columns reordered so both thin columns (land through
SNOWTEMP, sea ice through SNOWSEAICE) follow a deep two-layer pack in the same
LSMRUC call.  Under 4.7.1 they inherit its 2; under 4.8.1 they take 1.

The arms, each counted in words (every driver profile and column output,
graded as ``tests/test_ruc.py`` grades ``lsmruc.csv``):

* ``wrf_481`` rule (ilnb=1, no chain; the forecast runtime's rule) against
  the 4.8.1 module: 0 words differ;
* ``wrf_471`` rule (the column chain) against the 4.7.1 module: 0;
* the two crossed: nonzero, and only ``tsnav`` on the four thin
  (column, step) pairs per run;
* the same on the device driver (CUDA, or Metal through the facade), with the
  4.7.1 chain handed in as per-column seeds taken from the host chain.
"""

from __future__ import annotations

import lzma
from pathlib import Path

import numpy as np
import pytest

from woof.core.ruc import (RUC_DRIVER_COLUMN_FORCING, RUC_DRIVER_COLUMN_STATE,
                           RUC_DRIVER_PROFILE_STATE, ruc_land_surface_step)
from woof.core.ruc_runtime import DEFINED_ILNB, ruc_ilnb_rule

from test_ruc import (LSMRUC_ALIAS, _lsmruc_call, _lsmruc_expected,
                      _lsmruc_oracle)

FIXTURES = Path(__file__).parent / "data" / "oracles" / "ruc481"
THIN = {"urban_thin_snow", "thin_snow_sea_ice", "usgs_urban_thin_snow",
        "usgs_seaice_thin_snow"}


def _fixture(release, tmp_path_factory):
    path = tmp_path_factory.mktemp("ruc481") / f"lsmruc_ilnb-{release}.csv"
    path.write_bytes(lzma.decompress(
        (FIXTURES / f"lsmruc_ilnb-{release}.csv.xz").read_bytes()))
    return _lsmruc_oracle(path)


@pytest.fixture(scope="module")
def oracle(tmp_path_factory):
    return {release: _fixture(release, tmp_path_factory)
            for release in ("481", "471")}


def _calls(groups):
    calls = {}
    for case, (run, step, _) in enumerate(groups):
        calls.setdefault((run, step), []).append(case)
    assert sorted(calls) == [(1, 1), (1, 2), (2, 1), (2, 2)]
    return calls


def _domain(field, cases):
    columns = slice(cases[0], cases[-1] + 1)
    values = {}
    for name in RUC_DRIVER_PROFILE_STATE:
        values[name] = field[LSMRUC_ALIAS.get(name, name) + "_i"][:, columns]
    for name in RUC_DRIVER_COLUMN_STATE:
        values[name] = field[name + "_i"][0, columns]
    for name in RUC_DRIVER_COLUMN_FORCING:
        values[name] = field[name][0, columns]
    _, keywords = _lsmruc_call(field, cases[0])
    keywords["ivgtyp"] = field["ivgtyp"][0, columns].astype(np.int32)
    keywords["isltyp"] = field["isltyp"][0, columns].astype(np.int32)
    return values, keywords


def _chain_seeds(field, cases):
    """The ilnb each column of one WRF 4.7.1 LSMRUC call enters SFCTMP with,
    from the host chain run one column at a time."""
    seeds, carried = [], 0
    for case in cases:
        values, keywords = _lsmruc_call(field, case)
        seeds.append(carried)
        keywords.update(ilnb=carried, ilnb_chain=True)
        carried = int(ruc_land_surface_step(values, **keywords).ilnb)
    return np.asarray(seeds, dtype=np.int32)


def _replay(field, groups, rule, *, device=None):
    """Every output word of every call, by (field, case, level)."""
    out = {}
    for cases in _calls(groups).values():
        values, keywords = _domain(field, cases)
        if rule == "chain_seeds":
            keywords.update(ilnb=_chain_seeds(field, cases), ilnb_chain=False)
        else:
            ilnb, chain = ruc_ilnb_rule(rule)
            keywords.update(ilnb=ilnb, ilnb_chain=chain)
        result = (ruc_land_surface_step(values, **keywords) if device is None
                  else device(values, keywords))
        for name in RUC_DRIVER_PROFILE_STATE + RUC_DRIVER_COLUMN_STATE:
            got = np.asarray(getattr(result, name), dtype=np.float32)
            got = got.reshape(-1, len(cases))
            for offset, case in enumerate(cases):
                for level in range(got.shape[0]):
                    out[(name, case, level)] = got[level, offset]
    return out


def _compare(words, field, groups):
    """(words compared, {differing (field, case name, level)})."""
    differ = set()
    for (name, case, level), got in words.items():
        if name in RUC_DRIVER_PROFILE_STATE:
            expected = field[LSMRUC_ALIAS.get(name, name)][level, case]
        else:
            expected = _lsmruc_expected(field, name)[0, case]
        if np.float32(got).view(np.uint32) != np.float32(expected).view(
                np.uint32):
            differ.add((name, groups[case], level))
    return len(words), differ


def _report(arm, compared, differ):
    print(f"{arm}: {compared} words compared, {len(differ)} differ")


def _thin_tsnav_only(differ):
    assert differ, "the arm does not discriminate the two generations"
    assert {name for name, _, _ in differ} == {"tsnav"}
    assert {group[2] for _, group, _ in differ} == THIN
    # Both runs, both steps, both thin columns: 2 x 2 x 2.
    assert len(differ) == 8


def test_the_rule_selects_the_generation() -> None:
    assert ruc_ilnb_rule("wrf_481") == (DEFINED_ILNB, False)
    assert ruc_ilnb_rule("wrf_471") == (0, True)
    with pytest.raises(ValueError, match="ruc_generation"):
        ruc_ilnb_rule("wrf_480")


def test_host_arms_against_the_unmodified_modules(oracle, capsys) -> None:
    groups481, field481 = oracle["481"]
    groups471, field471 = oracle["471"]
    assert groups481 == groups471
    new = _replay(field481, groups481, "wrf_481")
    old = _replay(field471, groups471, "wrf_471")
    with capsys.disabled():
        for arm, words, field in (("host wrf_481 vs 4.8.1", new, field481),
                                  ("host wrf_471 vs 4.7.1", old, field471)):
            compared, differ = _compare(words, field, groups481)
            _report(arm, compared, differ)
            assert not differ, differ
        for arm, words, field in (("host wrf_481 vs 4.7.1", new, field471),
                                  ("host wrf_471 vs 4.8.1", old, field481)):
            compared, differ = _compare(words, field, groups481)
            _report(arm, compared, differ)
            _thin_tsnav_only(differ)


def test_chain_seeds_replay_the_chain_in_one_batched_call(oracle) -> None:
    groups, field = oracle["471"]
    chained = _replay(field, groups, "wrf_471")
    seeded = _replay(field, groups, "chain_seeds")
    assert all(np.float32(chained[key]).view(np.uint32)
               == np.float32(seeded[key]).view(np.uint32) for key in chained)


def test_the_forecast_rule_is_the_481_rule() -> None:
    """The forecast runner's ilnb (woof.core.ruc_runtime) is WRF 4.8.1's at
    either ruc_generation, so the ``wrf_481`` arms above grade the forecast
    column; ``wrf_471`` differs from it only through WRF's undefined read."""
    core = Path(__file__).parents[1] / "woof" / "core"
    assert ruc_ilnb_rule("wrf_481") == (DEFINED_ILNB, False)
    assert "ilnb=int(DEFINED_ILNB), ilnb_chain=False" in (
        core / "ruc_runtime.py").read_text()
    assert "ilnb=1, ilnb_chain=False" in (core / "ruc_fused.py").read_text()
    # The fused and ensemble drivers' prologue seeds the same 1 per column.
    assert "integer[4*n+i]=1;" in (
        core / "kernels" / "ruc_fused_driver.cuh").read_text()


@pytest.mark.gpu
def test_device_arms_against_the_unmodified_modules(oracle, capsys) -> None:
    cp = pytest.importorskip("cupy")
    from woof.core.ruc_gpu import (RUC_DEVICE_ARRAYS,
                                    RUC_SFCTMP_DEVICE_LEAVES_RESIDENT,
                                    RUC_SFCTMP_DEVICE_STAGES_RESIDENT)

    def device(values, keywords):
        keywords = dict(keywords)
        for name in ("ivgtyp", "isltyp"):
            keywords[name] = cp.asarray(keywords[name])
        if not isinstance(keywords["ilnb"], int):
            keywords["ilnb"] = cp.asarray(keywords["ilnb"])
        result = ruc_land_surface_step(
            {name: cp.asarray(np.ascontiguousarray(array))
             for name, array in values.items()},
            leaves=RUC_SFCTMP_DEVICE_LEAVES_RESIDENT,
            stages=RUC_SFCTMP_DEVICE_STAGES_RESIDENT,
            arrays=RUC_DEVICE_ARRAYS, **keywords)
        return {name: cp.asnumpy(cp.asarray(getattr(result, name)))
                for name in RUC_DRIVER_PROFILE_STATE + RUC_DRIVER_COLUMN_STATE}

    class _Result:
        def __init__(self, mapping):
            self.__dict__.update(mapping)

    def run(values, keywords):
        return _Result(device(values, keywords))

    groups481, field481 = oracle["481"]
    groups471, field471 = oracle["471"]
    new = _replay(field481, groups481, "wrf_481", device=run)
    old = _replay(field471, groups471, "chain_seeds", device=run)
    with capsys.disabled():
        for arm, words, field in (("device wrf_481 vs 4.8.1", new, field481),
                                  ("device wrf_471 vs 4.7.1", old, field471)):
            compared, differ = _compare(words, field, groups481)
            _report(arm, compared, differ)
            assert not differ, differ
        for arm, words, field in (("device wrf_481 vs 4.7.1", new, field471),
                                  ("device wrf_471 vs 4.8.1", old, field481)):
            compared, differ = _compare(words, field, groups481)
            _report(arm, compared, differ)
            _thin_tsnav_only(differ)
