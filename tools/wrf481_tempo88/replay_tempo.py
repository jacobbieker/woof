"""WOOF-ArWen strict replay of a native WRF 4.8.1 mp_physics = 88 (TEMPO) run (see README.md).

Every correction key is off (the dycore is word-exact with native 4.8.1 on this case), and the
exact-mode refusal of TEMPO's switches off (woof.config.refuse_wrf48_exact) is lifted here only:
this harness measures woof's documented non-aware column against what wrf.exe does instead.

Derived from tools/wrf481_dycore_confirm/replay_dycore.py (Kessler, everything else off).

Uses the verify-exact door and integrator: real.exe handoff -> resolve_wrfinput_run ->
exact (every correction key false) -> integrate with history at every step.

    replay_dycore.py ENGINE HANDOFF WORK [GENERATION]

The door pins the generations from the wrfinput's real.exe release (4.8.1 here, so
``mu_relax_generation`` and ``diffusion_generation`` are ``"wrf_481"``); a fourth
argument sets both keys, ``wrf_471`` for the arm faced with native 4.7.1, or
``KEY=VALUE[,KEY=VALUE]`` sets keys one by one (``diffusion_generation=wrf_471`` alone
shows R2/R3 change words on the diff_opt 1 and km_opt 5 arms).
"""
import os, re, sys, time, json
from pathlib import Path


def run_seconds(namelist: Path) -> float:
    """The handoff namelist's run length (run_hours/minutes/seconds)."""
    text = namelist.read_text()
    def get(key):
        m = re.search(rf"\b{key}\s*=\s*(\d+)", text)
        return int(m.group(1)) if m else 0
    return float(get("run_hours") * 3600 + get("run_minutes") * 60 + get("run_seconds"))


def main():
    engine, handoff, work = map(Path, sys.argv[1:4])
    generation = sys.argv[4] if len(sys.argv) > 4 else None
    sys.path.insert(0, str(engine))
    assert os.environ.get("GPUWM_WRF_EXACT") == "1"
    import woof.config
    woof.config.refuse_wrf48_exact = lambda cfg: None
    import woof.core.tempo  # noqa: F401  (imports the lifted check by name at call time)
    from woof.wrfinput_door import resolve_wrfinput_run
    from woof.correct_mode import CORRECTION_KEYS
    from woof.experiment import build_experiment
    from woof.verify_exact.replay import set_toml_key, integrate
    import dataclasses, tomllib

    resolved = resolve_wrfinput_run(handoff)
    text = resolved.toml_text
    # real.exe ran with this case's own namelist (Kessler, everything else off), so
    # the door's wrfinput identity check passes; the keys are set again so the run
    # cannot inherit a producer's physics.
    # The surface pair follows the case namelist (0/0, or the km_opt 5 arm's 1/1).
    nml = (handoff / "namelist.input").read_text()
    def nml_int(key):
        m = re.search(rf"\b{key}\s*=\s*(\d+)", nml)
        return int(m.group(1)) if m else 0
    for key, value in (("sf_sfclay_physics", nml_int("sf_sfclay_physics")),
                       ("sf_surface_physics", nml_int("sf_surface_physics")),
                       ("bl_pbl_physics", 0), ("ra_physics", 0), ("do_radar_ref", 0),
                       ("wrf_rrtmg_compatibility", "none")):
        text = set_toml_key(text, key, value)
    for key in CORRECTION_KEYS:
        text = set_toml_key(text, key, False)
    if generation is not None:
        # GENERATION, or KEY=VALUE[,KEY=VALUE] to set one key alone.
        pairs = ([tuple(p.split("=", 1)) for p in generation.split(",")] if "=" in generation
                 else [(k, generation) for k in ("mu_relax_generation", "diffusion_generation")])
        for key, value in pairs:
            text = set_toml_key(text, key, value)
    if text != resolved.toml_text:
        resolved = dataclasses.replace(resolved, toml_text=text,
                                       experiment=build_experiment(tomllib.loads(text), source=f"{handoff}:wrf481"))
    work.mkdir(parents=True, exist_ok=True)
    if os.environ.get("L15_CHECK_ONLY"):
        print(resolved.toml_text); return
    (work / "resolved.toml").write_text(resolved.toml_text)
    t0 = time.perf_counter()
    integrate(resolved, work / "out", run_seconds=run_seconds(handoff / "namelist.input"))
    print(json.dumps(dict(integrate_wall_s=round(time.perf_counter() - t0, 2))))


if __name__ == "__main__":  # spawned pool workers re-import this file
    main()
