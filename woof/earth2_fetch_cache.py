"""Reuse sealed acquisition receipts without copying another run's arrays.

The index is content keyed. WOOF_EARTH2_FETCH_RECEIPTS may name additional
read-only earth2-run.json files, separated by the platform path separator.
Fetch-v2 seals member/lead files. The original single-member contract is
accepted after checking its recorded fields, byte hashes and native file inventory.
Missing legacy producer provenance is explicitly unknown.
"""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity(spec):
    from woof.cyclone_search import resolve_region
    identity = {key: spec[key] for key in ("model", "cycle", "hours", "area", "ic_source", "table")}
    identity["search_region"] = resolve_region(spec["area"], automatic=spec["storm"] == "auto")
    # A forecast from adopted analyses is keyed by them too (job specs carry no observation or DA
    # options: a job's analyses always run with the defaults). Whole-hour specs have no ic_analysis,
    # so their keys are unchanged.
    if spec.get("ic_analysis"):
        identity["ic_analysis"] = spec["ic_analysis"]
    return identity


def adopted_analyses(folders):
    """``--ic-analysis`` folders as a cache identity: resolved, sorted, each with its receipt's sha256."""
    entries = []
    for folder in folders or ():
        root = Path(folder).expanduser().resolve()
        receipt = root / "earth2-run.json"
        entries.append({"folder": str(root), "receipt_sha256": _hash(receipt) if receipt.is_file() else None})
    return sorted(entries, key=lambda entry: entry["folder"])


def _index(spec):
    from woof.earth2_run import model_table
    policy = model_table()["runtime"]["weight_cache"]
    weights = Path(os.environ.get(policy["environment"], policy["default"])).expanduser()
    root = Path(os.environ.get("WOOF_EARTH2_FETCH_CACHE", str(weights / "fetch-receipts")))
    key = hashlib.sha256(json.dumps(_identity(spec), sort_keys=True).encode()).hexdigest()
    return root / (key + ".json")



def _relocate(receipt, request, directory):
    """Resolve a copied acquisition tree only when its original files are gone."""
    output = request.get("output")
    if not output:
        return
    original_root = Path(output).parent
    changes = {}

    def local(value):
        original = Path(value)
        if original.is_file():
            return str(original)
        try:
            relative = original.relative_to(original_root)
        except ValueError as error:
            raise ValueError(f"fetch artifact is outside the producer output tree: {original}") from error
        candidate = directory / relative
        if not candidate.is_file():
            raise ValueError(f"copied fetch artifact is missing: {candidate} (producer {original})")
        changes[str(original)] = str(candidate)
        return str(candidate)

    if isinstance(receipt.get("forecast"), str):
        receipt["forecast"] = local(receipt["forecast"])
    for entry in receipt.get("runner", {}).get("files", []):
        entry["path"] = local(entry["path"])
    if receipt.get("analysis"):
        receipt["analysis"] = local(receipt["analysis"])
    donor = receipt.get("donor", {})
    if donor.get("analysis"):
        donor["analysis"] = local(donor["analysis"])
    for role, value in donor.get("supplements", {}).items():
        donor["supplements"][role] = local(value)
    if changes:
        receipt["artifact_relocation"] = dict(producer_output_root=str(original_root),
            local_output_root=str(directory), paths=changes,
            verification="original receipt unchanged; forecast hashes and current artifact hashes checked")


def covers_area(available, wanted):
    """Containment of south,west,north,east rectangles, including 0..360 crops."""
    if available is None:
        return True
    if wanted is None:
        return False
    if any(len(area) != 4 or not all(math.isfinite(float(v)) for v in area)
           for area in (available, wanted)):
        raise ValueError("fetch area needs four finite bounds")
    south, west, north, east = map(float, available)
    s, w, n, e = map(float, wanted)
    width = (east - west) % 360 if abs(east - west) < 360 else 360
    needed = (e - w) % 360 if abs(e - w) < 360 else 360
    offset = (w - west) % 360
    return south <= s and n <= north and (width == 360 or offset + needed <= width + 1e-8)


def _area_union(first, second):
    """The smallest south,west,north,east box holding both, longitudes unwrapped (signed, -180..180)."""
    spans = [(float(w) % 360, (float(e) - float(w)) % 360 if abs(float(e) - float(w)) < 360 else 360.)
             for _, w, _, e in (first, second)]
    best = None
    for start, _ in spans:
        reach = max((w - start) % 360 + width for w, width in spans)
        if best is None or reach < best[1]:
            best = (start, reach)
    west, reach = best
    south = min(float(first[0]), float(second[0]))
    north = max(float(first[2]), float(second[2]))
    if reach >= 360:
        return [south, -180., north, 180.]
    wrap = lambda lon: (lon + 180.) % 360 - 180.
    east = wrap(west + reach)
    return [south, wrap(west), north, 180. if east == -180. else east]


def _area_text(area, outward=False):
    """S,W,N,E at two decimals; OUTWARD rounds each edge away from the box (latitudes within +/-90)."""
    if not outward:
        return ",".join(f"{float(v):.2f}" for v in area)
    south, west, north, east = (float(v) for v in area)
    down = lambda v: math.floor(round(v * 100, 6)) / 100  # round first: 125.71 * 100 is 12570.999...
    up = lambda v: math.ceil(round(v * 100, 6)) / 100
    return ",".join(f"{v:.2f}" for v in (max(-90., down(south)), down(west), min(90., up(north)), up(east)))


def _reads_back(text, width):
    """Whether the fetch door's ``parse_area`` reads ``text`` back as a box WIDTH degrees wide.

    parse_area sorts the two longitudes, so a box exactly 180 degrees wide over the
    antimeridian (``S,90,N,-90``) comes back as its complement (-90..90): same width,
    other hemisphere. Compare the western edge too, modulo 360."""

    from woof.fetch import parse_area
    west = float(text.split(",")[1])
    try:
        parsed = parse_area(text)
    except ValueError:
        return False
    return (abs((parsed.lon_east - parsed.lon_west) % 360 - width % 360) < 0.03
            and abs((parsed.lon_west - west + 180) % 360 - 180) < 0.05)


def _rerun_remedy(area):
    """How to rerun a nest job whose fresh fetch missed AREA (the job area widened to the parent).

    Only an --area that the fetch door reads back as this box and that run_model crops is offered:
    parse_area reads a box wider than 180 degrees of longitude as its complement, and run_model
    refuses a crop (the area plus its half-degree halo, in 0..360) that crosses 0 degrees.
    """
    south, west, north, east = (float(v) for v in area)
    width = (east - west) % 360 if abs(east - west) < 360 else 360.
    alternative = "pass --earth2-input with a completed fetch that covers it"
    if width > 180:
        return (f"the parent needs a fetch {width:.1f} degrees of longitude wide, wider than one --area "
                f"can express (180 degrees); {alternative}, or run a global fetch (no --area) "
                "and select the storm with --storm")
    if not _reads_back(_area_text(area, outward=True), width):
        return (f"the widened area {_area_text(area, outward=True)} does not read back as the same box "
                "through --area (a box about 180 degrees of longitude wide is read as the opposite "
                f"hemisphere); {alternative}, or run a global fetch (no --area) and select the storm "
                "with --storm")
    if (west - .5) % 360 > (east + .5) % 360:
        return (f"the widened area {_area_text(area, outward=True)} crosses 0 degrees longitude, which "
                f"one Earth-2 crop cannot (run_model refuses it); {alternative}, or run a global fetch "
                "(no --area) and select the storm with --storm")
    return (f"Rerun with --area {_area_text(area, outward=True)} (the job area widened to that parent; "
            f"name the storm with --storm to keep this selection), or {alternative}")


def check_domain_coverage(receipt, config, job_area=None, *, fresh=False):
    """Check the authored parent and moving corridor before allocating prep work.

    A reused fetch is checked against its receipt-verified coverage. With
    ``fresh`` (nest jobs only) a fresh regional fetch is checked against the
    crop it recorded (``area``: the job area plus its half-degree halo),
    because a nest job fetches before the storm is placed and its
    storm-centred parent can reach past that crop. Without ``fresh``, or for a
    global fetch (``area`` None) or one that records no area, a fresh fetch is
    not checked, so a regional job is never newly refused here.
    ``job_area`` (the job's --area) only shapes the remedy in the refusal.
    """
    import tomllib
    reused = receipt.get("cache_reuse", {}).get("coverage")
    if reused is not None:
        coverage = reused
    elif fresh and receipt.get("area") is not None:
        coverage = receipt["domain_coverage"] = dict(available_area=receipt["area"])
    else:
        return
    if coverage["available_area"] is None:
        return
    planned = tomllib.loads(Path(config).read_text())
    area = planned.get("fetch", {}).get("area")
    if area is None:
        # Cyclone configurations whose acquisition owner is global omit a
        # fetch hint. Reuse the wizard's projected root envelope and margin;
        # the following nest is already constrained to that parent corridor.
        from woof.domain_wizard import experiment_from_text, fetch_area_hint
        experiment = experiment_from_text(Path(config).read_text(), source=str(config))
        parent = experiment.domains[0].run
        area = fetch_area_hint(planned["projection"], parent.nx, parent.ny,
                               source=receipt["source"], root_dx_m=parent.dx)
    if isinstance(area, str):
        area = [float(v) for v in area.split(",")]
    if area is None or not covers_area(coverage["available_area"], area):
        message = (f"earth2 input area {coverage['available_area']} does not cover "
                   f"the authored storm domain/corridor {area}")
        if reused is not None or area is None:
            raise ValueError(message + "; supply a larger completed fetch")
        wider = area if job_area is None else _area_union(job_area, area)
        raise ValueError(
            message + f" (the storm-centred parent's forcing area {_area_text(area)} in {config}); "
            "the forecast was fetched for the job --area before the storm was placed, so preparation "
            "would refuse. " + _rerun_remedy(wider))
    coverage["checked_domain_area"] = area


def _verify(spec, path, *, explicit_input=False):
    """A longer forecast or a spatial superset is reusable after identity checks."""
    from woof.earth2_run import resolve_model
    path = Path(path).resolve()
    receipt = json.loads(path.read_text())
    if receipt.get("schema") not in ("gpuwm-earth2-fetch-v1", "gpuwm-earth2-fetch-v2"):
        raise ValueError("fetch cache needs a completed gpuwm-earth2-fetch-v1 or v2 receipt")
    _, row = resolve_model(spec["model"])
    cycle = datetime.fromisoformat(receipt["cycle"].replace("Z", "+00:00"))
    wanted = datetime.fromisoformat(spec["cycle"].replace("Z", "+00:00"))
    if cycle.replace(tzinfo=cycle.tzinfo or timezone.utc) != wanted:
        raise ValueError("fetch cache cycle differs")
    legacy = receipt["schema"] == "gpuwm-earth2-fetch-v1"
    checks = {"model": spec["model"], "model_row": row,
              "initial_condition_source": spec["ic_source"], "forecast_start_hour": 0}
    if legacy:
        checks = {key: value for key, value in dict(checks, members=[0]).items()
                  if key == "model" or (key != "model_row" and key in receipt)}
    for key, value in checks.items():
        if receipt.get(key) != value:
            raise ValueError(f"fetch cache {key} differs")
    # A generated ensemble fetch supplies its member 0 to a single job; its other
    # members stay for ensemble members. Named breakage: a completed global
    # ensemble fetch was refused as "members differs" for a single regional run.
    if not legacy and 0 not in receipt.get("members", ()):
        raise ValueError("fetch cache members differs: the fetch holds no member 0")
    if receipt["hours"] < spec["hours"]:
        raise ValueError("fetch cache forecast is shorter than the requested window")
    if spec.get("ic_analysis"):
        from woof.earth2_run import _requested_settings, _same_adopted_analyses
        if not _same_adopted_analyses(receipt.get("ic_analysis"),
                                      [entry["folder"] for entry in spec["ic_analysis"]],
                                      _requested_settings()):
            raise ValueError("fetch cache started from other (or changed) adopted analyses")
    request_path = path.parent / "earth2-request.json"
    if request_path.is_file():
        request = json.loads(request_path.read_text())
    elif legacy:
        request = {}
    else:
        raise ValueError("fetch request receipt is missing")
    if "area" not in request:
        if "area" not in receipt:
            raise ValueError("fetch receipt area is unknown")
        request["area"] = receipt["area"]
    elif "area" in receipt and receipt["area"] != request["area"]:
        raise ValueError("fetch receipt area differs from request")
    from woof.cyclone_search import resolve_region
    region = resolve_region(spec["area"], automatic=spec["storm"] == "auto")
    if spec["storm"] == "auto" and spec["area"] is None and request["area"] is not None:
        from woof.cyclone_search import parse_area
        region = dict(id="forecast-area", area=parse_area(request["area"]),
                      basis="receipt-checked regional forecast area")
    area = region["area"]
    # Explicit regional jobs retain their preparation halo. Configured search
    # bounds select cycle positions; the authored parent is checked separately.
    crop = area
    if spec["area"] is not None:
        crop = [max(-90., area[0] - .5), (area[1] - .5) % 360,
                min(90., area[2] + .5), (area[3] + .5) % 360]
    if not (explicit_input and area is None) and not covers_area(request["area"], crop):
        raise ValueError("fetch cache area differs; available area does not cover the requested domain")
    receipt["input_coverage"] = dict(available_area=request["area"], requested_area=crop,
        search_region=region,
        search_domain="explicit input coverage" if explicit_input and area is None else region["basis"])
    _relocate(receipt, request, path.parent)
    if legacy:
        from woof.earth2_legacy_cache import verify
        receipt["legacy_compatibility"] = verify(spec, receipt, request,
                                                allow_regional=explicit_input or area is not None)
        artifacts = {str(request_path): _hash(request_path)} if request_path.is_file() else {}
        for artifact in (receipt["forecast"], receipt["analysis"]):
            artifacts[str(artifact)] = _hash(artifact)
        return receipt, None, artifacts
    files = [entry for entry in receipt["runner"]["files"]
             if entry["member"] == 0 and 0 <= entry["lead_hours"] <= spec["hours"]]
    expected = list(range(0, spec["hours"] + 1, int(row["step_hours"])))
    if sorted(entry["lead_hours"] for entry in files) != expected:
        raise ValueError("fetch cache has missing or repeated member/lead frames")
    artifacts = {str(request_path): _hash(request_path)}
    for entry in files:
        if _hash(entry["path"]) != entry["sha256"]:
            raise ValueError(f"fetch cache forecast hash differs: {entry['path']}")
        artifacts[entry["path"]] = entry["sha256"]
    for donor in set(receipt["donor"]["supplements"].values()):
        artifacts[donor] = _hash(donor)
    return receipt, files, artifacts


def remember(spec, path):
    _, _, artifacts = _verify(spec, path)
    index = _index(spec)
    index.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(identity=_identity(spec), receipt=str(Path(path).resolve()),
                 receipt_sha256=_hash(path), artifacts=artifacts)
    temporary = index.with_suffix(f".{os.getpid()}.new")
    temporary.write_text(json.dumps(entry, sort_keys=True, indent=2) + "\n")
    temporary.replace(index)


def reuse(spec, out, input_dir=None):
    """Return a bound local receipt, or None when no cache was offered.

    A named but incompatible or corrupt cache refuses before another expensive
    model run. The caller can remove the cache entry or choose another output.
    """
    from woof.earth2_run import publish_handoffs
    started = time.monotonic()
    index = _index(spec)
    candidates = ([Path(input_dir).expanduser() / "earth2-run.json"] if input_dir is not None else
                  [Path(p) for p in os.environ.get("WOOF_EARTH2_FETCH_RECEIPTS", "").split(os.pathsep) if p])
    sealed = None
    if input_dir is None and index.is_file():
        sealed = json.loads(index.read_text())
        if sealed["identity"] != _identity(spec):
            raise ValueError("fetch cache index identity differs")
        # Raw forecasts are disposable. A retained index whose producer or
        # arrays have been retired is an ordinary miss, not a broken install.
        if all(Path(path).is_file() for path in [sealed["receipt"], *sealed["artifacts"]]):
            if _hash(sealed["receipt"]) != sealed["receipt_sha256"]:
                raise ValueError("fetch cache receipt hash differs")
            candidates.insert(0, Path(sealed["receipt"]))
        else:
            sealed = None
    if not candidates:
        return None
    errors = []
    for path in candidates:
        try:
            receipt, files, artifacts = _verify(spec, path, explicit_input=input_dir is not None)
            if sealed and path == Path(sealed["receipt"]) and artifacts != sealed["artifacts"]:
                raise ValueError("fetch cache donor or forecast hash differs")
        except (ValueError, KeyError, OSError) as error:
            errors.append(f"{path}: {error}")
            continue
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        receipt["cache_reuse"] = dict(parent_receipt=str(path.resolve()), parent_sha256=_hash(path),
                                     verified_artifacts=artifacts,
                                     coverage=receipt.pop("input_coverage"),
                                     wall_seconds=round(time.monotonic() - started, 3))
        receipt["hours"] = spec["hours"]
        if files is not None:
            receipt["runner"]["files"] = files
            receipt["forecast"] = [entry["path"] for entry in files]
            # One trajectory: the handoff is the job's own, not one per member.
            receipt["members"] = [0]
        else:
            receipt.update(source="earth2-" + spec["model"], members=[0], forecast_start_hour=0)
            receipt["donor"] = dict(source=spec["ic_source"], cycle=spec["cycle"],
                analysis=receipt["analysis"], supplements={"physical_analysis_surface_data": receipt["analysis"]})
        (out / "earth2-run.json").write_text(json.dumps(receipt, indent=2) + "\n")
        if files is not None:
            publish_handoffs(receipt, out)
        else:
            from woof.fetch_routes import write_prep_arguments
            from woof.source_adapters import canonical_source_token
            source = receipt["source"]
            tokens = ["--source", canonical_source_token(source), "--input", receipt["forecast"],
                      "--supplement", "physical_analysis_surface_data=" + receipt["analysis"],
                      "--author-input-manifest", str(out / "manifest-m0000.json")]
            write_prep_arguments(out=out, source=source, prep_source=canonical_source_token(source),
                                 cycle=datetime.fromisoformat(spec["cycle"]), tokens=tokens, member="0")
        return receipt
    raise ValueError("No compatible completed fetch cache: " + "; ".join(errors))
