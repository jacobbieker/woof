"""Calibrated ensemble products for small ensembles (opt-in post-processing).

``[ensemble.calibration]`` is opt-in. Without it nothing here runs and every
ensemble writes exactly the products it wrote before. With it, after the
aggregate products of a run are complete, each product frame is read back and
a calibrated companion file is written beside it, in
``<domain>/ensemble/calibrated/``; the raw product files are never opened for
writing. The same step runs on any finished product tree (a ``woof go``
ensemble or a hex ``woof hex products --ensemble`` tree) with
``python -m woof.ensemble.calibration apply ROOT``.

Two methods, both chosen to make a small ensemble's products usable:

* Gaussian fields (default ``temperature2``, ``dewpoint2``, ``wind10``):
  nonhomogeneous Gaussian regression (EMOS/NGR, Gneiting et al. 2005, Mon.
  Wea. Rev. 133, 1098-1118). The predictive distribution is
  N(a + b*mean, c + d*spread**2), with ``spread`` the product's sample
  standard deviation (ddof 1). ``wind10`` and ``gust`` are nonnegative and use
  the same parameters on a normal truncated at zero (Thorarinsdottir and
  Gneiting 2010, J. R. Stat. Soc. A 173, 371-388). The parameters come from
  the config, or from a parameters file written by ``fit`` (the CRPS-minimum
  fit of Gneiting et al. 2005 on a training set of matched pairs). With
  neither, a=0, b=1, c=0 and d=(1+1/N_eff): the predictive variance of a new
  draw from the distribution an N-member sample was drawn from, the
  finite-ensemble-size inflation (N_eff = 1/sum(normalized weights**2), the
  member count for equal members). ``inflation`` (a number) sets
  d = inflation**2 instead.
  Written: calibrated mean (the predictive mean, which for the truncated
  normal is not a + b*mean), predictive standard deviation, exceedance
  probabilities at the raw product's own thresholds and comparison, and
  predictive quantiles.

  The 10 m wind components ``u10`` and ``v10`` are Gaussian fields too, not
  default ones: name them in ``fields`` and the run makes their raw mean and
  spread. They are signed, so the normal is not truncated. Each is calibrated
  on its own, N(a + b*mean, c + d*spread**2): the form of the marginals of the
  bivariate EMOS of Schuhen, Thorarinsdottir and Gneiting (2012, Mon. Wea.
  Rev. 140, 3204-3219), fitted here by minimum CRPS where that paper uses
  maximum likelihood. The correlation between the two components is not
  modelled, so these are not a distribution of speed or
  direction (``wind10`` is). Both are along the grid's axes, as in wrfout;
  training observations must be turned to the same axes.

* Neighbourhood fields (default the precipitation fields ``qpf_1h``,
  ``qpf_3h``, ``qpf_6h``, ``rain_total``): the neighbourhood maximum
  ensemble probability, NMEP (Schwartz and Sobash 2017, Mon. Wea. Rev. 145,
  3397-3418), of NEIGHBOURHOOD_CONTRACT in woof.ensemble.batch_products,
  computed from the raw product's paintball member bits: a member counts
  where its event happens anywhere in the disc dy*dy + dx*dx <= r*r (r in
  grid lengths, clipped to the grid), then the (weighted) member fraction is
  taken. It equals the engine's GPU NMEP of the member values exactly (a
  member event in the disc is the disc maximum, or minimum for le/lt,
  passing the threshold; non-finite members never set a bit). ``nep``
  selects instead the neighbourhood ensemble probability (Schwartz et al.
  2010, Wea. Forecasting 25, 263-280): the mean of the point probability
  over the disc's finite points. Either multiplies the sample a small
  ensemble's probability is drawn from by the points in the disc.

A point where the raw product is missing (any member non-finite) stays NaN.
``maps = true`` (off by default) also draws each calibrated frame with the
ensemble product renderer, under ``<domain>/ensemble/calibrated/maps``: mean,
spread and probability maps of the Gaussian fields and neighbourhood
probability maps, each with "calibrated" in its source line, and one map per
quantile (drawn as the ensemble percentile maps are, ``ens_pct<NN>_<field>``)
when the renderer draws percentiles. ``u10`` and ``v10`` are not drawn.

The method, the parameters actually applied to every field and frame, the
radius in km and in grid lengths, the input and output SHA256 and the wall
time are written to ``<domain>/ensemble/calibrated/calibration-manifest.json``
and, for a ``woof go`` run, to ``ensemble-run.json`` under
``ensemble_calibration``.

This is post-processing of products already on the host (the frames are
read back from their NetCDF files, a few 2-D planes each), so it runs on the
CPU with numpy and scipy on every backend, CUDA, Metal or host alike.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np

SCHEMA = "woof-ensemble-calibration.v1"
PARAMETERS_SCHEMA = "woof-ensemble-calibration.parameters.v1"
KEYS = ("fields", "inflation", "parameters", "parameters_file", "quantiles",
        "neighbourhood_fields", "neighbourhood_km", "neighbourhood", "maps")
PARAMETER_KEYS = ("a", "b", "c", "d")
DEFAULT_GAUSSIAN_FIELDS = ("temperature2", "dewpoint2", "wind10")
DEFAULT_NEIGHBOURHOOD_FIELDS = ("qpf_1h", "qpf_3h", "qpf_6h", "rain_total")
#: Nonnegative fields: their predictive normal is truncated at zero.
TRUNCATED_AT_ZERO = ("wind10", "gust")
DEFAULT_QUANTILES = (0.1, 0.5, 0.9)
NEIGHBOURHOOD_METHODS = ("nmep", "nep")
FINITE_ENSEMBLE = "finite-ensemble"
CALIBRATED_DIRECTORY = "calibrated"


def _refuse(message):
    raise ValueError(f"[ensemble.calibration] {message}")


def _number(value, name, *, minimum=None, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _refuse(f"{name} must be a finite number")
    value = float(value)
    if positive and value <= 0:
        _refuse(f"{name} must be positive")
    if minimum is not None and value < minimum:
        _refuse(f"{name} must be at least {minimum}")
    return value


def _names(value, name):
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) or not item for item in value):
        _refuse(f"{name} must be a list of product field names")
    if len(set(value)) != len(value):
        _refuse(f"{name} names a field twice")
    return list(value)


def _parameter_row(row, name):
    if not isinstance(row, dict) or set(row) - set(PARAMETER_KEYS) or not row:
        _refuse(f"parameters.{name} is a table of a, b, c, d (N(a + b*mean, c + d*spread**2))")
    values = {"a": 0.0, "b": 1.0, "c": 0.0, "d": 1.0}
    for key, value in row.items():
        values[key] = _number(value, f"parameters.{name}.{key}", minimum=0.0 if key in ("c", "d") else None)
    if values["c"] == 0.0 and values["d"] == 0.0:
        _refuse(f"parameters.{name} needs c or d positive: a zero predictive variance is not a distribution")
    return values


def read_parameters_file(path):
    """Read a ``fit`` parameters file; returns (fields, sha256)."""
    path = Path(path)
    data = path.read_bytes()
    document = json.loads(data)
    if not isinstance(document, dict) or document.get("schema") != PARAMETERS_SCHEMA:
        _refuse(f"parameters_file {path} is not a {PARAMETERS_SCHEMA} document")
    fields = document.get("fields")
    if not isinstance(fields, dict) or not fields:
        _refuse(f"parameters_file {path} names no fields")
    return ({name: _parameter_row({key: row.get(key) for key in PARAMETER_KEYS}, name)
             for name, row in fields.items()}, hashlib.sha256(data).hexdigest())


def validate(value, *, members=None):
    """Normalize the [ensemble.calibration] table into its receipt form."""
    if value is True:
        value = {}
    if not isinstance(value, dict):
        _refuse("must be a table (an empty table takes every default)")
    unknown = sorted(set(value) - set(KEYS))
    if unknown:
        _refuse(f"unknown keys {unknown}; the table takes {', '.join(KEYS)}")
    fields = _names(value.get("fields", list(DEFAULT_GAUSSIAN_FIELDS)), "fields")
    inflation = value.get("inflation", FINITE_ENSEMBLE)
    if inflation != FINITE_ENSEMBLE:
        inflation = _number(inflation, "inflation", positive=True)
    parameters = value.get("parameters", {})
    if not isinstance(parameters, dict):
        _refuse("parameters is a table of field = { a, b, c, d }")
    parameters = {name: _parameter_row(row, name) for name, row in parameters.items()}
    parameters_file = value.get("parameters_file")
    if parameters_file is not None:
        if not isinstance(parameters_file, str) or not parameters_file:
            _refuse("parameters_file must be a path")
        read_parameters_file(parameters_file)
    named = set(parameters)
    if not named <= set(fields):
        _refuse(f"parameters name fields {sorted(named - set(fields))} that fields does not list")
    quantiles = value.get("quantiles", list(DEFAULT_QUANTILES))
    if not isinstance(quantiles, (list, tuple)):
        _refuse("quantiles must be a list of probabilities")
    quantiles = [_number(q, "quantiles") for q in quantiles]
    if any(not 0.0 < q < 1.0 for q in quantiles) or len(set(quantiles)) != len(quantiles):
        _refuse("quantiles must be distinct probabilities strictly between 0 and 1")
    if not quantiles:
        _refuse("quantiles must name at least one probability")
    neighbourhood_fields = _names(value.get("neighbourhood_fields", list(DEFAULT_NEIGHBOURHOOD_FIELDS)),
                                  "neighbourhood_fields")
    if set(neighbourhood_fields) & set(fields):
        _refuse("a field is either Gaussian (fields) or neighbourhood (neighbourhood_fields), not both")
    from woof.ensemble.batch_products import DEFAULT_NEIGHBOURHOODS
    radius = value.get("neighbourhood_km")
    if radius is None:
        radius = DEFAULT_NEIGHBOURHOODS["rain_total"]["nmep_km"][0]
    radius = _number(radius, "neighbourhood_km", positive=True)
    method = value.get("neighbourhood", "nmep")
    if method not in NEIGHBOURHOOD_METHODS:
        _refuse(f"neighbourhood must be one of {', '.join(NEIGHBOURHOOD_METHODS)}")
    if not fields and not neighbourhood_fields:
        _refuse("names no field to calibrate")
    maps = value.get("maps", False)
    if not isinstance(maps, bool):
        _refuse("maps must be true or false")
    return {**({"maps": True} if maps else {}), "fields": fields, "inflation": inflation, "parameters": parameters,
            **({"parameters_file": parameters_file} if parameters_file is not None else {}),
            "quantiles": quantiles, "neighbourhood_fields": neighbourhood_fields,
            "neighbourhood_km": radius, "neighbourhood": method}


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------

def _ndtr(x):
    from scipy.special import ndtr
    return ndtr(x)


def _log_ndtr(x):
    from scipy.special import log_ndtr
    return log_ndtr(x)


def _log_pdf(x):
    return -0.5 * x * x - 0.5 * math.log(2.0 * math.pi)


def _log_partial_expectation(z):
    """log(phi(z) - z * Phi(-z)), the normal's upper partial expectation E[(X-z)+].

    For z >= 0 it is computed through the scaled complementary error function,
    so it neither underflows nor cancels in the far tail.
    """
    from scipy.special import erfcx
    z = np.asarray(z, np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        upper = _log_pdf(z) + np.log(1.0 - z * math.sqrt(math.pi / 2.0) * erfcx(z / math.sqrt(2.0)))
        lower = np.log(np.exp(_log_pdf(z)) - z * _ndtr(-z))
    return np.where(z >= 0.0, upper, lower)


def predictive(mean, spread, row, *, truncated):
    """(location, scale) of N(a + b*mean, c + d*spread**2), float64."""
    mean = np.asarray(mean, np.float64)
    spread = np.asarray(spread, np.float64)
    location = row["a"] + row["b"] * mean
    scale = np.sqrt(row["c"] + row["d"] * spread * spread)
    return location, scale


def exceedance(location, scale, threshold, comparison, *, truncated):
    """P(X >= t) (ge/gt) or P(X <= t) (le/lt) of the predictive distribution.

    A zero scale is a point mass at the location (for the truncated normal,
    at max(location, 0)); the comparison is then applied to it exactly.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (threshold - location) / scale
        upper = _ndtr(-z)
        if truncated:
            # P(X >= t | X > 0) = Phi(-z) / Phi(location/scale), as a log ratio
            # so a far-negative location does not divide zero by zero.
            ratio = np.exp(_log_ndtr(-z) - _log_ndtr(location / scale))
            upper = np.where(threshold <= 0.0, 1.0, ratio)
    point = np.maximum(location, 0.0) if truncated else location
    from woof.ensemble.adaptive import _passes
    degenerate = _passes(point, threshold, comparison).astype(np.float64)
    if comparison in ("ge", "gt"):
        probability = upper
    else:
        probability = 1.0 - upper
    probability = np.where(scale > 0, probability, degenerate)
    return np.clip(probability, 0.0, 1.0)


def predictive_mean_sd(location, scale, *, truncated):
    if not truncated:
        return location, scale
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = -location / scale
        # inverse Mills ratio phi(alpha) / Phi(-alpha), in logs so it stays
        # finite where Phi(-alpha) underflows
        ratio = np.exp(_log_pdf(alpha) - _log_ndtr(-alpha))
        mean = location + scale * ratio
        variance = scale * scale * (1.0 + alpha * ratio - ratio * ratio)
    point = scale <= 0
    mean = np.where(point, np.maximum(location, 0.0), mean)
    sd = np.where(point, 0.0, np.sqrt(np.maximum(variance, 0.0)))
    return mean, sd


def quantile(location, scale, level, *, truncated):
    from scipy.special import ndtri, ndtri_exp
    if not truncated:
        return location + scale * ndtri(level)
    with np.errstate(divide="ignore", invalid="ignore"):
        # 1 - F(x) = (1 - level) * Phi(location/scale), inverted in logs so
        # neither 1 - Phi rounds to zero nor Phi underflows
        value = location - scale * ndtri_exp(math.log1p(-level) + _log_ndtr(location / scale))
    return np.where(scale > 0, np.maximum(value, 0.0), np.maximum(location, 0.0))


def crps_normal(location, scale, observation):
    """Closed-form CRPS of N(location, scale**2) (Gneiting et al. 2005, eq. 5)."""
    z = (observation - location) / scale
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return scale * (z * (2.0 * _ndtr(z) - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))


def crps_truncated_normal(location, scale, observation):
    """Closed-form CRPS of N(location, scale**2) truncated at zero
    (Thorarinsdottir and Gneiting 2010, eq. 5)."""
    # The published form divides by p = Phi(location/scale) squared. With
    # 2 Phi(z) - 2 = -2 Phi(-z) it is
    #   scale * (z + 2 (phi(z) - z Phi(-z)) / p - Phi(sqrt(2) m) / (p**2 sqrt(pi))),
    # and each ratio is taken in logs, so a far-negative location (p
    # underflowing) stays finite.
    z = (observation - location) / scale
    m = location / scale
    log_p = _log_ndtr(m)
    partial = np.exp(_log_partial_expectation(z) - log_p)
    overlap = np.exp(_log_ndtr(math.sqrt(2.0) * m) - 2.0 * log_p)
    return scale * (z + 2.0 * partial - overlap / math.sqrt(math.pi))


def fit_ngr(mean, spread, observation, *, truncated=False):
    """The CRPS-minimum a, b, c, d on matched training pairs (Gneiting et al. 2005).

    c and d are fitted as squares (c = gamma**2, d = delta**2) so the
    predictive variance stays positive. Non-finite rows are dropped.
    Deterministic: one L-BFGS-B run from a=0, b=1, gamma=0.1*std(obs-mean)+eps, delta=1.
    """
    from scipy.optimize import minimize
    mean, spread, observation = (np.asarray(x, np.float64).ravel() for x in (mean, spread, observation))
    if not (mean.shape == spread.shape == observation.shape):
        raise ValueError("fit needs mean, spread and observation of one shape")
    keep = np.isfinite(mean) & np.isfinite(spread) & np.isfinite(observation)
    mean, spread, observation = mean[keep], spread[keep], observation[keep]
    if mean.size < 4:
        raise ValueError("fit needs at least four finite matched pairs")
    score = crps_truncated_normal if truncated else crps_normal

    def objective(theta):
        a, b, gamma, delta = theta
        scale = np.sqrt(gamma * gamma + delta * delta * spread * spread + 1e-12)
        return float(np.mean(score(a + b * mean, scale, observation)))

    start = np.array([0.0, 1.0, 0.1 * float(np.std(observation - mean)) + 1e-3, 1.0])
    result = minimize(objective, start, method="L-BFGS-B")
    a, b, gamma, delta = (float(x) for x in result.x)
    return {"a": a, "b": b, "c": gamma * gamma, "d": delta * delta,
            "crps": float(result.fun), "crps_unfitted": objective(np.array([0.0, 1.0, 0.0, 1.0])),
            "pairs": int(mean.size), "converged": bool(result.success), "truncated_at_zero": truncated}


# ---------------------------------------------------------------------------
# Neighbourhood probabilities from paintball bits
# ---------------------------------------------------------------------------

def disc(radius_cells):
    reach = int(math.floor(radius_cells))
    offsets = np.arange(-reach, reach + 1)
    return (offsets[:, None] ** 2 + offsets[None, :] ** 2) <= radius_cells * radius_cells


def member_bits(paintball, members):
    """(threshold, member, y, x) bool from (threshold, word, y, x) uint64."""
    paintball = np.asarray(paintball, np.uint64)
    out = np.empty((paintball.shape[0], members) + paintball.shape[2:], bool)
    for member in range(members):
        word, bit = divmod(member, 64)
        out[:, member] = (paintball[:, word] >> np.uint64(bit)) & np.uint64(1) == 1
    return out


def nmep(bits, complete, radius_cells, *, weights=None):
    """NMEP (threshold, y, x) float32, NaN where the roster is incomplete.

    Accumulates exactly as the engine's ensemble_nmep kernel: weights
    normalized by their maximum, hits summed in member order in float64,
    then divided by the summed mass and rounded once to float32.
    """
    from scipy.ndimage import binary_dilation
    footprint = disc(radius_cells)
    thresholds, members = bits.shape[:2]
    weighted = weights is not None and any(w != weights[0] for w in weights)
    relative = [w / max(weights) for w in weights] if weighted else [1.0] * members
    mass = 0.0
    for w in relative:
        mass += w
    out = np.empty((thresholds,) + bits.shape[2:], np.float32)
    for t in range(thresholds):
        hits = np.zeros(bits.shape[2:], np.float64)
        for member in range(members):
            reached = binary_dilation(bits[t, member], structure=footprint, border_value=0)
            hits += np.where(reached, relative[member], 0.0)
        out[t] = (hits / (mass if weighted else float(members))).astype(np.float32)
    out[:, ~complete] = np.nan
    return out


def nep(probability, radius_cells):
    """Mean point probability over the disc's finite points; NaN where the point is."""
    from scipy.ndimage import correlate
    footprint = disc(radius_cells).astype(np.float64)
    probability = np.asarray(probability, np.float64)
    out = np.empty(probability.shape, np.float32)
    for t in range(probability.shape[0]):
        finite = np.isfinite(probability[t])
        total = correlate(np.where(finite, probability[t], 0.0), footprint, mode="constant", cval=0.0)
        count = correlate(finite.astype(np.float64), footprint, mode="constant", cval=0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = np.where(finite, total / count, np.nan).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Frames, domains, runs
# ---------------------------------------------------------------------------

def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _weights(dataset):
    try:
        receipt = json.loads(dataset.getncattr("ensemble_weighting"))
    except (AttributeError, KeyError, ValueError):
        return None
    if receipt.get("weighting") != "declared roster masses":
        return None
    return [float(row["weight"]) for row in receipt.get("member_weights", ())]


def effective_members(members, weights):
    if weights is None:
        return float(members)
    # scale by the largest mass first: equal relative weights give one N_eff
    # whatever their magnitude (no overflow or underflow in the squares)
    largest = max(weights)
    weights = [w / largest for w in weights]
    total = math.fsum(weights)
    return total * total / math.fsum(w * w for w in weights)


def field_parameters(options, field, members_effective, file_parameters=None):
    """The a, b, c, d this field gets, and where they came from."""
    if field in options["parameters"]:
        return dict(options["parameters"][field]), "config parameters"
    if file_parameters and field in file_parameters:
        return dict(file_parameters[field]), "parameters_file"
    if options["inflation"] == FINITE_ENSEMBLE:
        return ({"a": 0.0, "b": 1.0, "c": 0.0, "d": 1.0 + 1.0 / members_effective},
                "finite-ensemble inflation d = 1 + 1/N_eff")
    return ({"a": 0.0, "b": 1.0, "c": 0.0, "d": options["inflation"] ** 2},
            "configured inflation d = inflation**2")


def calibrate_frame(source, target, options, *, grid_spacing_m=None, file_parameters=None):
    """Read one raw product frame, write its calibrated companion; returns its receipt row."""
    import netCDF4
    from woof.io.classic_product import ClassicProduct
    source, target = Path(source), Path(target)
    row = {"source": str(source), "source_sha256": _sha256(source), "fields": {}, "skipped": {}}
    with netCDF4.Dataset(source) as dataset:
        dataset.set_auto_mask(False)
        members = int(dataset.getncattr("ensemble_members"))
        weights = _weights(dataset)
        n_eff = effective_members(members, weights)
        names = set(dataset.variables)
        planes = []
        for field in options["fields"]:
            if f"{field}_mean" not in names or f"{field}_spread" not in names:
                row["skipped"][field] = "no mean/spread product in this frame"
                continue
            parameters, origin = field_parameters(options, field, n_eff, file_parameters)
            truncated = field in TRUNCATED_AT_ZERO
            mean = dataset.variables[f"{field}_mean"][:]
            spread = dataset.variables[f"{field}_spread"][:]
            units = dataset.variables[f"{field}_mean"].units
            location, scale = predictive(mean, spread, parameters, truncated=truncated)
            missing = ~(np.isfinite(location) & np.isfinite(scale))
            out_mean, out_sd = predictive_mean_sd(location, scale, truncated=truncated)
            products = {"mean": out_mean, "spread": out_sd}
            if f"{field}_thresholds" in names:
                thresholds = np.asarray(dataset.variables[f"{field}_thresholds"][:], np.float64)
                comparison = dataset.variables[f"{field}_probability"].comparison
                products["probability"] = np.stack([exceedance(location, scale, t, comparison, truncated=truncated)
                                                    for t in thresholds])
            else:
                thresholds, comparison = None, None
            products["quantile"] = np.stack([quantile(location, scale, q, truncated=truncated)
                                             for q in options["quantiles"]])
            for name, array in products.items():
                array = np.asarray(array, np.float32)
                array[..., missing] = np.nan
                products[name] = array
            planes.append((field, units, units, thresholds, comparison, products))
            row["fields"][field] = {"method": "ngr-truncated-normal" if truncated else "ngr-normal",
                                    "parameters": parameters, "parameter_origin": origin,
                                    "members": members, "effective_members": n_eff}
        for field in options["neighbourhood_fields"]:
            if f"{field}_probability" not in names:
                row["skipped"][field] = "no probability product in this frame"
                continue
            if grid_spacing_m is None:
                row["skipped"][field] = "no grid spacing for the neighbourhood radius"
                continue
            radius_cells = options["neighbourhood_km"] * 1000.0 / float(grid_spacing_m)
            thresholds = np.asarray(dataset.variables[f"{field}_thresholds"][:], np.float64)
            comparison = dataset.variables[f"{field}_probability"].comparison
            method = options["neighbourhood"]
            if method == "nmep":
                if f"{field}_paintball" not in names:
                    row["skipped"][field] = "NMEP needs the paintball member bits, which this frame lacks"
                    continue
                complete = np.asarray(dataset.variables[f"{field}_finite_count"][:]) == members
                bits = member_bits(dataset.variables[f"{field}_paintball"][:], members)
                plane = nmep(bits, complete, radius_cells, weights=weights)
            else:
                plane = nep(dataset.variables[f"{field}_probability"][:], radius_cells)
            planes.append((field, "1", dataset.variables[f"{field}_thresholds"].units, thresholds, comparison,
                           {method: plane}))
            row["fields"][field] = {"method": method, "neighbourhood_km": options["neighbourhood_km"],
                                    "radius_cells": radius_cells, "grid_spacing_m": float(grid_spacing_m),
                                    "neighbourhood": "disc dy*dy+dx*dx <= r*r, clipped to the grid",
                                    "members": members, "effective_members": n_eff}
        shape = dataset.variables["XLAT"].shape
        latitude = np.asarray(dataset.variables["XLAT"][:], np.float32)
        longitude = np.asarray(dataset.variables["XLONG"][:], np.float32)
        valid_time = dataset.getncattr("valid_time")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    with ClassicProduct(partial) as writer:
        writer.createDimension("south_north", shape[0])
        writer.createDimension("west_east", shape[1])
        writer.setncattr("calibration_contract", SCHEMA)
        writer.setncattr("raw_product", source.name)
        writer.setncattr("raw_product_sha256", row["source_sha256"])
        writer.setncattr("ensemble_members", members)
        writer.setncattr("valid_time", valid_time)
        writer.setncattr("probability_scale", "fraction")
        writer.setncattr("calibration", json.dumps(row["fields"], sort_keys=True))
        writer.createVariable("XLAT", "float32", ("south_north", "west_east"))[:] = latitude
        writer.createVariable("XLONG", "float32", ("south_north", "west_east"))[:] = longitude
        for field, units, threshold_units, thresholds, comparison, products in planes:
            if thresholds is not None:
                dimension = f"{field}_threshold"
                writer.createDimension(dimension, len(thresholds))
                variable = writer.createVariable(f"{field}_thresholds", "float32", (dimension,))
                variable.units = threshold_units
                variable[:] = np.asarray(thresholds, np.float32)
            for name, array in products.items():
                if name == "quantile":
                    dimension = f"{field}_quantile_level"
                    writer.createDimension(dimension, len(options["quantiles"]))
                    writer.createVariable(f"{field}_quantile_levels", "float32", (dimension,))[:] = \
                        np.asarray(options["quantiles"], np.float32)
                    dims = (dimension, "south_north", "west_east")
                elif array.ndim == 3:
                    dims = (f"{field}_threshold", "south_north", "west_east")
                else:
                    dims = ("south_north", "west_east")
                variable = writer.createVariable(f"{field}_calibrated_{name}", "float32", dims)
                variable.units = "1" if name in ("probability", "nmep", "nep") else units
                variable.ensemble_product = f"calibrated_{name}"
                if comparison is not None and array.ndim == 3 and name != "quantile":
                    variable.comparison = comparison
                variable[:] = array
    partial.replace(target)
    row.update(target=str(target), target_sha256=_sha256(target))
    return row


#: Amounts the product renderer draws on whole hours only (ensemble_products.rs is_hourly_winter_amount);
#: a view holding nothing else off the hour would draw no map, which the renderer call refuses.
HOURLY_MAP_FIELDS = frozenset(
    ["snow_depth", "snow_depth_change", "snow_liquid_total", "ice_pellets_total", "rain_liquid_total"]
    + [f"snow_{kind}_{span}" for kind in ("10to1", "kuchera", "nbm", "model") for span in ("total", "24h")])


def write_map_view(source, calibrated, path, *, method):
    """The calibrated planes of one frame under the raw product names, for the product renderer.

    ``method`` is ``"gaussian"``, ``"nmep"`` or ``"nep"``; returns the fields written (none: no file).
    The view is a working file: the maps made from it say "calibrated" in their source line.
    """
    import netCDF4
    from woof.ensemble.batch_products import COMPONENT_THRESHOLDS, PRODUCT_CONTRACT
    from woof.io.classic_product import ClassicProduct
    with netCDF4.Dataset(source) as raw, netCDF4.Dataset(calibrated) as cal:
        raw.set_auto_mask(False)
        cal.set_auto_mask(False)
        kind = "mean" if method == "gaussian" else method
        fields = [name[:-len(f"_calibrated_{kind}")] for name in cal.variables if name.endswith(f"_calibrated_{kind}")]
        # no signed wind scale in the renderer
        fields = [name for name in fields if name not in COMPONENT_THRESHOLDS]
        if str(raw.getncattr("valid_time"))[14:16] not in ("", "00"):
            fields = [name for name in fields if name not in HOURLY_MAP_FIELDS]
        if not fields:
            return []
        members = int(raw.getncattr("ensemble_members"))
        shape = raw.variables["XLAT"].shape
        plane = ("south_north", "west_east")
        with ClassicProduct(path) as writer:
            writer.createDimension("south_north", shape[0])
            writer.createDimension("west_east", shape[1])
            for name in raw.ncattrs():
                writer.setncattr(name, raw.getncattr(name))
            writer.setncattr("ensemble_contract", PRODUCT_CONTRACT)
            writer.setncattr("probability_scale", "fraction")
            for name in ("XLAT", "XLONG"):
                writer.createVariable(name, "float32", plane)[:] = np.asarray(raw.variables[name][:], np.float32)

            def put(name, dtype, dims, values, **attributes):
                variable = writer.createVariable(name, dtype, dims)
                for key, value in attributes.items():
                    setattr(variable, key, value)
                variable[:] = np.asarray(values, dtype)

            for field in fields:
                thresholds = (np.asarray(cal.variables[f"{field}_thresholds"][:], np.float32)
                              if f"{field}_thresholds" in cal.variables else None)
                probability = None
                if method == "gaussian":
                    mean = cal.variables[f"{field}_calibrated_mean"]
                    units, values = mean.units, mean[:]
                    finite = np.isfinite(values)
                    put(f"{field}_spread", "float32", plane, cal.variables[f"{field}_calibrated_spread"][:], units=units)
                    levels = np.round(np.asarray(cal.variables[f"{field}_quantile_levels"][:], np.float64) * 100.0, 4)
                    level_dimension = f"{field}_percentile_level"
                    writer.createDimension(level_dimension, len(levels))
                    put(f"{field}_percentiles", "float32", (level_dimension,), levels)
                    put(f"{field}_percentile", "float32", (level_dimension,) + plane,
                        cal.variables[f"{field}_calibrated_quantile"][:], units=units)
                    if thresholds is not None:
                        probability = cal.variables[f"{field}_calibrated_probability"]
                else:
                    units = cal.variables[f"{field}_thresholds"].units
                    nb = cal.variables[f"{field}_calibrated_{method}"]
                    finite = np.isfinite(nb[:][0])
                    values = np.full(shape, np.nan, np.float32)  # carries the units; never drawn
                    probability = raw.variables[f"{field}_probability"] if method == "nmep" else nb
                put(f"{field}_mean", "float32", plane, values, units=units)
                put(f"{field}_finite_count", "uint32", plane, np.where(finite, members, 0))
                if thresholds is None:
                    continue
                dimension = f"{field}_threshold"
                writer.createDimension(dimension, len(thresholds))
                put(f"{field}_thresholds", "float32", (dimension,), thresholds,
                    units=cal.variables[f"{field}_thresholds"].units)
                comparison = cal.variables[f"{field}_calibrated_{'probability' if method == 'gaussian' else method}"
                                           ].comparison
                put(f"{field}_probability", "float32", (dimension,) + plane, probability[:], comparison=comparison)
                if method == "nmep":
                    radius = json.loads(cal.getncattr("calibration"))[field]["neighbourhood_km"]
                    writer.createDimension(f"{field}_nmep_radius", 1)
                    put(f"{field}_nmep_radius_km", "float32", (f"{field}_nmep_radius",), [radius])
                    put(f"{field}_nmep", "float32", (f"{field}_nmep_radius", dimension) + plane, nb[:][None],
                        comparison=comparison)
    return fields


def draw_maps(source, calibrated, out, *, domain, options):
    """Maps of one calibrated frame (the ``maps`` option), by the ensemble product renderer."""
    from woof import rustwx
    method = options["neighbourhood"]
    near = f"calibrated: {method.upper()} within {options['neighbourhood_km']:g} km"
    written = []
    quantiles = not rustwx.ensemble_percentile_unavailable(None)
    for kind, products, label in (("gaussian", ("mean", "spread", "prob"), "calibrated: NGR"),
                                  (method, ("nmep",) if method == "nmep" else ("prob",), near)):
        view = Path(calibrated).with_name(f"{Path(calibrated).stem}_{kind}.view.nc")
        try:
            fields = write_map_view(source, calibrated, view, method=kind)
            if fields:
                maps, _ = rustwx.run_ensemble_product_renderer(
                    None, view, out_dir=out, domain=domain, fields=fields, products=products,
                    source_label=f"{rustwx.product_source_label()} | {label}")
                written += [Path(item) for item in maps]
                if quantiles and kind == "gaussian":
                    # A second drawing, so a failure here costs the quantile maps only.
                    try:
                        maps, _ = rustwx.run_ensemble_product_renderer(
                            None, view, out_dir=out, domain=domain, fields=fields, products=("percentile",),
                            source_label=f"{rustwx.product_source_label()} | {label}")
                        written += [Path(item) for item in maps]
                    except Exception as error:  # noqa: BLE001 - the run and its other maps are kept
                        warnings.warn(f"calibrated quantile maps failed: {type(error).__name__}: {error}",
                                      RuntimeWarning, stacklevel=2)
        finally:
            view.unlink(missing_ok=True)
    return written


def calibrate_domain(root, manifest, options, *, grid_spacing_m=None):
    """Calibrate every complete frame a domain's ensemble-manifest.json lists."""
    root, manifest_path = Path(root), Path(root) / manifest
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    domain = manifest_path.parent.name
    directory = manifest_path.parent / "ensemble" / CALIBRATED_DIRECTORY
    file_parameters, file_sha = (None, None)
    if options.get("parameters_file") is not None:
        file_parameters, file_sha = read_parameters_file(options["parameters_file"])
    frames, skipped = [], []
    for frame in document.get("frames", ()):
        products = [path for path in frame.get("products", ()) if str(path).endswith(".nc")]
        if frame.get("status") != "complete" or not products:
            skipped.append({"valid_time": frame.get("valid_time"), "status": frame.get("status"),
                            "reason": "frame has no complete product file"})
            continue
        for relative in products:
            source = root / relative
            target = directory / (source.stem + "_calibrated.nc")
            row = calibrate_frame(source, target, options, grid_spacing_m=grid_spacing_m,
                                  file_parameters=file_parameters)
            if options.get("maps"):
                # Maps sit beside the calibrated files, never over the raw products' maps.
                row["maps"] = [str(Path(item).relative_to(root)) if Path(item).is_relative_to(root) else str(item)
                               for item in draw_maps(source, target, directory / "maps", domain=domain,
                                                     options=options)]
            row.update(valid_time=frame.get("valid_time"), source=str(Path(relative)),
                       target=str(target.relative_to(root)))
            frames.append(row)
    receipt = {"schema": SCHEMA, "domain": domain, "manifest": str(manifest),
               "manifest_sha256": _sha256(manifest_path), "options": options,
               **({"parameters_file_sha256": file_sha} if file_sha else {}),
               "grid_spacing_m": grid_spacing_m, "frames": frames, "skipped_frames": skipped,
               "raw_products": "unchanged: read only; calibrated files are written beside them"}
    path = directory / "calibration-manifest.json"
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"domain": domain, "manifest": str(path.relative_to(root)), "frames": len(frames),
            "skipped_frames": len(skipped)}


def _spacing(spacing, domain):
    """The grid spacing of a product domain. Lifecycle (dNN-episode-K) and
    moved-footprint (dNN-grid-...) product domains keep their grid's dx, so
    they resolve through the dNN prefix when the name itself is not listed."""
    if domain in spacing:
        return spacing[domain]
    return spacing.get(str(domain).split("-", 1)[0])


def calibrate_run(root, products, options, *, grid_spacing_m=None):
    """Calibrate each domain a run's products receipt lists; returns the run receipt."""
    started = time.perf_counter()
    spacing = dict(grid_spacing_m or {})
    domains = [calibrate_domain(root, row["manifest"], options, grid_spacing_m=_spacing(spacing, row["domain"]))
               for row in (products or {}).get("domain_manifests", ())]
    return {"schema": SCHEMA, "options": options, "domains": domains,
            "wall_seconds": time.perf_counter() - started,
            "methods": {"gaussian": "NGR/EMOS N(a+b*mean, c+d*spread**2), Gneiting et al. 2005; "
                                    "truncated at zero for " + ", ".join(TRUNCATED_AT_ZERO),
                        "neighbourhood": "NMEP (Schwartz and Sobash 2017) from paintball bits, or NEP "
                                         "(Schwartz et al. 2010)"}}


def estimate_grid_spacing(root, manifest):
    """Median great-circle distance between neighbouring points of the first product frame (m)."""
    import netCDF4
    root = Path(root)
    document = json.loads((root / manifest).read_text(encoding="utf-8"))
    for frame in document.get("frames", ()):
        for relative in frame.get("products", ()):
            if str(relative).endswith(".nc"):
                with netCDF4.Dataset(root / relative) as dataset:
                    lat = np.radians(np.asarray(dataset.variables["XLAT"][:], np.float64))
                    lon = np.radians(np.asarray(dataset.variables["XLONG"][:], np.float64))
                d = np.sin((lat[:, 1:] - lat[:, :-1]) / 2) ** 2 + np.cos(lat[:, 1:]) * np.cos(lat[:, :-1]) * \
                    np.sin((lon[:, 1:] - lon[:, :-1]) / 2) ** 2
                return float(np.median(2 * 6370000.0 * np.arcsin(np.sqrt(d))))
    return None


def _main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog="python -m woof.ensemble.calibration", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    apply = sub.add_parser("apply", help="calibrate a finished product tree (ROOT/<domain>/ensemble-manifest.json)")
    apply.add_argument("root")
    apply.add_argument("--options", help="TOML file whose [ensemble.calibration] (or top level) is the table")
    apply.add_argument("--grid-spacing-m", type=float,
                       help="lattice spacing for the neighbourhood radius (default: estimated from XLAT/XLONG)")
    fit = sub.add_parser("fit", help="fit a, b, c, d per field from matched training pairs")
    fit.add_argument("--field", action="append", required=True, metavar="NAME=PAIRS.npz",
                     help="an npz with arrays mean, spread, observation (any equal shape)")
    fit.add_argument("--out", required=True)
    archive = sub.add_parser("archive", help="add matched forecast/station pairs from product trees to a training "
                                             "archive (woof.ensemble.training)")
    archive.add_argument("roots", nargs="+", metavar="ROOT")
    archive.add_argument("--out", required=True, help="archive directory: one <field>.npz per field")
    archive.add_argument("--field", action="append", help="limit to this field (repeatable)")
    archive.add_argument("--grid", action="append", default=[], metavar="DOMAIN=FILE",
                         help="the domain's wrfinput/wrfout: height screen, and required for u10/v10")
    archive.add_argument("--tolerance-minutes", type=float, default=10.0)
    archive.add_argument("--max-height-difference", type=float, default=100.0, metavar="M")
    archive.add_argument("--snapshot", help="WIS2 archive snapshot id (default: the current one)")
    archive.add_argument("--window-hours", type=float, default=24.0, help="hours of frames read at once")
    args = parser.parse_args(argv)
    if args.command == "archive":
        from woof.ensemble import training
        receipt = training.build_archive(
            args.roots, args.out, fields=tuple(args.field or training.FIELDS),
            grid_files=dict(item.partition("=")[::2] for item in args.grid),
            tolerance_minutes=args.tolerance_minutes, max_height_difference=args.max_height_difference,
            snapshot=args.snapshot, window_hours=args.window_hours)
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0
    if args.command == "fit":
        fields, report = {}, {}
        for item in args.field:
            name, _, path = item.partition("=")
            with np.load(path) as pairs:
                result = fit_ngr(pairs["mean"], pairs["spread"], pairs["observation"],
                                 truncated=name in TRUNCATED_AT_ZERO)
            fields[name] = {key: result[key] for key in PARAMETER_KEYS}
            report[name] = {**result, "training": str(path), "training_sha256": _sha256(path)}
        Path(args.out).write_text(json.dumps({"schema": PARAMETERS_SCHEMA, "fields": fields, "fit": report},
                                             indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    table = {}
    if args.options:
        import tomllib
        document = tomllib.loads(Path(args.options).read_text(encoding="utf-8"))
        table = document.get("ensemble", {}).get("calibration", document)
    options = validate(table)
    root = Path(args.root)
    manifests = sorted(path.relative_to(root) for path in root.glob("*/ensemble-manifest.json"))
    if not manifests:
        raise SystemExit(f"{root} has no <domain>/ensemble-manifest.json")
    rows = [{"domain": path.parent.name, "manifest": str(path)} for path in manifests]
    spacing = {row["domain"]: (args.grid_spacing_m if args.grid_spacing_m is not None
                               else estimate_grid_spacing(root, row["manifest"])) for row in rows}
    receipt = calibrate_run(root, {"domain_manifests": rows}, options, grid_spacing_m=spacing)
    receipt["grid_spacing_m"] = spacing
    receipt["grid_spacing_origin"] = "--grid-spacing-m" if args.grid_spacing_m is not None else "estimated from XLAT/XLONG"
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
