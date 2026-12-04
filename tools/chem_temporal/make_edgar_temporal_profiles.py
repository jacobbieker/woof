"""Write woof/data/chem/temporal/edgar-temporal.v1.json, WOOF's sector
temporal profiles for annual anthropogenic inventories.

The table is distilled from published data, nothing else:

* EDGAR temporal profiles (Crippa, M., Solazzo, E., Huang, G., Guizzardi, D.,
  Koffi, E., Muntean, M., Schieberle, C., Friedrich, R. and
  Janssens-Maenhout, G.: High resolution temporal profiles in the Emissions
  Database for Global Atmospheric Research, Sci. Data 7, 121, 2020,
  doi:10.1038/s41597-020-0462-2; 2026 release of the tables): monthly
  profiles per country or world region and sector
  (``EDGAR_temporal_profiles_r1.xlsx``), weekly and hourly (local time)
  profiles per country and EDGAR activity code (``auxiliary_tables.rar``);
* EDGAR v8.1 national air-pollutant totals by IPCC 2006 category for 2022
  (``EDGAR_<SPECIES>_1970_2022.zip``), the inventory edgar-v81 grids.

Both are (c) European Union, JRC, CC-BY-4.0.

Reduction.  The per-country profiles need a country map at run time, and
EDGAR's TOTALS grids are not sector-resolved, so the table carries:

* ten sector groups (ENE, IND, TRO, TNR, RCO, SOL, MNM, AGS, AWB, WST; their
  IPCC 2006 categories and EDGAR activity codes below), each with a monthly
  (12), weekly (7, Monday first) and hourly (7 x 24, local time, by weekday)
  profile per latitude band (nh: north of 23.44 N, tropics, sh: south of
  23.44 S);
* per inventory field (bc, oc, so2, co, nox, nh3, nmvoc, pm25, pm10) and
  band, each sector group's share of the band's 2022 emissions.

A band's sector profile is the emission-weighted mean of its countries'
profiles (weights: the country's 2022 emissions of that sector group summed
over the nine species, in Gg); hourly profiles are weighted by the weekly
factor of the day too, and averaged over months with the monthly fractions.
Countries are put in bands by their EDGAR/IMAGE 24-region group (BANDS
below) with the southern extratropical countries named one by one.
International aviation and shipping (EDGAR's AIR and SEA pseudo-countries,
whose profiles are flat) are left out of the shares.

Run from the worktree root with the published files in DIR (downloaded on
first use over HTTPS and checked against the pins; the .rar is unpacked with
``bsdtar``, which macOS and libarchive ship).  ``--check`` exits 1 if the
committed file differs from what this script writes.

    pixi run -e mlx python tools/chem_temporal/make_edgar_temporal_profiles.py DIR [--check]
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

OUT = Path("woof/data/chem/temporal/edgar-temporal.v1.json")

EDGAR = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EDGAR/datasets"

#: Every published file read, with its sha256 as fetched on 2026-12-03.
INPUTS = {
    "EDGAR_temporal_profiles_r1.xlsx": (
        f"{EDGAR}/temp_profile/EDGAR_temporal_profiles_r1.xlsx",
        "3c54a36cf3da421dadff7c993d739aa9d2295ba4f5c623e2be51358b9d780bfd"),
    "auxiliary_tables.rar": (
        f"{EDGAR}/temp_profile/auxiliary_tables.rar",
        "63be19d6b0791e3f0393f9a6784b8db388631acb8b8036ffe468cf409b9617a8"),
    "EDGAR_BC_1970_2022.zip": (
        f"{EDGAR}/v81_FT2022_AP_new/EDGAR_BC_1970_2022.zip",
        "ba566276d533c1738a80f2d32720f6ea270392198c9be0d95e5b3e97d4c80a90"),
    "EDGAR_CO_1970_2022.zip": (
        f"{EDGAR}/v81_FT2022_AP_new/EDGAR_CO_1970_2022.zip",
        "fc4a36c0fdf54304c1be9815f9452a51980cdce8bcd4a7702349b0acb633ef83"),
    "EDGAR_NH3_1970_2022.zip": (
        f"{EDGAR}/v81_FT2022_AP_new/EDGAR_NH3_1970_2022.zip",
        "b908a8425bbf8c2fdb9f7b4d600a301315e152fa60f6111e6c2e9fcc599409e8"),
    "EDGAR_NMVOC_1970_2022.zip": (
        f"{EDGAR}/v81_FT2022_AP_new/EDGAR_NMVOC_1970_2022.zip",
        "e25ceb744534609bc88f98d26bb1fd611cb3763e1e803a8287421a2b3ebffe5a"),
    "EDGAR_NOx_1970_2022.zip": (
        f"{EDGAR}/v81_FT2022_AP_new/EDGAR_NOx_1970_2022.zip",
        "a1c99caeb3d7323df1b78b106226b8b5814146da85cc31ec9c996369103b9864"),
    "EDGAR_OC_1970_2022.zip": (
        f"{EDGAR}/v81_FT2022_AP_new/EDGAR_OC_1970_2022.zip",
        "1eab0929c4a043817cd1b2690db5dab982ad79b70bcedc529fc55e7a522a5b29"),
    "EDGAR_PM10_1970_2022.zip": (
        f"{EDGAR}/v81_FT2022_AP_new/EDGAR_PM10_1970_2022.zip",
        "3f1d84a1489d312a3012cfa18a46ce23da6c58142f4d3196359ffd12752d7e5d"),
    "EDGAR_PM25_1970_2022.zip": (
        f"{EDGAR}/v81_FT2022_AP_new/EDGAR_PM25_1970_2022.zip",
        "4af5b9c3fcac47d0b507f5b2d8cc55eb4bb851e31fb814ed45b8a50adda6c5a3"),
    "EDGAR_SO2_1970_2022_v2.zip": (
        f"{EDGAR}/v81_FT2022_AP_new/EDGAR_SO2_1970_2022_v2.zip",
        "0c1de211e70e22c2dfe4a53b80719401f66dc44a9a3295e76cea7312fa5eac10"),
}

#: Inventory field -> its national-totals archive.
SPECIES = {"bc": "EDGAR_BC_1970_2022.zip", "oc": "EDGAR_OC_1970_2022.zip",
           "so2": "EDGAR_SO2_1970_2022_v2.zip", "co": "EDGAR_CO_1970_2022.zip",
           "nox": "EDGAR_NOx_1970_2022.zip", "nh3": "EDGAR_NH3_1970_2022.zip",
           "nmvoc": "EDGAR_NMVOC_1970_2022.zip",
           "pm25": "EDGAR_PM25_1970_2022.zip", "pm10": "EDGAR_PM10_1970_2022.zip"}

#: Sector group -> (description, IPCC 2006 category prefixes of the national
#: tables, EDGAR activity code of the weekly/hourly tables, IPCC 2006
#: prefixes selecting its monthly-profile rows, description filter or None).
SECTORS = {
    "ENE": ("power generation", ("1.A.1.a",), "ENE", ("1.A.1.a",), None),
    "IND": ("industry: fuel transformation, manufacturing combustion, fuel "
            "exploitation and industrial processes",
            ("1.A.1.bc", "1.A.2", "1.B", "2.A", "2.B", "2.C", "2.H", "5.B"),
            "IND", ("1.A.2",), None),
    "TRO": ("road transport, exhaust and resuspension", ("1.A.3.b",), "TRO",
            ("1.A.3.b",), None),
    "TNR": ("other transport: domestic aviation, rail, navigation, pipelines "
            "and off-road", ("1.A.3.a", "1.A.3.c", "1.A.3.d", "1.A.3.e"),
            "TNR", ("1.A.3.a", "1.A.3.c", "1.A.3.d", "1.A.3.e"), None),
    "RCO": ("residential, commercial and other small combustion",
            ("1.A.4", "1.A.5"), "RCO", ("1.A.4",), None),
    "SOL": ("solvent and other product use", ("2.D", "2.G"), "SOL",
            ("2.D.3",), None),
    "MNM": ("manure management", ("3.A.2",), "MNM", ("3.A.2",), None),
    "AGS": ("agricultural soils", ("3.C.2", "3.C.4", "3.C.7"), "AGS",
            ("3.C.4",), None),
    "AWB": ("agricultural waste burning", ("3.C.1",), "AWB", ("3.C.1.b",),
            "Agricultural waste burning"),
    "WST": ("waste", ("4.",), "SWD", ("4.",), None),
}

#: The national tables' C_group_IM24_sh region -> band, and the countries
#: (ISO 3166 alpha-3) south of the tropic whatever their region.
#: A band is applied by grid latitude at run time, so a region goes where
#: most of its emissions lie: "India +" in nh (the Indo-Gangetic plain and
#: Pakistan are north of the tropic; its southern cells get the tropical
#: profiles at run time), "China +" in nh although Guangdong is tropical.
NH_REGIONS = {"Canada", "USA", "OECD_Europe", "Central Europe", "Turkey",
              "Ukraine +", "Asia-Stan", "Russia +", "Middle_East",
              "Northern_Africa", "Korea", "China +", "Japan", "India +"}
TROPICAL_REGIONS = {"Mexico", "Rest Central America", "Brazil",
                    "Rest South America", "Western_Africa", "Eastern_Africa",
                    "Southern_Africa", "Southeastern Asia",
                    "Indonesia +", "Oceania"}
INTERNATIONAL = {"Int. Aviation", "Int. Shipping"}
SH_COUNTRIES = {"ARG", "CHL", "URY", "PRY", "ZAF", "LSO", "SWZ", "NAM", "BWA",
                "AUS", "NZL"}
BANDS = ("nh", "tropics", "sh")
TROPIC_DEG = 23.44

#: EDGAR's weekend types (weekdays.csv): weekday 1..7 (Monday first) ->
#: hourly day type; countries not in weekenddays.csv are type 4.
DEFAULT_WEEKEND_TYPE = "4"

YEAR_COLUMN = "Y_2022"


# --------------------------------------------------------------- inputs

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in INPUTS.items():
        path = directory / name
        if not path.is_file():
            with urllib.request.urlopen(url, timeout=300) as response:
                path.write_bytes(response.read())
        got = _sha256(path)
        if got != sha:
            raise SystemExit(f"{path}: sha256 {got}, the pin says {sha}")
    aux = directory / "auxiliary_tables"
    if not (aux / "hourly_profiles.csv").is_file():
        aux.mkdir(exist_ok=True)
        subprocess.run(["bsdtar", "-xf", str(directory / "auxiliary_tables.rar"),
                        "-C", str(aux)], check=True)


_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def _column(ref: str) -> int:
    number = 0
    for letter in re.match(r"[A-Z]+", ref).group(0):
        number = number * 26 + ord(letter) - 64
    return number - 1


def xlsx_sheet(raw: bytes, sheet: str) -> list[list]:
    """The rows of ``sheet`` of an .xlsx (stdlib only: zip + XML)."""
    with zipfile.ZipFile(__import__("io").BytesIO(raw)) as book:
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            for item in ET.fromstring(book.read("xl/sharedStrings.xml")):
                shared.append("".join(t.text or "" for t in item.iter(f"{_NS}t")))
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        rels = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in rels}
        member = None
        for node in workbook.find(f"{_NS}sheets"):
            if node.get("name") == sheet:
                member = "xl/" + targets[node.get(_REL)].lstrip("/").removeprefix("xl/")
        if member is None:
            raise SystemExit(f"no sheet {sheet!r}")
        out = []
        for row in ET.fromstring(book.read(member)).iter(f"{_NS}row"):
            cells = {}
            for cell in row.findall(f"{_NS}c"):
                value = cell.find(f"{_NS}v")
                kind = cell.get("t")
                if value is None:
                    text = cell.find(f"{_NS}is")
                    item = (None if text is None else
                            "".join(t.text or "" for t in text.iter(f"{_NS}t")))
                elif kind == "s":
                    item = shared[int(value.text)]
                elif kind in ("str", "inlineStr", "e"):
                    item = value.text
                else:
                    item = float(value.text)
                cells[_column(cell.get("r"))] = item
            width = max(cells) + 1 if cells else 0
            out.append([cells.get(k) for k in range(width)])
        return out


def national(directory: Path):
    """``({field: {(iso, group): Gg}}, {iso: band})`` for 2022."""
    def group_of(code):
        for name, spec in SECTORS.items():
            if any(code.startswith(prefix) for prefix in spec[1]):
                return name
        return None

    emissions, bands = {}, {}
    for field, archive in SPECIES.items():
        with zipfile.ZipFile(directory / archive) as outer:
            member = next(n for n in outer.namelist() if n.endswith(".xlsx"))
            rows = xlsx_sheet(outer.read(member), "IPCC 2006")
        header_at = next(i for i, r in enumerate(rows) if r and r[0] == "IPCC_annex")
        header = rows[header_at]
        col = {name: header.index(name) for name in (
            "C_group_IM24_sh", "Country_code_A3",
            "ipcc_code_2006_for_standard_report", YEAR_COLUMN)}
        table = emissions[field] = defaultdict(float)
        for row in rows[header_at + 1:]:
            if len(row) <= col[YEAR_COLUMN] or not row[col[YEAR_COLUMN]]:
                continue
            region, iso = row[col["C_group_IM24_sh"]], row[col["Country_code_A3"]]
            if region in INTERNATIONAL:
                continue
            code = row[col["ipcc_code_2006_for_standard_report"]]
            group = group_of(code)
            if group is None:
                raise SystemExit(f"{archive}: IPCC 2006 {code!r} is in no group")
            if iso in SH_COUNTRIES:
                band = "sh"
            elif region in NH_REGIONS:
                band = "nh"
            elif region in TROPICAL_REGIONS:
                band = "tropics"
            else:
                raise SystemExit(f"{archive}: region {region!r} ({iso}) has no band")
            bands[iso] = band
            table[(iso, group)] += float(row[col[YEAR_COLUMN]])
    return emissions, bands


def monthly(directory: Path):
    """``{(iso, group): [12 fractions]}`` from the 2026 monthly sheet: the
    country's own rows (the latest year) where it has them, else its world
    region's; the mean of a group's matching rows, normalised to sum 1."""
    raw = (directory / "EDGAR_temporal_profiles_r1.xlsx").read_bytes()
    regions = {}
    for row in xlsx_sheet(raw, "countries and regions")[1:]:
        if row and row[0] and len(row) > 2 and row[2] is not None:
            regions[row[0]] = str(int(row[2]))
    rows = xlsx_sheet(raw, "monthly temporal profiles")
    header_at = next(i for i, r in enumerate(rows) if r and r[0] == "Region/country")
    by_key = defaultdict(list)
    for row in rows[header_at + 1:]:
        if not row or row[0] is None or len(row) < 17:
            continue
        key = row[0] if isinstance(row[0], str) else str(int(row[0]))
        by_key[key].append(row)

    def pick(rows_, group):
        _d, _c, _a, prefixes, description = SECTORS[group]
        hits = [r for r in rows_ if isinstance(r[3], str)
                and any(r[3].startswith(p) for p in prefixes)
                and (description is None or str(r[1]).startswith(description))]
        if not hits:
            return None
        latest = max(float(r[4] or 0.0) for r in hits)
        hits = [r for r in hits if float(r[4] or 0.0) == latest]
        sums = [sum(float(v) for v in r[5:17]) for r in hits]
        profile = [sum(float(r[5 + m]) / s for r, s in zip(hits, sums)) / len(hits)
                   for m in range(12)]
        return profile

    def profile(iso, group):
        return (pick(by_key.get(iso, ()), group)
                or pick(by_key.get(regions.get(iso, ""), ()), group)
                or pick(by_key.get("0", ()), group)
                or [1.0 / 12.0] * 12)
    return profile


def weekly_hourly(directory: Path):
    aux = directory / "auxiliary_tables"
    with (aux / "weekdays.csv").open(newline="") as stream:
        daytypes = defaultdict(dict)
        for row in csv.DictReader(stream, delimiter=";"):
            daytypes[row["Weekend_type_id"]][int(row["Weekday_id"])] = row["Daytype_id"]
    with (aux / "weekenddays.csv").open(newline="") as stream:
        weekend = {row["Country_code_A3"]: row["Weekend_type_id"]
                   for row in csv.DictReader(stream, delimiter=";")}
    weekly = defaultdict(dict)
    with (aux / "weekly_profiles.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            weekly[(row["Country_code_A3"], row["activity_code"])][
                int(row["Weekday_id"])] = float(row["daily_factor"])
    hourly = defaultdict(dict)
    with (aux / "hourly_profiles.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            hourly[(row["Country_code_A3"], row["activity_code"])][
                (int(row["month_id"]), row["Daytype_id"])] = [
                    float(row[f"h{h}"]) for h in range(1, 25)]

    def week(iso, code):
        days = weekly.get((iso, code))
        if not days or len(days) != 7:
            return [1.0] * 7
        total = sum(days.values())
        return [7.0 * days[d] / total for d in range(1, 8)]

    def day(iso, code, months):
        """7 x 24 local-time factors (mean 1 per day), month-weighted."""
        table = hourly.get((iso, code))
        kinds = daytypes[weekend.get(iso, DEFAULT_WEEKEND_TYPE)]
        out = []
        for weekday in range(1, 8):
            kind = kinds[weekday]
            acc = [0.0] * 24
            weight = 0.0
            for month in range(1, 13):
                hours = None if table is None else table.get((month, kind))
                if hours is None:
                    continue
                total = sum(hours)
                for h in range(24):
                    acc[h] += months[month - 1] * 24.0 * hours[h] / total
                weight += months[month - 1]
            out.append([a / weight for a in acc] if weight else [1.0] * 24)
        return out
    return week, day


# -------------------------------------------------------------- reduction

def _round(values, digits=6):
    return [float(f"{v:.{digits}g}") for v in values]


def build(directory: Path) -> dict:
    emissions, bands = national(directory)
    month_of = monthly(directory)
    week_of, day_of = weekly_hourly(directory)
    mass = defaultdict(float)
    for table in emissions.values():
        for key, value in table.items():
            mass[key] += value
    sectors = {}
    for group, (description, ipcc, code, mprefix, mdesc) in SECTORS.items():
        profiles = {}
        for band in BANDS:
            members = [(iso, mass[(iso, group)]) for iso, b in sorted(bands.items())
                       if b == band and mass[(iso, group)] > 0.0]
            total = sum(w for _i, w in members)
            if not total:
                raise SystemExit(f"{group}/{band}: no emissions")
            months = [0.0] * 12
            week = [0.0] * 7
            day = [[0.0] * 24 for _ in range(7)]
            for iso, weight in members:
                m = month_of(iso, group)
                w = week_of(iso, code)
                d = day_of(iso, code, m)
                for k in range(12):
                    months[k] += weight * m[k] / total
                for k in range(7):
                    week[k] += weight * w[k] / total
                    for h in range(24):
                        day[k][h] += weight * w[k] * d[k][h]
            msum, wsum = sum(months), sum(week)
            profiles[band] = {
                "monthly": _round([v / msum for v in months]),
                "weekly": _round([7.0 * v / wsum for v in week]),
                "hourly": [_round([24.0 * v / sum(row) for v in row])
                           for row in day]}
        sectors[group] = {"description": description, "ipcc_2006": list(ipcc),
                          "edgar_activity_code": code,
                          "monthly_rows_ipcc_2006": list(mprefix),
                          "profiles": profiles}
    shares = {}
    for field, table in emissions.items():
        shares[field] = {}
        for band in BANDS:
            sums = {g: sum(v for (iso, grp), v in table.items()
                           if grp == g and bands[iso] == band) for g in SECTORS}
            total = sum(sums.values())
            shares[field][band] = {g: float(f"{sums[g] / total:.6g}") for g in SECTORS}
    return {
        "schema": "woof.chem.temporal_profiles.v1",
        "name": "edgar",
        "description": (
            "Sector temporal profiles (monthly, day-of-week, hour of the local "
            "day) for annual anthropogenic inventories, reduced from the EDGAR "
            "temporal profiles to ten sector groups in three latitude bands, "
            "and each inventory field's 2022 sector shares per band from the "
            "EDGAR v8.1 national totals.  Generated by "
            "tools/chem_temporal/make_edgar_temporal_profiles.py."),
        "citation": (
            "Crippa, M., Solazzo, E., Huang, G., Guizzardi, D., Koffi, E., "
            "Muntean, M., Schieberle, C., Friedrich, R. and Janssens-Maenhout, "
            "G.: High resolution temporal profiles in the Emissions Database "
            "for Global Atmospheric Research, Sci. Data 7, 121, 2020, "
            "doi:10.1038/s41597-020-0462-2 (tables as published in 2026); "
            "EDGAR v8.1 air pollutant national totals, European Commission "
            "JRC, https://edgar.jrc.ec.europa.eu/dataset_ap81"),
        "licence": ("CC-BY-4.0 (EDGAR copyright notice, (c) European Union "
                    "1995-2026, Commission Decision 2011/833/EU)"),
        "inputs": {name: {"url": url, "sha256": sha}
                   for name, (url, sha) in INPUTS.items()},
        "bands": {"nh": {"lat_min": TROPIC_DEG},
                  "tropics": {"lat_min": -TROPIC_DEG, "lat_max": TROPIC_DEG},
                  "sh": {"lat_max": -TROPIC_DEG}},
        "band_regions": {"nh": sorted(NH_REGIONS),
                         "tropics": sorted(TROPICAL_REGIONS),
                         "sh_countries": sorted(SH_COUNTRIES)},
        "conventions": {
            "monthly": "fraction of the annual total per calendar month, Jan..Dec",
            "weekly": "relative daily factor, Monday..Sunday, mean 1",
            "hourly": ("relative factor per local hour 00-01..23-24, one row "
                       "per weekday Monday..Sunday, each row mean 1"),
            "shares": "fraction of the band's 2022 emissions of the field",
            "weights": ("country weights: 2022 emissions of the sector group "
                        "summed over the nine species, Gg"),
            "excluded": "international aviation and shipping (AIR, SEA)"},
        "sectors": sectors,
        "shares": shares,
    }


def text(directory: Path) -> str:
    """The file's text: indented, each list of numbers on one line."""
    raw = json.dumps(build(directory), indent=1)
    return re.sub(r"\[\s*([-+0-9.eE,\s]+?)\s*\]",
                  lambda m: "[" + ", ".join(v.strip() for v in m.group(1).split(","))
                  + "]", raw) + "\n"


def main(argv) -> int:
    args = [a for a in argv if not a.startswith("--")]
    if len(args) != 1:
        print(__doc__)
        return 2
    directory = Path(args[0])
    fetch(directory)
    out = text(directory)
    if "--check" in argv:
        return 0 if OUT.read_text(encoding="utf-8") == out else 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(out, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
