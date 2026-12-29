#!/usr/bin/env python3
"""Tables of CMAQ's in-line photolysis, from CSQY_DATA_<mech>, PHOT_OPTICS.dat, SEAS_STRAT_O3_MIN.F and
CSQY_DATA.F's case lists.

    python3 -I tools/chem_cmaq/build_phot_tables.py CCTM/src cracmm2 [--check]

Writes woof/cmaq/data/phot_<mech>.json and phot_optics.json; --check compares instead.  Numbers stay the
sources' decimal text rounded to binary32, as Fortran reads them."""
import argparse
import json
from pathlib import Path
import re
import struct
import sys

OUT = Path(__file__).resolve().parents[2] / "woof/cmaq/data"
# CSQY_DATA.F's parameters, in order: code of each adjustment (kernels/phot.cu, cq_csqy).
CODES = ("ACETALDEHYDE HIGHER_ALDEHYDES METHYL_VINYL_KETONE METHYL_ACROLEIN METHYL_ETHYL_KETONE METHYL_GLYOXAL_IUPAC04 "
         "ACROLEIN FORMALDEHYDE_MOLECULAR ACETONE KETONE_LEGACY KETONE_RACM2 GLYOXAL_RACM2 METHYL_GLYOXAL_LEGACY "
         "NBUTYRALDEHYDE BIACETYL ACETONE_CH3CO GLYOXAL_IUPAC_2013 CH3CHO_IUPAC2013").split()
TOP_MBAR = 9.86923267e-3 * 1000.0  # SEASONAL_STRAT_O3's PTOP on MPAS (its "mbar per Pa" is atm per 100 kPa)


def single(text):
    """Shortest decimal that rounds to the same binary32 as ``text``."""
    value = struct.unpack("f", struct.pack("f", float(text)))[0]
    for digits in range(1, 10):
        short = float(f"{value:.{digits}g}")
        if struct.unpack("f", struct.pack("f", short))[0] == value:
            return short
    raise ValueError(text)


def number(line):
    return int(line.split("=")[1])


def cases(source, start, stop):
    """{name: last assignment's right-hand side or target} of a SELECT CASE over rate names."""
    text = source[source.index(start):source.index(stop)]
    text = re.sub(r"!.*", "", text)
    text = re.sub(r"\n     &", " ", text)
    return [(re.findall(r"'([^']+)'", names), body) for names, body in
            re.findall(r"CASE\s*\(([^)]*)\)(.*?)(?=CASE|END SELECT)", text, re.S)]


def mechanism(src, folder):
    lines = (src / f"MECHS/{folder}/CSQY_DATA_{folder}").read_text().splitlines()
    count = number(lines[1])
    names = [line[:16].strip() for line in lines[3:3 + count]]
    at = 3 + count
    ntemp = number(lines[at])
    at = next(i for i, line in enumerate(lines) if line.startswith("N_INLINE_BAND"))
    nwl = number(lines[at])
    bands = [[v.strip() for v in line.split(",")] for line in lines[at + 2:at + 2 + nwl]]
    rows = {}
    strat = []
    for line in lines[at + 2 + nwl:]:
        m = re.match(r"(\S+)\s+(CS|EQY|QY)\s+([\d.]+)\s+(.*)", line)
        if not m:
            continue
        name, kind, temp, values = m.groups()
        values = [single(v) for v in values.split()]
        if len(values) != nwl:
            raise ValueError(line)
        if name == "O3_STRAT":
            strat.append([single(temp), values])
        else:
            rows.setdefault(name[:16], []).append((single(temp), values))
    source = (src / "phot/inline/CSQY_DATA.F").read_text()
    adjust = {n: CODES.index(re.search(r"CSQY_ADJUST\( IPHOT \) = (\w+)", body).group(1)) + 1
              for ns, body in cases(source, "SUBROUTINE DEFINE_CSQY_ADJUST", "END SUBROUTINE DEFINE_CSQY_ADJUST") for n in ns}
    special = {}
    for ns, body in cases(source, "SELECT CASE ( PHOTOLYSIS_RATE( IPHOT ) )", "END SUBROUTINE LOAD_CSQY_DATA"):
        target = re.search(r"\b(L\w+)\s*=\s*IPHOT", body)
        if target:
            special.update({n: target.group(1) for n in ns if n in names})
    order = json.loads((OUT / f"{folder}.json").read_text())["photolysis"]
    missing = [n for n in order if n not in rows]
    if missing:
        raise SystemExit(f"no cross sections for {missing}")
    if any(adjust.get(n) == 18 for n in order):
        raise SystemExit("CH3CHO_IUPAC2013 is not in the kernel")
    where = {special[n]: order.index(n) for n in order if n in special}
    for n in order:
        if len(rows[n]) != 2 * ntemp or any(a[0] != b[0] for a, b in zip(rows[n][::2], rows[n][1::2])):
            raise ValueError(n)
    return {"rates": order, "adjust": [adjust.get(n, 0) for n in order],
            "o3": where["LO3O3P"], "no2": where["LNO2"], "radical": where.get("LHCHOR_06", -1),
            "wavelength": [single(b[2]) for b in bands], "solar": [single(b[4]) for b in bands],
            "temperature": [[t for t, _ in rows[n][::2]] for n in order],
            "cross_section": [[[v[w] for _, v in rows[n][::2]] for w in range(nwl)] for n in order],
            "yield": [[[v[w] for _, v in rows[n][1::2]] for w in range(nwl)] for n in order],
            "strat_temperature": [t for t, _ in strat],
            "strat_o3": [[v[w] for _, v in strat] for w in range(nwl)]}


def optics(src):
    lines = (src / "phot/inline/PHOT_OPTICS.dat").read_text().splitlines()
    nwl = number(lines[0])
    out = {"wavelength": [single(line.split(",")[2]) for line in lines[16:16 + nwl]]}
    for key, tag in (("liquid", "LIQ"), ("ice", "ICE")):
        block = {}
        for line in lines:
            m = re.match(rf"\s*{tag}_(EXT|ASY|COA|DEL)\s+([\d.]+)\s+(.*)", line)
            if m:
                block.setdefault(m.group(1).lower(), []).append((single(m.group(2)), [single(v) for v in m.group(3).split()]))
        sizes = [s for s, _ in block["ext"]]
        if any([s for s, _ in rows] != sizes or any(len(v) != nwl for _, v in rows) for rows in block.values()):
            raise ValueError(tag)
        out[key] = {"size": sizes, **{k: [[v[w] for _, v in rows] for w in range(nwl)] for k, rows in block.items()}}
    at = next(i for i, line in enumerate(lines) if line.startswith("INDEX_GRASSLAND"))
    count = number(lines[at - 4])
    out["ocean"], out["sea_ice"] = number(lines[at + 1]) - 1, number(lines[at + 2]) - 1
    surfaces = []
    for i in range(count):
        coefficients = lines[at + 4 + i][35:].split()
        spectral = lines[at + 5 + count + i][31:].split()
        surfaces.append({"name": lines[at + 4 + i][4:34].strip(),
                         **dict(zip(("zenith", "season", "snow"), map(single, coefficients))),
                         "albedo": [single(v) for v in spectral[:nwl]]})
    out["surfaces"] = surfaces
    for key, tag, keep in (("usgs", "NUMB_USGS", 24), ("modis", "NUMB_MODIS_NOAH", 20)):
        at = next(i for i, line in enumerate(lines) if line.strip().startswith(tag))
        rows = [line[65:].split() for line in lines[at + 2:at + 2 + keep]]
        out[key] = [[int(a) - 1, single(b)] for a, b in rows]
    text = (src / "phot/inline/SEAS_STRAT_O3_MIN.F").read_text()
    data = {m.group(1): m.group(2) for m in re.finditer(r"DATA (\w+_PROFILE)\s*/(.*?)/", re.sub(r"\n     &", " ", text), re.S)}
    level = [float(v) for v in data["LEV_PROFILE"].split(",")]
    k = next(i for i in range(len(level) - 1) if level[i + 1] < TOP_MBAR <= level[i])
    fraction = {}
    for m in re.finditer(r"DATA \( FRAC_O3_COLUMN\( IILAT,\s*(\d+),\s*(\d+) \), IILAT = 1, NLAT_PROFILE \) /(.*?)/", text, re.S):
        if int(m.group(1)) in (k + 1, k + 2):
            fraction[int(m.group(2)), int(m.group(1))] = [single(v) for v in re.findall(r"\d\.\d+", m.group(3))]
    out["strat_minimum"] = {"time": [single(v) for v in data["TIME_PROFILE"].split(",")],
                            "level": [single(level[k]), single(level[k + 1])],
                            "fraction": [[fraction[t, k + 1], fraction[t, k + 2]] for t in range(1, 13)]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("mechanism")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    bad = 0
    for name, table in ((f"phot_{args.mechanism}.json", mechanism(args.source, args.mechanism)),
                        ("phot_optics.json", optics(args.source))):
        text = json.dumps(table, separators=(",", ":")) + "\n"
        path = OUT / name
        if args.check:
            bad += path.read_text() != text
        else:
            path.write_text(text)
            print(path, len(text))
    if bad:
        raise SystemExit("photolysis tables differ from the sources")


if __name__ == "__main__":
    main(sys.argv[1:])
