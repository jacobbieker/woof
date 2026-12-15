"""Full Lower-48 CONUS WSR-88D NEXRAD site registry (144 operational sites) and coverage selectors.

Fork ("RDA anywhere" item A9): :data:`OUTLYING_SITES` adds the 16 WSR-88Ds outside the lower 48 whose Level II
volumes are in the same NODD bucket (``unidata-nexrad-level2``) and decode with the same decoder: Alaska, Hawaii,
Puerto Rico, Guam and the DoD sites in Korea and Okinawa.  :data:`NEXRAD_SITES` stays the lower-48 table, and every
selector takes it by default, so a CONUS run selects the radars it always did; :func:`sites_for_box` hands the
extended table (:data:`ALL_SITES`) only to a box that leaves upstream's CONUS rectangle.
"""
from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Tuple

KBMX_NINE_RADARS: Tuple[str, ...] = (
    "KBMX", "KHTX", "KGWX", "KMXX", "KDGX", "KOHX", "KFFC", "KEOX", "KMOB",
)

# All 144 operational Lower-48 CONUS WSR-88D sites: (lat_deg, lon_deg, antenna_alt_m_msl)
NEXRAD_SITES: Dict[str, Tuple[float, float, float]] = {
    "KABR": (45.456, -98.413, 421.5),
    "KABX": (35.15, -106.824, 1813.9),
    "KAKQ": (36.984, -77.008, 77.4),
    "KAMA": (35.233, -101.709, 1128.7),
    "KAMX": (25.611, -80.413, 33.8),
    "KAPX": (44.906, -84.72, 475.8),
    "KARX": (43.823, -91.191, 413.6),
    "KATX": (48.195, -122.496, 195.7),
    "KBBX": (39.496, -121.632, 67.4),
    "KBGM": (42.2, -75.985, 519.1),
    "KBHX": (40.499, -124.292, 766.9),
    "KBIS": (46.771, -100.76, 534.9),
    "KBLX": (45.854, -108.607, 1128.7),
    "KBMX": (33.172, -86.77, 231.3),
    "KBOX": (41.956, -71.137, 70.4),
    "KBRO": (25.916, -97.419, 26.5),
    "KBUF": (42.949, -78.737, 240.8),
    "KBYX": (24.597, -81.703, 27.1),
    "KCAE": (33.949, -81.119, 104.9),
    "KCBW": (46.039, -67.806, 261.8),
    "KCBX": (43.49, -116.236, 966.5),
    "KCCX": (40.923, -78.004, 757.7),
    "KCLE": (41.413, -81.86, 262.1),
    "KCLX": (32.655, -81.042, 69.5),
    "KCRP": (27.784, -97.511, 43.3),
    "KCXX": (44.511, -73.166, 131.4),
    "KCYS": (41.152, -104.806, 1887.3),
    "KDAX": (38.501, -121.678, 43.9),
    "KDDC": (37.761, -99.969, 814.1),
    "KDFX": (29.273, -100.28, 364.5),
    "KDGX": (32.28, -89.984, 185.6),
    "KDIX": (39.947, -74.411, 70.1),
    "KDLH": (46.837, -92.21, 470.0),
    "KDMX": (41.731, -93.723, 333.5),
    "KDOX": (38.826, -75.44, 49.7),
    "KDTX": (42.7, -83.472, 370.6),
    "KDVN": (41.612, -90.581, 259.4),
    "KDYX": (32.538, -99.254, 481.9),
    "KEAX": (38.81, -94.264, 334.7),
    "KEMX": (31.894, -110.63, 1621.2),
    "KENX": (42.586, -74.064, 589.5),
    "KEOX": (31.46, -85.459, 163.7),
    "KEPZ": (31.873, -106.698, 1285.6),
    "KESX": (35.701, -114.891, 1508.2),
    "KEVX": (30.565, -85.922, 67.7),
    "KEWX": (29.704, -98.029, 233.5),
    "KEYX": (35.098, -117.561, 875.7),
    "KFCX": (37.024, -80.274, 903.7),
    "KFDR": (34.362, -98.977, 399.6),
    "KFDX": (34.634, -103.619, 1432.0),
    "KFFC": (33.363, -84.566, 296.3),
    "KFSD": (43.588, -96.729, 455.7),
    "KFSX": (34.574, -111.198, 2290.3),
    "KFTG": (39.786, -104.546, 1709.9),
    "KFWS": (32.573, -97.303, 236.5),
    "KGGW": (48.206, -106.625, 726.6),
    "KGJX": (39.062, -108.214, 3078.5),
    "KGLD": (39.367, -101.7, 1132.9),
    "KGRB": (44.499, -88.111, 250.5),
    "KGRK": (30.722, -97.383, 183.5),
    "KGRR": (42.894, -85.545, 266.7),
    "KGSP": (34.883, -82.22, 325.5),
    "KGWX": (33.897, -88.329, 179.5),
    "KGYX": (43.891, -70.256, 144.2),
    "KHDC": (30.5193, -90.4074, 47.0),
    "KHDX": (33.077, -106.12, 1301.5),
    "KHGX": (29.472, -95.079, 35.1),
    "KHNX": (36.314, -119.632, 103.6),
    "KHPX": (36.737, -87.285, 190.2),
    "KHTX": (34.931, -86.084, 566.6),
    "KICT": (37.654, -97.443, 427.6),
    "KICX": (37.591, -112.862, 3278.4),
    "KILN": (39.42, -83.822, 356.6),
    "KILX": (40.15, -89.337, 222.5),
    "KIND": (39.708, -86.28, 270.4),
    "KINX": (36.175, -95.564, 228.3),
    "KIWA": (33.289, -111.67, 434.6),
    "KIWX": (41.359, -85.7, 321.6),
    "KJAX": (30.485, -81.702, 48.5),
    "KJGX": (32.675, -83.351, 188.4),
    "KJKL": (37.591, -83.313, 445.3),
    "KLBB": (33.654, -101.814, 1029.6),
    "KLCH": (30.125, -93.216, 41.5),
    "KLGX": (47.116, -124.107, 111.6),
    "KLIX": (30.337, -89.825, 54.6),
    "KLNX": (41.958, -100.576, 948.5),
    "KLOT": (41.604, -88.085, 231.6),
    "KLRX": (40.74, -116.803, 2101.6),
    "KLSX": (38.699, -90.683, 219.8),
    "KLTX": (33.989, -78.429, 44.2),
    "KLVX": (37.975, -85.944, 253.9),
    "KLWX": (38.976, -77.487, 123.1),
    "KLZK": (34.836, -92.262, 197.8),
    "KMAF": (31.943, -102.189, 902.5),
    "KMAX": (42.081, -122.717, 2302.2),
    "KMBX": (48.393, -100.864, 484.6),
    "KMHX": (34.776, -76.876, 43.9),
    "KMKX": (42.968, -88.551, 311.5),
    "KMLB": (28.113, -80.654, 45.4),
    "KMOB": (30.679, -88.24, 88.1),
    "KMPX": (44.849, -93.565, 335.6),
    "KMQT": (46.531, -87.548, 464.8),
    "KMRX": (36.168, -83.402, 437.1),
    "KMSX": (47.041, -113.986, 2431.7),
    "KMTX": (41.263, -112.448, 2009.5),
    "KMUX": (37.155, -121.898, 1082.0),
    "KMVX": (47.528, -97.325, 329.2),
    "KMXX": (32.537, -85.79, 170.7),
    "KNKX": (32.919, -117.041, 320.6),
    "KNQA": (35.345, -89.873, 132.6),
    "KOAX": (41.32, -96.367, 384.0),
    "KOHX": (36.247, -86.563, 206.0),
    "KOKX": (40.865, -72.864, 60.4),
    "KOTX": (47.681, -117.626, 746.5),
    "KPAH": (37.068, -88.772, 153.9),
    "KPBZ": (40.532, -80.218, 385.9),
    "KPDT": (45.691, -118.853, 481.6),
    "KPOE": (31.155, -92.976, 143.9),
    "KPUX": (38.46, -104.181, 1634.6),
    "KRAX": (35.665, -78.49, 140.5),
    "KRGX": (39.754, -119.462, 2559.1),
    "KRIW": (43.066, -108.477, 1716.9),
    "KRLX": (38.311, -81.723, 369.4),
    "KRTX": (45.715, -122.965, 526.7),
    "KSFX": (43.106, -112.686, 1383.5),
    "KSGF": (37.235, -93.4, 419.1),
    "KSHV": (32.451, -93.841, 117.7),
    "KSJT": (31.371, -100.492, 610.8),
    "KSOX": (33.818, -117.636, 946.4),
    "KSRX": (35.29, -94.362, 224.6),
    "KTBW": (27.705, -82.402, 37.2),
    "KTFX": (47.46, -111.385, 1159.5),
    "KTLH": (30.398, -84.329, 53.6),
    "KTLX": (35.333, -97.278, 389.2),
    "KTWX": (38.997, -96.232, 431.3),
    "KTYX": (43.756, -75.68, 597.4),
    "KUDX": (44.125, -102.83, 973.5),
    "KUEX": (40.321, -98.442, 627.0),
    "KVAX": (30.89, -83.002, 100.6),
    "KVBX": (34.839, -120.398, 412.7),
    "KVNX": (36.741, -98.128, 383.4),
    "KVTX": (34.412, -119.179, 855.6),
    "KVWX": (38.26, -87.724, 191.1),
    "KYUX": (32.495, -114.656, 72.8),
}

# Fork (A9): the WSR-88Ds outside the lower 48 (lat_deg, lon_deg, antenna_alt_m_msl).  Coordinates and elevations
# are NCEI HOMR's NEXRAD station list (nexrad-stations.txt; ELEV in feet times 0.3048), which agrees with the
# site block (VOL: latitude, longitude, height plus feedhorn) of each site's Level II volumes in
# unidata-nexrad-level2 (checked 2026-12-15: every site to 1e-4 degree and 1.3 m).  RKJK and RODN post volumes
# on some days only.  Lajes (LPLA, Azores) is in the station list but has no volumes in the bucket, so it is left out.
OUTLYING_SITES: Dict[str, Tuple[float, float, float]] = {
    # Alaska (FAA)
    "PABC": (60.792, -161.876, 58.8),
    "PACG": (56.853, -135.529, 82.9),
    "PAEC": (64.511, -165.295, 27.4),
    "PAHG": (60.726, -151.351, 108.5),
    "PAIH": (59.461, -146.303, 40.2),
    "PAKC": (58.679, -156.629, 43.9),
    "PAPD": (65.035, -147.501, 825.1),
    # Hawaii
    "PHKI": (21.894, -159.553, 103.6),
    "PHKM": (20.125, -155.778, 1208.8),
    "PHMO": (21.133, -157.18, 440.1),
    "PHWA": (19.095, -155.569, 445.3),
    # Puerto Rico
    "TJUA": (18.116, -66.078, 901.6),
    # Guam (Andersen AFB)
    "PGUA": (13.456, 144.811, 117.7),
    # Korea (Kunsan AB, Camp Humphreys) and Okinawa (Kadena AB)
    "RKJK": (35.924, 126.622, 58.5),
    "RKSG": (37.208, 127.286, 463.6),
    "RODN": (26.308, 127.903, 125.6),
}

#: Every WSR-88D RDA knows: the lower 48 and the outlying sites.
ALL_SITES: Dict[str, Tuple[float, float, float]] = {**NEXRAD_SITES, **OUTLYING_SITES}

#: Upstream's CONUS rectangle (the fast recipe's start_analysis.domain_guard): a box inside it selects from the
#: lower-48 table alone, as upstream did (:func:`sites_for_box`).
CONUS_LAT_BOUNDS = (24.0, 50.0)
CONUS_LON_BOUNDS = (-126.0, -66.0)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def find_covering_radars(
    lat_c: float,
    lon_c: float,
    radius_km: float = 220.0,
    max_range_km: float = 230.0,
    sites: Optional[Mapping[str, Tuple[float, float, float]]] = None,
) -> List[Tuple[str, float, float, float, float]]:
    """Return [(icao, dist_km, lat, lon, alt_m), ...] sorted by distance from (lat_c, lon_c).
    ``sites``: the table to search (the lower-48 :data:`NEXRAD_SITES` by default)."""
    cutoff = radius_km + max_range_km
    hits: List[Tuple[str, float, float, float, float]] = []
    for icao, (slat, slon, salt) in (NEXRAD_SITES if sites is None else sites).items():
        d = haversine_km(lat_c, lon_c, slat, slon)
        if d <= cutoff:
            hits.append((icao, round(d, 2), slat, slon, salt))
    hits.sort(key=lambda x: x[1])
    return hits


def point_to_box_km(lat: float, lon: float, west: float, east: float, south: float, north: float) -> float:
    """Minimum great-circle distance (km) from (lat, lon) to the lat/lon rectangle [west,east]x[south,north]."""
    clat = min(max(lat, south), north)
    clon = min(max(lon, west), east)
    return haversine_km(lat, lon, clat, clon)


def find_covering_radars_for_box(
    west: float,
    east: float,
    south: float,
    north: float,
    max_range_km: float = 230.0,
    sites: Optional[Mapping[str, Tuple[float, float, float]]] = None,
) -> List[Tuple[str, float, float, float, float]]:
    """Return all CONUS WSR-88D sites whose max_range_km beam reaches the box [west,east]x[south,north].
    Sorted by distance from box center.  ``sites``: the table to search (the lower-48 :data:`NEXRAD_SITES` by
    default; :data:`ALL_SITES` or :func:`sites_for_box` for the outlying sites too)."""
    c_lat = 0.5 * (south + north)
    c_lon = 0.5 * (west + east)
    hits: List[Tuple[str, float, float, float, float]] = []
    for icao, (slat, slon, salt) in (NEXRAD_SITES if sites is None else sites).items():
        if point_to_box_km(slat, slon, west, east, south, north) <= max_range_km:
            d_center = haversine_km(c_lat, c_lon, slat, slon)
            hits.append((icao, round(d_center, 2), slat, slon, salt))
    hits.sort(key=lambda x: x[1])
    return hits


def inside_conus_box(west: float, east: float, south: float, north: float) -> bool:
    """The box lies inside upstream's CONUS rectangle (:data:`CONUS_LAT_BOUNDS`, :data:`CONUS_LON_BOUNDS`)."""
    return (CONUS_LAT_BOUNDS[0] <= south <= north <= CONUS_LAT_BOUNDS[1]
            and CONUS_LON_BOUNDS[0] <= west <= east <= CONUS_LON_BOUNDS[1])


def sites_for_box(west: float, east: float, south: float, north: float) -> Dict[str, Tuple[float, float, float]]:
    """The site table an observation builder searches for this box: upstream's lower-48 table inside the CONUS
    rectangle (so a CONUS build selects exactly the radars it always did), every WSR-88D (:data:`ALL_SITES`)
    elsewhere.  No WSR-88D lies within range of the 180th meridian, so a box that leaves the CONUS rectangle
    needs no wrap."""
    return NEXRAD_SITES if inside_conus_box(west, east, south, north) else ALL_SITES
