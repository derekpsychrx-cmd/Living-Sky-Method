"""
The Living Sky Method™: A 3D.Caruso™ Stellar-Midpoint Framework of Astronomical Alchemy™ (v5.0)
© 2026 Derek Sebastian Caruso. All Rights Reserved.

Multi-Profile & Custom Chart Edition:
  - Press [1] or Return -> Runs Derek S. Caruso (100% Offline JPL + NASA Verified)
  - Press [2]           -> Interactive custom chart builder for any person/date/city
                           (Auto-converts local timezone via zoneinfo + saves named PDFs!)
  - Saves all PNGs & Landscape PDFs cleanly into ~/Desktop/Astrology_Charts/
"""

import json
import os
import re
import ssl
import subprocess
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Wedge
from skyfield.api import Loader, Star, load_constellation_map, position_of_radec, wgs84
from skyfield.framelib import true_equator_and_equinox_of_date

MU_EARTH_MOON_KM3_S2 = 398600.4418 + 4902.800066

ECLIPTIC_13_SIGNS = {
    "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra",
    "Scorpius", "Ophiuchus", "Sagittarius", "Capricornus", "Aquarius", "Pisces",
}

CONSTELLATION_STARS = {
    "Scorpius": [
        ("Antares", 16.4901, -26.4320),
        ("Dschubba", 16.0056, -22.6217),
        ("Graffias", 16.0906, -19.8055),
        ("Shaula", 17.5600, -37.1038),
    ],
    "Ophiuchus": [
        ("Sabik", 17.1732, -15.7249),
        ("Zeta Oph", 16.6196, -10.5671),
        ("Yed Prior", 16.2392, -3.6943),
        ("Cebalrai", 17.7241, 4.5673),
    ],
    "Sagittarius": [
        ("Alnasl", 18.0968, -30.4241),
        ("Kaus Media", 18.3499, -29.8281),
        ("Nunki", 18.9211, -26.2967),
        ("Rukbat", 19.3981, -40.6159),
    ],
    "Virgo": [
        ("Spica", 13.4199, -11.1613),
        ("Porrima", 12.6941, -1.4494),
        ("Vindemiatrix", 13.0362, 10.9591),
        ("Syrma", 14.2770, -6.0005),
    ],
    "Aquarius": [
        ("Sadalmelik", 22.0964, -0.3198),
        ("Sadalsuud", 21.5258, -5.5712),
        ("Skat", 22.9119, -15.8206),
        ("Hydor", 22.3638, -7.7810),
    ],
    "Leo": [
        ("Regulus", 10.1395, 11.9672),
        ("Algieba", 10.3328, 19.8415),
        ("Zosma", 11.2351, 20.5237),
        ("Denebola", 11.8177, 14.5721),
    ],
    "Cancer": [
        ("Asellus Australis", 8.7449, 18.1543),
        ("Acubens", 8.9748, 11.8576),
        ("Asellus Borealis", 8.7185, 21.4685),
        ("Altarf", 8.2752, 9.1856),
    ],
    "Gemini": [
        ("Pollux", 7.7553, 28.0262),
        ("Castor", 7.5767, 31.8883),
        ("Alhena", 6.6285, 16.3993),
        ("Mebsuta", 6.7322, 25.1311),
    ],
    "Taurus": [
        ("Aldebaran", 4.5987, 16.5093),
        ("Elnath", 5.4382, 28.6075),
        ("Alcyone", 3.7906, 24.1051),
        ("Ain", 4.4769, 19.1804),
    ],
    "Aries": [
        ("Hamal", 2.1196, 23.4628),
        ("Sheratan", 1.9107, 20.8080),
        ("Mesarthim", 1.8924, 19.2942),
        ("Botein", 3.1932, 19.7268),
    ],
    "Pisces": [
        ("Alrescha", 2.0332, 2.7586),
        ("Omega Psc", 23.9885, 6.8634),
        ("Iota Psc", 23.6660, 5.6263),
        ("Lambda Psc", 23.7024, 1.7750),
    ],
    "Capricornus": [
        ("Deneb Algedi", 21.7836, -16.1273),
        ("Algiedi", 20.3001, -12.5449),
        ("Dabih", 20.3496, -14.7815),
        ("Nashira", 21.6684, -16.6625),
    ],
    "Libra": [
        ("Zubenelgenubi", 14.8480, -16.0418),
        ("Zubeneschamali", 15.2834, -9.3829),
        ("Brachium", 15.0682, -25.2821),
        ("Upsilon Lib", 15.6194, -28.1345),
    ],
}


def _cluster_unit(pos) -> np.ndarray:
    v = pos.xyz.au
    return v / np.linalg.norm(v)


def _cluster_ang_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0))))


def build_cluster_vectors(observer, t, star_map=CONSTELLATION_STARS) -> dict:
    clusters = {}
    for sign, stars in star_map.items():
        vecs = np.array([
            _cluster_unit(observer.at(t).observe(Star(ra_hours=ra_h, dec_degrees=dec_deg)))
            for _, ra_h, dec_deg in stars
        ])
        centroid = np.mean(vecs, axis=0)
        centroid /= np.linalg.norm(centroid)
        clusters[sign] = {"members": vecs, "centroid": centroid}
    return clusters


def score_vector_against_clusters(body_vec: np.ndarray, clusters: dict) -> dict:
    nearest_scores = []
    center_scores = []
    for sign, data in clusters.items():
        min_d = min(_cluster_ang_deg(body_vec, m) for m in data["members"])
        cen_d = _cluster_ang_deg(body_vec, data["centroid"])
        nearest_scores.append((sign, min_d))
        center_scores.append((sign, cen_d))

    nearest_sign, nearest_deg = min(nearest_scores, key=lambda x: x[1])
    center_sign, center_deg = min(center_scores, key=lambda x: x[1])
    return {
        "primary_sign": nearest_sign,
        "nearest_sign": nearest_sign,
        "nearest_deg": nearest_deg,
        "center_sign": center_sign,
        "center_deg": center_deg,
        "split": nearest_sign != center_sign,
    }


BASE_DIR = os.path.expanduser("~/Desktop/Astrology_Charts")


PROPRIETARY_FOOTER_TEXT = (
    "The Living Sky Method™: A 3D.Caruso™ Stellar-Midpoint Framework of Astronomical Alchemy™ | "
    "© 2026 Derek Sebastian Caruso. All Rights Reserved.\n"
    "Licensed strictly for personal, non-commercial use. Unauthorized reproduction, commercial distribution, "
    "or reverse engineering of 3D.Caruso™ algorithms is prohibited."
)


def add_proprietary_footer(fig) -> None:
    """Reserves bottom margin and embeds the proprietary trademark & copyright notice."""
    fig.subplots_adjust(bottom=0.14)
    fig.text(
        0.5, 0.012,
        PROPRIETARY_FOOTER_TEXT,
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#9CA3AF",
        alpha=0.88,
        linespacing=1.35,
    )


# ---------------------------------------------------------------------------
# 1. Preset Profiles & Ephemeris Loader
# ---------------------------------------------------------------------------
PRESET_PROFILES = {
    "1": {
        "name": "Derek S. Caruso",
        "subtitle": "Dec 13, 1986 · 12:36 AM EST\nOyster Bay, NY",
        "slug": "derek_caruso",
        "utc_tuple": (1986, 12, 13, 5, 36, 0),
        "lat_deg": 40.8656,
        "lon_east_deg": -73.5321,
        "elev_m": 15.0,
        "embedded_asteroids": [
            {"label": "Ceres",  "ra_h": 16.8964, "dec_d": -22.971, "lon": 254.02, "lat": -0.74},
            {"label": "Pallas", "ra_h": 15.9311, "dec_d": +2.036,  "lon": 232.91, "lat": +20.77},
            {"label": "Juno",   "ra_h": 19.9206, "dec_d": -19.155, "lon": 297.28, "lat": +1.57},
            {"label": "Vesta",  "ra_h": 0.7328,  "dec_d": -6.536,  "lon": 7.12,   "lat": -10.23},
            {"label": "Chiron", "ra_h": 5.2903,  "dec_d": +17.272, "lon": 79.67,  "lat": -5.80},
        ],
    },
}


def load_ephemeris_safely() -> tuple:
    data_dir = os.path.join(BASE_DIR, "skyfield_data")
    os.makedirs(data_dir, exist_ok=True)
    loader = Loader(data_dir)
    bsp_path = os.path.join(data_dir, "de421.bsp")

    if os.path.exists(bsp_path) and os.path.getsize(bsp_path) < 16_000_000:
        os.remove(bsp_path)

    ts = loader.timescale()
    eph = loader("de421.bsp")
    return ts, eph


def try_fetch_horizons_asteroids(
    utc_dt: datetime, lat_deg: float, lon_east_deg: float, slug: str
) -> list[dict]:
    """
    Optional live NASA JPL Horizons lookup for custom profiles (cached per slug).
    Never crashes: if offline or NASA times out, returns [] gracefully so all
    planets, angles, nodes, and Lilith still plot cleanly!
    """
    cache_file = os.path.join(BASE_DIR, "skyfield_data", f"horizons_{slug}.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE

    start_str = utc_dt.strftime("%Y-%m-%d %H:%M")
    stop_dt = datetime.fromtimestamp(utc_dt.timestamp() + 60, tz=utc_dt.tzinfo)
    stop_str = stop_dt.strftime("%Y-%m-%d %H:%M")

    results = []
    try:
        print("Fetching exact asteroid positions from NASA JPL Horizons (optional)...")
        for cmd, label in [("1;", "Ceres"), ("2;", "Pallas"), ("3;", "Juno"), ("4;", "Vesta"), ("2060;", "Chiron")]:
            params = {
                "format": "json",
                "COMMAND": f"'{cmd}'",
                "OBJ_DATA": "'NO'",
                "MAKE_EPHEM": "'YES'",
                "EPHEM_TYPE": "'OBSERVER'",
                "CENTER": "'coord@399'",
                "COORD_TYPE": "'GEODETIC'",
                "SITE_COORD": f"'{lon_east_deg:.4f},{lat_deg:.4f},0.015'",
                "START_TIME": f"'{start_str}'",
                "STOP_TIME": f"'{stop_str}'",
                "STEP_SIZE": "'2m'",
                "QUANTITIES": "'1,31'",
                "ANG_FORMAT": "'DEG'",
                "CSV_FORMAT": "'YES'",
            }
            url = "https://ssd.jpl.nasa.gov/api/horizons.api?" + urllib.parse.urlencode(params)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=12) as resp:
                raw = json.loads(resp.read().decode("utf-8")).get("result", "")
            if "$$SOE" not in raw:
                return []
            line = raw.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()[0]
            nums = []
            for col in line.split(",")[1:]:
                try:
                    nums.append(float(col.strip()))
                except ValueError:
                    continue
            ra_deg, dec_deg, ecl_lon, ecl_lat = nums[-4:]
            results.append({
                "label": label, "ra_h": ra_deg / 15.0, "dec_d": dec_deg,
                "lon": ecl_lon % 360.0, "lat": ecl_lat,
            })
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        return results
    except Exception as exc:
        print(f"  (Note: Offline or NASA busy [{exc}] — plotting planets, angles, Nodes & Lilith.)")
        return []


# ---------------------------------------------------------------------------
# 2. Visible Constellation Figure Skeletons (13 Zodiac + Off-Ecliptic Neighbors)
# ---------------------------------------------------------------------------
@dataclass
class AnchorStar:
    name: str
    constellation: str
    ra_hours: float
    dec_deg: float
    vmag: float


ASTERISM_CATALOG: list[AnchorStar] = [
    # Aries
    AnchorStar("Hamal (α Ari)", "Aries", 2.1196, 23.462, 2.01),
    AnchorStar("Sheratan (β Ari)", "Aries", 1.9107, 20.808, 2.64),
    AnchorStar("Mesarthim (γ Ari)", "Aries", 1.8923, 19.294, 3.88),
    AnchorStar("Botein (δ Ari)", "Aries", 3.1938, 19.727, 4.35),
    # Taurus
    AnchorStar("Aldebaran (α Tau)", "Taurus", 4.5987, 16.509, 0.87),
    AnchorStar("Elnath (β Tau)", "Taurus", 5.4382, 28.608, 1.65),
    AnchorStar("Alcyone / Pleiades (η Tau)", "Taurus", 3.7914, 24.105, 2.85),
    AnchorStar("Tianguan (ζ Tau)", "Taurus", 5.6274, 21.143, 2.97),
    AnchorStar("Prima Hyadum (γ Tau)", "Taurus", 4.3299, 15.628, 3.65),
    # Gemini
    AnchorStar("Pollux (β Gem)", "Gemini", 7.7553, 28.026, 1.16),
    AnchorStar("Castor (α Gem)", "Gemini", 7.5767, 31.888, 1.58),
    AnchorStar("Alhena (γ Gem)", "Gemini", 6.6285, 16.399, 1.93),
    AnchorStar("Tejat Posterior (μ Gem)", "Gemini", 6.3833, 22.514, 2.87),
    AnchorStar("Tejat Prior (η Gem)", "Gemini", 6.2477, 22.507, 3.31),
    AnchorStar("Mebsuta (ε Gem)", "Gemini", 6.7322, 25.131, 3.06),
    # Cancer
    AnchorStar("Altarf (β Cnc)", "Cancer", 8.2754, 9.186, 3.53),
    AnchorStar("Asellus Australis (δ Cnc)", "Cancer", 8.7449, 18.154, 3.94),
    AnchorStar("Asellus Borealis (γ Cnc)", "Cancer", 8.7212, 21.469, 4.66),
    AnchorStar("Acubens (α Cnc)", "Cancer", 8.9750, 11.858, 4.26),
    # Leo
    AnchorStar("Regulus (α Leo)", "Leo", 10.1395, 11.967, 1.36),
    AnchorStar("Denebola (β Leo)", "Leo", 11.8177, 14.572, 2.14),
    AnchorStar("Algieba (γ Leo)", "Leo", 10.3329, 19.841, 2.01),
    AnchorStar("Zosma (δ Leo)", "Leo", 11.2351, 20.524, 2.56),
    AnchorStar("Chertan (θ Leo)", "Leo", 11.2373, 15.429, 3.33),
    # Virgo
    AnchorStar("Spica (α Vir)", "Virgo", 13.4199, -11.161, 0.98),
    AnchorStar("Porrima (γ Vir)", "Virgo", 12.6943, -1.449, 2.74),
    AnchorStar("Vindemiatrix (ε Vir)", "Virgo", 13.0363, 10.959, 2.85),
    AnchorStar("Zavijava (β Vir)", "Virgo", 11.8449, 1.765, 3.61),
    AnchorStar("Auva (δ Vir)", "Virgo", 12.9266, 3.397, 3.39),
    AnchorStar("Syrma (ι Vir)", "Virgo", 14.2669, -6.000, 4.07),
    # Libra
    AnchorStar("Zubeneschamali (β Lib)", "Libra", 15.2834, -9.383, 2.61),
    AnchorStar("Zubenelgenubi (α Lib)", "Libra", 14.8480, -16.042, 2.75),
    AnchorStar("Brachium (σ Lib)", "Libra", 15.0683, -25.282, 3.25),
    AnchorStar("Zubenelhakrabi (γ Lib)", "Libra", 15.5922, -14.789, 3.91),
    # Scorpius
    AnchorStar("Antares (α Sco)", "Scorpius", 16.4901, -26.432, 1.06),
    AnchorStar("Dschubba (δ Sco)", "Scorpius", 16.0056, -22.622, 2.29),
    AnchorStar("Acrab (β Sco)", "Scorpius", 16.0906, -19.805, 2.56),
    AnchorStar("Fang (π Sco)", "Scorpius", 15.9809, -26.114, 2.89),
    AnchorStar("Shaula (λ Sco)", "Scorpius", 17.5601, -37.104, 1.62),
    # Ophiuchus
    AnchorStar("Rasalhague (α Oph)", "Ophiuchus", 17.5822, 12.560, 2.08),
    AnchorStar("Sabik (η Oph)", "Ophiuchus", 17.1730, -15.725, 2.43),
    AnchorStar("Yed Prior (δ Oph)", "Ophiuchus", 16.2391, -3.694, 2.73),
    AnchorStar("Zeta Ophiuchi (ζ Oph)", "Ophiuchus", 16.6193, -10.567, 2.54),
    AnchorStar("Theta Ophiuchi (θ Oph)", "Ophiuchus", 17.3670, -24.999, 3.27),
    AnchorStar("Cebalrai (β Oph)", "Ophiuchus", 17.7245, 4.567, 2.76),
    AnchorStar("Nu Ophiuchi (ν Oph)", "Ophiuchus", 17.9835, -9.774, 3.32),
    # Sagittarius
    AnchorStar("Kaus Australis (ε Sgr)", "Sagittarius", 18.4029, -34.385, 1.79),
    AnchorStar("Nunki (σ Sgr)", "Sagittarius", 18.9211, -26.297, 2.05),
    AnchorStar("Kaus Media (δ Sgr)", "Sagittarius", 18.3499, -29.828, 2.72),
    AnchorStar("Kaus Borealis (λ Sgr)", "Sagittarius", 18.4662, -25.422, 2.82),
    AnchorStar("Alnasl (γ2 Sgr)", "Sagittarius", 18.0968, -30.424, 2.98),
    AnchorStar("Ascella (ζ Sgr)", "Sagittarius", 19.0435, -29.880, 2.60),
    AnchorStar("Pi Sagittarii (π Sgr)", "Sagittarius", 19.1627, -21.024, 2.88),
    # Capricornus
    AnchorStar("Deneb Algedi (δ Cap)", "Capricornus", 21.7840, -16.127, 2.85),
    AnchorStar("Dabih (β Cap)", "Capricornus", 20.3501, -14.781, 3.05),
    AnchorStar("Algedi (α2 Cap)", "Capricornus", 20.2946, -12.545, 3.58),
    AnchorStar("Nashira (γ Cap)", "Capricornus", 21.6681, -16.662, 3.69),
    AnchorStar("Theta Capricorni (θ Cap)", "Capricornus", 21.0987, -17.233, 4.08),
    # Aquarius
    AnchorStar("Sadalsuud (β Aqr)", "Aquarius", 21.5260, -5.571, 2.90),
    AnchorStar("Sadalmelik (α Aqr)", "Aquarius", 22.0964, -0.320, 2.95),
    AnchorStar("Skat (δ Aqr)", "Aquarius", 22.9108, -15.821, 3.27),
    AnchorStar("Hydor (λ Aqr)", "Aquarius", 22.8768, -7.579, 3.73),
    AnchorStar("Phi Aquarii (φ Aqr)", "Aquarius", 23.2386, -6.049, 4.22),
    # Pisces
    AnchorStar("Eta Piscium (η Psc)", "Pisces", 1.5248, 15.346, 3.62),
    AnchorStar("Gamma Piscium (γ Psc)", "Pisces", 23.2861, 3.282, 3.70),
    AnchorStar("Alrescha (α Psc)", "Pisces", 2.0342, 2.764, 3.82),
    AnchorStar("Omega Piscium (ω Psc)", "Pisces", 23.9896, 6.863, 4.03),
    AnchorStar("Delta Piscium (δ Psc)", "Pisces", 0.8112, 7.585, 4.44),
    # Off-Ecliptic Neighbors
    AnchorStar("Arcturus (α Boo)", "Bootes", 14.2610, 19.182, -0.05),
    AnchorStar("Muphrid (η Boo)", "Bootes", 13.9114, 18.398, 2.68),
    AnchorStar("Zeta Bootis (ζ Boo)", "Bootes", 14.6857, 13.728, 3.78),
    AnchorStar("Kornephoros (β Her)", "Hercules", 16.5034, 21.490, 2.77),
    AnchorStar("Rasalgethi (α1 Her)", "Hercules", 17.2441, 14.390, 3.31),
    AnchorStar("Unukalhai (α Ser)", "Serpens Caput", 15.7378, 6.426, 2.63),
    AnchorStar("Mu Serpentis (μ Ser)", "Serpens Caput", 15.8271, -3.430, 3.54),
    AnchorStar("Beta Serpentis (β Ser)", "Serpens Caput", 15.7709, 15.422, 3.65),
    AnchorStar("Eta Serpentis (η Ser)", "Serpens Cauda", 18.3551, -2.899, 3.23),
    AnchorStar("Alpha Scuti (α Sct)", "Scutum", 18.5869, -8.244, 3.85),
    AnchorStar("Altair (α Aql)", "Aquila", 19.8464, 8.868, 0.76),
    AnchorStar("Lambda Aquilae (λ Aql)", "Aquila", 19.1042, -4.882, 3.43),
    AnchorStar("Betelgeuse (α Ori)", "Orion", 5.9195, 7.407, 0.45),
    AnchorStar("Bellatrix (γ Ori)", "Orion", 5.4189, 6.350, 1.64),
    AnchorStar("Chi1 Orionis (χ1 Ori)", "Orion", 5.9064, 20.276, 4.39),
    AnchorStar("Menkar (α Cet)", "Cetus", 3.0380, 4.090, 2.54),
    AnchorStar("Diphda (β Cet)", "Cetus", 0.7265, -17.987, 2.04),
    AnchorStar("Kaffaljidhma (γ Cet)", "Cetus", 2.7217, 3.236, 3.47),
    AnchorStar("Capella (α Aur)", "Auriga", 5.2782, 45.998, 0.08),
    AnchorStar("Hassaleh (ι Aur)", "Auriga", 4.9499, 33.166, 2.69),
]

STAR_VEC_MATRIX = np.array([
    [
        np.cos(np.deg2rad(s.dec_deg)) * np.cos(np.deg2rad(s.ra_hours * 15.0)),
        np.cos(np.deg2rad(s.dec_deg)) * np.sin(np.deg2rad(s.ra_hours * 15.0)),
        np.sin(np.deg2rad(s.dec_deg)),
    ]
    for s in ASTERISM_CATALOG
])
STAR_VMAGS = np.array([s.vmag for s in ASTERISM_CATALOG])
STAR_CONSTS = [s.constellation for s in ASTERISM_CATALOG]


# ---------------------------------------------------------------------------
# 3. Spherical Voronoi, Coordinate & Anti-Collision Helpers
# ---------------------------------------------------------------------------
def radec_to_unit_vec(ra_hours: float, dec_deg: float) -> np.ndarray:
    ra_rad = np.deg2rad(ra_hours * 15.0)
    dec_rad = np.deg2rad(dec_deg)
    return np.array([
        np.cos(dec_rad) * np.cos(ra_rad),
        np.cos(dec_rad) * np.sin(ra_rad),
        np.sin(dec_rad),
    ])


def true_ecliptic_of_date_to_j2000_radec(
    t, lon_deg: float, lat_deg: float = 0.0
) -> tuple[float, float, str]:
    iau_map = load_constellation_map()
    T = (t.tt - 2451545.0) / 36525.0
    eps_arcsec = 84381.406 - 46.836769 * T - 0.0001831 * T**2 + 0.00200340 * T**3
    eps = np.deg2rad(eps_arcsec / 3600.0)

    lam = np.deg2rad(lon_deg)
    bet = np.deg2rad(lat_deg)

    v_true_eq = np.array([
        np.cos(bet) * np.cos(lam),
        np.cos(bet) * np.sin(lam) * np.cos(eps) - np.sin(bet) * np.sin(eps),
        np.cos(bet) * np.sin(lam) * np.sin(eps) + np.sin(bet) * np.cos(eps),
    ])

    R_icrf_to_date = true_equator_and_equinox_of_date.rotation_at(t)
    v_icrf = R_icrf_to_date.T @ v_true_eq

    dec_rad = np.arcsin(np.clip(v_icrf[2], -1.0, 1.0))
    ra_rad = np.arctan2(v_icrf[1], v_icrf[0]) % (2.0 * np.pi)

    ra_hours = float(np.rad2deg(ra_rad) / 15.0)
    dec_deg = float(np.rad2deg(dec_rad))
    iau_abbr = iau_map(position_of_radec(ra_hours, dec_deg, t=t))
    return ra_hours, dec_deg, iau_abbr


def score_radec_against_clusters(ra_hours: float, dec_deg: float, clusters: dict) -> dict:
    vec = radec_to_unit_vec(ra_hours, dec_deg)
    return score_vector_against_clusters(vec, clusters)


def evaluate_3d_star_midpoint(
    ra_hours: float,
    dec_deg: float,
    mag_weight: float = 0.65,
    cusp_orb_deg: float = 2.0,
    ecliptic_13_only: bool = False,
) -> dict:
    p_vec = radec_to_unit_vec(ra_hours, dec_deg)
    best_by_const: dict[str, dict] = {}

    for star in ASTERISM_CATALOG:
        if ecliptic_13_only and star.constellation not in ECLIPTIC_13_SIGNS:
            continue
        s_vec = radec_to_unit_vec(star.ra_hours, star.dec_deg)
        cos_ang = np.clip(np.dot(p_vec, s_vec), -1.0, 1.0)
        raw_deg = float(np.rad2deg(np.arccos(cos_ang)))
        eff_deg = raw_deg - mag_weight * (3.5 - star.vmag)

        prev = best_by_const.get(star.constellation)
        if prev is None or eff_deg < prev["eff_deg"]:
            best_by_const[star.constellation] = {
                "constellation": star.constellation,
                "eff_deg": eff_deg,
                "raw_deg": raw_deg,
                "anchor_star": star.name,
            }

    ranked = sorted(best_by_const.values(), key=lambda x: x["eff_deg"])
    primary, runner_up = ranked[0], ranked[1]
    margin = runner_up["eff_deg"] - primary["eff_deg"]

    return {
        "primary": primary["constellation"],
        "anchor_star": primary["anchor_star"],
        "raw_dist_deg": primary["raw_deg"],
        "runner_up": runner_up["constellation"],
        "margin_deg": margin,
        "is_cusp": margin <= cusp_orb_deg,
    }


def spread_circular_angles(angles_deg: list[float], min_sep_deg: float = 8.4) -> list[float]:
    arr = np.array(angles_deg, dtype=float)
    n = len(arr)
    for _ in range(180):
        moved = False
        for i in range(n):
            j = (i + 1) % n
            diff = (arr[j] - arr[i]) % 360.0
            if diff < min_sep_deg:
                push = 0.5 * (min_sep_deg - diff) + 0.05
                arr[i] = (arr[i] - push) % 360.0
                arr[j] = (arr[j] + push) % 360.0
                moved = True
        if not moved:
            break
    return arr.tolist()


# ---------------------------------------------------------------------------
# 4. Exact Chart Angles (AC/MC), Lunar Nodes, & Black Moon Lilith
# ---------------------------------------------------------------------------
def compute_ascendant_midheaven(t, lat_deg: float, lon_east_deg: float) -> dict:
    last_hours = (t.gast + lon_east_deg / 15.0) % 24.0
    theta = np.deg2rad(last_hours * 15.0)
    phi = np.deg2rad(lat_deg)

    T = (t.tt - 2451545.0) / 36525.0
    eps = np.deg2rad((84381.406 - 46.836769 * T) / 3600.0)

    mc_deg = float(np.rad2deg(np.arctan2(np.sin(theta), np.cos(theta) * np.cos(eps)) % (2.0 * np.pi)))
    y_ac = np.cos(theta)
    x_ac = -(np.sin(theta) * np.cos(eps) + np.tan(phi) * np.sin(eps))
    ac_deg = float(np.rad2deg(np.arctan2(y_ac, x_ac) % (2.0 * np.pi)))

    return {
        "Ascendant (AC)": ac_deg,
        "Descendant (DC)": (ac_deg + 180.0) % 360.0,
        "Midheaven (MC)": mc_deg,
        "Imum Coeli (IC)": (mc_deg + 180.0) % 360.0,
    }


def compute_lunar_nodes_and_lilith(t, eph) -> dict:
    earth, moon = eph["earth"], eph["moon"]
    astrometric = (moon - earth).at(t)
    r_icrf_km = astrometric.xyz.km
    v_icrf_km_s = astrometric.velocity.km_per_s

    T = (t.tt - 2451545.0) / 36525.0
    eps = np.deg2rad((84381.406 - 46.836769 * T) / 3600.0)
    R_eq = true_equator_and_equinox_of_date.rotation_at(t)
    R_ecl_from_eq = np.array([
        [1.0, 0.0, 0.0],
        [0.0, np.cos(eps), np.sin(eps)],
        [0.0, -np.sin(eps), np.cos(eps)],
    ])
    R_total = R_ecl_from_eq @ R_eq

    r = R_total @ r_icrf_km
    v = R_total @ v_icrf_km_s

    h = np.cross(r, v)
    n = np.array([-h[1], h[0], 0.0])
    true_node_lon = float(np.rad2deg(np.arctan2(n[1], n[0])) % 360.0)

    e_vec = np.cross(v, h) / MU_EARTH_MOON_KM3_S2 - r / np.linalg.norm(r)
    apogee_vec = -e_vec
    apogee_norm = np.linalg.norm(apogee_vec)
    true_lilith_lon = float(np.rad2deg(np.arctan2(apogee_vec[1], apogee_vec[0])) % 360.0)
    true_lilith_lat = float(np.rad2deg(np.arcsin(apogee_vec[2] / apogee_norm)))

    mean_perigee = (
        83.3532465 + 4069.0137287 * T - 0.0103200 * T**2
        - (T**3) / 80053.0 + (T**4) / 18999000.0
    )
    mean_lilith_lon = float((mean_perigee + 180.0) % 360.0)

    return {
        "true_node_lon": true_node_lon,
        "south_node_lon": (true_node_lon + 180.0) % 360.0,
        "mean_lilith_lon": mean_lilith_lon,
        "true_lilith_lon": true_lilith_lon,
        "true_lilith_lat": true_lilith_lat,
    }


# ---------------------------------------------------------------------------
# 5. VISUALIZERS (Living Sky™ 3D.Caruso™ Map + Zero-Collision Draconic Bi-Wheel)
# ---------------------------------------------------------------------------
def plot_3d_voronoi_sky_sector(t, records: list[dict], title_name: str, base_name: str) -> tuple[str, str]:
    png_path = os.path.join(BASE_DIR, f"{base_name}_sky_map.png")
    pdf_path = os.path.join(BASE_DIR, f"{base_name}_sky_map.pdf")
    iau_map = load_constellation_map()

    ra_grid = np.linspace(0.0, 24.0, 360)
    dec_grid = np.linspace(-38.0, 38.0, 180)
    RA, DEC = np.meshgrid(ra_grid, dec_grid)

    ra_rad, dec_rad = np.deg2rad(RA * 15.0), np.deg2rad(DEC)
    grid_vecs = np.stack(
        [np.cos(dec_rad) * np.cos(ra_rad), np.cos(dec_rad) * np.sin(ra_rad), np.sin(dec_rad)], axis=-1
    )

    dots = np.clip(np.tensordot(grid_vecs, STAR_VEC_MATRIX, axes=([2], [1])), -1.0, 1.0)
    eff_deg = np.rad2deg(np.arccos(dots)) - 0.65 * (3.5 - STAR_VMAGS[None, None, :])

    unique_consts = sorted(list(set(STAR_CONSTS)))
    const_to_id = {c: i for i, c in enumerate(unique_consts)}
    vor_id_grid = np.zeros(RA.shape, dtype=int)
    best_eff = np.full(RA.shape, np.inf)

    for c_name in unique_consts:
        c_idx = [i for i, c in enumerate(STAR_CONSTS) if c == c_name]
        c_min = np.min(eff_deg[:, :, c_idx], axis=-1)
        mask = c_min < best_eff
        best_eff[mask] = c_min[mask]
        vor_id_grid[mask] = const_to_id[c_name]

    pos_grid = position_of_radec(RA.ravel(), DEC.ravel(), t=t)
    iau_abbrs = iau_map(pos_grid)
    unique_iau = sorted(list(set(iau_abbrs)))
    iau_to_id = {a: i for i, a in enumerate(unique_iau)}
    iau_id_grid = np.array([iau_to_id[a] for a in iau_abbrs]).reshape(RA.shape)

    palette = {
        "Pisces": "#3b8fa6",
        "Aries": "#e06d8c",
        "Taurus": "#2ea8a0",
        "Gemini": "#4f8dd6",
        "Cancer": "#c9a834",
        "Leo": "#d97b29",
        "Virgo": "#3b9c5c",
        "Bootes": "#6cc25b",
        "Libra": "#c48a28",
        "Serpens Caput": "#2b90c9",
        "Serpens Cauda": "#2e6b9c",
        "Scorpius": "#7a5ca6",
        "Ophiuchus": "#5b4fb3",
        "Sagittarius": "#c9386b",
        "Capricornus": "#3f4ea8",
        "Aquarius": "#2b59a3",
        "Hercules": "#4a3f8a",
        "Scutum": "#38788a",
        "Aquila": "#2a5d7c",
    }
    rgb_img = np.zeros((*RA.shape, 3))
    for c_name, cid in const_to_id.items():
        hex_c = palette.get(c_name, "#161b29")
        rgb_img[vor_id_grid == cid] = tuple(int(hex_c.lstrip("#")[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    fig, ax = plt.subplots(figsize=(22, 7.5), facecolor="#0b0e17")
    ax.set_facecolor("#0b0e17")
    ax.imshow(rgb_img, origin="lower", extent=[0.0, 24.0, -38.0, 38.0], aspect="auto", alpha=0.88, zorder=1)
    ax.contour(RA, DEC, vor_id_grid, levels=np.arange(-0.5, len(unique_consts) + 0.5, 1.0), colors="#38bdf8", linewidths=1.5, alpha=0.9, zorder=3)
    ax.contour(RA, DEC, iau_id_grid, levels=np.arange(-0.5, len(unique_iau) + 0.5, 1.0), colors="#94a3b8", linewidths=0.9, linestyles="dashed", alpha=0.55, zorder=2)

    ecl_ra, ecl_dec = [], []
    for l_deg in np.linspace(0.0, 360.0, 720):
            rh, dd, _ = true_ecliptic_of_date_to_j2000_radec(t, float(l_deg), 0.0)
            if ecl_ra and abs(rh - ecl_ra[-1]) > 12.0:
                ecl_ra.append(np.nan)
                ecl_dec.append(np.nan)
            ecl_ra.append(rh)
            ecl_dec.append(dd)

    ax.plot(ecl_ra, ecl_dec, color="#fbbf24", lw=2.0, alpha=0.85, label="Ecliptic Path (β = 0°)", zorder=4)
    ax.axhline(0.0, color="#64748b", lw=0.8, ls=":", alpha=0.6, label="Celestial Equator (Dec = 0°)", zorder=2)

    for star in ASTERISM_CATALOG:
            if 0.0 <= star.ra_hours <= 24.0 and -38.0 <= star.dec_deg <= 38.0:
                sz = max(18.0, (4.8 - star.vmag) ** 2.05 * 11.5)
                ax.scatter(star.ra_hours, star.dec_deg, s=sz, color="#f8fafc", edgecolors="#bae6fd", linewidths=0.6, zorder=5)
                if star.vmag <= 1.5:
                    ax.annotate(star.name.split(" (")[0], (star.ra_hours, star.dec_deg), xytext=(4, 4), textcoords="offset points", fontsize=7.0, color="#cbd5e1", alpha=0.65, zorder=6)

    ax.scatter(17.7611, -29.0078, marker="D", s=115, color="#f43f5e", edgecolors="white", lw=1.1, zorder=7)
    ax.annotate("Galactic Center (Sgr A*)", (17.7611, -29.0078), xytext=(0, -18), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color="#fda4af", zorder=8)

    body_styles = {
        "Sun": ("#facc15", "o", 160), "Moon": ("#e2e8f0", "o", 150),
        "Mercury": ("#a78bfa", "o", 145), "Venus": ("#f472b6", "o", 150),
        "Mars": ("#ef4444", "o", 145), "Jupiter": ("#fb923c", "o", 150),
        "Saturn": ("#f59e0b", "o", 150), "Uranus": ("#2dd4bf", "o", 150),
        "Neptune": ("#60a5fa", "o", 150), "Pluto": ("#e879f9", "o", 150),
        "Pallas": ("#67e8f9", "^", 160), "Ceres": ("#fde047", "s", 135),
        "Juno": ("#fda4af", "D", 135), "Vesta": ("#fdba74", "s", 130),
        "Chiron": ("#a3e635", "o", 140), "Imum Coeli (IC)": ("#ffffff", "P", 135),
    }

    in_window = [r for r in records if r["label"] in body_styles and 0.0 <= r["ra_h"] <= 24.0 and -38.0 <= r["dec_d"] <= 38.0]
    in_window.sort(key=lambda r: (round(r["ra_h"], 1), r["dec_d"]))
    placed_boxes = [(17.76, -29.0)]
    for rec in in_window:
        lbl, rh, dd = rec["label"], rec["ra_h"], rec["dec_d"]
        col, mk, sz = body_styles[lbl]
        if abs(rec["lat"]) >= 0.8:
            ecl_rh, ecl_dd, _ = true_ecliptic_of_date_to_j2000_radec(t, rec["lon"], 0.0)
            ax.plot([rh, ecl_rh], [dd, ecl_dd], color=col, ls="--", lw=1.2, alpha=0.78, zorder=6)
            ax.scatter(ecl_rh, ecl_dd, s=22, color=col, alpha=0.55, zorder=6)
        ax.scatter(rh, dd, marker=mk, s=sz, color=col, edgecolors="#0b0e17", linewidths=1.4, zorder=8)

        best_pos = (rh, dd + 5.5)
        offsets = [
            (0.0, 5.5), (0.0, -5.5),
            (-0.8, 7.5), (0.8, -7.5), (0.8, 7.5), (-0.8, -7.5),
            (0.0, 10.5), (0.0, -10.5),
            (-1.4, 11.5), (1.4, -11.5), (1.4, 11.5), (-1.4, -11.5),
            (0.0, 15.0), (0.0, -15.0),
            (-2.0, 16.0), (2.0, -16.0),
        ]
        for dra, ddec in offsets:
            tx, ty = rh + dra, dd + ddec
            if all(abs(tx - px) > 1.35 or abs(ty - py) > 4.2 for px, py in placed_boxes):
                best_pos = (tx, ty)
                break

        placed_boxes.append(best_pos)
        lat_tag = f" ({rec['lat']:+.1f}°)" if abs(rec["lat"]) >= 0.5 else ""
        ax.annotate(
            f"{lbl}{lat_tag}", xy=(rh, dd), xytext=best_pos, textcoords="data",
            fontsize=8.8, fontweight="bold", color=col, ha="center", va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.85, alpha=0.75),
            bbox=dict(boxstyle="round,pad=0.22", fc="#0b0e17", ec=col, alpha=0.88, lw=0.9), zorder=9,
        )

        constellation_labels = [
                    (0.9, -15.0, "PISCES"),
                    (2.8, 30.0, "ARIES"),
                    (4.4, 28.0, "TAURUS"),
                    (7.4, 27.0, "GEMINI"),
                    (8.6, 26.0, "CANCER"),
                    (10.8, 25.0, "LEO"),
                    (13.2, -5.0, "VIRGO"),
                    (14.3, 28.0, "BOOTES"),
                    (15.2, -25.0, "LIBRA"),
                    (15.8, 14.0, "SERPENS CAPUT"),
                    (17.1, -30.5, "SCORPIUS"),
                    (17.2, 16.0, "OPHIUCHUS"),
                    (19.9, -35.5, "SAGITTARIUS"),
                    (21.0, -24.0, "CAPRICORNUS"),
                    (23.0, -20.0, "AQUARIUS"),
                ]
        for rx, ry, rtxt in constellation_labels:
                    ax.text(
                        rx, ry, rtxt,
                        fontsize=9.5, fontweight="bold",
                        color="#ffffff", alpha=0.92,
                        ha="center", va="center",
                        zorder=4,
                    )

        ax.set_xlim(24.0, 0.0)
        ax.set_ylim(-38.0, 38.0)
        ax.set_xticks(range(24, -1, -2))
        ax.set_xticklabels([f"{h}h" for h in range(24, -1, -2)])
        ax.set_xlabel("Right Ascension (J2000 Hours — East ← to → West)", color="#e2e8f0", fontsize=10.5)
        ax.set_ylabel("Declination (J2000 Degrees)", color="#e2e8f0", fontsize=10.5)
        ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.plot([], [], color="#38bdf8", lw=1.8, label="The Living Sky Method™ (3D.Caruso™) Curves")
    ax.plot([], [], color="#94a3b8", lw=1.0, ls="--", label="1930 IAU Rectangular Boxes (Delporte)")
    leg = ax.legend(loc="upper left", facecolor="#111827", edgecolor="#334155", fontsize=8.6)
    for text in leg.get_texts():
        text.set_color("#f1f5f9")
    ax.set_title(
        f"The Living Sky Method™: A 3D.Caruso™ Stellar-Midpoint Framework of Astronomical Alchemy™\n"
        f"True 3D Sky Sector vs. 1930 IAU Survey Boxes — {title_name}",
        color="#f8fafc", fontsize=11.2, fontweight="bold", pad=12,
    )

    fig.subplots_adjust(left=0.04, right=0.99, top=0.89, bottom=0.14)
    add_proprietary_footer(fig)
    fig.savefig(png_path, dpi=300, facecolor=fig.get_facecolor())
    fig.savefig(pdf_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return png_path, pdf_path


def plot_3d_draconic_biwheel(t, records: list[dict], nn_lon: float, hub_title: str, base_name: str) -> tuple[str, str]:
    png_path = os.path.join(BASE_DIR, f"{base_name}_biwheel.png")
    pdf_path = os.path.join(BASE_DIR, f"{base_name}_biwheel.pdf")

    step = 0.5
    degs = np.arange(0.0, 360.0, step)
    ecl_signs = [evaluate_3d_star_midpoint(*true_ecliptic_of_date_to_j2000_radec(t, float(d), 0.0)[:2], ecliptic_13_only=True)["primary"] for d in degs]

    segments = []
    s_idx = 0
    for i in range(1, len(ecl_signs) + 1):
        if i == len(ecl_signs) or ecl_signs[i] != ecl_signs[s_idx]:
            segments.append([ecl_signs[s_idx], degs[s_idx], degs[i - 1] + step])
            s_idx = i
    if len(segments) > 1 and segments[0][0] == segments[-1][0]:
        segments[-1][2] = 360.0 + segments[0][2]
        segments.pop(0)

    ac_lon = next(r["lon"] for r in records if r["label"] == "Ascendant (AC)")
    lon_to_wheel_deg = lambda lv: (180.0 + (lv - ac_lon)) % 360.0

    sign_colors = {
        "Aries": "#991b1b", "Taurus": "#3f6212", "Gemini": "#92400e",
        "Cancer": "#1e3a8a", "Leo": "#9a3412", "Virgo": "#365314",
        "Libra": "#075985", "Scorpius": "#701a75", "Ophiuchus": "#115e59",
        "Sagittarius": "#854d0e", "Capricornus": "#334155", "Aquarius": "#1d4ed8", "Pisces": "#4c1d95",
    }
    drac_12 = [
        ("Ari", "#991b1b"), ("Tau", "#3f6212"), ("Gem", "#92400e"), ("Can", "#1e3a8a"),
        ("Leo", "#9a3412"), ("Vir", "#365314"), ("Lib", "#075985"), ("Sco", "#701a75"),
        ("Sag", "#854d0e"), ("Cap", "#334155"), ("Aqr", "#1d4ed8"), ("Psc", "#4c1d95"),
    ]

    fig, ax = plt.subplots(figsize=(26, 9.5), facecolor="#0b0e17")
    ax.set_facecolor("#090d16")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.26, 1.26)
    ax.set_aspect("equal")
    ax.axis("off")

    for s_name, lon1, lon2 in segments:
        span = lon2 - lon1
        th1 = lon_to_wheel_deg(lon1)
        ax.add_patch(Wedge((0, 0), 1.06, th1, th1 + span, width=0.16, facecolor=sign_colors.get(s_name, "#1e293b"), alpha=0.56, edgecolor="#38bdf8", lw=1.1))
        mid_th = np.deg2rad(th1 + 0.5 * span)
        short_lbl = "Oph" if s_name == "Ophiuchus" else s_name[:3]
        ax.text(0.98 * np.cos(mid_th), 0.98 * np.sin(mid_th), f"{short_lbl}\n({span:.0f}°)", color="#f8fafc", fontsize=8.0, fontweight="bold", ha="center", va="center")

    ax.add_patch(Circle((0, 0), 0.72, fill=False, edgecolor="#fbbf24", lw=1.0, ls="--", alpha=0.65))

    for idx, (d_name, d_col) in enumerate(drac_12):
        th1 = lon_to_wheel_deg((nn_lon + idx * 30.0) % 360.0)
        ax.add_patch(Wedge((0, 0), 0.56, th1, th1 + 30.0, width=0.11, facecolor=d_col, alpha=0.45, edgecolor="#c084fc", lw=0.9))
        mid_th = np.deg2rad(th1 + 15.0)
        ax.text(0.505 * np.cos(mid_th), 0.505 * np.sin(mid_th), d_name, color="#e9d5ff", fontsize=7.8, fontweight="bold", ha="center", va="center")

    for angle_lbl, a_col in [("Ascendant (AC)", "#38bdf8"), ("Descendant (DC)", "#38bdf8"), ("Midheaven (MC)", "#f472b6"), ("Imum Coeli (IC)", "#f472b6")]:
        rec = next(r for r in records if r["label"] == angle_lbl)
        th = np.deg2rad(lon_to_wheel_deg(rec["lon"]))
        ax.plot([0.23 * np.cos(th), 1.10 * np.cos(th)], [0.23 * np.sin(th), 1.10 * np.sin(th)], color=a_col, lw=1.5, alpha=0.82)
        short_a = angle_lbl.split("(")[1].rstrip(")")
        ax.text(1.16 * np.cos(th), 1.16 * np.sin(th), f"{short_a}\n({rec['voronoi']['primary'][:3]})", color=a_col, fontsize=9.0, fontweight="bold", ha="center", va="center")

    short_codes = {
        "Sun": "Sun", "Moon": "Moon", "Mercury": "Mer", "Venus": "Ven",
        "Mars": "Mar", "Jupiter": "Jup", "Saturn": "Sat", "Uranus": "Ura",
        "Neptune": "Nep", "Pluto": "Plu", "Chiron": "Chi",
        "Ceres": "Cer", "Pallas": "Pal", "Juno": "Jun", "Vesta": "Ves",
        "True North Node": "NN", "Lilith (Mean)": "Lil",
    }
    p_cols = {
        "Sun": "#facc15", "Moon": "#e2e8f0", "Mercury": "#a78bfa", "Venus": "#f472b6",
        "Mars": "#ef4444", "Jupiter": "#fb923c", "Saturn": "#f59e0b", "Uranus": "#2dd4bf",
        "Neptune": "#60a5fa", "Pluto": "#e879f9", "Chiron": "#a3e635",
        "Ceres": "#fde047", "Pallas": "#67e8f9", "Juno": "#fda4af", "Vesta": "#fdba74",
        "True North Node": "#c084fc", "Lilith (Mean)": "#94a3b8",
    }

    plotted = sorted([r for r in records if r["label"] in short_codes], key=lambda r: lon_to_wheel_deg(r["lon"]))
    true_angles = [lon_to_wheel_deg(r["lon"]) for r in plotted]
    disp_angles_outer = spread_circular_angles(true_angles, min_sep_deg=6.5)
    disp_angles_inner = spread_circular_angles(true_angles, min_sep_deg=9.5)
    inner_r_tiers = [0.375, 0.325, 0.275]

    for idx, rec in enumerate(plotted):
        code, col = short_codes[rec["label"]], p_cols[rec["label"]]
        th_true = np.deg2rad(true_angles[idx])
        th_out = np.deg2rad(disp_angles_outer[idx])
        th_in = np.deg2rad(disp_angles_inner[idx])

        r_3d = np.clip(0.72 + (rec["lat"] / 30.0) * 0.11, 0.62, 0.83)
        x_ecl, y_ecl = 0.72 * np.cos(th_true), 0.72 * np.sin(th_true)
        x_3d, y_3d = r_3d * np.cos(th_true), r_3d * np.sin(th_true)

        if abs(rec["lat"]) >= 0.8:
            ax.plot([x_ecl, x_3d], [y_ecl, y_3d], color=col, lw=1.25, alpha=0.85, zorder=6)
        ax.scatter(x_3d, y_3d, s=54, color=col, edgecolors="#090d16", lw=0.9, zorder=7)

        r_lbl_out = 0.865 if idx % 2 == 0 else 0.835
        lx_out, ly_out = r_lbl_out * np.cos(th_out), r_lbl_out * np.sin(th_out)
        ax.plot([x_3d, lx_out * 0.97], [y_3d, ly_out * 0.97], color=col, lw=0.65, alpha=0.55, zorder=6)
        ax.text(lx_out, ly_out, code, color=col, fontsize=7.8, fontweight="bold", ha="center", va="center", bbox=dict(boxstyle="round,pad=0.12", fc="#090d16", ec="none", alpha=0.75), zorder=8)

        dx_dot, dy_dot = 0.425 * np.cos(th_true), 0.425 * np.sin(th_true)
        r_lbl_in = inner_r_tiers[idx % 3]
        lx_in, ly_in = r_lbl_in * np.cos(th_in), r_lbl_in * np.sin(th_in)
        ax.scatter(dx_dot, dy_dot, s=30, color=col, alpha=0.92, zorder=6)
        ax.plot([dx_dot, lx_in * 1.05], [dy_dot, ly_in * 1.05], color=col, lw=0.6, alpha=0.5, zorder=5)
        ax.text(lx_in, ly_in, code, color=col, fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=8)

    ax.add_patch(Circle((0, 0), 0.22, facecolor="#111827", edgecolor="#334155", lw=1.2, zorder=9))
    ax.text(0, 0, f"{hub_title}\n\nOuter: Living Sky™ (3D.Caruso™)\nInner: Draconic (NN=0°Ari)", color="#f8fafc", fontsize=6.9, fontweight="bold", ha="center", va="center", zorder=10)
    ax.set_title(
        "The Living Sky Method™: A 3D.Caruso™ Stellar-Midpoint Framework of Astronomical Alchemy™\n"
        "13-Sign True 3D Outer Sky & Harmonic Draconic Bi-Wheel",
        color="#f8fafc", fontsize=11.3, fontweight="bold", pad=10,
    )

    fig.tight_layout()
    add_proprietary_footer(fig)
    fig.savefig(png_path, dpi=300, facecolor=fig.get_facecolor())
    fig.savefig(pdf_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return png_path, pdf_path


# ---------------------------------------------------------------------------
# 6. Interactive Menu & Chart Runner
# ---------------------------------------------------------------------------
def select_or_prompt_profile() -> dict:
    print("\n=== THE LIVING SKY METHOD™ (3D.CARUSO™) + DRACONIC ENGINE (v5.0) ===")
    print("  [1] Derek S. Caruso (Dec 13, 1986 · 12:36 AM EST · Oyster Bay, NY) [Default]")
    print("  [2] Enter a Custom Birth Chart (Friend, Family, or Client)")
    choice = input("\nSelect [1] or [2] (press Return for 1): ").strip()

    if choice != "2":
        return PRESET_PROFILES["1"]

    name = input("Person's Full Name: ").strip() or "Custom Chart"
    date_str = input("Birth Date (YYYY-MM-DD, e.g. 1987-08-10): ").strip()
    time_str = input("Birth Time 24h (HH:MM, e.g. 14:30): ").strip()
    tz_str = input("IANA Timezone (press Return for America/New_York): ").strip() or "America/New_York"
    city_label = input("City/State label for chart hub (e.g. White Plains, NY): ").strip() or "Custom Location"
    lat_deg = float(input("Latitude in decimal degrees (+N / -S, e.g. 40.7128): ").strip())
    lon_east_deg = float(input("Longitude in decimal degrees (-W / +E, e.g. -74.0060): ").strip())

    local_dt = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo(tz_str))
    utc_dt = local_dt.astimezone(ZoneInfo("UTC"))
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "custom"

    asteroids = try_fetch_horizons_asteroids(utc_dt, lat_deg, lon_east_deg, slug)
    return {
        "name": name,
        "subtitle": f"{local_dt.strftime('%b %d, %Y · %H:%M %Z')}\n{city_label}",
        "slug": slug,
        "utc_tuple": (utc_dt.year, utc_dt.month, utc_dt.day, utc_dt.hour, utc_dt.minute, 0),
        "lat_deg": lat_deg,
        "lon_east_deg": lon_east_deg,
        "elev_m": 15.0,
        "embedded_asteroids": asteroids,
    }


def run_chart():
    profile = select_or_prompt_profile()
    ts, eph = load_ephemeris_safely()
    iau_constellation_at = load_constellation_map()

    t = ts.utc(*profile["utc_tuple"])
    observer = eph["earth"] + wgs84.latlon(profile["lat_deg"], profile["lon_east_deg"], elevation_m=profile["elev_m"])
    clusters = build_cluster_vectors(observer, t)
    

    de421_bodies = [
        ("Sun", eph["sun"]), ("Moon", eph["moon"]),
        ("Mercury", eph["mercury"]), ("Venus", eph["venus"]),
        ("Mars", eph["mars"]), ("Jupiter", eph["jupiter barycenter"]),
        ("Saturn", eph["saturn barycenter"]), ("Uranus", eph["uranus barycenter"]),
        ("Neptune", eph["neptune barycenter"]), ("Pluto", eph["pluto barycenter"]),
    ]

    records = []
    for label, target in de421_bodies:
        apparent = observer.at(t).observe(target).apparent()
        ra, dec, _ = apparent.radec()
        lat, lon, _ = apparent.ecliptic_latlon(epoch="date")
        records.append({
            "label": label, "lon": lon.degrees, "lat": lat.degrees,
            "ra_h": ra.hours, "dec_d": dec.degrees,
            "iau": iau_constellation_at(apparent),
            "voronoi": evaluate_3d_star_midpoint(ra.hours, dec.degrees),
        })

    for mb in profile["embedded_asteroids"]:
        pos = position_of_radec(mb["ra_h"], mb["dec_d"], t=t)
        records.append({
            "label": mb["label"], "lon": mb["lon"], "lat": mb["lat"],
            "ra_h": mb["ra_h"], "dec_d": mb["dec_d"],
            "iau": iau_constellation_at(pos),
            "voronoi": evaluate_3d_star_midpoint(mb["ra_h"], mb["dec_d"]),
        })

    for label, lon_deg in compute_ascendant_midheaven(t, profile["lat_deg"], profile["lon_east_deg"]).items():
        ra_h, dec_d, iau_abbr = true_ecliptic_of_date_to_j2000_radec(t, lon_deg, 0.0)
        records.append({
            "label": label, "lon": lon_deg, "lat": 0.0, "ra_h": ra_h, "dec_d": dec_d,
            "iau": iau_abbr, "voronoi": evaluate_3d_star_midpoint(ra_h, dec_d, ecliptic_13_only=True),
        })

    lunar_pts = compute_lunar_nodes_and_lilith(t, eph)
    for label, lon_deg, lat_deg in [
        ("True North Node", lunar_pts["true_node_lon"], 0.0),
        ("True South Node", lunar_pts["south_node_lon"], 0.0),
        ("Lilith (Mean)", lunar_pts["mean_lilith_lon"], 0.0),
        ("Lilith (True 3D)", lunar_pts["true_lilith_lon"], lunar_pts["true_lilith_lat"]),
    ]:
        ra_h, dec_d, iau_abbr = true_ecliptic_of_date_to_j2000_radec(t, lon_deg, lat_deg)
        records.append({
            "label": label, "lon": lon_deg, "lat": lat_deg, "ra_h": ra_h, "dec_d": dec_d,
            "iau": iau_abbr, "voronoi": evaluate_3d_star_midpoint(ra_h, dec_d),
        })

    IAU_TO_FULL = {
        "Ari": "Aries", "Tau": "Taurus", "Gem": "Gemini", "Cnc": "Cancer",
        "Leo": "Leo", "Vir": "Virgo", "Lib": "Libra", "Sco": "Scorpius",
        "Oph": "Ophiuchus", "Sgr": "Sagittarius", "Cap": "Capricornus",
        "Aqr": "Aquarius", "Psc": "Pisces", "Boo": "Bootes", "Her": "Hercules",
        "Ser": "Serpens", "Sct": "Scutum", "Aql": "Aquila", "Ori": "Orion",
        "Cet": "Cetus", "Aur": "Auriga",
    }

    nn_lon = lunar_pts["true_node_lon"]
    print("\n" + "=" * 128)
    print(f"THE LIVING SKY METHOD™ (3D.CARUSO™) + DRACONIC REGISTRY: {profile['name'].upper()}")
    print("=" * 128)
    header = (
        f"{'Body / Point':<17} | {'Trop Lon':>8} | {'Ecl Lat':>7} | {'Drac Lon':>8} | "
        f"{'1930 IAU':<8} | {'Living Sky™ (3D.Caruso™)':<25} | {'Nearest Anchor Star':<28} | {'Margin / Flags'}"
    )
    print(header + "\n" + "-" * len(header))
    for rec in records:
        rec["cluster"] = score_radec_against_clusters(rec["ra_h"], rec["dec_d"], clusters)
        vor = rec["voronoi"]
        sign_str = vor["primary"] + (f"/{vor['runner_up']}*" if vor["is_cusp"] else "")
        drac_lon = (rec["lon"] - nn_lon) % 360.0
        star_str = f"{vor['anchor_star']} ({vor['raw_dist_deg']:.1f}°)"

        iau_full = IAU_TO_FULL.get(rec["iau"], rec["iau"])
        flags = [f"+{vor['margin_deg']:.1f}°"]
        if not vor["primary"].startswith(iau_full):
            flags.append("SPLIT")
        if rec["cluster"]["split"]:
            flags.append("CLUSTER-SPLIT")
        if abs(rec["lat"]) >= 3.0:
            flags.append("HIGH-LAT")


        print(
            f"{rec['label']:<17} | {rec['lon']:7.2f}° | {rec['lat']:+6.2f}° | {drac_lon:7.2f}° | "
            f"{rec['iau']:<8} | {sign_str:<25} | {star_str:<28} | {' '.join(flags)}"
        )

    hub_text = f"{profile['name'].upper()}\n{profile['subtitle']}"
    _, sky_pdf = plot_3d_voronoi_sky_sector(t, records, profile["name"], profile["slug"])
    _, wheel_pdf = plot_3d_draconic_biwheel(t, records, nn_lon, hub_text, profile["slug"])
    print(f"\nSaved charts in {BASE_DIR}:\n  • {sky_pdf}\n  • {wheel_pdf}")

    if sys.platform == "darwin":
        subprocess.run(["open", sky_pdf, wheel_pdf], check=False)


if __name__ == "__main__":
    run_chart()
