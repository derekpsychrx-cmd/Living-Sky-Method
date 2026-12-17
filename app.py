import base64
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from geopy.geocoders import Nominatim
from timezonefinder import TimezoneFinder
from skyfield.api import wgs84, position_of_radec

import matplotlib
matplotlib.use("Agg")
import astrology_engine_3d as engine

app = FastAPI(title="The Living Sky Method API")

@app.get("/")
def serve_home():
    return FileResponse("index.html")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

geolocator = Nominatim(user_agent="living_sky_method_app")
tf = TimezoneFinder()

# Load ephemeris & constellation map once on server startup
TS, EPH = engine.load_ephemeris_safely()
IAU_CONSTELLATION_AT = engine.load_constellation_map()


class ChartRequest(BaseModel):
    name: str
    birth_date: str   # "YYYY-MM-DD"
    birth_time: str   # "HH:MM" (24-hour)
    location: str     # e.g., "Oyster Bay, NY"


def resolve_location_and_utc(date_str: str, time_str: str, location_str: str):
    import requests

    geo_res = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": location_str, "count": 1, "language": "en", "format": "json"},
        timeout=10,
    ).json()

    if not geo_res.get("results"):
        raise HTTPException(status_code=400, detail=f"Could not find location: {location_str}")

    top = geo_res["results"][0]
    lat, lon = top["latitude"], top["longitude"]

    tz_name = tf.timezone_at(lat=lat, lng=lon)
    if not tz_name:
        raise HTTPException(status_code=400, detail="Could not determine timezone for that location.")

    local_dt = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H:%M")
    local_dt = local_dt.replace(tzinfo=ZoneInfo(tz_name))
    utc_dt = local_dt.astimezone(ZoneInfo("UTC"))

    utc_tuple = (
        utc_dt.year,
        utc_dt.month,
        utc_dt.day,
        utc_dt.hour,
        utc_dt.minute,
        0,
    )
    return lat, lon, tz_name, utc_tuple, local_dt, utc_dt


def encode_png(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


@app.post("/generate")
def generate_charts(req: ChartRequest):
    lat, lon, tz_name, utc_tuple, local_dt, utc_dt = resolve_location_and_utc(
        req.birth_date, req.birth_time, req.location
    )

    slug = re.sub(r"[^a-z0-9]+", "_", req.name.lower()).strip("_") or "custom"
    subtitle = f"{local_dt.strftime('%b %d, %Y • %H:%M %Z')}\n{req.location}"

    asteroids = engine.try_fetch_horizons_asteroids(utc_dt, lat, lon, slug)

    t = TS.utc(*utc_tuple)
    observer = EPH["earth"] + wgs84.latlon(lat, lon, elevation_m=15.0)
    clusters = engine.build_cluster_vectors(observer, t)

    de421_bodies = [
        ("Sun", EPH["sun"]), ("Moon", EPH["moon"]),
        ("Mercury", EPH["mercury"]), ("Venus", EPH["venus"]),
        ("Mars", EPH["mars"]), ("Jupiter", EPH["jupiter barycenter"]),
        ("Saturn", EPH["saturn barycenter"]), ("Uranus", EPH["uranus barycenter"]),
        ("Neptune", EPH["neptune barycenter"]), ("Pluto", EPH["pluto barycenter"]),
    ]

    records = []
    for label, target in de421_bodies:
        apparent = observer.at(t).observe(target).apparent()
        ra, dec, _ = apparent.radec()
        lat_e, lon_e, _ = apparent.ecliptic_latlon(epoch="date")
        records.append({
            "label": label, "lon": lon_e.degrees, "lat": lat_e.degrees,
            "ra_h": ra.hours, "dec_d": dec.degrees,
            "iau": IAU_CONSTELLATION_AT(apparent),
            "voronoi": engine.evaluate_3d_star_midpoint(ra.hours, dec.degrees),
        })

    for mb in asteroids:
        pos = position_of_radec(mb["ra_h"], mb["dec_d"], t=t)
        records.append({
            "label": mb["label"], "lon": mb["lon"], "lat": mb["lat"],
            "ra_h": mb["ra_h"], "dec_d": mb["dec_d"],
            "iau": IAU_CONSTELLATION_AT(pos),
            "voronoi": engine.evaluate_3d_star_midpoint(mb["ra_h"], mb["dec_d"]),
        })

    for label, lon_deg in engine.compute_ascendant_midheaven(t, lat, lon).items():
        ra_h, dec_d, iau_abbr = engine.true_ecliptic_of_date_to_j2000_radec(t, lon_deg, 0.0)
        records.append({
            "label": label, "lon": lon_deg, "lat": 0.0, "ra_h": ra_h, "dec_d": dec_d,
            "iau": iau_abbr,
            "voronoi": engine.evaluate_3d_star_midpoint(ra_h, dec_d, ecliptic_13_only=True),
        })

    lunar_pts = engine.compute_lunar_nodes_and_lilith(t, EPH)
    for label, lon_deg, lat_deg in [
        ("True North Node", lunar_pts["true_node_lon"], 0.0),
        ("True South Node", lunar_pts["south_node_lon"], 0.0),
        ("Lilith (Mean)", lunar_pts["mean_lilith_lon"], 0.0),
        ("Lilith (True 3D)", lunar_pts["true_lilith_lon"], lunar_pts["true_lilith_lat"]),
    ]:
        ra_h, dec_d, iau_abbr = engine.true_ecliptic_of_date_to_j2000_radec(t, lon_deg, lat_deg)
        records.append({
            "label": label, "lon": lon_deg, "lat": lat_deg, "ra_h": ra_h, "dec_d": dec_d,
            "iau": iau_abbr,
            "voronoi": engine.evaluate_3d_star_midpoint(ra_h, dec_d),
        })

    nn_lon = lunar_pts["true_node_lon"]
    hub_text = f"{req.name.upper()}\n{subtitle}"
    sky_png, sky_pdf = engine.plot_3d_voronoi_sky_sector(t, records, req.name, slug)
    wheel_png, wheel_pdf = engine.plot_3d_draconic_biwheel(t, records, nn_lon, hub_text, slug)

    return {
        "name": req.name,
        "location_resolved": {"lat": lat, "lon": lon, "timezone": tz_name},
        "utc_tuple": utc_tuple,
        "sky_map_png_base64": encode_png(sky_png),
        "biwheel_png_base64": encode_png(wheel_png),
    }
