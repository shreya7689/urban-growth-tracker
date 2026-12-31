"""Download matching Sentinel-2 images of any place from Copernicus.

Every image covers exactly the same area at 10 m per pixel, and uses the same
brightness range as the EuroSAT training images.
"""
import calendar
import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone

import numpy as np
import requests
from PIL import Image
from pyproj import Transformer

TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
SEARCH_URL = "https://sh.dataspace.copernicus.eu/catalog/v1/search"
IMAGE_URL = "https://sh.dataspace.copernicus.eu/process/v1"
PLACE_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "land-use-analyzer-student-project/1.0"

FIRST_YEAR = 2016
MAX_SCENE_CLOUD = 60    # percent, for the whole satellite pass (our small area may still be clear)
MAX_LOCAL_CLOUD = 0.10  # share of cloudy pixels allowed in our own area
EXTRA_DAYS = 10         # also look this many days before and after the chosen month
PREVIEW = 160           # small preview size in pixels, used to judge each day

EVALSCRIPT = """//VERSION=3
function setup() {
  return { input: ["B02", "B03", "B04", "dataMask"], output: { bands: 4 } };
}
function evaluatePixel(s) {
  return [s.B04 / 0.275, s.B03 / 0.275, s.B02 / 0.275, s.dataMask];
}"""


class FetchError(Exception):
    """A problem with a message that is safe to show to the user."""


def send(method, url, **kwargs):
    """Send a request. Short connection problems are retried twice."""
    for wait in (2, 5, None):
        try:
            reply = requests.request(method, url, timeout=60, **kwargs)
        except requests.RequestException:
            reply = None
        if reply is not None and reply.status_code < 500 and reply.status_code != 429:
            break
        if wait:
            time.sleep(wait)
    if reply is None:
        raise FetchError("Could not reach the server. Check your internet connection and try again.")
    if reply.status_code == 429:
        raise FetchError("Too many requests, or the monthly limit is used up. Wait a minute and try again.")
    if not reply.ok:
        raise FetchError(f"The server refused the request (error {reply.status_code}): {reply.text[:200]}")
    return reply


# ---------------------------------------------------------------- finding a place
_place_lock = threading.Lock()
_last_place_call = 0.0


def find_place(text):
    """Accepts 'lat, lon' or a place name. Returns (name, lat, lon)."""
    match = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*", text)
    if match:
        lat, lon = float(match[1]), float(match[2])
        if not (-80 <= lat <= 84 and -180 <= lon <= 180):
            raise FetchError("Those coordinates are out of range. Use latitude, longitude, such as 12.97, 77.75.")
        return f"{lat:.4f}, {lon:.4f}", lat, lon

    # OpenStreetMap allows at most 1 request per second for the whole app.
    global _last_place_call
    with _place_lock:
        time.sleep(max(0.0, 1.1 - (time.monotonic() - _last_place_call)))
        _last_place_call = time.monotonic()
        try:
            found = send("GET", PLACE_URL, params={"q": text, "format": "jsonv2", "limit": 1},
                         headers={"User-Agent": USER_AGENT}).json()
        except FetchError:
            raise FetchError("The place search is not answering. Enter coordinates instead, such as 12.97, 77.75. "
                             "In Google Maps, right-click a place to copy them.") from None
    if not found:
        raise FetchError(f"Could not find '{text}'. Add the city or country, or enter coordinates.")
    return found[0]["display_name"], float(found[0]["lat"]), float(found[0]["lon"])


def make_area(lat, lon, tiles):
    """A square of tiles x tiles around the point, measured in metres (UTM)."""
    epsg = (32600 if lat >= 0 else 32700) + min(int((lon + 180) // 6) + 1, 60)
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    half = tiles * 64 * 10 / 2
    x, y = round(x / 10) * 10, round(y / 10) * 10
    box = [x - half, y - half, x + half, y + half]
    lonlat = Transformer.from_crs(epsg, 4326, always_xy=True).transform_bounds(*box)
    return {"epsg": epsg, "box": box, "lonlat": list(lonlat), "pixels": tiles * 64}


# ---------------------------------------------------------------- judging an image
def quality(image):
    """Return (complete, cloud, haze) for one image. Lower cloud and haze are better.

    cloud: share of pixels that are bright and colourless.
    haze:  brightness of the darkest blue pixels. Clear air leaves shadows and water
           dark; haze and smog scatter blue light and lift them (dark-object method).
    """
    pixels = np.asarray(image.convert("RGBA")).astype(int)
    seen = pixels[..., 3] > 0
    if seen.mean() < 0.98:
        return False, 1.0, 1.0
    rgb = pixels[..., :3][seen]
    low, high = rgb.min(1), rgb.max(1)
    cloud = float(((low > 200) & (high - low < 40)).mean())
    haze = float(np.percentile(rgb[:, 2], 2)) / 255
    return True, cloud, haze


# ---------------------------------------------------------------- Copernicus
class Copernicus:
    def __init__(self, client_id, client_secret):
        self.login = {"grant_type": "client_credentials", "client_id": client_id, "client_secret": client_secret}
        self.token, self.expires = None, 0.0
        self.lock = threading.Lock()

    def headers(self):
        with self.lock:
            if time.time() > self.expires - 30:
                try:
                    reply = requests.post(TOKEN_URL, data=self.login, timeout=60)
                except requests.RequestException:
                    raise FetchError("Could not reach Copernicus. Check your internet connection.") from None
                if not reply.ok:
                    raise FetchError("Copernicus did not accept the key. Check both values in .streamlit/secrets.toml.")
                data = reply.json()
                self.token, self.expires = data["access_token"], time.time() + data.get("expires_in", 300)
            return {"Authorization": f"Bearer {self.token}"}

    def clear_days(self, area, start, end):
        """Days with a satellite pass that is not mostly cloud."""
        body = {"bbox": area["lonlat"], "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
                "collections": ["sentinel-2-l1c"], "limit": 100}
        clouds = {}
        for _ in range(10):
            reply = send("POST", SEARCH_URL, json=body, headers=self.headers()).json()
            for item in reply.get("features", []):
                day = date.fromisoformat(item["properties"]["datetime"][:10])
                clouds[day] = max(clouds.get(day, 0), item["properties"].get("eo:cloud_cover", 100))
            following = reply.get("context", {}).get("next")
            if not following:
                break
            body["next"] = following
        return [day for day, cloud in clouds.items() if cloud <= MAX_SCENE_CLOUD]

    def download(self, area, day, pixels=None):
        size = pixels or area["pixels"]
        body = {
            "input": {
                "bounds": {"bbox": area["box"],
                           "properties": {"crs": f"http://www.opengis.net/def/crs/EPSG/0/{area['epsg']}"}},
                "data": [{"type": "sentinel-2-l1c",
                          "dataFilter": {"timeRange": {"from": f"{day}T00:00:00Z", "to": f"{day}T23:59:59Z"}}}],
            },
            "output": {"width": size, "height": size,
                       "responses": [{"identifier": "default", "format": {"type": "image/png"}}]},
            "evalscript": EVALSCRIPT,
        }
        reply = send("POST", IMAGE_URL, json=body, headers=self.headers() | {"Accept": "image/png"})
        return Image.open(io.BytesIO(reply.content)).convert("RGBA")

    def clearest(self, area, year, month, keep=3, today=None):
        """Check every pass around the month and return the clearest days, or None.

        "image" and "day" are the single best day. "images" and "days" hold up to
        `keep` days, best first. A day is kept only if it is nearly as clear as the best.
        """
        today = today or datetime.now(timezone.utc).date()
        start = date(year, month, 1) - timedelta(days=EXTRA_DAYS)
        end = date(year, month, calendar.monthrange(year, month)[1]) + timedelta(days=EXTRA_DAYS)
        days = sorted(self.clear_days(area, start, min(end, today)))
        if not days:
            return None
        with ThreadPoolExecutor(4) as pool:
            previews = pool.map(lambda day: self.download(area, day, PREVIEW), days)
            scores = [(day, *quality(preview)) for day, preview in zip(days, previews)]
            usable = sorted((haze + 3 * cloud, day, cloud, haze) for day, complete, cloud, haze in scores
                            if complete and cloud <= MAX_LOCAL_CLOUD)
            if not usable:
                return None
            best, day, cloud, haze = usable[0]
            chosen = [row[1] for row in usable[:keep] if row[0] <= best + 0.10]
            images = list(pool.map(lambda d: self.download(area, d), chosen))
        return {"image": images[0], "day": day, "images": images, "days": chosen,
                "checked": len(days), "cloud": cloud, "haze": haze}


def years_to_check(first, month, step, today=None):
    """Years from `first` to the latest year in which the month has finished."""
    today = today or date.today()
    last = today.year if (today.year, today.month) > (today.year, month) else today.year - 1
    return sorted({first, *range(last, first, -step)}) if first < last else [last]
