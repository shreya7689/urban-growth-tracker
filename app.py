"""Urban Growth and Forest Loss Tracker.   Run:  streamlit run app.py"""
import calendar
import hashlib
import io
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.change import compare, match_sizes
from src.fetch import FIRST_YEAR, Copernicus, FetchError, find_place, make_area, years_to_check
from src.gradcam import explain, overlay
from src.predict import (COLORS, GROUPS, HAZE_MODEL_PATH, MODEL_PATH, NO_DATA, TILE, TILE_KM2, LandUseModel,
                         decide, draw_boxes, draw_map, percentages)
from src.timeline import draw_years, first_built_year, suspicious, year_colors

st.set_page_config(page_title="Urban Growth and Forest Loss Tracker", page_icon="🛰️", layout="wide")
st.title("Urban Growth and Forest Loss Tracker")
st.write("See where forest or farmland became built-up, and when, using satellite images of one place over several years.")


@st.cache_resource(show_spinner="Loading the model...")
def get_model(path, changed):
    return LandUseModel(path)


@st.cache_data(show_spinner="Classifying tiles...", max_entries=80)
def classify(key, path, changed, _image):
    return get_model(path, changed).probabilities(_image)


def analyse(days):
    """Label every tile, averaging over one or more images of the same place."""
    scores = []
    for image in days:
        key = hashlib.md5(image.tobytes()).hexdigest() + str(image.size)
        scores.append(classify(key, str(model_path), model_path.stat().st_mtime, image))
    return decide(scores)


def legend(items):
    st.markdown(" ".join(
        f"<span style='white-space:nowrap;margin-right:12px'><span style='display:inline-block;width:14px;height:14px;"
        f"background:rgb{color};vertical-align:middle;margin-right:4px'></span>{label}</span>"
        for color, label in items), unsafe_allow_html=True)


@st.cache_resource
def get_copernicus(client_id, client_secret):
    return Copernicus(client_id, client_secret)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_place(text):
    return find_place(text)


def read_key():
    try:
        return st.secrets["CDSE_CLIENT_ID"], st.secrets["CDSE_CLIENT_SECRET"]
    except (KeyError, FileNotFoundError):
        return None


def to_png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


if not MODEL_PATH.exists():
    st.error("models/model.pth is missing. Run train.ipynb first.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    opacity = st.slider("Map colour strength", 0.0, 1.0, 0.45, 0.05)
    min_conf = st.slider("Minimum confidence for a change", 0.0, 0.95, 0.60, 0.05,
                         help="Higher values report fewer changes, but surer ones.")
    model_path = MODEL_PATH
    if HAZE_MODEL_PATH.exists() and st.toggle("Use the haze-trained model", value=True):
        model_path = HAZE_MODEL_PATH
    st.caption(f"Each tile is 64 x 64 pixels. At 10 m per pixel, that is {TILE_KM2:.2f} km².")

AREAS = {"5 x 5 km": 8, "8 x 8 km": 12, "10 x 10 km": 16, "15 x 15 km": 24}


MONTHS = list(calendar.month_name)[1:]


def fetch_years(client, area, years, month, status):
    """Get the clearest image of each year. Years without one are skipped."""
    shots, missing = [], []
    for i, year in enumerate(years, start=1):
        status.update(label=f"Looking for the clearest days around {MONTHS[month - 1]} {year} ({i} of {len(years)})...")
        shot = client.clearest(area, year, month)
        if shot:
            shots.append({"year": year, **shot})
        else:
            missing.append(year)
    if len(shots) < 2:
        raise FetchError("Fewer than two years had a clear image. Try another month, such as February.")
    return shots, missing


def choose_place():
    """Download one image per year. Returns two chosen (images, labels), or None."""
    key = read_key()
    if not key:
        st.info("Automatic download needs a free Copernicus key in .streamlit/secrets.toml. "
                "You can still use 'Upload my own images'.")
        return None
    with st.form("place"):
        text = st.text_input("Place name or coordinates", placeholder="Whitefield, Bengaluru   or   12.97, 77.75")
        a, b, c, d = st.columns(4)
        choices = list(range(FIRST_YEAR, date.today().year - 1))
        first = a.selectbox("From year", choices, index=min(2, len(choices) - 1))
        step = b.selectbox("Check", [1, 2, 3], index=1, format_func=lambda n: "every year" if n == 1 else f"every {n} years")
        month = c.selectbox("Month", range(1, 13), index=1, format_func=lambda m: MONTHS[m - 1],
                            help="The same month is used every year, so seasons don't look like change. "
                                 "The app averages the clearest days around it (up to 3).")
        size = d.selectbox("Area", list(AREAS), index=2)
        go = st.form_submit_button("Show timeline", type="primary")
    if go:
        st.session_state.pop("timeline", None)
        if not text.strip():
            st.warning("Enter a place first.")
            return None
        try:
            with st.status("Finding the place...") as status:
                name, lat, lon = cached_place(text.strip())
                area = make_area(lat, lon, AREAS[size])
                shots, missing = fetch_years(get_copernicus(*key), area, years_to_check(first, month, step), month, status)
                status.update(label="Images ready", state="complete")
        except FetchError as error:
            st.error(str(error))
            return None
        st.session_state.timeline = {"shots": shots, "missing": missing, "name": name, "lat": lat, "lon": lon}
    data = st.session_state.get("timeline")
    if not data:
        return None
    st.markdown(f"**{data['name']}** ([check on map](https://www.openstreetmap.org/?mlat={data['lat']}"
                f"&mlon={data['lon']}#map=12/{data['lat']}/{data['lon']}))")
    st.caption("Place search © OpenStreetMap contributors. Contains modified Copernicus Sentinel data.")
    show_timeline(data["shots"], data["missing"])

    st.subheader("Compare two years")
    years = [shot["year"] for shot in data["shots"]]
    a, b = st.columns(2)
    old = a.selectbox("Before", years[:-1])
    new = b.selectbox("After", [y for y in years if y > old], index=len([y for y in years if y > old]) - 1)
    pair = [next(shot for shot in data["shots"] if shot["year"] == y) for y in (old, new)]
    return [shot["images"] for shot in pair], [f"{shot['day']:%d %B %Y}" for shot in pair]


def show_timeline(shots, missing):
    years = [shot["year"] for shot in shots]
    results = [analyse(shot["images"]) for shot in shots]
    shares = [percentages(grid) for grid, _ in results]
    notes = suspicious(years, results, [shot["haze"] for shot in shots])

    st.subheader("Built-up area over time")
    table = pd.DataFrame({
        "Year": [str(y) for y in years],
        "Image date": [f"{shot['day']:%d %b %Y}" for shot in shots],
        "Days averaged": [", ".join(f"{d:%d %b}" for d in sorted(shot["days"])) for shot in shots],
        **{f"{g} (%)": [round(s[g], 1) for s in shares] for g in GROUPS},
        "Days checked": [shot["checked"] for shot in shots],
        "Haze (0-100)": [round(100 * shot["haze"]) for shot in shots],
        "Check": [notes.get(y, "") for y in years],
    })
    chart_data = table.rename(columns={"Built-up (%)": "built"})
    base = alt.Chart(chart_data).encode(
        x=alt.X("Year:O", title=None, axis=alt.Axis(labelAngle=0, ticks=False)),
        y=alt.Y("built:Q", title="Built-up area (% of tiles)", scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(values=[0, 25, 50, 75, 100])),
        tooltip=["Year:O", "Image date:N", alt.Tooltip("built:Q", title="Built-up (%)"), "Haze (0-100):Q", "Check:N"])
    bars = base.mark_bar(size=44, cornerRadiusEnd=4, color="#d73027")
    ink = "#fafafa" if st.context.theme.type == "dark" else "#31333f"
    numbers = base.mark_text(dy=-9, fontSize=14, color=ink).encode(text=alt.Text("built:Q", format=".1f"))
    left, right = st.columns([3, 2])
    left.altair_chart(bars + numbers, width="stretch")

    built_year = first_built_year([grid for grid, _ in results], years)
    colors = year_colors(years)
    right.image(draw_years(shots[-1]["image"], built_year, colors), width="stretch",
                caption="When each tile became built-up and stayed that way")
    with right:
        legend([(colors[years[0]], f"by {years[0]}")] + [(colors[y], f"{p + 1}-{y}" if y - p > 1 else str(y))
                                                         for p, y in zip(years, years[1:])])

    for year, reason in notes.items():
        st.warning(f"Be careful with {year}: {reason}.")
    if missing:
        st.caption("Skipped because no clear image was found: " + ", ".join(map(str, missing)))
    with st.expander("Table for every year"):
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Download timeline (CSV)", table.to_csv(index=False).encode("utf-8-sig"), "timeline.csv", "text/csv")


def upload():
    left, right = st.columns(2)
    files = [left.file_uploader("Before (earlier date)", type=["png", "jpg", "jpeg"]),
             right.file_uploader("After (later date)", type=["png", "jpg", "jpeg"])]
    if not any(files):
        st.info("Upload two images to compare them, or one image to map it.")
        return None
    try:
        images = [Image.open(f).convert("RGBA") for f in files if f]
        if len(images) == 2:
            images = list(match_sizes(*images))
    except (ValueError, OSError) as error:
        st.error(f"Could not use these images. {error}")
        return None
    return [[image] for image in images], ["Before", "After"]


mode = st.radio("Images", ["Choose a place", "Upload my own images"], horizontal=True, label_visibility="collapsed")
picked = choose_place() if mode == "Choose a place" else upload()
if not picked:
    st.stop()
day_sets, labels = picked
images = [days[0] for days in day_sets]      # the clearest day, used for display

try:
    results = [analyse(days) for days in day_sets]
except ValueError as error:
    st.error(str(error))
    st.stop()

if any((grid == NO_DATA).all() for grid, _ in results):
    st.error("One of the images is empty (all black or transparent).")
    st.stop()

legend([(COLORS[g], g) for g in GROUPS])


def show_reasons(start):
    """Grad-CAM for one tile, on every image being compared."""
    st.subheader("Why did the model choose this label?")
    rows, cols = results[0][0].shape
    a, b, _ = st.columns([1, 1, 3])
    row = a.number_input("Row (from the top)", 1, rows, int(start[0]) + 1)
    col = b.number_input("Column (from the left)", 1, cols, int(start[1]) + 1)
    r, c = row - 1, col - 1

    where = np.zeros((rows, cols), bool)
    where[r, c] = True
    columns = st.columns([2] + [3] * len(images))
    columns[0].image(draw_boxes(images[-1], where, width=10), caption="Where this tile is", width="stretch")
    model = get_model(str(model_path), model_path.stat().st_mtime)
    for column, image, label, (grid, conf) in zip(columns[1:], images, labels, results):
        if grid[r, c] == NO_DATA:
            column.info(f"{label}: no data for this tile.")
            continue
        group = GROUPS[grid[r, c]]
        tile = image.crop((c * TILE, r * TILE, (c + 1) * TILE, (r + 1) * TILE))
        name, chance, heat = explain(model, tile, group)
        plain, hot = column.columns(2)
        plain.image(tile.convert("RGB").resize((TILE * 5, TILE * 5), Image.BICUBIC), caption=label, width="stretch")
        hot.image(overlay(tile, heat), caption="Red = mattered most", width="stretch")
        column.markdown(f"**{group}** ({conf[r, c]:.0%} sure). Closest EuroSAT class: {name}, "
                        f"{chance:.0%} on the image shown.")
    st.caption("This is Grad-CAM. It shows roughly where the model looked, not proof of its reasons. "
               "Any label averaged over several days is explained using the clearest day.")


if len(images) == 1:
    grid, conf = results[0]
    left, right = st.columns([2, 1])
    left.image(draw_map(images[0], grid, opacity), width="stretch")
    right.dataframe(pd.DataFrame({"Land use": GROUPS, "Share (%)": [round(percentages(grid)[g], 1) for g in GROUPS]}),
                    hide_index=True, width="stretch")
    right.caption(f"Average confidence: {conf[grid != NO_DATA].mean():.0%}")
    show_reasons((0, 0))
    st.stop()

(g1, c1), (g2, c2) = results
p1, p2 = percentages(g1), percentages(g2)
change = compare(g1, c1, g2, c2, min_conf)

a, b, c = st.columns(3)
for column, group in ((a, "Built-up"), (b, "Forest"), (c, "Farmland")):
    column.metric(f"{group}, after", f"{p2[group]:.1f}%", f"{p2[group] - p1[group]:+.1f} points",
                  delta_color="off")

left, right = st.columns(2)
left.image(draw_map(images[0], g1, opacity), caption=labels[0], width="stretch")
right.image(draw_map(images[1], g2, opacity), caption=labels[1], width="stretch")

st.subheader("What changed")
new_built = int(change["new_built_up"].sum())
st.write(f"**{new_built} tiles ({new_built * TILE_KM2:.1f} km²)** went from forest or farmland to built-up. "
         f"In total, {int(change['changed'].sum())} of {change['valid']} tiles changed.")
left, right = st.columns(2)
only_built = left.toggle("Show only new built-up areas", value=True)
picture = draw_boxes(images[1], change["new_built_up"] if only_built else change["changed"])
left.image(picture, caption="Changed tiles are outlined on the later image", width="stretch")
right.dataframe(pd.DataFrame({
    "Land use": GROUPS,
    "Before (%)": [round(p1[g], 1) for g in GROUPS],
    "After (%)": [round(p2[g], 1) for g in GROUPS],
    "Change (points)": [round(p2[g] - p1[g], 1) for g in GROUPS],
}), hide_index=True, width="stretch")
if change["transitions"]:
    table = pd.DataFrame(change["transitions"])
    right.dataframe(table, hide_index=True, width="stretch")
    right.download_button("Download changes (CSV)", table.to_csv(index=False).encode("utf-8-sig"), "changes.csv", "text/csv")
right.download_button("Download change map (PNG)", to_png(picture), "change_map.png", "image/png")

interesting = np.argwhere(change["new_built_up"] if new_built else change["changed"])
show_reasons(interesting[0] if len(interesting) else (0, 0))

if change["unsure"]:
    st.caption(f"Tiles left out of the change count because the model wasn't confident enough: {change['unsure']}")
st.caption("These are model estimates for a first look, not proof of land-use change. The model learned from European "
           "images, so expect more mistakes elsewhere. Clouds and different seasons can also look like change.")
