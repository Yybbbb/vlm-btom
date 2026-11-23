"""Rebuild both Aboody tasks from the local CogGym and OSF archives."""
import argparse
import csv
import os
import html
import json
import re

import numpy as np
from PIL import Image, ImageDraw
from vlmbtom.scene_reading.aboody2.grid import boundaries
from vlmbtom.scene_reading.aboody2.pixel_check import DIRECT_ROUTE_TRIAL_IDS, measure_geometry, shared_template
from vlmbtom.config import ROOT, SOURCE_ROOT, TASK_ROOT, require_source
from vlmbtom.evaluation.metrics import corrected_correlation, participant_orders
from vlmbtom.evaluation.scoring import PARTICIPANT_SPLITS, RESAMPLING_SEED
from vlmbtom.tasks.aboody import (CELL_PITCH, ENTRANCE, LEFT_INNER_X, RIGHT_INNER_X,
                                  align_egg_record, labels, load, pirate_picture, split_at)

FIELD_ORIGINS = {"left": (LEFT_INNER_X, -1), "right": (RIGHT_INNER_X, 1)}
VERTICAL_PITCH = 11.25
BASELINE_Y = 239
FIELD_TOP, FIELD_BOTTOM = 37, 238
CROP_START = {"left": 35, "right": RIGHT_INNER_X}
CROP_WIDTH = 268
EGG_COLOR_BOUNDS = (210, 155, 145)
MIN_EGG_PIXELS = 24
RING_COLOR_MIN = (200, 210, 178)
RING_RADII = (8, 15)
MIN_PRIZE_PIXELS = 35
PRIZE_MARGIN = 10
ARROW_ROWS = slice(250, 260)
ARROW_COLUMNS = (slice(260, 320), slice(430, 490))
ARROW_DARK_LIMIT = 65
MIN_ARROW_PIXELS = 8
MIN_ORIENTATION_MARGIN = 2
MEAN_TOLERANCE = 1e-9
OSF = SOURCE_ROOT / "aboody_osf"
DEV = [["7", "11", "38", "59", "52"], ["36_40_1X", "36_20_0X", "24_1_1X", "12_40_1X", "12_20_0X"]]


def csv_rows(path):
    """Read a source CSV and return its rows as mappings."""
    with require_source(path, "Aboody OSF CSV table").open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def included(row, experiment):
    """Return whether a participant row satisfies the experiment inclusion rules."""
    if experiment == 1:
        return float(row["AttnCheck1_LEFT"]) > float(row["AttnCheck1_RIGHT"])
    return (row["passed_beginning_inclusion"] == "included"
            and float(row["Attn1Xpirate"]) > float(row["Attn1Xmap"])
            and float(row["Attn2Xpirate"]) < float(row["Attn2Xmap"]))


def egg_scene(row):
    """Decode a stimulus row into fields, prizes and choice in the OSF frame.

    Right_Egg identifies the displayed prize in each field.
    """
    truth = {"choice": row["Choice"].lower()}
    assert truth["choice"] in ("left", "right")
    for side, suffix in [("left", "A"), ("right", "B")]:
        entrance, *eggs = json.loads(row["Coordinates_" + suffix])
        prize = int(row["Right_Egg_" + suffix])
        assert entrance == list(ENTRANCE) and len(eggs) == int(row["Number_Eggs_" + suffix])
        assert prize in [egg[0] for egg in eggs]
        truth[side] = dict(entrance=entrance, eggs=eggs, prize_node=prize)
    return truth


def egg_offset(side, x, y):
    _, direction = FIELD_ORIGINS[side]
    return direction * CELL_PITCH * x, VERTICAL_PITCH * y


def overlay(trial, directory):
    """Write a development trial image with truth annotations into the directory."""
    im = Image.open(ROOT / trial["images"][0]).convert("RGB")
    truth = trial["truth"]
    if "left" in truth:
        draw = ImageDraw.Draw(im)
        for side in FIELD_ORIGINS:
            field = truth[side]
            for node, x, y in [field["entrance"], *field["eggs"]]:
                dx, dy = egg_offset(side, x, y)
                u, v = FIELD_ORIGINS[side][0] + dx, BASELINE_Y - dy
                color = "red" if node == field["prize_node"] else "navy"
                draw.ellipse((u-6, v-6, u+6, v+6), outline=color, width=2)
                draw.text((u+4, v-12), str(node), fill=color)
        draw.text((10, 305), "Choice: " + truth["choice"] + "    Red ring: prize", fill="black")
    else:
        canvas = Image.new("RGB", (im.width+225, im.height), "white")
        canvas.paste(im)
        ImageDraw.Draw(canvas).multiline_text((im.width+8, 15), "\n".join(
            f"{key}: {value}" for key, value in truth.items() if key != "picture"), fill="black", spacing=8)
        im = canvas
    im.save(directory / f"overlay_{trial['id']}.png")


def picture_agrees(trial):
    """Compare an egg trial's original picture with its truth and return a single verdict."""
    with Image.open(ROOT / trial["images"][0]) as picture:
        rgb = np.asarray(picture.convert("RGB"))
    truth = trial["truth"]
    differences = []
    for side, other in (("left", "right"), ("right", "left")):
        origin, direction = FIELD_ORIGINS[side]
        start = CROP_START[side]
        field = rgb[FIELD_TOP:FIELD_BOTTOM, start:start + CROP_WIDTH]
        red, green, blue = field.transpose(2, 0, 1)
        yellow = (red > EGG_COLOR_BOUNDS[0]) & (green > EGG_COLOR_BOUNDS[1]) & (blue < EGG_COLOR_BOUNDS[2])
        rows, cols = np.nonzero(yellow)
        # Project yellow interiors to the nearest field grid intersection.
        x = np.rint((cols + start - origin) / (direction * CELL_PITCH))
        y = np.rint((BASELINE_Y - rows - FIELD_TOP) / VERTICAL_PITCH)
        cells, counts = np.unique(np.column_stack((x, y)), axis=0, return_counts=True)
        observed = set(map(tuple, cells[counts >= MIN_EGG_PIXELS]))
        expected = {(x, y) for _, x, y in truth[side]["eggs"]}
        swapped = {(x, y) for _, x, y in truth[other]["eggs"]}
        differences.append(len(observed ^ swapped) - len(observed ^ expected))
        if observed != expected:
            return False
        # Count white circumference pixels around every detected egg center.
        rows, cols = np.nonzero((red > RING_COLOR_MIN[0]) & (green > RING_COLOR_MIN[1]) & (blue > RING_COLOR_MIN[2]))
        ring_counts = {}
        for x, y in observed:
            field_x, field_y = egg_offset(side, x, y)
            dx = cols + start - origin - field_x
            dy = rows + FIELD_TOP - BASELINE_Y + field_y
            radius = np.hypot(dx, dy)
            ring_counts[x, y] = np.count_nonzero((radius >= RING_RADII[0]) & (radius <= RING_RADII[1]))
        prize = truth[side]["prize_node"]
        _, x, y = next(egg for egg in truth[side]["eggs"] if egg[0] == prize)
        prize_count = ring_counts.pop((x, y))
        if prize_count < MIN_PRIZE_PIXELS or prize_count <= max(ring_counts.values(), default=0) + PRIZE_MARGIN:
            return False
    # At arrowhead height, only the chosen side has black ink.
    arrow = np.max(rgb[ARROW_ROWS], axis=2) < ARROW_DARK_LIMIT
    left, right = (arrow[:, columns].sum() > MIN_ARROW_PIXELS for columns in ARROW_COLUMNS)
    return bool(sum(differences) >= MIN_ORIENTATION_MARGIN and left != right and left == (truth["choice"] == "left"))


def participant_agreement(records):
    """Print participant agreement statistics computed from development records."""
    dev = [r for r in records if r["trial"]["split"] == "dev"]
    ratings = np.array([v for r in dev for v in r["ratings"].values()])
    means = ratings.mean(axis=1)
    correlations = []
    for order in participant_orders(ratings.shape[1], PARTICIPANT_SPLITS, RESAMPLING_SEED):
        a, b = np.split(order, 2)
        correlations.append(np.corrcoef(ratings[:, a].mean(1), ratings[:, b].mean(1))[0, 1])
    r = np.mean(correlations)
    print("Means", means, "split half", r, "SB", corrected_correlation(r))


def stimulus_paths(source, trial):
    return [source / name for stimulus in trial["stimuli"] for name in stimulus["media_url"]]


def pirate_route_template(source, trials):
    """Read the two calibration pictures from CogGym before converted records exist."""
    by_id = {trial["id"]: trial for trial in trials}
    patterns = []
    for ident in DIRECT_ROUTE_TRIAL_IDS:
        if ident not in by_id:
            raise ValueError(f"Missing pirate calibration trial {ident} in {source / 'trial.jsonl'}")
        path, = stimulus_paths(source, by_id[ident])
        with Image.open(require_source(path, "pirate direct-route calibration picture")) as image:
            _, pattern = measure_geometry(image, boundaries(image))
        patterns.append(pattern)
    return shared_template(patterns)


def build(n):
    """Convert the numbered experiment into a task directory with data and audit files."""
    task = f"aboody{n}"
    directory = TASK_ROOT / task
    directory.mkdir(parents=True, exist_ok=True)
    source = require_source(SOURCE_ROOT / f"coggym/EML/Aboody2025Inferring/exp{n}", "CogGym trial materials")
    require_source(OSF / "Data", "Aboody OSF participant and stimulus tables")

    def lines(name):
        path = require_source(source / f"{name}.jsonl", f"CogGym {name} records")
        return [json.loads(line) for line in path.read_text().splitlines()]

    def rows(name):
        return csv_rows(OSF / "Data" / f"Experiment {n} Data_{name}.csv")

    trials = lines("trial")
    assert [t["id"] for i, t in enumerate(trials, 1) if split_at(i) == "dev"] == ["trial_"+s for s in DEV[n-1]]
    direct_route = pirate_route_template(source, trials) if n == 2 else None
    items = [i for i in lines("instruction") if i["type"] == "instruction"]
    paragraphs = []
    for item in items:
        blocks = re.findall(r"<p>(.*?)</p>", item["text"], re.S)
        paragraphs.append("\n".join(" ".join(html.unescape(re.sub("<[^>]+>", "", b)).split()) for b in blocks))
    queries = []
    for q in trials[0]["queries"]:
        bounds = {k: q["slider_config"][k] for k in ("min", "max")}
        low, high = labels(q["prompt"], *bounds.values())
        queries.append(dict(tag=q["tag"], prompt=q["prompt"], **bounds, low_label=low, high_label=high))
    metadata = dict(task=task, instructions="\n\n".join(paragraphs), queries=queries,
                    instruction_images=[os.path.relpath(source/p, ROOT) for i in items for p in i.get("media_url", [])])
    people = [p for p in rows("Participants") if included(p, n)]
    participants = [p["N" if n == 1 else "SubjectID"] for p in people]
    raw = json.loads(require_source(source/"human_data_ind.json", "CogGym participant responses").read_text())
    assert len(set(participants)) == len(people) == raw["participants_info"]["count"]
    stimuli = rows("Main Model" if n == 1 else "Model")
    records, mismatches, order_issues = [], [], []
    picture_checks = {}
    for position, t in enumerate(trials, 1):
        assert t["queries"] == trials[0]["queries"]
        tid = t["id"]
        key = tid.removeprefix("trial_")
        ratings = {}
        osf_ratings = {}
        same = True
        for q in queries:
            tag = q["tag"]
            field = tag.split("_")[0]
            column = f"T{key}_{field.upper()}" if n == 1 else key+field
            expected = [float(p[column]) for p in people]
            osf_ratings[tag] = expected
            ratings[tag] = raw[tid][tag]
            same &= np.isclose(np.mean(expected), np.mean(ratings[tag]), atol=MEAN_TOLERANCE, rtol=0)
            if expected != ratings[tag]:
                order_issues.append(tid)
            assert len(ratings[tag]) == len(people)
        if not same:
            mismatches.append(tid)
        record = dict(ratings=ratings)
        if n == 1:
            matches = [row for row in stimuli if row["Trial"] == key]
            truth = egg_scene(matches[0])
            assert all(egg_scene(row) == truth for row in matches)
        else:
            fields = ("island size", "map travel cost", "choice")
            match, = [row for row in stimuli if "_".join(row[k] for k in fields) + "X" == key]
            truth = {k: json.loads(v) for k, v in match.items() if not k.startswith("predicted")}
        images = [os.path.relpath(path, ROOT) for path in stimulus_paths(source, t)]
        assert len(images) == 1 and all(require_source(ROOT / p, "Aboody stimulus").is_file() for p in images)
        if n == 2:
            with Image.open(ROOT / images[0]) as image:
                axes = boundaries(image)
                reading, pattern = measure_geometry(image, axes)
                reading["via_map"] = not np.array_equal(pattern, direct_route)
                picture = pirate_picture(reading, axes, fetched_map=truth["choice"])
            checks = {
                "route_agrees": reading["via_map"] == truth["choice"],
                "land_count_agrees": len(picture["land"]) == truth["island size"],
            }
            picture_checks[tid] = checks
            print(tid, *(f"{name}={'PASS' if agrees else 'FAIL'}" for name, agrees in checks.items()))
            truth["picture"] = picture
        trial = dict(id=tid, position=position, split=split_at(position), images=images, truth=truth)
        record["trial"] = trial
        if n == 1:
            align_egg_record(record, osf_ratings)
        records.append(record)
        if trial["split"] == "dev":
            overlay(trial, directory)
    (directory/"data.json").write_text(json.dumps(dict(metadata=metadata, participants=participants,
        records=records), indent=2, allow_nan=False)+"\n")
    audit = {"mean_mismatch_ids": mismatches, "participant_vector_mismatch_ids": sorted(set(order_issues))}
    if n == 1:
        audit["osf_scene_mirrored_ids"] = [
            r["trial"]["id"] for r in records if r["trial"]["osf_scene_mirrored"]
        ]
    else:
        audit["picture_checks"] = picture_checks
    (directory/"validation.json").write_text(json.dumps(audit, indent=2)+"\n")
    participant_agreement(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-pictures", choices=("dev", "all"))
    split = parser.parse_args().check_pictures
    if split:
        passed = True
        for trial in load("aboody1", split, allow_heldout=split == "all")["trials"]:
            agrees = picture_agrees(trial)
            print(trial["id"], "PASS" if agrees else "FAIL")
            passed &= agrees
        return int(not passed)
    else:
        for experiment in (1, 2):
            build(experiment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
