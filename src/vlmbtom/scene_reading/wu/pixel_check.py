"""Check Wu scene readings independently against the decoded participant pixels and the authored moves."""

from collections import defaultdict

from ...results import save
from ...tasks import wu
from ...tasks.wu_frames import pixels

# The authored display starts the countdown here before applying the action sequence.
AUTHORED_COUNTDOWN_START = 10


class _Comparisons:
    """Accumulate frame- and trial-level agreement for each source and field."""

    def __init__(self):
        """Initialize empty field results and disagreement records."""
        self.fields = defaultdict(list)
        self.disagreements = []

    def record(self, source, trial, filename, observed, expected):
        """Compare expected fields with observed for source, trial and filename. Return None."""
        for field, reference in expected.items():
            reading = observed.get(field)
            if field in ("boxes", "held", "walls"):
                reading = sorted(reading) if reading is not None else None
                reference = sorted(reference) if reference is not None else None
            self.fields[source + "/" + field].append((trial, reading == reference))
            if reading != reference:
                self.disagreements.append(
                    dict(
                        source=source,
                        trial=trial,
                        frame=filename,
                        field=field,
                        reader=reading,
                        check=reference,
                    )
                )

    def report(self):
        """Return per-field counts and all individual disagreement records."""
        totals = {}
        for field, observations in self.fields.items():
            trials = {trial for trial, _ in observations}
            failures = {trial for trial, agrees in observations if not agrees}
            totals[field] = dict(
                frames=len(observations),
                agree=sum(agrees for _, agrees in observations),
                trials=len(trials),
                all_agree=len(trials - failures),
            )
        return dict(counts=totals, disagreements=self.disagreements)


def _move(cell, delta):
    """Return cell translated by the column and row displacement delta."""
    return [cell[0] + delta[0], cell[1] + delta[1]]


def _authored_display(definition, geometry):
    """Yield experiment-one display states from the authored action definition and grid geometry."""
    red = definition["red_start"]
    blue = definition["blue_start"]
    boxes = geometry["box_starts"]
    held = set()
    duration = AUTHORED_COUNTDOWN_START
    for turn in range(duration + 1):
        state = dict(
            red=red,
            blue=blue,
            boxes=boxes,
            goal=geometry["goal"],
            other=None,
            held=[box for index, box in enumerate(boxes) if index in held],
            time_left=duration - turn,
            result=None,
        )
        yield state
        if red == geometry["goal"] or turn == duration:
            yield dict(state, result="SUCCESS" if red == geometry["goal"] else "FAIL")
            return
        if turn < len(definition["blue_path"]):
            delta = definition["blue_path"][turn]
            blue = _move(blue, delta)
            boxes = [_move(box, delta) if index in held else box for index, box in enumerate(boxes)]
        if turn < len(definition["red_path"]):
            red = _move(red, definition["red_path"][turn])
        changes = definition["box_changes"].get(str(turn + 1), [])
        held.symmetric_difference_update(index for index, box in enumerate(boxes) if box in changes)


def _check_trial(checks, authored_checks, experiment, trial, episode, definition):
    """Accumulate checks and authored_checks for trial and episode using the authored experiment and definition.
    Return None. Experiment one supplies full actions and experiment two supplies starts.
    """
    number = trial["num"]
    geometry = wu.authored_grid(experiment, number)
    scene = episode["scene"] or {}
    paths = trial["frames"]
    authored = list(_authored_display(definition, geometry)) if experiment == 1 else None
    if authored is not None and len(authored) != len(paths):
        raise ValueError(
            f"trial {number}: authored display length disagrees with participant images"
        )
    for index, path in enumerate(paths):
        positions = scene["frames"][index] if scene else {}
        display = episode["frames"][index]
        reading = {**positions, **display, "goal": scene.get("goal")}
        decoded = pixels(path)
        if authored is not None:
            authored_checks.record("authored", number, path.name, decoded, authored[index])
            checks.record("pixels", number, path.name, reading, decoded)
            continue
        expected = {key: geometry[key] for key in ("grid", "goal", "walls")}
        if index == 0:
            expected["boxes"] = geometry["box_starts"]
            for player in ("red", "blue"):
                if player + "_start" in definition:
                    expected[player] = definition[player + "_start"]
        checks.record("definitions", number, path.name, {**scene, **positions}, expected)
        checks.record("pixels", number, path.name, reading, decoded)


def compare(experiment, out, trials, episodes, definitions):
    """Check trials and episodes against pixels and authored definitions for experiment.
    Write pixel_check.json under out plus authored_pixel_check.json for experiment one. Return None.
    """
    by_number = {definition["num"]: definition for definition in definitions}
    checks = _Comparisons()
    authored_checks = _Comparisons()
    for trial in trials:
        number = trial["num"]
        _check_trial(
            checks, authored_checks, experiment, trial, episodes[str(number)], by_number[number]
        )
    save(out / "pixel_check.json", checks.report())
    if experiment == 1:
        save(out / "authored_pixel_check.json", authored_checks.report())
