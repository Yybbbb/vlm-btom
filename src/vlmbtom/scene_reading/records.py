"""Collect trial readings and measure their accuracy."""

from vlmbtom.config import ROOT
from vlmbtom.results import save
from vlmbtom.vlm.client import ordered_map


def no_context(_data, _metadata):
    """Return None for readers that use only trial pictures."""
    return None


def collect(package, data, client, output, position):
    """Write each trial reading and the reader's accuracy summary below output; a trial's requests are asked at
    position (the task) with the trial."""
    arm = package.ARM
    instructions = {key: data[key] for key in ("instructions", "instruction_images") if key in data}

    def read(trial):
        """Write one trial reading and return its accuracy row."""
        ident = trial["id"]
        directory = output / "pictures" / ident
        directory.mkdir(parents=True, exist_ok=True)
        metadata = {"instructions": trial.get("instructions")}
        context = package.context(instructions, metadata)
        images = [ROOT / path for path in trial["images"]]
        record = package.read_trial(client, images, directory, context, dict(position, trial=ident))
        accuracy = dict(trial=ident, **package.accuracy(trial["truth"], record))
        save(output / arm / (ident + ".json"), dict(trial=ident, **record))
        return accuracy

    rows = ordered_map(client, read, data["trials"])
    save(output / "accuracy" / (arm + ".json"), rows)
