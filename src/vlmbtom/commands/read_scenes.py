"""Read and score still-picture and animation trials with the fixed scene readers, then check each reading against its task's rules."""

import argparse
from importlib import import_module
import json

from vlmbtom.commands import add_run_option, start_run
from vlmbtom.results import run_folder, save
from vlmbtom.scene_reading.records import collect
from vlmbtom.scene_reading.rules import RULES, RejectedReading, episode_scene
from vlmbtom.scene_reading.wu import pixel_check, reader
from vlmbtom.tasks import aboody, wu
from vlmbtom.vlm.client import VLMClient, collect_missing_options

# The Wu animations are read by the frame reader; the other tasks have standalone scene-reading packages.
WU_TASKS = ("wu1", "wu2")
TASKS = tuple(RULES)


def read_wu(task, client, folder):
    """Read every Wu animation of task with the frame reader and check the episodes against the pixels.

    Return the task data and the episodes by trial number. Reader and I/O errors propagate.
    """
    number = int(task[-1])
    data = wu.load(task)
    records, definitions = wu.trials(number)
    episodes = reader.read_trials(client, records, folder, dict(task=task))
    # The checker compares episodes in their saved JSON form.
    pixel_check.compare(number, folder.parent, records, json.loads(json.dumps(episodes)), definitions)
    return data, episodes


def rejected_readings(task, data, folder, episodes=None):
    """Apply the task's rules to the reading of every trial: Wu episodes, or the saved records of the other readers.

    Return the trials whose reading the reader or the rules rejected, with the reason. A malformed reading
    raises ValueError naming the trial.
    """
    rejected = []
    for trial in data["trials"]:
        location = trial["id"]
        try:
            if episodes is not None:
                scene = episode_scene(episodes[trial["id"]])
            else:
                location = folder / import_module("vlmbtom.scene_reading." + task).ARM / f"{trial['id']}.json"
                record = json.loads(location.read_text())
                if record["scene"] is None:
                    raise RejectedReading(record["failure"])
                scene = record["scene"]
                if task == "aboody2" and "via_map" in scene:
                    scene = aboody.pirate_picture(scene, record["grid"])
            RULES[task](scene)
        except RejectedReading as error:
            rejected.append(dict(trial=trial["id"], reason=str(error)))
        except (ValueError, KeyError, TypeError) as error:
            error.add_note(f"While checking {task} reading {location}")
            raise
    return rejected


def main():
    """Parse the scene reader CLI and publish its outputs. Return None.

    Invalid arguments exit through argparse. Client, reader and I/O errors propagate.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    add_run_option(parser)
    args = parser.parse_args()
    client = VLMClient(run=args.run)
    folder = run_folder(args.task, client.model_id) / "reading"
    start_run(folder, args.run)
    with collect_missing_options() as missing:
        if args.task in WU_TASKS:
            data, episodes = read_wu(args.task, client, folder)
        else:
            package = import_module("vlmbtom.scene_reading." + args.task)
            data = package.load(args.task)
            collect(package, data, client, folder, dict(task=args.task))
            episodes = None
    rejected = rejected_readings(args.task, data, folder, episodes)
    totals = {name: value for name, value in vars(client.stats).items() if name in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "image_tokens", "cached_tokens")}
    totals.update(rate_limit_retries=client.stats.rate_limit_retries, missing_options=missing, rejected_readings=rejected)
    save(folder / "diagnostics.json", totals)
    print(client.stats)
    print(f"{client.stats.cache_hits} cache hits, {client.stats.calls - client.stats.cache_hits} sent, "
          f"{len(rejected)} of {len(data['trials'])} readings rejected")


if __name__ == "__main__":
    main()
