"""Read and score still-picture and animation trials."""

import argparse
from importlib import import_module

from vlmbtom.heldout import log_scoring, split_options
from vlmbtom.results import run_folder, save
from vlmbtom.scene_reading.records import collect
from vlmbtom.vlm.client import VLMClient, collect_missing_options

# The four tasks with standalone scene-reading packages.
TASKS = ("aboody1", "aboody2", "baker1", "baker2")


def main():
    """Parse the scene reader CLI and publish its outputs. Return None.

    Invalid arguments exit through argparse. Client, reader and I/O errors propagate.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--heldout", action="store_true", help="Score only the held-out split")
    args = parser.parse_args()
    try:
        split_options(args.task, args.heldout)
    except ValueError as error:
        parser.error(str(error))
    package = import_module("vlmbtom.scene_reading." + args.task)
    client = VLMClient(cache_only=args.cache_only)
    folder = run_folder(args.task, "reader", client.model_id, heldout=args.heldout) / "reading"
    print(client.settings.banner(folder) + (" split=heldout" if args.heldout else ""), flush=True)
    with collect_missing_options() as missing:
        data = package.load(args.task, **split_options(args.task, args.heldout))
        collect(package, data, client, folder)
        if args.heldout:
            log_scoring(client.model_id, args.task, "read_scenes", data["trials"])
    totals = {name: value for name, value in vars(client.stats).items() if name in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "image_tokens", "cached_tokens")}
    totals.update(rate_limit_retries=client.stats.rate_limit_retries, missing_options=missing)
    save(folder / "diagnostics.json", totals)
    print(client.stats)
    print(f"{client.stats.cache_hits} cache hits, {client.stats.calls - client.stats.cache_hits} sent")


if __name__ == "__main__":
    main()
