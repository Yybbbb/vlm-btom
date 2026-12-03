"""Command-line entry points for experiments, data conversion and API checks, and the run name of the commands that
send requests."""
from datetime import datetime
import os

from vlmbtom.results import save


def new_run_name():
    """Return a new run name from the local date and time and the process id, such as 2026-12-02-153012-48213, so that
    two processes started in the same second never share a run."""
    return f"{datetime.now():%Y-%m-%d-%H%M%S}-{os.getpid()}"


def run_name(value):
    """Return value as a run name. Raise ValueError for an empty name, which argparse reports."""
    if not value.strip():
        raise ValueError("empty run name")
    return value


def add_run_option(parser):
    """Add --run to parser: the name of the run, a new one by default; an earlier run's name resumes that run."""
    parser.add_argument("--run", type=run_name, default=new_run_name(),
                        help="Name of the run; give an earlier run's name to resume it (default: a new name from the "
                             "date, time and process id)")


def start_run(folder, run):
    """Print the run name and how to resume the run, and save the name with the outputs in folder (run.json), replacing
    the run.json of an earlier run there."""
    print(f"Run {run}. To resume it after a crash, run the same command again with --run {run}", flush=True)
    save(folder / "run.json", dict(run=run))
