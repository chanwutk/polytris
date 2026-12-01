"""File helpers shared by the profiling steps."""

import json
import os


def write_json_atomically(path: str, value, indent: int | None = 2) -> None:
    """Write to a temporary file and rename, so a reader never sees half a file."""
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(value, f, indent=indent)
    # The rename is atomic on one filesystem: the file is either the old one or the whole new one.
    os.replace(tmp, path)
