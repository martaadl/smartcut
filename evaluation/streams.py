"""CSV streams shared by the different ranking exporters."""

import gzip
import io
from contextlib import contextmanager


@contextmanager
def ranking_file(path):
    """Omit timestamps and file names so a repeat export has a stable digest."""
    with path.open("wb") as output:
        with gzip.GzipFile(filename="", fileobj=output, mode="wb", compresslevel=4, mtime=0) as raw:
            with io.TextIOWrapper(raw, encoding="utf-8", newline="") as stream:
                yield stream
