"""Data sets no version of the package carries, because their sources state no licence.

A test that needs one is skipped with the command that fetches it; CI runs these commands first."""
import pytest

from woof.core.fast_sbm_tables import OUTPUTS, TEXT_FOLDER, table_folder
from woof.ingest import hrrr_soil_class

needs_fast_sbm = pytest.mark.skipif(
    not all((table_folder() / name).exists() for name in (*OUTPUTS.values(), TEXT_FOLDER)),
    reason="needs `woof fetch-tables --schemes fast-sbm` (1.3 MB from NCAR)")
needs_hrrr_soil = pytest.mark.skipif(
    not hrrr_soil_class.path().is_file(), reason=f"needs `{hrrr_soil_class.COMMAND}` (7.6 MB from NOAA)")
