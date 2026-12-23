"""Host only: the regional kernel set on disk is the one the admitted classes name.

A stale hash lapses every admitted class. A limited-area CUDA forecast still
runs, but its receipt says ``"matched": false``, the contract stage mints a
class again and ``--preflight`` reports a refusal. No card test is needed to
see it.
"""
from dataclasses import replace

from woof.hex.cuda_backend import regional_admission as ra

_WHAT_TO_DO = (
    "a file in REGIONAL_KERNEL_SOURCES changed. Either keep the new code outside those files (as "
    "woof/hex/pair_add_form.py does), or show on a card that regional words are unchanged, add a note "
    "above MINTED_KERNEL_SET_SHA256 in woof/hex/cuda_backend/regional_admission.py, and run "
    "python components/hex/tools/repin_source_tables.py --write"
)


def test_recorded_hash_is_the_tree():
    assert ra.kernel_set_sha256() == ra.MINTED_KERNEL_SET_SHA256, _WHAT_TO_DO


def test_every_admitted_class_is_admitted():
    digest = ra.kernel_set_sha256()
    assert ra.ADMITTED_CLASSES
    refused = [name for name, row in ra.ADMITTED_CLASSES.items()
               if ra.admitted_class_for_key(replace(row.key, kernel_set_sha256=digest)) is None]
    assert not refused, f"{refused}: {_WHAT_TO_DO}"
