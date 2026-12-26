# WOOF-OPTIN: noahmp-v5
"""The package door: it loads by the licence opt-in alone and names its upstream pin."""
import hashlib
from pathlib import Path

from woof import optin


def test_the_package_loads_by_the_licence_opt_in_and_names_its_pin():
    package = optin.load("noahmp_v5", licence_named=True)
    licence = Path(package.__file__).resolve().parents[1] / "LICENSE"
    assert hashlib.sha256(licence.read_bytes()).hexdigest() == package.LICENSE_SHA256
    assert "f34984b2c89353cf31c235b08d3b4acd96b37bb3" in package.SOURCE
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in package.PORTS.items())
