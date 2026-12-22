# WOOF-OPTIN: gotm
"""GOTM's turbulence closures for woof's E3SM v3.2.0 ocean: an explicit opt-in under the GNU GPL (../NOTICE.md).

Loaded only through :func:`woof.optin.load` with ``WOOF_ENABLE_GOTM=1``.
"""
from .mixing import check_config, cold_start, coefs_build  # noqa: F401
