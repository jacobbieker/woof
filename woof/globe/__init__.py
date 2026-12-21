# SPDX-License-Identifier: Apache-2.0
"""The woof global ocean exchange, the part the atmosphere side needs: no engine, no GPU stack.

Source: gpuwm-global 0.5.3 (Apache-2.0) ocean_dyn grid, tripolar, exchange, eos, copied unchanged but for two
imports (constants and the books layout, now beside them). Pure numpy and scipy; the CuPy card is used when handed.
"""
