"""Sea-ice columns for the ice call (test tool): writes surface-inputs.hex for run_sfclayrev480.F90."""
import struct
import sys

import numpy as np


def columns():
    """u v t qv p dz8w psfc tsk pblh mavail xland lakemask dx znt ust ustm mol hfx qfx qsfc zol varf, per column.

    Cold start over ice (WRF's ice call: xland 1, znt 0.001): skin minus air from -20 K to +20 K at three winds.
    """
    for wind in (1.0, 5.0, 14.0):
        for contrast in (-20.0, -8.0, -2.0, -0.2, 0.2, 2.0, 8.0, 20.0):
            air = 250.0
            yield (wind, 0.4 * wind, air, 4e-4, 100500.0, 40.0, 100750.0, air + contrast, 500.0, 1.0, 1.0, 0.0,
                   12000.0, 1e-3, 1e-4, 1e-4, 0.0, 0.0, 0.0, 5e-4, 0.0, 0.0)


if __name__ == "__main__":
    with open(sys.argv[1], "w") as out:
        for case, row in enumerate(columns(), 1):
            words = (f"{struct.unpack('>I', struct.pack('>f', np.float32(v)))[0]:08X}" for v in row)
            out.write(f"{case} " + " ".join(words) + "\n")
