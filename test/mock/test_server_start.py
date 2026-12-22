"""A mock server starts whatever the process starting it has already done,
and however its main script is written."""
import os
import subprocess
import sys

import pytest

SESSION = '''
import rfmux
s = rfmux.load_session("""
!HardwareMap
- !flavour "rfmux.mock"
- !CRS { serial: "0000", hostname: "127.0.0.1" }
""")
'''

#: The client enters a numba parallel region, then the server does: ten
#: tones are enough for the solver to take its parallel build.
PARALLEL_CLIENT = '''
import asyncio
import numpy as np
from rfmux.mr_resonator import jit_physics as jp
jp._vectorized_update_params_from_nqp_par(np.full(8, 52.9), *(
    np.full(8, v) for v in (1e9, 0.12, 2.91456e-23, 1.0737e29, 1.25e7,
                            30e-9, 2e-6, 9e-3, 0.0)))
''' + SESSION + '''
async def main():
    crs = s.query(rfmux.CRS).one()
    await crs.resolve()
    await crs.generate_resonators({"num_resonances": 10, "auto_bias_kids": True})
    await crs.get_samples(10, channel=1, module=1)
    print("SAMPLES")

asyncio.run(main())
'''


def _run(tmp_path, source, **env):
    script = tmp_path / "client.py"
    script.write_text(source)
    out = tmp_path / "client.out"       # a server left behind would hold a pipe
    with open(out, "w") as f:
        subprocess.run([sys.executable, str(script)], stdout=f,
                       stderr=subprocess.STDOUT, timeout=120,
                       env={**os.environ, **env})
    return out.read_text()


def test_an_unguarded_script_starts_a_server(tmp_path):
    out = _run(tmp_path, SESSION + 'print("STARTED")\n')
    assert out.count("STARTED") == 1, out


@pytest.mark.skipif(sys.platform != "linux",
                    reason="GNU OpenMP is numba's OpenMP on Linux only")
def test_a_server_survives_its_client_having_used_openmp(tmp_path):
    out = _run(tmp_path, PARALLEL_CLIENT, NUMBA_THREADING_LAYER="omp")
    assert "SAMPLES" in out, out
