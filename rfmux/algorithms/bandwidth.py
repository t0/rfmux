"""Usable tone-placement bandwidth, pending a board bandwidth query."""

import re
from collections.abc import Mapping

from ..core.transferfunctions import ALLOWED_NCO_BANDWIDTH_HZ


async def allowed_nco_bandwidth_hz(crs) -> float:
    """Use 2 GHz for stable releases after r1.7.0 and v1.8.0-2ghz-rc2.

    Other unknown and prerelease builds retain 500 MHz.

    Release-query errors propagate before any board settings are changed.
    """
    release = await crs.get_firmware_release()
    version = (release.get("version") if isinstance(release, Mapping)
               else getattr(release, "version", None))
    if not isinstance(version, str):
        return ALLOWED_NCO_BANDWIDTH_HZ
    if version == "v1.8.0-2ghz-rc2":
        return 2e9
    match = re.fullmatch(r"[rv]?(\d+)\.(\d+)\.(\d+)(?:\+[\w.-]+)?", version)
    if match and tuple(map(int, match.group(1, 2, 3))) > (1, 7, 0):
        return 2e9
    return ALLOWED_NCO_BANDWIDTH_HZ
