"""Utilities to generate SUMO networks and routes programmatically."""

from __future__ import annotations

import os
import random
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

from config import CONFIG, Config


class NetworkGenerationError(RuntimeError):
    """Raised when SUMO network generation fails."""


def _get_sumo_home() -> Path:
    """Resolve SUMO_HOME from the environment or raise a helpful error."""

    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        raise NetworkGenerationError(
            "SUMO_HOME is not set. Please set SUMO_HOME to your SUMO installation "
            "root and ensure that netgenerate, duarouter, and tools/randomTrips.py "
            "are available."
        )
    return Path(sumo_home)


def _run_command(command: list[str], cwd: Optional[Path] = None) -> None:
    """Run a subprocess command and raise a detailed error on failure."""

    try:
        subprocess.run(command, cwd=str(cwd) if cwd else None, check=True)
    except subprocess.CalledProcessError as exc:
        raise NetworkGenerationError(
            f"Command failed with exit code {exc.returncode}: {' '.join(command)}"
        ) from exc


def _apply_realistic_tls_phases(net_file: Path, config: Config) -> None:
    tree = ET.parse(net_file)
    root = tree.getroot()
    green_duration = max(config.min_green_s, 30)
    yellow_duration = max(config.yellow_s, 3)
    changed = False
    for tl in root.findall("tlLogic"):
        phases = tl.findall("phase")
        if not phases:
            continue
        state = phases[0].attrib.get("state", "")
        if len(state) != 2:
            continue
        for phase in list(phases):
            tl.remove(phase)
        tl.append(
            ET.Element(
                "phase",
                {"duration": str(green_duration), "state": "Gr"},
            )
        )
        tl.append(
            ET.Element(
                "phase",
                {"duration": str(yellow_duration), "state": "yr"},
            )
        )
        tl.append(
            ET.Element(
                "phase",
                {"duration": str(green_duration), "state": "rG"},
            )
        )
        tl.append(
            ET.Element(
                "phase",
                {"duration": str(yellow_duration), "state": "ry"},
            )
        )
        changed = True
    if changed:
        tree.write(net_file, encoding="utf-8", xml_declaration=True)


def generate_network_files(
    config: Config = CONFIG, vehicle_count: Optional[int] = None, seed: Optional[int] = None
) -> None:
    """Generate the SUMO network, trips, routes, and configuration files."""

    config.sumo_files_dir.mkdir(parents=True, exist_ok=True)

    sumo_home = _get_sumo_home()
    bin_dir = sumo_home / "bin"
    if not bin_dir.exists():
        bin_dir = sumo_home.parent / "bin"
    if not bin_dir.exists():
        bin_dir = sumo_home.parent.parent / "bin"
    tools_dir = sumo_home / "tools"
    if not tools_dir.exists():
        tools_dir = sumo_home / "share" / "sumo" / "tools"
    random_trips = tools_dir / "randomTrips.py"

    if not random_trips.exists():
        raise NetworkGenerationError(
            f"randomTrips.py not found under {tools_dir}. Please verify SUMO_HOME."
        )

    resolved_seed = config.random_seed if seed is None else seed
    vehicle_count = vehicle_count or random.Random(resolved_seed).randint(
        config.min_vehicles, config.max_vehicles
    )
    trip_file = config.sumo_files_dir / "trips.trips.xml"

    raw_net_file = config.sumo_files_dir / "grid.raw.net.xml"
    netgenerate_cmd = [
        str(bin_dir / "netgenerate"),
        "--grid",
        f"--grid.number={config.grid_size}",
        f"--grid.length={config.block_size_m}",
        f"--default.lanenumber={config.default_lanes}",
        "--output-file",
        str(raw_net_file),
    ]

    _run_command(netgenerate_cmd)

    tls_ids = [
        f"{chr(ord('A') + row)}{col}"
        for row in range(config.grid_size)
        for col in range(config.grid_size)
    ]
    netconvert_cmd = [
        str(bin_dir / "netconvert"),
        "--tls.set",
        ",".join(tls_ids),
        "-s",
        str(raw_net_file),
        "-o",
        str(config.net_file),
    ]

    _run_command(netconvert_cmd)
    _apply_realistic_tls_phases(config.net_file, config)

    period = max(1, int(config.sim_duration_s / max(vehicle_count, 1)))
    random_trips_cmd = [
        sys.executable,
        str(random_trips),
        "--net-file",
        str(config.net_file),
        "--output-trip-file",
        str(trip_file),
        "--begin",
        "0",
        "--end",
        str(config.sim_duration_s),
        "--period",
        str(period),
        "--seed",
        str(resolved_seed),
    ]

    _run_command(random_trips_cmd, cwd=config.sumo_files_dir)

    duarouter_cmd = [
        str(bin_dir / "duarouter"),
        "-n",
        str(config.net_file),
        "-t",
        str(trip_file),
        "-o",
        str(config.route_file),
        "--seed",
        str(resolved_seed),
    ]

    _run_command(duarouter_cmd)

    sumocfg_content = f"""<configuration>
    <input>
        <net-file value="{config.net_file.name}"/>
        <route-files value="{config.route_file.name}"/>
    </input>
    <time>
        <begin value="0"/>
        <end value="{config.sim_duration_s}"/>
        <step-length value="{config.step_length_s}"/>
    </time>
</configuration>
"""

    config.sumo_cfg_file.write_text(sumocfg_content, encoding="utf-8")


def generate_if_missing(config: Config = CONFIG) -> None:
    """Generate SUMO files if any expected output is missing or empty."""

    expected = [config.net_file, config.route_file, config.sumo_cfg_file]
    needs_generation = False
    for path in expected:
        if not path.exists() or path.stat().st_size == 0:
            needs_generation = True
            break
        if "PLACEHOLDER" in path.read_text(encoding="utf-8"):
            needs_generation = True
            break
    if needs_generation:
        generate_network_files(config)


def main() -> None:
    """CLI entry point for network generation."""

    generate_network_files(CONFIG)


if __name__ == "__main__":
    main()
