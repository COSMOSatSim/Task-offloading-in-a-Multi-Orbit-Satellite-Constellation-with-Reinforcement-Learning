from datetime import datetime

from skyfield.api import load

from src.topology.user_based_topology import (
    get_orbit_proximity,
)
from src.utils.utils import are_satellites_equal


def compute_distances_from_target_sw(sat, closerServer_Sorted, t):
    """
    Compute the distances from the target satellite to other satellites.

    :param sat: The target satellite.
    :param closerSatellite_Sorted: List of satellites sorted by proximity.
    :param t: Current time.

    :return: List of tuples containing satellites and their distances from the target satellite.
    """
    config = globals.config
    vector_Sat_Topology = []
    for i in range(len(closerServer_Sorted)):
        if are_satellites_equal(sat.satellite, closerServer_Sorted[i].satellite):
            pass
        else:
            proximity = get_orbit_proximity(
                sat.get_satellite(), closerServer_Sorted[i].get_satellite(), t
            )
            if proximity < config["Laser_Communication_Range"]:  # Check laser distance
                vector_Sat_Topology.append((closerServer_Sorted[i], proximity))

    sat_vector_Topology_sorted = sorted(vector_Sat_Topology, key=lambda x: x[1])
    return sat_vector_Topology_sorted


def print_progress_bar(current_step, total_steps, bar_width=40, prefix="Avanzamento"):
    """
    Stampa una barra di progresso aggiornata sulla stessa riga.
    current_step: 1-based index della iterazione corrente
    total_steps: numero totale di step
    """
    if total_steps <= 0:
        return
    progress = current_step / total_steps
    filled = int(bar_width * progress)
    bar = "[" + "#" * filled + "-" * (bar_width - filled) + "]"
    percent = progress * 100
    print(
        f"\r{prefix}: {bar} {current_step}/{total_steps} ({percent:5.1f}%)",
        end="",
        flush=True,
    )


def get_progress_bar(seconds):
    """Generate a progress bar for simulation time."""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    hours = minutes // 60
    minutes = minutes % 60

    bar_length = 40
    # Fill the bar proportionally based on time
    max_time = 300
    filled = min(bar_length, int(seconds / max_time * bar_length))
    bar = "█" * filled + "░" * (bar_length - filled)

    time_str = (
        f"{hours}h {minutes}m {secs:02d}s" if hours > 0 else f"{minutes}m {secs:02d}s"
    )
    return f"[{bar}] {time_str}"


def string_to_skyfield_time(time_str):
    # Converte la stringa in oggetto datetime
    dt = datetime.fromisoformat(time_str)
    ts = load.timescale()
    return ts.from_datetime(dt)
