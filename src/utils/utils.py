"""
Module for utility functions in the satellite network simulation.

This module includes helper functions for sending tasks between satellites,
calculating transmission times, and colorizing terminal output for better
readability.
"""

from datetime import timedelta
from math import sqrt

from skyfield.api import load
from skyfield.timelib import Time

from src.classes.StaticSatellite import get_bandwidth_range
from src.core import globals


def sendTask(env, task, sender, receiver, algorithm):
    """
    Transfers a task from a sender satellite to a receiver satellite, updating its state and attributes.

    Args:
        task (Task): The task object to be transferred. It contains attributes such as `hop`, `ttl`,
                     `id`, `current_server`, and `satellite_destination`.
        sender (Satellite): The satellite currently holding the task. It must have a `remove_task` method.
        receiver (Satellite): The satellite to which the task is being sent. It must have an `add_task` method.
        algorithm (Str): Algorithm name.
    Behavior:
        - Increments the `hop` count of the task by 1 to track the number of hops.
        - Decrements the `ttl` (time-to-live) of the task by 1 to reflect its remaining lifespan.
        - Removes the task from the sender using `sender.remove_task(task.id)`.
        - Adds the task to the receiver using `receiver.add_task(task)`.
        - Updates the `current_server` attribute of the task to the receiver.
        - Checks if the receiver is the task's `satellite_destination`. If so, marks the task as arrived by
          setting `task.arrived` to `True`.
        - Logs the transfer operation in the format: "[task.id] sender.name -> receiver.name".

    Note:
        This function assumes that the `task`, `sender`, and `receiver` objects are properly defined and
        implement the required attributes and methods.
    """
    if task.ttl > 0:
        # Gestione dell'attesa nell'env
        if receiver.name != "OBS":
            # Get bandwidth range based on link type
            bw_min, bw_max = get_bandwidth_range(sender.satellite, receiver.satellite)
            bandwidth = globals.rnd.randint(bw_min, bw_max)
            bandwidth = bandwidth * (1024**2) if bandwidth is not None else 0.0

            trasmission_time = getTransmissionTime(
                bandwidth, task.weight, sender.latency[receiver]
            )
            print(
                f"[{task.id}][{algorithm}] {sender.name} -> {receiver.name} | Tramission-time: {trasmission_time}"
            )

            energy_tx = sender.compute_routing_energy(task.weight, bandwidth)
            sender.energy -= energy_tx
            print(
                f"[{task.id}] Energy routing consumed by {sender.name}: {energy_tx:.6f} J (remaining {sender.energy:.2f})"
            )
        else:
            # For OBS delivery, use a default or sender-based bandwidth
            bw_min, bw_max = get_bandwidth_range(sender.satellite, sender.satellite)
            bandwidth = globals.rnd.randint(bw_min, bw_max)
            bandwidth = bandwidth * (1024**2) if bandwidth is not None else 0.0

            trasmission_time = getTransmissionTime(bandwidth, task.weight, 0)
            print(
                f"[{task.id}][{algorithm}] CONSEGNATO! {sender.name} -> {receiver.name} | Tramission-time: {trasmission_time}"
            )

        task.hop += 1
        task.ttl -= 1

        task.add_algorithm(algorithm)  # Contiamo quale algoritmo abbiamo usato

        sender.tasks.remove(task)  # Rimuoviamo il task dal Sender
        yield env.timeout(trasmission_time)

        receiver.tasks.append(task)  # Inviamo il task al Receiver

        task.current_node = receiver.name  # Modifichiamo le informazioni sul task

        if task.dest_node == receiver.name:
            task.arrived = True
            task.label = "TASK_ARRIVED"

        # task.hop_History.append(receiver.name)     # Aggiorno la History
        task.visited.add(receiver.name)  # Aggiorno i visitati

    else:
        # Rimuoviamo il task
        print(f"[{task.id}] RIMOZIONE TASK DA {sender.name}, TTL finito")
        task.label = "TTL_EXPIRED"
        sender.dead_tasks.append(task)
        sender.tasks.remove(task)


def getTransmissionTime(bandwidth, weight, latency):
    return (weight / bandwidth) + latency


def colorize(text: str, color: str) -> str:
    """
    Colora una stringa con i codici ANSI per il terminale.

    Args:
        text (str): La stringa da colorare.
        color (str): Il colore (es: "red", "green", "yellow", "blue", "magenta", "cyan", "white").

    Returns:
        str: La stringa colorata con codici ANSI.
    """
    colors = {
        "black": "\033[30m",
        "red": "\033[91m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "blue": "\033[94m",
        "magenta": "\033[95m",
        "cyan": "\033[96m",
        "white": "\033[97m",
        "reset": "\033[0m",
        "orange": "\033[33m",
    }

    start = colors.get(color.lower(), "")
    end = colors["reset"] if start else ""
    return f"{start}{text}{end}"


def network_metrics(image_size_MB, Volume_size_MB=0.0):
    """
    Calcola la larghezza di banda disponibile (in Bps) e la dimensione totale dei dati (in Byte).

    Args:
        image_size_MB (float): Dimensione dell'immagine in MB.
        Volume_size_MB (float, optional): Dimensione aggiuntiva del volume in MB. Default a 0.0.

    Returns:
        tuple: (bw_Bps, data_bytes)
    """
    config = globals.config

    bw_MBps = float(config.get("available_bandwidth", {}).get("min", 2150.0))
    bw_Bps = bw_MBps * (1024**2) if bw_MBps is not None else 0.0

    # Calcola la dimensione totale dei dati in MB e poi in Byte
    total_data_MB = image_size_MB + Volume_size_MB
    data_bytes = total_data_MB * (1024**2)

    return bw_Bps, data_bytes


def get_current_time() -> Time:
    """
    Get the current time using Skyfield's timescale.

    This function loads the timescale from the Skyfield library and returns the current time.

    Returns:
        skyfield.timelib.Time: The current time according to Skyfield's timescale.
    """
    ts = load.timescale()  # Carica la scala temporale di Skyfield
    return ts.now()


def advance_time(current_time, minutes_to_add):
    """
    Advance the given Skyfield Time object by a specified number of minutes.

    Args:
        current_time (skyfield.timelib.Time): The current time from ts.now().
        minutes_to_add (int): The number of minutes to add to the current time.

    Returns:
        skyfield.timelib.Time: The new time advanced by the specified number of minutes.
    """
    # Convert the Skyfield Time object to a datetime object
    current_datetime = current_time.utc_datetime()

    # Add the specified number of minutes
    new_datetime = current_datetime + timedelta(minutes=minutes_to_add)

    # Convert the new datetime object back to a Skyfield Time object
    ts = load.timescale()
    new_time = ts.from_datetime(new_datetime)

    return new_time


def get_pos_proximity(pos1, pos2):
    """
    Calcola la distanza fra due punti in uno spazio tridimensionale
    Args:
        pos1: Vettore posizionale dell'obj1
        pos2: Vettore posizionale dell'obj2
    :return: lunghezza del segmento obj1 -> obj2
    """
    # Extraction of coordinate components
    x1, y1, z1 = pos1
    x2, y2, z2 = pos2

    # Calculate the Euclidean distance
    return sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)


def are_satellites_equal(sat1, sat2):
    """
    Compare two satellites to check if they are the same based on their name and satellite number.

    Args:
        sat1: EarthSatellite object representing the first satellite.
        sat2: EarthSatellite object representing the second satellite.

    Returns:
        bool: True if the satellites are the same, False otherwise.
    """
    # Confronta per nome e numero satnum
    return sat1.name == sat2.name and sat1.model.satnum == sat2.model.satnum


def getLatency(distance: float):
    LIGHT_SPEED = 299792458  # m/s
    # convert distance to meters
    distance_m = distance * 1000

    return distance_m / LIGHT_SPEED  # Calculate latency in seconds
