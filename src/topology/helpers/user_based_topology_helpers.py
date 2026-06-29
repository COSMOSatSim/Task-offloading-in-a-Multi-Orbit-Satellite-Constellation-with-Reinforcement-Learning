from datetime import timedelta

from skyfield.api import load

from src.utils.utils import colorize


def loadTLEFromFile(filename):
    try:
        with open(filename) as file:
            tle_data = file.read().splitlines()
        return tle_data
    except FileNotFoundError:
        print(colorize(f"[TLE] Il file {filename} non è stato trovato.", "red"))
        return None
    except OSError as e:
        print(colorize(f"[TLE] Errore nella lettura del file: {e}", "red"))
        return None
    

def check_satellite_visibility(satellite, location, start, end):
    ts = load.timescale()
    # Intervallo di tempo con step di 1 minuto
    times = ts.utc_range(start.utc_datetime(), end.utc_datetime(), timedelta(minutes=1))

    # Trova elevazioni per ogni punto temporale
    elevations = []
    for t in times:
        difference = satellite - location
        topocentric = difference.at(t)
        alt, _, _ = topocentric.altaz()
        elevations.append((t, alt.degrees))

    # Filtra le elevazioni tra 20° e 40° e verifica se superano i 40°
    between_20_40 = any(20 <= alt <= 40 for _, alt in elevations)
    exceeds_40 = any(alt > 40 for _, alt in elevations)

    return between_20_40 and exceeds_40

# Unused functions from user_based_topology

# def classifySat_BufferZone(buffer_satellites, time=time_now):
#     time_end = ts.utc(time.utc_datetime() + timedelta(minutes=40))
#     selected_satellites = []

#     min_elev_cone = (
#         90 - config["Phi_max"]
#     )  # Quantità di gradi al di sotto della soglia dove osservo.
#     buffer_Phi = config["Phi_max"] - config["Phi_buffer"]  # Angle of a Buffer Zone

#     for s in buffer_satellites:
#         # Calcolo eventi di passaggio
#         t, events = s[0].find_events(
#             OBSERVER, time, time_end, altitude_degrees=buffer_Phi
#         )
#         max_elevation = 0  # ? Masimo punto di elevazione del satellite

#         for ti, event in zip(t, events):
#             if event == 1:  # Max Alt
#                 syst = getSystemFromSat(s[0], time=time)  # reference system
#                 alt, az, distance = syst.altaz()

#                 max_elevation = alt.degrees  # Elevazione in gradi
#                 break
#         print(f"SAT: {s[0].name} - Elevation: {max_elevation} >= {min_elev_cone}")
#         # Verifica se il satellite raggiunge almeno la soglia del cono di osservazione
#         if max_elevation >= min_elev_cone:
#             selected_satellites.append((s[0], s[1], max_elevation))

#     return selected_satellites

