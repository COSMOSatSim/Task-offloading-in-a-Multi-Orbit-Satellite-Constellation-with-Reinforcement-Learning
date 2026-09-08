"""
Static Satellite class for MEO and GEO satellites.

This module provides a StaticSatellite class that mimics EarthSatellite behavior
but returns fixed positions at specified altitudes. Useful for simulating
static MEO and GEO satellites without requiring TLE data.
"""

import numpy as np
from skyfield.api import load


class StaticPosition:
    """
    A simple class that holds a fixed geocentric position and provides
    a Skyfield-like interface for compatibility with the rest of the codebase.
    """
    
    def __init__(self, position_km, velocity_km_per_s=None):
        """
        Initialize a static position.
        
        Args:
            position_km: 3-element array/list of [x, y, z] position in km (geocentric)
            velocity_km_per_s: Optional 3-element velocity vector (defaults to zero)
        """
        self.position_km = np.array(position_km, dtype=float)
        if velocity_km_per_s is None:
            self.velocity_km_per_s = np.array([0.0, 0.0, 0.0])
        else:
            self.velocity_km_per_s = np.array(velocity_km_per_s, dtype=float)
        
        # Create a simple position object that has the expected attributes
        self._position = type("Position", (), {
            "km": self.position_km,
            "m": self.position_km * 1000,
        })()
        
        self._velocity = type("Velocity", (), {
            "km_per_s": self.velocity_km_per_s,
            "m_per_s": self.velocity_km_per_s * 1000,
        })()
    
    @property
    def position(self):
        return self._position
    
    @property
    def velocity(self):
        return self._velocity


class StaticSatellite:
    """
    A mock EarthSatellite that returns fixed positions.
    
    This class provides the same interface as skyfield.api.EarthSatellite
    but returns static positions instead of computing orbital positions from TLE.
    Compatible with the Satellite wrapper class.
    """
    
    def __init__(self, name, altitude_km, longitude_deg=0.0, latitude_deg=0.0):
        """
        Initialize a static satellite at a fixed position.
        
        Args:
            name: Name/ID of the satellite
            altitude_km: Altitude above Earth's surface in km
            longitude_deg: Longitude in degrees (for positioning)
            latitude_deg: Latitude in degrees (for positioning)
        """
        self.name = name
        self.altitude_km = altitude_km
        self.longitude_deg = longitude_deg
        self.latitude_deg = latitude_deg
        
        # Earth's radius in km
        EARTH_RADIUS_KM = 6371.0
        
        # Calculate geocentric position
        # Convert lat/lon to radians
        lat_rad = np.radians(self.latitude_deg)
        lon_rad = np.radians(self.longitude_deg)
        
        # Geocentric radius (Earth radius + altitude)
        r = EARTH_RADIUS_KM + altitude_km
        
        # Convert to Cartesian coordinates
        x = r * np.cos(lat_rad) * np.cos(lon_rad)
        y = r * np.cos(lat_rad) * np.sin(lon_rad)
        z = r * np.sin(lat_rad)
        
        self._position_km = np.array([x, y, z])
        
        # Zero velocity for static satellites
        self._velocity_km_per_s = np.array([0.0, 0.0, 0.0])
        
        # Store timescale for compatibility
        self._ts = load.timescale()
        
        # Create mock model
        self.model = type("Model", (), {"satnum": hash(name) % 100000})()
    
    def at(self, t):
        """
        Return the position at time t (always the same for static satellites).
        
        Args:
            t: Skyfield Time object
            
        Returns:
            StaticPosition with position and velocity attributes
        """
        return StaticPosition(self._position_km, self._velocity_km_per_s)
    
    def __sub__(self, observer):
        """
        Subtract observer position to get topocentric reference.
        Returns a new StaticSatellite positioned relative to the observer.
        """
        # For static satellites, we return self
        # The actual topocentric calculation is done elsewhere
        return self
    
    def find_events(self, observer, t_start, t_end, altitude_degrees=0):
        """
        Mock find_events - static satellites are always visible.
        Returns empty arrays as static satellites don't rise/set.
        """
        return np.array([]), []


def get_satellite_altitude(satellite):
    """
    Get the altitude of a satellite in km.
    
    Args:
        satellite: EarthSatellite or StaticSatellite object
        
    Returns:
        float: Altitude in km, or None if cannot be determined
    """
    from src.classes.StaticSatellite import StaticSatellite
    
    if isinstance(satellite, StaticSatellite):
        return satellite.altitude_km
    
    # For EarthSatellite, we can't easily get altitude from the object itself
    # without TLE parsing. For now, return None and use config defaults.
    return None


def get_satellite_type(satellite):
    """
    Classify a satellite based on its altitude.
    
    Args:
        satellite: EarthSatellite or StaticSatellite object
        
    Returns:
        str: "LEO", "MEO", "GEO", or "UNKNOWN"
    """
    from src.core import globals
    
    config = globals.config
    alt = get_satellite_altitude(satellite)
    
    if alt is None:
        # Assume non-static satellites are LEO
        return "LEO"
    
    meo_alt = config.get("MEO_altitude_km", 20000)
    geo_alt = config.get("GEO_altitude_km", 35786)
    leo_alt = config.get("LEO_orbit", 300)
    
    if abs(alt - meo_alt) < 1000:
        return "MEO"
    if abs(alt - geo_alt) < 1000:
        return "GEO"
    if alt < 2000:
        return "LEO"
    return "UNKNOWN"


def get_csen_multiplier(satellite):
    """
    Get the C_sen multiplier based on satellite type.
    
    Args:
        satellite: EarthSatellite or StaticSatellite object
        
    Returns:
        float: Multiplier for C_sen (1.0 for LEO, 1.35 for MEO, 1.5 for GEO)
    """
    sat_type = get_satellite_type(satellite)
    
    if sat_type == "MEO":
        return 1.35  # 35% more capable
    if sat_type == "GEO":
        return 1.50  # 50% more capable
    return 1.0  # LEO and others: baseline


def get_communication_range(sat1, sat2):
    """
    Get the communication range between two satellites based on their types.
    
    Args:
        sat1: First satellite (EarthSatellite or StaticSatellite)
        sat2: Second satellite (EarthSatellite or StaticSatellite)
        
    Returns:
        float: Maximum communication range in km
    """
    from src.classes.StaticSatellite import StaticSatellite
    from src.core import globals
    
    config = globals.config
    
    # Determine types
    sat1_is_static = isinstance(sat1, StaticSatellite)
    sat2_is_static = isinstance(sat2, StaticSatellite)
    
    # Get altitudes if available
    alt1 = get_satellite_altitude(sat1)
    alt2 = get_satellite_altitude(sat2)
    
    # Classify satellites based on type
    type1 = get_satellite_type(sat1)
    type2 = get_satellite_type(sat2)
    
    # Return the appropriate range
    # Order: LEO, MEO, GEO
    types = sorted([type1, type2])
    
    if types == ["LEO", "LEO"]:
        return config.get("Laser_Communication_Range", 659)
    if types == ["LEO", "MEO"]:
        # LEO-MEO: ~20,000 km
        return 25000
    if types == ["LEO", "GEO"]:
        # LEO-GEO: ~36,000 km
        return 36000
    if types == ["MEO", "MEO"]:
        # MEO-MEO: ~4,000 km (with our spacing)
        return 4000
    if types == ["MEO", "GEO"]:
        # MEO-GEO: ~16,000 km
        return 16000
    if types == ["GEO", "GEO"]:
        # GEO-GEO: ~7,000 km
        return 7000
    # Fallback: use a large range
    return 50000


def get_bandwidth_range(sat1, sat2):
    """
    Get the bandwidth range between two satellites based on their types.
    
    Args:
        sat1: First satellite (EarthSatellite or StaticSatellite)
        sat2: Second satellite (EarthSatellite or StaticSatellite)
        
    Returns:
        tuple: (min_bandwidth, max_bandwidth) in Mbps
    """
    from src.core import globals
    
    config = globals.config
    bandwidth_config = config.get("bandwidth_by_link_type", {})
    
    # Classify satellites based on type
    type1 = get_satellite_type(sat1)
    type2 = get_satellite_type(sat2)
    
    # Order: LEO, MEO, GEO
    types = sorted([type1, type2])
    
    # Create the key for the config
    key = "_".join(types)
    
    # Get from config or use fallback
    link_config = bandwidth_config.get(key)
    if link_config:
        return link_config.get("min", 2150), link_config.get("max", 3125)
    
    # Fallback to available_bandwidth
    fallback = config.get("available_bandwidth", {})
    return fallback.get("min", 2150), fallback.get("max", 3125)


def create_static_meo_geo_satellites():
    """
    Create static MEO and GEO satellites with realistic orbital positions.
    
    GEO satellites: Positioned at 120° intervals around the equator for global
    coverage, with one satellite above Rome's longitude.
    
    MEO satellites: Positioned in a Walker Delta constellation with zero inclination,
    3 orbital planes spaced 120° apart, and 3 equidistant satellites per plane.
    
    Returns:
        list: List of Satellite wrapper objects for static MEO/GEO satellites
    """
    from skyfield.api import load, wgs84

    from src.classes.Satellite import Satellite
    from src.core import globals
    
    config = globals.config
    
    # Rome's coordinates
    rome_lat = config["locations"]["Roma"]["lat"]  # 41.8967
    rome_lon = config["locations"]["Roma"]["lon"]  # 12.4822
    
    # Observer position for distance calculations
    observer = wgs84.latlon(rome_lat, rome_lon)
    ts = load.timescale()
    
    all_static_sats = []
    
    # MEO Satellites (20,000 km altitude)
    num_meo = config.get("num_MEO_satellites", 9)
    meo_altitude = config.get("MEO_altitude_km", 20000.0)
    
    # MEO satellites in Walker Delta constellation: 3 planes, 3 sats/plane, zero inclination
    num_planes = 3
    sats_per_plane = num_meo // num_planes
    
    for plane in range(num_planes):
        # RAAN for this plane (0°, 120°, 240°)
        raan = plane * (360.0 / num_planes)
        
        for sat_in_plane in range(sats_per_plane):
            # Mean anomaly for this satellite in the plane
            mean_anomaly = sat_in_plane * (360.0 / sats_per_plane)
            
            # For zero inclination equatorial orbit: longitude = RAAN + mean_anomaly
            longitude = raan + mean_anomaly
            latitude = 0.0  # Zero inclination
            
            index = plane * sats_per_plane + sat_in_plane
            name = f"MEO-{index+1:02d}"
            static_sat = StaticSatellite(name, meo_altitude, longitude, latitude)
            
            # Calculate distance from Rome using position vectors
            sat_pos = static_sat.at(ts.now()).position.km
            obs_pos = observer.at(ts.now()).position.km
            distance_km = float(np.linalg.norm(sat_pos - obs_pos))
            
            # Create a Satellite wrapper (same as for TLE-based satellites)
            wrapped_sat = Satellite(
                static_sat,
                distance_km,
                (name, f"FAKE-TLE-1-{name}", f"FAKE-TLE-2-{name}"),
                False  # is_acc_point
            )
            all_static_sats.append(wrapped_sat)
    
    # GEO Satellites (35,786 km altitude)
    num_geo = config.get("num_GEO_satellites", 3)
    geo_altitude = config.get("GEO_altitude_km", 35786.0)
    
    # Position GEO satellites at 120° intervals around the equator for global coverage
    # Start with one above Rome's longitude
    for i in range(num_geo):
        # Longitude: Rome's longitude + i * 120°
        longitude = rome_lon + (i * 120.0)
        # GEO satellites are in equatorial orbit (0° latitude)
        latitude = 0.0
        
        name = f"GEO-{i+1:02d}"
        static_sat = StaticSatellite(name, geo_altitude, longitude, latitude)
        
        # Calculate distance from Rome
        sat_pos = static_sat.at(ts.now()).position.km
        obs_pos = observer.at(ts.now()).position.km
        distance_km = float(np.linalg.norm(sat_pos - obs_pos))
        
        # Create a Satellite wrapper
        wrapped_sat = Satellite(
            static_sat,
            distance_km,
            (name, f"FAKE-TLE-1-{name}", f"FAKE-TLE-2-{name}"),
            False  # is_acc_point
        )
        all_static_sats.append(wrapped_sat)
    
    return all_static_sats
