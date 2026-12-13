"""Shared geometry helpers: a local metric projection centred on campus."""
import math

LAT0 = 40.4255
LON0 = -86.9185
M_PER_DEG_LAT = 110_540.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))

N_DIRS = 16  # wind sectors: 0=N, 1=NNE, ... (direction the wind comes FROM)
DIR_NAMES = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
             "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def to_xy(lat, lon):
    return (lon - LON0) * M_PER_DEG_LON, (lat - LAT0) * M_PER_DEG_LAT


def to_latlon(x, y):
    return y / M_PER_DEG_LAT + LAT0, x / M_PER_DEG_LON + LON0


def sector_of(deg):
    return int(round((deg % 360) / (360 / N_DIRS))) % N_DIRS


def upwind_vec(deg):
    """Unit vector (x=east, y=north) pointing TOWARD where the wind comes from."""
    r = math.radians(deg)
    return math.sin(r), math.cos(r)
