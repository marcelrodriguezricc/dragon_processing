"""Convert raw NMEA GPS logs into the gps.nc file that process_all() looks for.

Edit the values below, then run:
    python tools/gps_to_netcdf.py

process_all() loads <proc>/dragon/<deployment relative to raw>/gps.nc for each
*_dragon deployment folder under raw. This script writes gps.nc into that same
folder for every deployment it finds, so raw and proc must match the Config used
in tools/process_data.py.

The time and position come from $GPRMC sentences, the only ones that carry the
date. $GPGGA sentences at the same time add fix quality, satellite count, HDOP
and altitude. Sentences that fail their NMEA checksum, and RMC fixes not flagged
valid ('A'), are dropped. Times are UTC, as reported by the GPS.

After writing gps.nc, rerun process_all with overwrite=True, or the existing
dragon_<deployment>.nc is skipped and will not pick up the GPS data.
"""

from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr

from dragon_processing import Config
from dragon_processing.dragon import find_deployments, get_proc_path

# ===== Paths (match tools/process_data.py) =====
raw = Path('/Volumes/LeConte Pro/dragon_data/raw/20260817_1800')
proc = Path('/Volumes/LeConte Pro/dragon_data/proc/20260817_1800_dragon')

# ===== GPS logs (one or more NMEA .log files, combined in time order) =====
gps_logs = [
    Path('/Volumes/LeConte Pro/dragon_data/gps/20260817/GPS_20260817134026.log'),
]

overwrite = False # Replace an existing gps.nc (default: False)


def _checksum_ok(sentence):
    """True if an NMEA sentence ($...*hh) matches its checksum."""
    if not sentence.startswith('$') or '*' not in sentence:
        return False
    body, _, given = sentence[1:].rpartition('*')
    if '$' in body or len(given) < 2:
        return False
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(given[:2], 16)
    except ValueError:
        return False


def _degrees(value, hemisphere):
    """Convert NMEA ddmm.mmmm / dddmm.mmmm plus N/S/E/W to signed decimal degrees."""
    dot = value.index('.')
    deg = float(value[:dot - 2]) + float(value[dot - 2:]) / 60
    return -deg if hemisphere in ('S', 'W') else deg


def _float(value):
    return float(value) if value else np.nan


def parse_nmea_log(path):
    """Return {'rmc': {time: (lat, lon, sog_knots, cog_deg)}, 'gga': {hhmmss.ss: (...)}}."""
    rmc = {}
    gga = {}
    with open(path, errors='replace') as f:
        for raw_line in f:
            line = raw_line.strip()
            if not _checksum_ok(line):
                continue
            fields = line[1:line.rindex('*')].split(',')
            talker = fields[0][2:]
            try:
                if talker == 'RMC' and fields[2] == 'A':
                    t = datetime.strptime(fields[9] + fields[1], '%d%m%y%H%M%S.%f')
                    rmc[np.datetime64(t, 'ms')] = (
                        _degrees(fields[3], fields[4]),
                        _degrees(fields[5], fields[6]),
                        _float(fields[7]),
                        _float(fields[8]),
                    )
                elif talker == 'GGA' and fields[2]:
                    # No date in GGA, so key by time of day and match to RMC below
                    gga[fields[1]] = (
                        int(fields[6]),
                        int(fields[7]) if fields[7] else -1,
                        _float(fields[8]),
                        _float(fields[9]),
                    )
            except (ValueError, IndexError):
                continue  # malformed field in an otherwise valid-checksum sentence
    return rmc, gga


def build_gps_dataset(log_paths):
    rmc = {}
    gga = {}
    for path in log_paths:
        r, g = parse_nmea_log(path)
        rmc.update(r)
        gga.update(g)
    if not rmc:
        raise ValueError(f'no valid $GPRMC fixes found in {log_paths}')

    times = np.array(sorted(rmc), dtype='datetime64[ns]')
    rows = [rmc[t] for t in sorted(rmc)]
    lat, lon, sog, cog = (np.array(col, dtype=float) for col in zip(*rows))

    # Match GGA by time of day (hhmmss.ss); the logs never repeat a time of day
    # within the span of a deployment, so this is unambiguous
    tod_keys = [str(t)[11:13] + str(t)[14:16] + f'{float(str(t)[17:23]):05.2f}' for t in times.astype('datetime64[ms]')]
    missing = (-1, -1, np.nan, np.nan)
    quality, nsat, hdop, alt = (np.array(col) for col in zip(*(gga.get(k, missing) for k in tod_keys)))

    ds = xr.Dataset(
        {
            'latitude': ('time', lat, {'units': 'degrees_north', 'long_name': 'latitude'}),
            'longitude': ('time', lon, {'units': 'degrees_east', 'long_name': 'longitude'}),
            'speed_over_ground': ('time', sog * 0.514444, {'units': 'm s-1', 'notes': 'From $GPRMC, converted from knots.'}),
            'course_over_ground': ('time', cog, {'units': 'degrees', 'notes': 'True course from $GPRMC.'}),
            'fix_quality': ('time', quality.astype('int8'), {'notes': '$GPGGA fix quality (0 invalid, 1 GPS, 2 DGPS, 4 RTK fixed, 5 RTK float). -1 means no GGA at this time.'}),
            'num_satellites': ('time', nsat.astype('int8'), {'notes': 'Satellites used, from $GPGGA. -1 means no GGA at this time.'}),
            'hdop': ('time', hdop.astype(float), {'notes': 'Horizontal dilution of precision, from $GPGGA.'}),
            'altitude': ('time', alt.astype(float), {'units': 'm', 'notes': 'Antenna altitude above mean sea level, from $GPGGA.'}),
        },
        coords={'time': ('time', times)},
        attrs={
            'source_files': ', '.join(str(p) for p in log_paths),
            'notes': 'Polly GPS converted from NMEA by tools/gps_to_netcdf.py. Time is UTC.',
        },
    )
    ds.time.encoding['units'] = 'nanoseconds since 1970-01-01'
    return ds


def main():
    config = Config(raw=raw, proc=proc)
    deployments = find_deployments(config)
    if not deployments:
        raise SystemExit(f'no *_dragon deployment folders found under {config.raw_path}')

    gps = build_gps_dataset(gps_logs)
    print(
        f'{gps.sizes["time"]} fixes from {gps.time.values[0]} to {gps.time.values[-1]} UTC, '
        f'mean position {float(gps.latitude.mean()):.5f}, {float(gps.longitude.mean()):.5f}'
    )

    for dep in deployments:
        out_dir = get_proc_path(dep, config)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / 'gps.nc'
        if out_file.exists() and not overwrite:
            print(f'skipping {out_file}, already exists (set overwrite = True to replace)')
            continue
        gps.to_netcdf(out_file)
        print(f'wrote {out_file}')


if __name__ == '__main__':
    main()
