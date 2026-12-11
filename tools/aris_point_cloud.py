"""Map the beam peaks of ARIS frames from a combined *_aris.nc file as a point cloud in UTM coordinates.

Filters only apply to finding the peaks:
    --threshold: samples at or below this intensity can't be a peak
    --min-range/--max-range: samples outside this distance from the sonar can't be a peak

The strongest echo along each beam that survives both filters is that beam's peak. Peaks that are outliers are removed by a median absolute deviation (MAD) filter on each peak's median range difference to its neighbors and, if given, by a cutoff on distance from the median range of the peaks. Peaks are only mapped from frames that pass a structure test, which compares the coherence and concentration of the peaks, before outlier removal, to what pure noise across the window would give.

Each remaining peak is placed at the dragon's position plus its range along its beam, with the beam rotated by the dragon's heading, pitch, and roll. Frames without a position or orientation are skipped. The ARIS is assumed to be at the position of the ADCP and oriented the same as the ADCP, no mounting offset or rotation is applied. Each peak is placed at the center of its beam's vertical width.

The rotation rate (deg/s) of the dragon's heading, pitch, and roll is found for each frame from the change in each angle between
neighboring frames, and given to every point from that frame. Angles are unwrapped first so a heading through north or a roll
through 180 degrees doesn't look like a spin. Rates are NaN for frames without an orientation and across gaps over 1 s.
If the file has the ADCP's gyroscope rates (gyro_x, gyro_y, gyro_z, deg/s about the ADCP's own axes), they are exported for each
point as well. These are measured directly rather than found from the change in angle, so they catch faster motion. Files
converted before the gyroscope was added get it the next time process_all runs on the deployment.

Outputs:
    point_cloud.ply: the points relative to a local origin, which is given in the file's header, with intensity, rotation rates, and gyroscope rates, for viewing in e.g. CloudCompare
    point_cloud.csv: UTM and latitude/longitude position, time, frame, beam, range, intensity, rotation rates, and gyroscope rates of every point

Arguments:
    <nc_file>: input NetCDF file with dragon aris3000 data, including dragon position and orientation
    <output_dir>: directory to which the point cloud will be written
    --start/--end: start and end frames for the point cloud
    --start-time/--end-time: start and end datetime timestamp for the point cloud (UTC), will approximate to closest timestamp
    --min-range/--max-range: specifies minimum and maximum extents for band-pass range filter
    --threshold: specifies high-pass intensity threshold value
    --dynamic-threshold-coef: intensity the threshold is lowered for every meter a frame's median peak range is beyond the sonar's minimum range (default: 0, off)
    --dynamic-threshold-hold: most frames a noise-like frame can keep the last passing frame's threshold before resetting to --threshold (default: 10)
    --min-depth/--max-depth: band-pass depth filter (m), only frames whose CTD depth is between them are mapped (default: no limit)
    --outlier-mad: scaled MADs above the median score a peak must be to be removed, lower removes more
    --outlier-neighbors: number of nearest peaks each peak is compared with for the MAD filter
    --outlier-min-diff: smallest median range difference (m) from its neighbors a peak must have to be removed
    --no-outlier-filter: don't apply the MAD filter
    --outlier-max-from-median: remove peaks more than this range (m) from the median range of the peaks
    --structure-max-coherence: highest coherence (1.0 = noise-like spread, 0.0 = closely packed) a frame can have for its peaks to be mapped
    --structure-max-concentration: highest concentration (1.0 = noise-like spread, 0.0 = all at one range) a frame can have for its peaks to be mapped
    --structure-neighbors: number of nearest peaks each peak is compared with for the coherence test
    --structure-min-peaks: fewest peaks a frame needs to be tested, frames with fewer are not mapped
    --no-structure-test: map peaks without testing whether the peaks are noise-like

Usage:
    python tools/aris_point_cloud.py <nc_file> <output_dir>
    python tools/aris_point_cloud.py <nc_file> <output_dir> --start 1000 --end 2000
    python tools/aris_point_cloud.py <nc_file> <output_dir> --start-time 2026-08-17T20:15:00 --end-time 2026-08-17T20:20:00
    python tools/aris_point_cloud.py <nc_file> <output_dir> --start 1000 --end 2000 --threshold 80 --min-range 2 --max-range 8
    python tools/aris_point_cloud.py <nc_file> <output_dir> --threshold 80 --outlier-mad 4 --outlier-max-from-median 2 --structure-max-concentration 0.3
"""

# ===== Dependencies =====
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from dragon_processing.aris3000 import get_beam_direction
from dragon_processing.utilities import utm_to_lat_lon
# ========================

# ===== Helper Functions =====
def nearest_frame(times, timestamp):
    # Get the index of the frame whose time is closest to the timestamp (e.g. 2026-08-17T20:15:00)

    return int(np.abs(times - np.datetime64(timestamp)).argmin()) # Subtract specified timestamp from all timestamps and get lowest


def read_frame(ds, i, filter_min, filter_max):
    # Get frame i, the distance of each of its bins from the sonar, and which bins fall inside the range filter

    n_bins = int(ds.number_of_bins[i]) # Get number of bins
    image = ds.frame[i, :n_bins, :].values # Drop the zero padding beyond this frame's bins
    ranges = np.linspace(float(ds.min_range[i]), float(ds.max_range[i]), n_bins) # Distance of each bin from the sonar
    in_range = (ranges >= filter_min) & (ranges <= filter_max) # Bins between the range filter cutoffs
    return image, ranges, in_range


def beam_peaks(image, in_range, threshold):
    # Get the bin of the strongest echo along each beam, only counting samples inside the range filter that exceed the threshold

    candidates = np.where(in_range[:, np.newaxis], image, 0) # Zero out bins outside the range filter so they can't be the peak
    peak_bins = candidates.argmax(axis=0) # Bin of the maximum intensity along each beam (nearest bin wins ties)
    beams = np.arange(image.shape[1]) # Index of every beam
    has_peak = candidates[peak_bins, beams] > threshold # Beams whose strongest echo survives the intensity filter
    return peak_bins[has_peak], beams[has_peak]


def neighbor_scores(peak_beams, peak_ranges, n_neighbors):
    # Get each peak's median range difference (m) to its n number of user defined neighboring peaks by beam number

    beam_dist = np.abs(peak_beams[:, np.newaxis] - peak_beams[np.newaxis, :]) # Create a matrix of beam distances from one another
    np.fill_diagonal(beam_dist, beam_dist.max() + 1) # Prevent a peak from being its own neighbor by giving the matrix cell pairing a beam with itself a distance which is beyond the max number of beams
    neighbors = np.argsort(beam_dist, axis=1, kind='stable')[:, :n_neighbors] # Indices of the nearest peaks to each peak, ties go to lower beam
    return np.median(np.abs(peak_ranges[:, np.newaxis] - peak_ranges[neighbors]), axis=1) # Median range difference (m) to ranges of neighbors


def remove_outliers(peak_beams, peak_ranges, n_neighbors, n_mad, min_diff):
    # Score each peak by the median range difference to its nearest peaks, and flag peaks whose score is greater than the median range difference of the neighborhood

    keep = np.ones(peak_beams.size, dtype=bool) # Initialize array of peaks to keep
    if peak_beams.size <= n_neighbors: # If there are too few peaks for a neighborhood size of n...
        return keep # Keep them all
    score = neighbor_scores(peak_beams, peak_ranges, n_neighbors) # Get the median range difference score of each neighbor
    median = np.median(score) # Find the median of median range difference scores for the neighborhood
    mad = 1.4826 * np.median(np.abs(score - median)) # Get median of absolute deviations from center, then scale to standard deviation units to get median absolute deviation
    return ~((score > median + n_mad * mad) & (score > min_diff)) # Return a mask of the peaks to keep


def remove_far_from_median(peak_ranges, max_dist):
    # Flag peaks whose range is more than some user specified distance in meters from the median range of all the peaks

    if peak_ranges.size == 0: # If there are no peaks...
        return np.ones(0, dtype=bool) # Return nothing
    return np.abs(peak_ranges - np.median(peak_ranges)) <= max_dist # Return only those with a distance in meters below that specified


def peak_structure(peak_beams, peak_ranges, window_width, n_neighbors, min_peaks):
    # Get the concentration (how tightly the peak ranges cluster) and coherence (how well neighboring peaks agree) of a frame's peak each divided by what pure noise across the window would give, values nearer to 1 have noise-like spread and values nearer to 0 are closely packed

    if peak_beams.size < min_peaks or window_width <= 0: # If there are too few peaks
        return np.nan, np.nan # Return NaN
    q1, q3 = np.percentile(peak_ranges, [25, 75]) # Retrieve value that represent the extents of band holding the middle half of the peak ranges (1st and 3rd quartiles)
    concentration = (q3 - q1) / (window_width / 2) # Concentration is the ratio of middle half of peak ranges to the interquartile range of noise (1/2 window width)
    coherence = np.median(neighbor_scores(peak_beams, peak_ranges, n_neighbors)) / (0.3 * window_width) # Ratio of median difference scores in neighborhood to that of noise, simulated to give a score of ~0.3 of the window width
    return concentration, coherence # Return both ratios


def structure_passes(concentration, coherence, max_coherence, max_concentration):
    # Get whether a frame passes the structure test

    if np.isnan(coherence): # If there are not enough peaks to test...
        return False # Fail
    if coherence > max_coherence: #  If the calculated coherence is greater than the user set cutoff...
        return False # Fail the coherence test
    if max_concentration is not None and concentration > max_concentration: # If calculated concentration is greater than the user set cutoff...
        return False # Fail the concentration test
    return True # If all tests are passed


def rotation_rate(times, angle, max_gap):
    # Get the rate of change (deg/s) of an angle at each frame, from the frames on either side, NaN without an angle or across gaps longer than max_gap seconds

    seconds = (times - times[0]) / np.timedelta64(1, 's') # Time of each frame in seconds
    rate = np.full(angle.size, np.nan) # Initialize rates
    split = (np.diff(seconds) > max_gap) | ~np.isfinite(angle[1:]) | ~np.isfinite(angle[:-1]) # Break wherever frames are too far apart or an angle is missing
    for segment in np.split(np.arange(angle.size), np.flatnonzero(split) + 1): # For each run of frames with angles and no gap...
        if segment.size < 2 or not np.isfinite(angle[segment[0]]): # A rate needs two frames with angles
            continue
        unwrapped = np.unwrap(angle[segment], period=360) # Remove jumps of 360 degrees, so 359 to 1 is a change of 2 degrees
        rate[segment] = np.gradient(unwrapped, seconds[segment]) # Central difference inside the segment, one-sided at its ends
    return rate


def write_ply(ply_file, xyz, intensity, rates, origin, gyro=None):
    # Write points to a binary .ply file, relative to the origin because most viewers only keep enough digits for small coordinates

    rate_names = ('heading_rate', 'pitch_rate', 'roll_rate') # Rotation rates (deg/s)
    if gyro is not None: # If the gyroscope rates are in the file...
        rate_names += ('gyro_x', 'gyro_y', 'gyro_z') # Gyroscope rates (deg/s)
        rates = np.column_stack([rates, gyro])
    points = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', 'u1')] + [(name, '<f4') for name in rate_names]) # Initialize table of points
    for k, name in enumerate('xyz'): # For each coordinate...
        points[name] = xyz[:, k] - origin[k] # Shift to the local origin
    points['intensity'] = intensity
    for k, name in enumerate(rate_names): # For each rotation rate...
        points[name] = rates[:, k]
    header = [
        'ply',
        'format binary_little_endian 1.0',
        f'comment add origin to get UTM coordinates (m), relative to x0 and y0: {origin[0]:.3f} {origin[1]:.3f} {origin[2]:.3f}',
        f'element vertex {len(points)}',
        'property float x',
        'property float y',
        'property float z',
        'property uchar intensity',
        *[f'property float {name}' for name in rate_names],
        'end_header',
    ]
    with open(ply_file, 'wb') as f: # Header is text, points are binary
        f.write(('\n'.join(header) + '\n').encode('ascii'))
        f.write(points.tobytes())

# ============================

# ===== Main Runtime Loop =====
def main():

    # Arguments
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('nc_file', type=Path)
    parser.add_argument('output_dir', type=Path)
    start_group = parser.add_mutually_exclusive_group() # Start by frame index or by time, not both
    start_group.add_argument('--start', type=int, default=0, help='First frame to map (default: 0)')
    start_group.add_argument('--start-time', help='First frame to map is the one nearest this time, e.g. 2026-08-17T20:15:00')
    end_group = parser.add_mutually_exclusive_group() # End by frame index or by time, not both
    end_group.add_argument('--end', type=int, help='Last frame to map (default: last frame in the file)')
    end_group.add_argument('--end-time', help='Last frame to map is the one nearest this time, e.g. 2026-08-17T20:20:00')
    parser.add_argument('--threshold', type=int, default=50, help='Intensity a sample must exceed to survive the filter (default: 50)')
    parser.add_argument('--dynamic-threshold-coef', type=float, default=0.0, help="Intensity the threshold is lowered for every meter a frame's median peak range is beyond the sonar's minimum range for that frame, --threshold applies at the sonar's minimum range, must be 0 or more (default: 0, dynamic threshold off)")
    parser.add_argument('--dynamic-threshold-hold', type=int, default=10, help='Most frames since the last frame that passed the structure test that a frame failing the coherence or concentration test can keep that frame\'s threshold, after which it resets to --threshold (default: 10)')
    parser.add_argument('--min-range', type=float, default=0, help='Closest range from the sonar (m) a sample must be at to survive the filter (default: no limit)')
    parser.add_argument('--max-range', type=float, default=float('inf'), help='Farthest range from the sonar (m) a sample must be at to survive the filter (default: no limit)')
    parser.add_argument('--min-depth', type=float, default=float('-inf'), help='Shallowest CTD depth (m) a frame can be at for its peaks to be mapped (default: no limit)')
    parser.add_argument('--max-depth', type=float, default=float('inf'), help='Deepest CTD depth (m) a frame can be at for its peaks to be mapped (default: no limit)')
    parser.add_argument('--outlier-mad', type=float, default=3.0, help='Scales the amount that the median absolute deviation above the median of all points in a frame a peak must be to be removed as an outlier, lower removes more (default: 3)')
    parser.add_argument('--outlier-neighbors', type=int, default=4, help='Neighborhood size / number of nearest peaks each peak is compared with for outlier removal by scaled median absolute deviation (default: 4)')
    parser.add_argument('--outlier-min-diff', type=float, default=0.2, help='Smallest median range difference (m) from its neighbors a peak must have to be removed (default: 0.2)')
    parser.add_argument('--no-outlier-filter', action='store_true', help="Don't remove outlier peaks")
    parser.add_argument('--outlier-max-from-median', type=float, help='Remove peaks more than this range (m) from the median range of the peaks, applied alongside the MAD filter (default: off)')
    parser.add_argument('--structure-max-coherence', type=float, default=0.5, help='Highest coherence (1 = noise-like spread, 0 = closely packed) a frame can have for its peaks to be mapped (default: 0.5)')
    parser.add_argument('--structure-max-concentration', type=float, help='Highest concentration (1 = spread like noise, 0 = all at one range) a frame can have for its peaks to be mapped (default: off)')
    parser.add_argument('--structure-neighbors', type=int, default=4, help='Neighborhood size / number of nearest peaks each peak is compared with for coherence test (default: 4)')
    parser.add_argument('--structure-min-peaks', type=int, default=10, help='Fewest peaks a frame needs to be tested, frames with fewer are not mapped (default: 10)')
    parser.add_argument('--no-structure-test', action='store_true', help="Map peaks without testing whether the peaks are noise-like")
    args = parser.parse_args()
    if not 0 <= args.threshold < 255:
        parser.error('--threshold must be between 0 and 254')
    if args.dynamic_threshold_coef < 0:
        parser.error('--dynamic-threshold-coef must be 0 or more')
    if args.dynamic_threshold_hold < 0:
        parser.error('--dynamic-threshold-hold must be 0 or more')
    if args.min_range >= args.max_range:
        parser.error('--min-range must be less than --max-range')
    if args.min_depth >= args.max_depth:
        parser.error('--min-depth must be less than --max-depth')
    if args.outlier_mad < 0:
        parser.error('--outlier-mad must be 0 or more')
    if args.outlier_neighbors < 1:
        parser.error('--outlier-neighbors must be at least 1')
    if args.outlier_min_diff < 0:
        parser.error('--outlier-min-diff must be 0 or more')
    if args.outlier_max_from_median is not None and args.outlier_max_from_median <= 0:
        parser.error('--outlier-max-from-median must be greater than 0')
    if args.structure_max_coherence <= 0:
        parser.error('--structure-max-coherence must be greater than 0')
    if args.structure_max_concentration is not None and args.structure_max_concentration <= 0:
        parser.error('--structure-max-concentration must be greater than 0')
    if args.structure_neighbors < 1:
        parser.error('--structure-neighbors must be at least 1')
    if args.structure_min_peaks <= args.structure_neighbors:
        parser.error('--structure-min-peaks must be greater than --structure-neighbors')

    # Load dataset (frames stay on disk and are read one at a time)
    ds = xr.open_dataset(args.nc_file)

    # Check that the dragon's position and orientation are in the file
    missing = [name for name in ('x_dragon', 'y_dragon', 'z_dragon', 'heading', 'pitch', 'roll') if name not in ds]
    if missing:
        parser.error(f'{args.nc_file.name} does not have {missing}, process the deployment with GPS and bottom track first')

    # Get pertinent values from dataset
    times = ds.time.values
    min_range = ds.min_range.values
    max_range = ds.max_range.values
    beam_angle = ds.beam_angle.values
    degrees = ds.attrs['beam_angle_units'] == 'degrees'
    location = np.column_stack([ds.x_dragon.values, ds.y_dragon.values, ds.z_dragon.values]) # UTM x, y, z of the dragon at each frame
    heading, pitch, roll = ds['heading'].values, ds['pitch'].values, ds['roll'].values # Orientation of the dragon at each frame (ds.roll is an xarray method, not the variable)
    has_position = np.isfinite(location).all(axis=1) # Frames with a complete position
    has_orientation = np.isfinite(heading) & np.isfinite(pitch) & np.isfinite(roll) # Frames with a complete orientation
    rates = np.column_stack([rotation_rate(times, angle, max_gap=1.0) for angle in (heading, pitch, roll)]) # Heading, pitch, and roll rate (deg/s) of each frame
    has_gyro = all(f'gyro_{axis}' in ds for axis in 'xyz') # Whether the gyroscope rates are in the file
    gyro = np.column_stack([ds[f'gyro_{axis}'].values for axis in 'xyz']) if has_gyro else None # Gyroscope rate (deg/s) about each ADCP axis at each frame
    if not has_gyro: # Exports will have no gyroscope columns
        print(f'{args.nc_file.name} has no gyroscope rates, run process_all on the deployment to add them, exporting without them')
    depth = ds.depth.values if 'depth' in ds else None
    depth_filter = np.isfinite(args.min_depth) or np.isfinite(args.max_depth) # Whether the depth band is set
    if depth_filter and depth is None: # The band needs each frame's depth
        parser.error(f'--min-depth/--max-depth need a depth variable, which {args.nc_file.name} does not have')

    # Start at specified frame if no start timestamp is specified, or else start the frame nearest to specified start time
    start = args.start if args.start_time is None else nearest_frame(times, args.start_time)
    if args.end_time is not None: # If end time is specified...
        end = nearest_frame(times, args.end_time) # End at frame with timestamp nearest to that specified
    else: # If no end time is specified...
        end = times.size - 1 if args.end is None else min(args.end, times.size - 1) # Check if end frame is specified, if not pick last frame
    if start > end: # Throw an error if the start time is later than the end time
        parser.error(f'start frame ({start}) is after end frame ({end})')
    frames = range(start, end + 1)
    print(f'mapping frames {start}-{end} ({str(times[start])[:23]} to {str(times[end])[:23]})')

    args.output_dir.mkdir(parents=True, exist_ok=True) # Create the output directory if needed

    # Dynamic threshold, lowered for each frame by coef for every meter its median peak range is beyond the sonar's minimum range for that frame
    thresholds = np.full(len(frames), args.threshold, dtype=int) # Intensity threshold of each frame, the base threshold unless the dynamic threshold is on
    if args.dynamic_threshold_coef > 0: # If the dynamic threshold is on...
        median_ranges = np.full(len(frames), np.nan) # Median peak range of each frame, NaN for frames with no peaks or that fail the structure test
        n_carried = 0 # Number of frames that kept the previous frame's threshold
        n_held = 0 # Number of noise-like frames that kept the last passing frame's threshold
        last_pass = args.threshold # Threshold of the last frame that passed the structure test
        since_pass = 0 # Frames since the last frame that passed the structure test
        for k, i in enumerate(frames): # For each frame, in order, so each one can use the threshold set for the one before it...
            image, ranges, in_range = read_frame(ds, i, args.min_range, args.max_range) # Read the frame
            previous = thresholds[k - 1] if k > 0 else args.threshold # Previous frame's threshold, the base threshold for the first frame
            since_pass += 1 # Count this frame, reset below if it passes
            peak_bins, peak_beams = beam_peaks(image, in_range, previous) # First pass peaks, found with the previous frame's threshold
            if peak_bins.size == 0: # If there are no peaks to take a median of...
                thresholds[k] = previous # Keep the previous frame's threshold instead of snapping back to the base threshold
                n_carried += 1
                continue # Leave it NaN
            peak_r = ranges[peak_bins] # Range of each beam peak
            if not args.no_structure_test: # If the structure test is on...
                window_width = min(max_range[i], args.max_range) - max(min_range[i], args.min_range) # Get width (m) of the window peaks can fall in
                concentration, coherence = peak_structure(peak_beams, peak_r, window_width, args.structure_neighbors, args.structure_min_peaks) # Get concentration and coherence ratios
                if np.isnan(coherence): # If the frame fails only for having too few peaks...
                    thresholds[k] = previous # Keep the previous frame's threshold instead of snapping back to the base threshold
                    n_carried += 1
                    continue # Leave it NaN
                if not structure_passes(concentration, coherence, args.structure_max_coherence, args.structure_max_concentration): # If the frame fails the coherence or concentration test, its peaks look like noise...
                    if since_pass <= args.dynamic_threshold_hold: # And the last passing frame is recent...
                        thresholds[k] = last_pass # Keep the last passing frame's threshold
                        n_held += 1
                    continue # Leave it NaN, otherwise it resets to the base threshold
            median_ranges[k] = np.median(peak_r) # Get its median peak range
            shifted = args.threshold - args.dynamic_threshold_coef * (median_ranges[k] - min_range[i]) # Lower the base threshold linearly with how far the median peak range is beyond the sonar's minimum range, where the threshold equals --threshold
            thresholds[k] = np.clip(np.round(shifted), 0, 254) # Round to a whole intensity and keep it a valid threshold
            last_pass = thresholds[k] # Remember it for later noise-like frames
            since_pass = 0 # Restart the hold
        has_median = ~np.isnan(median_ranges) # Frames with peaks that pass the structure test
        n_reset = len(frames) - has_median.sum() - n_carried - n_held # Noise-like frames past the hold, which use the base threshold
        print(f'Dynamic threshold: {has_median.sum()} of {len(frames)} frames shifted, {n_carried} kept the previous threshold, {n_held} held the last passing threshold, {n_reset} reset, thresholds {thresholds.min()}-{thresholds.max()}')

    # Find the peaks of each frame and place them in UTM coordinates
    cloud = {name: [] for name in ('xyz', 'frame', 'beam', 'range', 'intensity', 'rates', 'gyro')} # Storage for the points of each mapped frame
    skipped = Counter() # Number of frames skipped for each reason
    for k, i in enumerate(frames): # For each frame...
        if (i - start) % 100 == 0:
            print(f'Frame {i}/{end}')
        skip_reason = None # Map the frame unless a check below fails
        if not has_position[i]: # If the frame has no position, its peaks can't be placed
            skip_reason = 'no position' # Report no position
        elif not has_orientation[i]: # If the frame has no orientation, its beams can't be rotated
            skip_reason = 'no orientation' # Report no orientation
        elif depth_filter: # If the depth band is set...
            if np.isnan(depth[i]): # If the frame has no CTD depth, it can't be checked
                skip_reason = 'no depth' # Report no depth
            elif not args.min_depth <= depth[i] <= args.max_depth: # If the frame is outside the depth band...
                skip_reason = 'depth' # Report frame not mapped due to depth filter
        if skip_reason is not None: # If the frame failed a check...
            skipped[skip_reason] += 1 # Count it
            continue # Skip it without reading its samples

        # Peaks
        image, ranges, in_range = read_frame(ds, i, args.min_range, args.max_range) # Get frame, distance, and bins
        threshold = int(thresholds[k]) # This frame's intensity threshold
        peak_bins, peak_beams = beam_peaks(image, in_range, threshold) # Get strongest surviving echo on each beam
        peak_r = ranges[peak_bins] # Range of each beam peak
        keep = np.ones(peak_beams.size, dtype=bool) # Initialize array of peaks to keep
        if not args.no_outlier_filter: # If the MAD filter is on...
            keep = remove_outliers(peak_beams, peak_r, args.outlier_neighbors, args.outlier_mad, args.outlier_min_diff) # Flag outlier peaks
        if args.outlier_max_from_median is not None: # If the median filter is on...
            keep[keep] = remove_far_from_median(peak_r[keep], args.outlier_max_from_median) # Remove peaks that are beyond the hard threshold distance from the median of the frame

        # Structure Test — Concentration / Coherence
        if not args.no_structure_test: # If the coherence/concentration structure test is on...
            window_width = min(max_range[i], args.max_range) - max(min_range[i], args.min_range) # Get width (m) of the window peaks can fall in, the instrument's range cut down by the range filter
            concentration, coherence = peak_structure(peak_beams, peak_r, window_width, args.structure_neighbors, args.structure_min_peaks) # Get concentration and coherence ratios
            if not structure_passes(concentration, coherence, args.structure_max_coherence, args.structure_max_concentration): # If the frame fails the structure test...
                continue # Skip it
        if not keep.any(): # If the frame has no peaks to map...
            skipped['no peaks'] += 1 # Count it
            continue # Skip it

        # Point cloud
        directions = get_beam_direction(beam_angle[peak_beams[keep]], heading[i], roll[i], pitch[i], degrees=degrees, orientation='up') # Direction of each peak's beam in Earth coordinates
        cloud['xyz'].append(location[i] + peak_r[keep, np.newaxis] * directions) # Place each peak its range along its beam from the dragon
        cloud['frame'].append(np.full(keep.sum(), i))
        cloud['beam'].append(ds.beam.values[peak_beams[keep]])
        cloud['range'].append(peak_r[keep])
        cloud['intensity'].append(image[peak_bins[keep], peak_beams[keep]])
        cloud['rates'].append(np.repeat(rates[i][np.newaxis], keep.sum(), axis=0)) # Rotation rates of the frame, for each of its points
        if has_gyro: # If the gyroscope rates are in the file...
            cloud['gyro'].append(np.repeat(gyro[i][np.newaxis], keep.sum(), axis=0)) # Gyroscope rates of the frame, for each of its points

    # Report frames
    n_mapped = len(cloud['xyz'])
    print(f'Mapped {n_mapped} of {len(frames)} frames')
    for reason, count in skipped.most_common(): # For each reason a frame was skipped...
        print(f'    skipped {count} ({reason})')
    if n_mapped == 0: # If nothing was mapped, there is nothing to save
        parser.exit(1, 'No frames were mapped, no point cloud saved\n')
    cloud = {name: np.concatenate(values) if values else None for name, values in cloud.items()} # Combine the points of all frames
    xyz = cloud['xyz']

    # Save point cloud for viewing
    origin = np.array([*np.floor(xyz[:, :2].mean(axis=0)), 0.0]) # Local origin, z is already small
    write_ply(args.output_dir / 'point_cloud.ply', xyz, cloud['intensity'], cloud['rates'], origin, gyro=cloud['gyro'])

    # Save point cloud as CSV
    projection = ds.x_dragon.attrs # UTM zone and origin recorded with the dragon's position
    x0, y0, epsg = float(projection['x0']), float(projection['y0']), int(projection['epsg'])
    latitude, longitude = utm_to_lat_lon(xyz[:, 0], xyz[:, 1], epsg, x0=x0, y0=y0) # Convert to latitude and longitude
    columns = {
        'x_utm': (xyz[:, 0] + x0).round(3), # UTM x coordinate (m), with x0 added back so it is the full coordinate
        'y_utm': (xyz[:, 1] + y0).round(3), # UTM y coordinate (m), with y0 added back
        'z': xyz[:, 2].round(3), # z coordinate (m, positive up, so negative below the surface)
        'latitude': latitude.round(8), # Degrees north
        'longitude': longitude.round(8), # Degrees east
        'time': pd.to_datetime(times[cloud['frame']]).strftime('%Y-%m-%dT%H:%M:%S.%f'), # Time of the frame each point is from (UTC)
        'frame': cloud['frame'], # Index of the frame each point is from
        'beam': cloud['beam'], # Number of the beam each point is from
        'range': cloud['range'].round(3), # Distance from the sonar (m)
        'intensity': cloud['intensity'], # Echo intensity (0 - 255)
        'heading_rate': cloud['rates'][:, 0].round(3), # Rate of change of heading (deg/s), positive clockwise seen from above
        'pitch_rate': cloud['rates'][:, 1].round(3), # Rate of change of pitch (deg/s)
        'roll_rate': cloud['rates'][:, 2].round(3), # Rate of change of roll (deg/s)
    }
    if has_gyro: # If the gyroscope rates are in the file...
        for k, axis in enumerate('xyz'): # For each ADCP axis...
            columns[f'gyro_{axis}'] = cloud['gyro'][:, k].round(3) # Gyroscope rate about the ADCP's axis (deg/s)
    pd.DataFrame(columns).to_csv(args.output_dir / 'point_cloud.csv', index=False)
    print(f'UTM coordinates are in EPSG:{epsg} (zone {int(projection["utm_zone"])})')
    print(f'Saved {len(xyz)} points to {args.output_dir}')

# =============================

if __name__ == '__main__':
    main()
