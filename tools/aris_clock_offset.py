"""Find the clock offset between the ARIS and the ADCP from a point cloud CSV, and write a copy of the point cloud placed with it.

The ARIS measures its own motion: the ice face is fixed, so between two nearby frames its outline in the sonar's own
coordinates moves by exactly the reverse of the sonar's motion. Each pair of nearby frames is registered (the rotation
and shift that best lay one frame's peak outline on the other's), which gives the rotation and shift of the sonar
between the two frames, on the sonar's clock. The ADCP measures the same rotation on its own clock with its gyroscope.
The time shift (offset) that makes the two agree best is the offset between the clocks.

Steps:
    1. Peaks: frame, beam, and range of each point in the CSV (never its x_utm/y_utm/z, which were placed with the
       ADCP's orientation and would make the test circular), and the beam angles from the ARIS file
    2. Frames: only frames with at least --min-peaks peaks spread over at least --min-span degrees of beam angle are used
    3. Outlines: each frame's peaks are placed in the plane of the fan (along = range * cos(angle), along the center
       beam, ADCP z; across = range * sin(angle), ADCP x), ordered by beam, and joined into an outline, split wherever
       more than --outline-max-gap beams in a row have no peak or the range jumps more than --outline-max-jump
    4. Pairs: each frame with the next used frame, if no more than --max-pair-dt seconds apart
    5. Registration: the rotation and shift that lay each frame's peaks closest to the earlier frame's outline
       (point-to-line ICP with robust weights), started from the best of a coarse set of rotations, with the uncertainty
       of each from the fit. Peaks beyond either end of the outline, or more than --max-match-dist from it, are left out
    6. Quality: pairs with too few matched peaks, a large leftover distance, or an implausible rotation are dropped
    7. ARIS motion: the rotation and shift of each pair, over its interval on the sonar's clock
    8. ADCP motion: the gyroscope rates added up into a running angle, so the rotation over any interval is the change
       in it
    9. Offset: for each trial offset, the ARIS rotation is fit with the gyroscope rotation over the same interval shifted
       by the offset (rotation = s * gyro_y rotation + b * dt, weighted by each pair's uncertainty), and the offset with
       the smallest weighted squared misfit is the best. The pairs that fit poorly at the best offset are then
       down-weighted and the search is repeated.

The offset applied to the copy of the point cloud is the one from rotation, unless --offset is given. Every point is
placed again exactly as aris_point_cloud.py placed it, but with the dragon's position, orientation, and gyroscope
rates taken at the frame's time plus the offset. The time column stays the frame's time on the sonar's clock.

Confidence columns added to each point:
    clock_offset: the offset applied (s)
    motion_misfit: the rotation (deg) of the point's frame that the sonar saw but the gyroscope doesn't explain, the mean
        over the pairs the frame is in, NaN for frames that weren't registered. It includes registration noise (about 0.15 deg)
    motion_misfit_m: the motion misfit as a distance (m) at the point's range
    motion_weight: 1 if the frame fit the offset search normally, lower if it was down-weighted as a poor fit
    footprint_vertical: half the beam's vertical width (m) at the point's range. The point is placed at the middle of the
        beam, but the echo could be from anywhere this far either side of the fan
    footprint_horizontal: half the beam's horizontal width (m) at the point's range, across the fan
    position_error: the combined error (m), the root sum of squares of motion_misfit_m and each footprint
        divided by sqrt(3) (the spread of an echo equally likely from anywhere across the beam), NaN if any part is NaN.
        Errors shared by whole stretches of the cloud (compass deviation, declination, GPS, the ADCP-ARIS lever arm) are
        not included, so it is a lower bound

Signs, under the code's assumptions (fan in the ADCP's x-z plane, beams as in get_beam_direction):
    s near +1: the beam sign and spacing are right. s near -1: the image is mirrored

A positive offset means the ADCP's clock reads later than the sonar's: something seen by the sonar at time t is
recorded by the ADCP at t + offset.

Outputs:
    point_cloud_corrected.csv: the point cloud, with the columns of point_cloud.csv, placed with the offset, and the confidence columns
    clock_offset.png: the misfit against offset, ARIS against gyroscope rotation at the best offset, and both over time

Arguments:
    <nc_file>: input NetCDF file with dragon aris3000 data, for the frame times and beam angles
    <csv_file>: point_cloud.csv from aris_point_cloud.py
    <adcp_file>: processed ADCP NetCDF file (*_sig500.nc), with gyro_xyz and heading/pitch/roll_angle
    <dragon_file>: dragon NetCDF file (dragon_*.nc), with adcp_location
    <output_dir>: directory to which the outputs will be written
    --min-peaks: fewest peaks a frame needs to be registered
    --min-span: smallest spread of beam angle (degrees) a frame's peaks need to be registered
    --outline-max-gap: most beams in a row without a peak that an outline can span before it is split
    --outline-max-jump: largest range difference (m) between consecutive peaks before an outline is split
    --max-pair-dt: most time (s) between two frames for them to be registered as a pair
    --max-match-dist: farthest (m) a peak can be from the other frame's outline to count in the registration
    --max-angle: largest rotation (degrees) the coarse search tries in either direction
    --min-matched: smallest fraction of a frame's peaks that must match the other frame's outline for the pair to be used
    --max-residual: largest leftover distance (m, root mean square) after registration for the pair to be used
    --max-rate: fastest rotation (deg/s) a pair can show to be used
    --min-offset/--max-offset/--offset-step: trial offsets (s) searched
    --offset: apply this offset (s) instead of the one found, the search still runs for the summary and the plot

Usage:
    python tools/aris_clock_offset.py <nc_file> <csv_file> <adcp_file> <dragon_file> <output_dir>
    python tools/aris_clock_offset.py <nc_file> <csv_file> <adcp_file> <dragon_file> <output_dir> --min-offset -3 --max-offset 3
    python tools/aris_clock_offset.py <nc_file> <csv_file> <adcp_file> <dragon_file> <output_dir> --offset 0.42
"""

# ===== Dependencies =====
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg') # No window is opened, images are only saved
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree
from dragon_processing.aris3000 import get_beam_direction, interp_value_onto_frames
from dragon_processing.utilities import utm_to_lat_lon
# ========================

# ===== Helper Functions =====
def seconds_since(times, epoch):
    # Get the time of each datetime64 in seconds since epoch

    return (np.asarray(times, dtype='datetime64[ns]') - epoch) / np.timedelta64(1, 's')


def rotate(points, angle):
    # Rotate 2D points (along, across) counterclockwise by angle (radians)

    c, s = np.cos(angle), np.sin(angle) # Get components of given angle
    return np.column_stack([c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]]) # Angle addition identity to transform each point by given angle


def frame_outline(beams, ranges, beam_angle, degrees, max_gap, max_jump):
    # Get a frame's peaks in the plane of the fan, ordered by beam, and whether each peak is joined to the next one in the outline

    angle = beam_angle[beams - 1] * (np.pi / 180 if degrees else 1) # Beam angle of each peak (radians), beams are numbered from 1
    points = np.column_stack([ranges * np.cos(angle), ranges * np.sin(angle)]) # Along the center beam (ADCP z) and across the fan (ADCP x)
    joined = (np.diff(beams) - 1 <= max_gap) & (np.abs(np.diff(ranges)) <= max_jump) # Split wherever too many beams in a row have no peak or the range jumps
    return points, joined


class Outline:
    # A frame's outline, the line through its peaks in beam order, for finding the nearest point on it to other points

    def __init__(self, points, joined):
        self.points = points
        self.tree = cKDTree(points) # For finding the nearest peak: k-d tree splits a set of points into regions so nearest point can be found without checking every point
        self.has_next = np.append(joined, False) # Whether each peak is joined to the next
        self.has_prev = np.insert(joined, 0, False) # Whether each peak is joined to the one before

    def match(self, query):
        # For each query point, get the nearest point on the outline (foot) using k-d tree, the direction to measure the distance along (normal), the distance, and whether it lies beyond an end of the outline (doesn't overlap it)

        # Get nearest peak from k-d tree and initialize holder variables / lists / arrays
        _, j = self.tree.query(query) # Nearest peak of the outline from k-d tree
        n = len(query) # Number of peak points in later frame
        best = np.full(n, np.inf) # Initialize list to hold distances to the nearest outline piece
        foot = self.points[j].copy() # Nearest point on the outline, the nearest peak until a piece is closer
        normal = np.zeros((n, 2)) # Create an empty table to hold each moved peak's normal
        beyond = ~(self.has_prev[j] | self.has_next[j]) # Flag peaks from later frame whose nearest outline peak is isolated to be left out of the matching process
        interior = np.zeros(n, dtype=bool) # Whether the nearest point in later frame is inside a piece (two connected peaks in the earlier frame)

        # Loop to find nearest piece
        for has, a_index, b_index, a_is_j in ((self.has_prev[j], j - 1, j, False), (self.has_next[j], j, j + 1, True)): # Run loop twice for the pieces before and after the nearest peak
            idx = np.flatnonzero(has) # Marks whether nearest outline peak have a piece on this pass's side
            if idx.size == 0: # Skip if it does not
                continue

            # Get the peaks at the piece's start and end
            a = self.points[a_index[idx]] # Start peak
            b = self.points[b_index[idx]] # End peak
            d = b - a # Direction and length of the piece
            length2 = (d ** 2).sum(axis=1) # Length squared
            s = ((query[idx] - a) * d).sum(axis=1) / length2 # Orthogonal projection onto an infinite line continuation of the piece to get position of the nearest point (numerator is dot product, denominator is the length squared)
            clamped = np.clip(s, 0, 1) # Clamp the point to stay within the piece, as opposed to an infinite line
            f = a + clamped[:, np.newaxis] * d # The foot, or the nearest point on the piece
            dist = np.linalg.norm(query[idx] - f, axis=1) # Distance from query point to foot on piece 
            closer = dist < best[idx] # Compare distance to current piece from current peak to best found so far across both iterations
            k = idx[closer] # Create a mask with peaks to be updated marked True 
            best[k] = dist[closer] # For all peaks to be updated because a closer piece was found, store closest distance
            foot[k] = f[closer] # For all peaks to be updated, store ratio of foot position along piece
            inside = (s[closer] > 0) & (s[closer] < 1) # Mark true when a foot lands within the extents of a piece
            interior[k] = inside # Mark all peaks that are within the extent of the piece
            perpendicular = np.column_stack([-d[closer, 1], d[closer, 0]]) / np.sqrt(length2[closer])[:, np.newaxis] # Rotate vector of the closest piece by 90 degrees to get normal as a unit vector
            normal[k] = perpendicular # Store the perpendicular unit vector for each peak to be updated
            at_j = ~inside & (s[closer] <= 0 if a_is_j else s[closer] >= 1) # Flag if nearest point is the nearest peak itself, past the end of this piece
            open_side = ~self.has_prev[j[k]] if a_is_j else ~self.has_next[j[k]] # Flag if no piece continues the outline on that side 
            beyond[k] = at_j & open_side # Mask marks True if point is beyond an end of the outline (it's past the end of the piece, and no piece is present past that same end)

        # Get distance for query points whose peaks were not part of an outline (which were handled in the for loop)
        isolated = ~np.isfinite(best) # Nearest peak was not part of an outline
        best[isolated] = np.linalg.norm(query[isolated] - foot[isolated], axis=1) # Get the distance from the query point to the nearest peak for isolated peak

        # Check whether a query point marked non-interior is actually a corner point, which lies outside the extent of two pieces that meet at an angle, but is within the outline (these points are valid for matching)
        corner = ~interior # Get every query point marked as non-interior
        offset = query[corner] - foot[corner] # Vector from foot to query point
        length = np.linalg.norm(offset, axis=1) # Get distance of vector from foot to query point
        ok = length > 1e-9 # Marks whether foot to query vector is long enough to have a direction, avoids dividing by zero
        normal_corner = np.zeros_like(offset) # Initialize a list to hold normalized corner distances
        normal_corner[ok] = offset[ok] / length[ok, np.newaxis] # Normalize to get direction as unit vector
        normal[corner] = normal_corner # Store normalized unit vector of corner query points
        signed = ((query - foot) * normal).sum(axis=1) # Signed distance positive or negative based on whether or not the query point is on the same side the normal points toward
        return foot, normal, signed, best, beyond


def huber_weights(residuals, k=1.345):
    # Get weights that discount large residuals, scaled by the median absolute deviation

    scale = max(1.4826 * np.median(np.abs(residuals)), 1e-3)
    ratio = np.abs(residuals) / (k * scale)
    return np.where(ratio <= 1, 1.0, 1.0 / np.maximum(ratio, 1e-12))


def coarse_start(outline, points, max_angle, angle_step, cutoff):
    # Get the rotation (radians) and shift from a coarse set of rotations, each with its best shift, that lays the points closest to the outline

    best = (np.inf, 0.0, np.zeros(2))
    for angle in np.deg2rad(np.arange(-max_angle, max_angle + angle_step / 2, angle_step)): # For each trial rotation...
        rotated = rotate(points, angle) # Find the rotated points
        shift = np.zeros(2) # Reset shift
        for _ in range(3): # Run three times (Guass-Newton Iteration)
            _, normal, signed, dist, beyond = outline.match(rotated + shift) # Find nearest peak on previous frame's outline
            use = ~beyond & (dist <= cutoff) # Only use peaks overlapping outline and within cutoff
            if use.sum() < 3: # Minimum number needed to solve for both unknowns (along and across)
                break

            J = normal[use] # Build the Jacobian holding the normals for all valid matching points
            w = huber_weights(signed[use]) # Down-weight outliers using Huber Weights
            step, *_ = np.linalg.lstsq(J * np.sqrt(w)[:, np.newaxis], -signed[use] * np.sqrt(w), rcond=None) # Calculate the shift that minimizes the error using least squares
            shift = shift + step # Add step to shift for next iteration
        _, _, _, dist, beyond = outline.match(rotated + shift) # Get distances and points beyond the outline given the shift which minimizes the error
        score = np.where(beyond, cutoff, np.minimum(dist, cutoff)).mean() # Replace points beyond the outline with the cap penalty, 
        
        # Store the angle with the best score
        if score < best[0]: # If the score is lower than the best so far...
            best = (score, angle, shift) # Replace with the lower score

    # Return the angle and shift of the angle with the lowest score
    return best[1], best[2]

def register(outline, points, max_angle, max_match_dist, n_iter=30):
    # Get the rotation and shift that lay points (a later frame) closest to the outline (an earlier frame), so
    # earlier = rotate(later, angle) + shift. Returns the rotation (degrees), shift (m), their covariance, the number
    # and fraction of peaks matched, and the root mean square leftover distance (m)

    angle, shift = coarse_start(outline, points, max_angle, 0.5, 3 * max_match_dist) # Begin with a coarse registration, iterating through rotations (5 degree steps), finding a best fit shift for each, and giving the angle and shift which minimizes the error between the peaks of the later frame and the closest point on the outline of the earlier frame

    # Point-to-line matching and best-fit using Huber Weights
    converged = False # Initialize flag to mark point convergence
    for iteration in range(n_iter): 
        cutoff = 3 * max_match_dist if iteration < 5 else max_match_dist # Set the cutoff distance wider first, so the fit can pull in
        moved = rotate(points, angle) + shift # Apply rotation and shift from coarse start
        _, normal, signed, dist, beyond = outline.match(moved) # Point-to-line matching
        use = ~beyond & (dist <= cutoff) # Only use peaks overlapping outline and within cutoff
        if use.sum() < 6: # Minimum number of points needed to confidently measure scatter, estimate uncertainty, and apply Huber weights
            return None
        perpendicular = np.column_stack([-moved[use, 1], moved[use, 0]]) # Change of each point per radian of rotation along a line tangent to the circle about the sonar which has a radius that is the range of the peak
        J = np.column_stack([(normal[use] * perpendicular).sum(axis=1), normal[use]]) # Build the Jacobian matrix
        w = huber_weights(signed[use]) # Down-weight outliers using Huber weights
        JW = J * w[:, np.newaxis] # Apply weights to each row of the the Jacobian
        step = np.linalg.solve(JW.T @ J + 1e-12 * np.eye(3), -JW.T @ signed[use]) # Solve for both angle and shift that minimize the residual
        angle += step[0] # Add to angle
        shift = rotate(shift[np.newaxis], step[0])[0] + step[1:] # Compose the small rotation and shift with the current ones
        
        # Exit if points converge because step solved for rotation less than 0.00006 degrees, shift less than 1 micrometer (only after 5 iterations at least have occurred)
        if iteration >= 5 and abs(step[0]) < 1e-6 and np.abs(step[1:]).max() < 1e-6:
            converged = True
            break

    # Final match, uncertainty, and quality
    moved = rotate(points, angle) + shift # Apply best fit rotation and shift from previous step
    _, normal, signed, dist, beyond = outline.match(moved) # Final point-to-line match
    use = ~beyond & (dist <= max_match_dist) # Only use peaks overlapping outline and within cutoff
    n_matched = int(use.sum()) # Number of peaks used in matching
    if n_matched < 6: # Check if enough peaks are used to trust the fit, or else drop the pair
        return None
    
    perpendicular = np.column_stack([-moved[use, 1], moved[use, 0]]) # Change of each point by radian of rotation
    J = np.column_stack([(normal[use] * perpendicular).sum(axis=1), normal[use]]) # Build the Jacobian matrix
    w = huber_weights(signed[use]) # Down-weight outliers using Huber weights
    variance = (w * signed[use] ** 2).sum() / max(n_matched - 3, 1) # Calculate how much scatter is left, weighted 
    covariance = variance * np.linalg.pinv((J * w[:, np.newaxis]).T @ J)
    scale = np.array([180 / np.pi, 1, 1]) # Rotation in degrees
    covariance = covariance * np.outer(scale, scale)
    return {
        'theta': np.rad2deg(angle),
        'shift': shift,
        'covariance': covariance,
        'n_matched': n_matched,
        'matched_fraction': n_matched / len(points),
        'rms': float(np.sqrt((signed[use] ** 2).mean())),
        'converged': converged,
    }


def running_integral(seconds, rate, max_gap):
    # Get the running total of a rate over time (trapezoid rule) and the run of samples (no gap over max_gap seconds) each sample is in

    increments = 0.5 * (rate[1:] + rate[:-1]) * np.diff(seconds)
    total = np.concatenate([[0.0], np.cumsum(increments)])
    run = np.concatenate([[0], np.cumsum(np.diff(seconds) > max_gap)]) # Intervals across a gap are not used, so its increment doesn't matter
    return total, run


def interval_change(seconds, total, run, start, end):
    # Get the change of a running total over each interval [start, end], NaN for intervals outside the record or across a gap

    change = np.interp(end, seconds, total) - np.interp(start, seconds, total)
    first = np.searchsorted(seconds, start, side='right') - 1 # Sample at or before the start
    last = np.searchsorted(seconds, end, side='left') # Sample at or after the end
    inside = (first >= 0) & (last < seconds.size)
    same_run = np.zeros(start.shape, dtype=bool)
    same_run[inside] = run[first[inside]] == run[last[inside]]
    return np.where(same_run, change, np.nan)


def fit_rotation(theta, weights, columns):
    # Weighted least squares fit of the ARIS rotation by the given columns. Returns the coefficients, their covariance, the weighted misfit, and the residuals

    A = np.column_stack(columns)
    sw = np.sqrt(weights)
    coef, *_ = np.linalg.lstsq(A * sw[:, np.newaxis], theta * sw, rcond=None)
    residuals = theta - A @ coef
    chi2 = float((weights * residuals ** 2).sum())
    dof = max(len(theta) - A.shape[1], 1)
    covariance = chi2 / dof * np.linalg.pinv((A * weights[:, np.newaxis]).T @ A)
    return coef, covariance, chi2, residuals


def best_offset(offsets, chi2):
    # Get the offset at the smallest misfit, refined by a parabola through it and its neighbors, and the parabola's curvature

    i = int(np.nanargmin(chi2))
    lo, hi = max(i - 2, 0), min(i + 3, offsets.size)
    if hi - lo < 3 or i in (0, offsets.size - 1): # At the end of the search, no refinement
        return float(offsets[i]), np.nan, True
    a, b, _ = np.polyfit(offsets[lo:hi], chi2[lo:hi], 2)
    if a <= 0:
        return float(offsets[i]), np.nan, False
    return float(np.clip(-b / (2 * a), offsets[lo], offsets[hi - 1])), float(a), False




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


def place_points(cloud, offset, frame_times, adcp, gyro_times, gyro, position_times, location, beam_angle, degrees):
    # Place every point of the point cloud as aris_point_cloud.py does, with the dragon's position, orientation, and gyroscope rates taken at frame time + offset
    # Returns the points (NaN where the frame has no position or orientation at that time) and the orientation and gyroscope rates of every frame

    # Apply clock offset and re-interpolate heading, position, and gyro rates to ARIS grid
    shifted = frame_times + np.timedelta64(int(round(offset * 1e9)), 'ns') # Apply offset to every frame's time
    orientation_times = adcp.heading_angle[adcp.heading_angle.dims[0]].values
    heading = interp_value_onto_frames(shifted, orientation_times, adcp.heading_angle.values, 1.0, orientation=True) % 360
    pitch = interp_value_onto_frames(shifted, orientation_times, adcp.pitch_angle.values, 1.0)
    roll = interp_value_onto_frames(shifted, orientation_times, adcp.roll_angle.values, 1.0, orientation=True)
    gyro_frames = np.column_stack([interp_value_onto_frames(shifted, gyro_times, gyro[:, k], 1.0) for k in range(3)])
    position = np.column_stack([interp_value_onto_frames(shifted, position_times, location[:, k], 2.0) for k in range(3)])

    # Place every point of the cloud again in Earth coordinates
    frames = cloud.frame.values
    placed = np.isfinite(position[frames]).all(axis=1) & np.isfinite(heading[frames]) & np.isfinite(pitch[frames]) & np.isfinite(roll[frames])
    xyz = np.full((len(cloud), 3), np.nan)
    placed_rows = np.flatnonzero(placed)
    for frame, index in cloud.iloc[placed_rows].groupby('frame').indices.items(): # For each frame, its points...
        rows = placed_rows[index]
        directions = get_beam_direction(beam_angle[cloud.beam.values[rows] - 1], heading[frame], roll[frame], pitch[frame], degrees=degrees, orientation='up')
        xyz[rows] = position[frame] + cloud.range.values[rows, np.newaxis] * directions
    return xyz, (heading, pitch, roll), gyro_frames

# ============================

# ===== Main Runtime Loop =====
def main():

    # ----- Initialization -----

    # Arguments
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('nc_file', type=Path)
    parser.add_argument('csv_file', type=Path)
    parser.add_argument('adcp_file', type=Path)
    parser.add_argument('dragon_file', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--min-peaks', type=int, default=30, help='Fewest peaks a frame needs to be registered (default: 30)')
    parser.add_argument('--min-span', type=float, default=10.0, help="Smallest spread of beam angle (degrees) a frame's peaks need to be registered (default: 10)")
    parser.add_argument('--outline-max-gap', type=int, default=3, help='Most beams in a row without a peak that an outline can span before it is split (default: 3)')
    parser.add_argument('--outline-max-jump', type=float, default=0.3, help='Largest range difference (m) between consecutive peaks before an outline is split (default: 0.3)')
    parser.add_argument('--max-pair-dt', type=float, default=1.0, help='Most time (s) between two frames for them to be registered as a pair (default: 1)')
    parser.add_argument('--max-match-dist', type=float, default=0.3, help="Farthest (m) a peak can be from the other frame's outline to count in the registration (default: 0.3)")
    parser.add_argument('--max-angle', type=float, default=6.0, help='Largest rotation (degrees) the coarse search tries in either direction (default: 6)')
    parser.add_argument('--min-matched', type=float, default=0.5, help="Smallest fraction of a frame's peaks that must match the other frame's outline for the pair to be used (default: 0.5)")
    parser.add_argument('--max-residual', type=float, default=0.1, help='Largest leftover distance (m, root mean square) after registration for the pair to be used (default: 0.1)')
    parser.add_argument('--max-rate', type=float, default=30.0, help='Fastest rotation (deg/s) a pair can show to be used (default: 30)')
    parser.add_argument('--min-offset', type=float, default=-2.0, help='Smallest trial offset (s) (default: -2)')
    parser.add_argument('--max-offset', type=float, default=2.0, help='Largest trial offset (s) (default: 2)')
    parser.add_argument('--offset-step', type=float, default=0.02, help='Step between trial offsets (s) (default: 0.02)')
    parser.add_argument('--offset', type=float, help='Apply this offset (s) instead of the one found, the search still runs for the summary and the plot')
    args = parser.parse_args()
    if args.min_peaks < 6:
        parser.error('--min-peaks must be at least 6')
    if args.outline_max_gap < 0:
        parser.error('--outline-max-gap must be 0 or more')
    for name in ('min_span', 'outline_max_jump', 'max_pair_dt', 'max_match_dist', 'max_angle', 'max_residual', 'max_rate', 'offset_step'):
        if getattr(args, name) <= 0:
            parser.error(f'--{name.replace("_", "-")} must be greater than 0')
    if not 0 < args.min_matched <= 1:
        parser.error('--min-matched must be between 0 and 1')
    if args.min_offset >= args.max_offset:
        parser.error('--min-offset must be less than --max-offset')

    args.output_dir.mkdir(parents=True, exist_ok=True) # Create the output directory if needed

    # Load data
    ds = xr.open_dataset(args.nc_file) # ARIS NetCDF
    adcp = xr.open_dataset(args.adcp_file) # ADCP NetCDF
    dragon = xr.open_dataset(args.dragon_file) # Dragon NetCDF
    cloud = pd.read_csv(args.csv_file) # Peak point cloud CSV

    # Check imported datasets for necessary variables
    for name in ('gyro_xyz', 'heading_angle', 'pitch_angle', 'roll_angle'): # ADCP NetCDF
        if name not in adcp:
            parser.error(f'{args.adcp_file.name} does not have {name}')
    if 'adcp_location' not in dragon: # Dragon NetCDF
        parser.error(f'{args.dragon_file.name} does not have adcp_location')
    if 'x_dragon' not in ds: # ARIS NetCDF
        parser.error(f'{args.nc_file.name} does not have x_dragon, process the deployment with GPS and bottom track first')

    # Get or calculate variables necessary for clock offset correction
    frame_times = ds.time.values # Time of every frame, on the sonar's clock
    epoch = frame_times[0] # Get time of first frame
    frame_seconds = seconds_since(frame_times, epoch) # Calculate time since start for each frame
    beam_angle = ds.beam_angle.values # Get beam angle from ARIS NetCDF
    degrees = ds.attrs['beam_angle_units'] == 'degrees' # Test that units are degrees
    gyro_times = adcp.gyro_xyz[adcp.gyro_xyz.dims[0]].values # Get ADCP gyroscope time stamps
    gyro_seconds = seconds_since(gyro_times, epoch) # Calculate time since first sonar frame
    gyro = adcp.gyro_xyz.values.astype('f8') # Gyroscope rates (deg/s) about the ADCP's x, y, z axes
    location = dragon.adcp_location.values # Get UTM x, y, z of the ADCP, relative to x0 and y0
    valid = np.isfinite(location).all(axis=1) # Mark valid those entires with location
    position_times, location = dragon.time.values[valid].astype('datetime64[ns]'), location[valid] # Assign two arrays, one with valid timestamps, and the matching valid locations

    # ----- Grouping -----

    # For appropriate frames which meet criterion, group adjacent points which meet max_gap and max_jump thresholds into outlines for feature matching
    outlines = {} # Initialize outline array
    for frame, peaks in cloud.groupby('frame'): # For each frame in the point cloud...
        beams = peaks.beam.values.astype(int) # Get beam number for each peak
        angles = beam_angle[beams - 1] * (1 if degrees else 180 / np.pi) # Get beam angles
        if beams.size < args.min_peaks or np.ptp(angles) < args.min_span: # If too few peaks, or too short an arc...
            continue # Skip frame
        points, joined = frame_outline(beams, peaks.range.values, beam_angle, degrees, args.outline_max_gap, args.outline_max_jump) # Create outlines from adjacent points that meet the max_gap and max_jump conditions
        outlines[frame] = Outline(points, joined) # Store points and groupings of points in an Outline class object
    kept = np.array(sorted(outlines)) # Store only frames that have passed tests to be kepts
    print(f'{kept.size} of {cloud.frame.nunique()} frames have at least {args.min_peaks} peaks over {args.min_span} degrees')

    # Pairs each frame with the next kept frame
    pairs = [] # Initialize pairs list
    for a, b in zip(kept[:-1], kept[1:]): # For each frame and the next kept frame...
        if frame_seconds[b] - frame_seconds[a] <= args.max_pair_dt: # Check the difference in time between them
            pairs.append((a, b)) # Store pair
    print(f'Registering {len(pairs)} pairs')

    # ----- Registration -----

    # Perform pair registration and check quality
    rows = [] # Initialize row to collect dictionaries of registered pairs
    for n, (a, b) in enumerate(pairs): # For each pair...

        # Print to console each time a batch of 500 pairs is processed
        if n % 500 == 0: 
            print(f'Pair {n}/{len(pairs)}')

        # Run registration process on the frame pair
        result = register(outlines[a], outlines[b].points, args.max_angle, args.max_match_dist)

        # Row keys
        row = {'frame_a': a, 'frame_b': b, 'dt': frame_seconds[b] - frame_seconds[a]}

        # If fewer than 6 matched peaks, mark as too few matches
        if result is None:
            row['reason'] = 'too few matches'
            rows.append(row)
            continue

        # Get covriance 
        cov = result['covariance']

        # Populate row with best fit rotation and shift, uncertainty of each rotational and translational component, covariance between two shift errors, ratio of matched peaks to total peaks, and root-mean-square leftover distance after the fit
        row.update({
            'theta': result['theta'], 
            'shift_along': result['shift'][0],
            'shift_across': result['shift'][1],
            'sigma_theta': np.sqrt(cov[0, 0]),
            'sigma_along': np.sqrt(cov[1, 1]),
            'sigma_across': np.sqrt(cov[2, 2]),
            'cov_along_across': cov[1, 2],
            'matched_fraction': result['matched_fraction'],
            'rms': result['rms'],
        })

        # Apply conditions for pairs to pass
        if result['matched_fraction'] < args.min_matched: # Too few matches
            row['reason'] = 'few matched'
        elif result['rms'] > args.max_residual: # Too large a leftover distance after fit
            row['reason'] = 'large residual' 
        elif abs(result['theta']) / row['dt'] > args.max_rate: # Rate of rotation exceeds max_rate
            row['reason'] = 'implausible rotation'
        elif not np.isfinite(cov).all() or cov[0, 0] <= 0: # Uncertainty could not be computed
            row['reason'] = 'no uncertainty'
        else:
            row['reason'] = ''
        rows.append(row)

    # Build table of passed pairs
    table = pd.DataFrame(rows)
    table['passed'] = table.reason == ''
    single = table[table.passed].reset_index(drop=True)
    print(f'{len(single)} of {len(table)} pairs passed: ' + ', '.join(f'{count} {reason}' for reason, count in table.reason.value_counts().items() if reason))
    if len(single) < 20:
        parser.exit(1, 'Fewer than 20 pairs passed, no offset found and no point cloud written\n')

    # ----- ARIS and ADCP Motion -----

    # Get change in time from earlier to later frame in pair
    start = frame_seconds[single.frame_a.values]
    end = frame_seconds[single.frame_b.values]
    dt = end - start

    # For ARIS, Weight pairs based on rotational uncertainty
    theta = single.theta.values
    sigma_floor = 0.02 # Put a floor on rotational uncertainty (degrees) a pair is given, so a few very sharp fits don't dominate
    weights = 1 / (single.sigma_theta.values ** 2 + sigma_floor ** 2) # Weight pairs by rotational uncertainty

    # Get gyroscope motion per offset
    offsets = np.arange(args.min_offset, args.max_offset + args.offset_step / 2, args.offset_step) # Build grid of clock offsets
    totals = [running_integral(gyro_seconds, gyro[:, k], max_gap=1.0) for k in range(3)] # Running angle (degrees) about each ADCP axis
    gyro_change = np.stack([[interval_change(gyro_seconds, total, run, start + tau, end + tau) for total, run in totals] for tau in offsets]) # At each offset, find the rotation
    u = np.isfinite(gyro_change).all(axis=(0, 1)) # Keep pairs with gyroscope over their interval at every trial offset, so every offset is fit with the same pairs

    # Too few gyroscope rate to pair matches to confidently find clock offset
    n_used = int(u.sum())
    if n_used < 20:
        parser.exit(1, 'Fewer than 20 pairs have gyroscope rates, no offset found and no point cloud written\n')

    # ----- Offset Search -----

    # For a given trial offset, calculate weighted misfit left after best fit of ARIS rotations to the gyroscope rotations
    def search(robust):
        chi2 = np.empty(offsets.size)
        for i in range(offsets.size):
            chi2[i] = fit_rotation(theta[u], weights[u] * robust, [gyro_change[i, 1, u], dt[u]])[2]
        return chi2

    # Find smallest misfit registration uncertainty as weight
    chi2_plain = search(np.ones(n_used)) # Calculate weighted misfit for all offsets that passed prior conditions weighted only by registration uncertainty
    tau_plain, _, _ = best_offset(offsets, chi2_plain) # Get offset with lowest misfit
    i_plain = int(np.argmin(np.abs(offsets - tau_plain))) # Index of grid offset closest to first-pass best offset
    _, _, _, residuals = fit_rotation(theta[u], weights[u], [gyro_change[i_plain, 1, u], dt[u]]) # Weighted least-squares fit
    robust = huber_weights(residuals * np.sqrt(weights[u])) # Down-weight pairs that fit poorly at the first best offset for robust pass

    # Find smallest misfit using robust Huber weights
    chi2_rotation = search(robust) # Search with uncertainty * Huber weight
    tau_rotation, _, at_edge = best_offset(offsets, chi2_rotation) # Get offset with lowest misfit

    # Get midpoint time of each pair, for the plot
    middle_seconds = (start[u] + end[u]) / 2 

    # Fit ARIS rotations to AHRS at offset
    applied = tau_rotation if args.offset is None else args.offset # Offset found by robust rotation or given by --offset argument
    best_change = np.stack([interval_change(gyro_seconds, total, run, start[u] + applied, end[u] + applied) for total, run in totals]) # (axes, pairs)
    fit_ok = np.isfinite(best_change).all(axis=0) # A given offset outside the search can leave pairs without gyroscope
    coef_a, _, _, _ = fit_rotation(theta[u][fit_ok], (weights[u] * robust)[fit_ok], [best_change[1, fit_ok], dt[u][fit_ok]])
    misfit_pairs = theta[u] - (coef_a[0] * best_change[1] + coef_a[1] * dt[u]) # Rotation the sonar saw that the gyroscope doesn't explain (degrees), for each pair

    # Motion misfit of each frame: the mean misfit of the pairs it is in, and the smallest robust weight of those pairs
    by_frame = pd.DataFrame({
        'frame': np.concatenate([single.frame_a.values[u], single.frame_b.values[u]]),
        'misfit': np.abs(np.tile(misfit_pairs, 2)),
        'weight': np.tile(robust, 2),
    }).groupby('frame').agg(misfit=('misfit', 'mean'), weight=('weight', 'min'))

    # Apply the clock offset, re-interpolate, and re-place points
    xyz, (heading, pitch, roll), gyro_frames = place_points(cloud, applied, frame_times, adcp, gyro_times, gyro, position_times, location, beam_angle, degrees)
    rates = np.column_stack([rotation_rate(frame_times, angle, max_gap=1.0) for angle in (heading, pitch, roll)]) # Get new rates

    # ----- Compile Corrected Point Cloud CSV -----

    placed = np.isfinite(xyz).all(axis=1)
    corrected = cloud[placed].copy()
    xyz = xyz[placed]
    point_frames = corrected.frame.values
    point_range = corrected.range.values
    projection = ds.x_dragon.attrs # UTM zone and origin recorded with the dragon's position
    x0, y0, epsg = float(projection['x0']), float(projection['y0']), int(projection['epsg'])
    latitude, longitude = utm_to_lat_lon(xyz[:, 0], xyz[:, 1], epsg, x0=x0, y0=y0)
    corrected['x_utm'] = (xyz[:, 0] + x0).round(3)
    corrected['y_utm'] = (xyz[:, 1] + y0).round(3)
    corrected['z'] = xyz[:, 2].round(3)
    corrected['latitude'] = latitude.round(8)
    corrected['longitude'] = longitude.round(8)
    for k, name in enumerate(('heading_rate', 'pitch_rate', 'roll_rate')):
        if name in corrected:
            corrected[name] = rates[point_frames, k].round(3)
    for k, axis in enumerate('xyz'):
        if f'gyro_{axis}' in corrected:
            corrected[f'gyro_{axis}'] = gyro_frames[point_frames, k].round(3)

    # Confidence of each point
    misfit = by_frame.misfit.reindex(point_frames).values # NaN for frames that weren't registered
    misfit_m = np.deg2rad(misfit) * point_range
    footprint_vertical = point_range * np.tan(np.deg2rad(float(ds.attrs['beam_width_vertical']) / 2))
    footprint_horizontal = point_range * np.tan(np.deg2rad(float(ds.attrs['beam_width_horizontal']) / 2))
    corrected['clock_offset'] = round(applied, 4) # Offset applied (s), ADCP time = sonar time + offset
    corrected['motion_misfit'] = misfit.round(3) # Rotation (deg) of the frame the sonar saw that the gyroscope doesn't explain, includes registration noise, NaN if the frame wasn't registered
    corrected['motion_misfit_m'] = misfit_m.round(3) # The motion misfit as a distance (m) at the point's range
    corrected['motion_weight'] = by_frame.weight.reindex(point_frames).values.round(3) # 1 if the frame fit the offset search normally, lower if it was down-weighted as a poor fit
    corrected['footprint_vertical'] = footprint_vertical.round(3) # Half the beam's vertical width (m) at the point's range, the echo could be from anywhere this far either side of the fan
    corrected['footprint_horizontal'] = footprint_horizontal.round(3) # Half the beam's horizontal width (m) at the point's range, across the fan
    corrected['position_error'] = np.sqrt(misfit_m ** 2 +(footprint_vertical ** 2 + footprint_horizontal ** 2) / 3).round(3) # Combined (m), footprints as the spread of an even spread across the beam (half width / sqrt(3)), NaN if any part is
    corrected.to_csv(args.output_dir / 'point_cloud_corrected.csv', index=False)

    # ---- Summary -----

    lines = [
        '',
        f'Frames registered: {kept.size}, pairs passed: {len(single)}, used in offset search: {n_used}',
        f'Clock offset: {tau_rotation:+.3f} s' + (' (at the end of the search, widen --min-offset/--max-offset)' if at_edge else ''),
        f'Corrected point cloud: offset {applied:+.3f} s applied, {placed.sum()} of {len(cloud)} points placed',
    ]
    if coef_a[0] < 0:
        lines.append('Warning: s is negative, the image looks mirrored. Check the beam sign in get_beam_direction')
    print('\n'.join(lines))

    # ----- Plots -----

    fig, axes = plt.subplots(3, 1, figsize=(11, 12))
    ax = axes[0]
    ax.plot(offsets, (chi2_rotation - np.nanmin(chi2_rotation)) / np.nanmin(chi2_rotation), label='Rotation (AHRS Heading)')
    ax.axvline(tau_rotation, color='k', ls='--', lw=0.8)
    ax.annotate(f'Best {tau_rotation:+.3f} s', xy=(tau_rotation, 0.95), xycoords=('data', 'axes fraction'), xytext=(4, 0), textcoords='offset points', ha='left', va='top') # Label beside the line, near the top of the plot
    if args.offset is not None:
        ax.axvline(applied, color='r', ls=':', lw=1, label=f'Applied {applied:+.3f} s')
    ax.set_xlabel('Offset (s), ADCP time = sonar time + offset')
    ax.set_ylabel('Misfit, relative to its minimum')
    ax.set_title('Offset Search: Weighted Misfit at Each Trial Offset')
    ax.legend()
    ax = axes[1]
    ax.scatter(best_change[1], theta[u], s=4, c=robust, cmap='viridis', vmin=0, vmax=1)
    limit = np.nanpercentile(np.abs(np.concatenate([best_change[1], theta[u]])), 99.5)
    ax.plot([-limit, limit], [coef_a[0] * -limit, coef_a[0] * limit], 'r-', lw=1, label=f'Fitted Slope, s = {coef_a[0]:+.3f}')
    ax.set_xlabel(f'AHRS Heading rotation over the pair at {applied:+.3f} s (°)')
    ax.set_ylabel('ARIS Rotation, colored by robust weight')
    ax.set_title(f'Fit at the Applied Offset: ARIS Rotation vs. AHRS Rotation for Each Pair ({applied:+.3f} s)')
    ax.legend()
    ax = axes[2]
    rate_aris = theta[u] / dt[u] # ARIS rotation rate of each pair (deg/s)
    ax.plot(middle_seconds, rate_aris, '.', ms=2, color='0.4', label='ARIS')

    # Curve through the ARIS rates: weighted moving average of the pairs within smooth_half_width seconds of each pair, weighted as in the offset search so outlying pairs count little
    smooth_half_width = 0.25 # Half the width (s) of the moving average window
    w_fit = weights[u] * robust
    lo = np.searchsorted(middle_seconds, middle_seconds - smooth_half_width, side='left') # First pair in each window
    hi = np.searchsorted(middle_seconds, middle_seconds + smooth_half_width, side='right') # One past the last pair in each window
    cum_wy = np.concatenate([[0.0], np.cumsum(w_fit * rate_aris)]) # Running sums, so each window's sum is a difference of two of them
    cum_w = np.concatenate([[0.0], np.cumsum(w_fit)])
    rate_aris_smooth = (cum_wy[hi] - cum_wy[lo]) / (cum_w[hi] - cum_w[lo])
    breaks = np.flatnonzero(np.diff(middle_seconds) > 1.0) + 1 # Break the curves across gaps of more than 1 s between pairs
    t_line = np.insert(middle_seconds, breaks, np.nan)
    ax.plot(t_line, np.insert(rate_aris_smooth, breaks, np.nan), lw=1, color='k', label=f'ARIS, {2 * smooth_half_width:.1f} s moving average')
    ax.plot(t_line, np.insert(coef_a[0] * best_change[1] / dt[u], breaks, np.nan), lw=0.8, label=f's * gyro_y, offset {applied:+.3f} s')
    ax.set_xlabel(f'Seconds since {str(epoch)[:19]} (sonar start frame)')
    ax.set_ylabel('Rotation rate (°/s)')
    ax.set_title(f'ARIS and AHRS Rotation Rates Over Time, Aligned by the Applied Offset ({applied:+.3f} s)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / 'clock_offset.png', dpi=130)
    plt.close(fig)
    print(f'Saved point_cloud_corrected.csv and clock_offset.png to {args.output_dir}')

# =============================

if __name__ == '__main__':
    main()
