"""Export ARIS frames from a combined *_aris.nc file as images (.png) with the sonar fan and its peaks on the left, and the point cloud with the platform's trajectory on the right.

The peaks drawn on the fan are the points of the CSV, so both panels show the same data with the filters already applied. The
trajectory is drawn over the point cloud, seen from the platform's side, with a marker at the platform's position for the frame shown
and an arrow along the center of the sonar fan, from the platform's heading, pitch, and roll.
If the CSV is clock offset corrected, the same offset is applied to the trajectory and orientation.

Arguments:
    <nc_file>: input NetCDF file with dragon aris3000 data, including dragon position
    <csv_file>: point cloud made from nc_file, point_cloud.csv (aris_point_cloud.py) or point_cloud_corrected.csv (aris_clock_offset.py)
    <output_dir>: directory to which rendered frames will be written
    --start/--end: start and end frames to export (default: first and last frame in the CSV)
    --azim/--elev: direction (degrees) the point cloud is viewed from (default: 35 degrees to the side of the platform, 15 degrees up)
    --light: shade the echo intensity colors of the point cloud by how directly its surface faces a light above and to the side of the platform
    --light-radius: distance (m) within which a point's neighbors set which way its surface faces, larger is smoother (default: 0.75)
    --gauges: add gauges of how fast the platform is turning and moving, the point cloud seen from above, and a line down the center of the point cloud
        Heading rate: deg/s the sonar is turning, + is clockwise seen from above. Tilt rate: deg/s the sonar is tipping, + is upward. A needle stops at the end of its dial if the rate is beyond it, the number below is always the rate
        East/North velocity: m/s the platform is moving east and north, not including depth. The dot is at the center when the platform is still
        The center line is vertical, at the median of the median easting and northing of each frame's points. From above, the dashed line is at its easting

Usage:
    python tools/aris_trajectory.py <nc_file> <csv_file> <output_dir>
    python tools/aris_trajectory.py <nc_file> <csv_file> <output_dir> --start 1000 --end 2000
    python tools/aris_trajectory.py <nc_file> <csv_file> <output_dir> --light --gauges
"""

# ===== Dependencies =====
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import xarray as xr
from dragon_processing.aris3000 import get_beam_direction, interp_value_onto_frames
from aris_point_cloud import rotation_rate
from aris_sonargram import fan_coordinates, read_frame # Also sets matplotlib to only save images
# ========================

# ===== Helper Functions =====
def light_surface(xyz, platform, light, radius):
    # Get the brightness (0 - 1) of each point, from the angle between the light and the normal of a plane fit to the points within radius

    sample = xyz[::4] # Every 4th point is plenty to fit a plane to, and much faster
    brightness = np.full(len(xyz), np.nan)
    for k, near in enumerate(cKDTree(sample).query_ball_point(xyz, radius)): # For each point, its neighbors...
        if len(near) < 6: # Too few to fit a plane to, leave it NaN
            continue
        offsets = sample[near] - sample[near].mean(axis=0)
        normal = np.linalg.eigh(offsets.T @ offsets)[1][:, 0] # Direction the neighbors vary in least
        if normal @ (platform[k] - xyz[k]) < 0: # The sonar saw the front of the surface, so the normal points to its side
            normal = -normal
        brightness[k] = max(normal @ light, 0) # 1 facing the light, 0 edge-on or facing away
    brightness[np.isnan(brightness)] = np.nanmedian(brightness)
    return 0.25 + 0.75 * np.clip(brightness / np.percentile(brightness, 95), 0, 1) # Brightest surfaces keep their full color, and some ambient light keeps the rest from going black

# ============================

# ===== Main Runtime Loop =====
def main():

    # Arguments
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('nc_file', type=Path)
    parser.add_argument('csv_file', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--start', type=int, help='First frame to export (default: first frame in the CSV)')
    parser.add_argument('--end', type=int, help='Last frame to export (default: last frame in the CSV)')
    parser.add_argument('--azim', type=float, help="Angle (degrees counterclockwise from east) the point cloud is viewed from (default: 35 degrees to the side of the platform)")
    parser.add_argument('--elev', type=float, default=15, help='Angle (degrees) above horizontal the point cloud is viewed from (default: 15)')
    parser.add_argument('--light', action='store_true', help='Shade the echo intensity colors of the point cloud with a light above and to the side of the platform')
    parser.add_argument('--light-radius', type=float, default=0.75, help="Distance (m) within which a point's neighbors set which way its surface faces, larger is smoother (default: 0.75)")
    parser.add_argument('--gauges', action='store_true', help="Add gauges of the platform's heading rate, tilt rate, and east/north velocity, a view of the point cloud from above, and a line down the center of the point cloud")
    args = parser.parse_args()
    if args.light_radius <= 0:
        parser.error('--light-radius must be greater than 0')

    # Load data
    ds = xr.open_dataset(args.nc_file)
    cloud = pd.read_csv(args.csv_file)
    times = ds.time.values
    beam_angle = ds.beam_angle.values
    first, last = cloud.frame.min(), cloud.frame.max() # Frames covered by the point cloud
    start = first if args.start is None else max(args.start, 0)
    end = last if args.end is None else min(args.end, times.size - 1)
    if start > end:
        parser.error(f'start frame ({start}) is after end frame ({end})')
    args.output_dir.mkdir(parents=True, exist_ok=True) # Create the output directory if needed

    # Position of the platform at every frame, at frame time + clock offset
    position = np.column_stack([ds[name].values for name in ('x_dragon', 'y_dragon', 'z_dragon')])
    seconds = (times - times[0]) / np.timedelta64(1, 's')
    offset = cloud.clock_offset.iloc[0] if 'clock_offset' in cloud else 0.0
    valid = np.isfinite(position).all(axis=1)
    shifted = np.column_stack([np.interp(seconds + offset, seconds[valid], position[valid, k]) for k in range(3)])
    shifted[~valid] = np.nan # Don't make up positions where there are none

    # Orientation of the platform at every frame, at the same times
    shifted_times = times + np.timedelta64(int(round(offset * 1e9)), 'ns')
    heading, pitch, roll = [interp_value_onto_frames(shifted_times, times, ds[name].values, 1.0, orientation=True) for name in ('heading', 'pitch', 'roll')]
    directions = np.full((times.size, 3), np.nan) # Center of the sonar fan in Earth coordinates, NaN without an orientation
    oriented = np.isfinite(heading) & np.isfinite(pitch) & np.isfinite(roll)
    for i in range(max(start - 1, 0), min(end + 2, times.size)): # One more frame on either side, for the rates
        if oriented[i]:
            directions[i] = get_beam_direction([0], heading[i], roll[i], pitch[i], degrees=True, orientation='up')[0]

    # Put the point cloud and trajectory on the same local origin
    xyz = cloud[['x_utm', 'y_utm', 'z']].values - [float(ds.x_dragon.attrs['x0']), float(ds.x_dragon.attrs['y0']), 0]
    origin = np.array([*np.nanmean(xyz[:, :2], axis=0), 0])
    xyz, shifted = xyz - origin, shifted - origin
    path = shifted[min(first, start):max(last, end) + 1]

    # Sonar fan, with one fixed extent covering every exported frame
    fig_width, fig_height = 20 if args.gauges else 14, 7.6 # Inches, the panels fill the bottom 7 and the title goes above them
    fig = plt.figure(figsize=(fig_width, fig_height), dpi=150)
    scale = np.array([14 / fig_width, 7 / fig_height, 14 / fig_width, 7 / fig_height]) # Keeps the panels the same size whatever the size of the figure
    ax = fig.add_axes(scale * [0.05, 0.08, 0.42, 0.82])
    r_max = ds.max_range.values[start:end + 1].max()
    half_angle = np.deg2rad(np.abs(beam_angle).max())
    ax.set(xlim=np.array([-1, 1]) * r_max * np.sin(half_angle), ylim=(ds.min_range.values[start:end + 1].min() * np.cos(half_angle), r_max),
           aspect='equal', xlabel='Across-beam Distance (m)', ylabel='Range from Sonar (m)')
    peaks, = ax.plot([], [], '.', color='red', markersize=4, animated=True)
    title = fig.text(0.5, 1 - 0.35 / fig_height, '', fontsize=20, fontweight='bold', ha='center', va='center', animated=True) # Frame, time, and depth, above all panels

    # Point cloud, with the trajectory always drawn in front
    ax3 = fig.add_axes(scale * [0.48, 0.07, 0.44, 0.88], projection='3d', computed_zorder=False)
    ax3.plot(*path.T, color='black', linewidth=1.5, zorder=3)
    marker, = ax3.plot([], [], [], 'o', color='red', markeredgecolor='white', markersize=9, zorder=4, animated=True)
    toward = np.nanmean(path, axis=0) # Platform's side of the point cloud
    platform_azim = np.rad2deg(np.arctan2(toward[1], toward[0]))
    ax3.view_init(args.elev, platform_azim + 35 if args.azim is None else args.azim)
    colors = plt.cm.viridis(cloud.intensity.values / 255) # Same colors as the sonar fan
    if args.light:
        azim, elev = np.deg2rad(platform_azim - 50), np.deg2rad(35) # Low and from the side, across from the default view, so relief stands out
        light = np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
        colors[:, :3] *= light_surface(xyz, shifted[cloud.frame.values], light, args.light_radius)[:, np.newaxis] # Darken the colors where the surface faces away
    ax3.scatter(*xyz.T, c=colors, s=1, linewidths=0, depthshade=not args.light)
    width = np.array([np.ptp(ax3.get_xlim()), np.ptp(ax3.get_ylim())])
    ax3.set_box_aspect((*width / width.max(), 2), zoom=0.93) # Easting and northing share a scale, depth is squeezed to fit
    ax3.locator_params(axis='x', nbins=4)
    ax3.locator_params(axis='y', nbins=4)
    ax3.set(xlabel='Easting (m)', ylabel='Northing (m)')
    ax3.set_zlabel('z (m)', labelpad=12)
    fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 255), 'viridis'), cax=fig.add_axes(scale * [0.94, 0.2, 0.012, 0.6]), label='Echo Intensity (0 - 255)')

    # Center line, rate gauges, and the point cloud from above
    if args.gauges:
        line = pd.DataFrame(xyz[:, :2]).groupby(cloud.frame.values).median().median().values # Median of the center points of all frames
        ax3.plot(*np.repeat(line[:, np.newaxis], 2, axis=1), [xyz[:, 2].min(), xyz[:, 2].max()], color='magenta', linewidth=1.5, linestyle='--', zorder=3, label='Center line: median easting\nand northing of frame centers')
        ax3.legend(loc='upper left', fontsize=8)

        # One dial for each rate, with the same limits for every cast
        inches = np.array([fig_width, fig_height, fig_width, fig_height]) # To place the panels in inches
        rates = {
            'Heading Rate': (rotation_rate(times, np.rad2deg(np.arctan2(directions[:, 0], directions[:, 1])), 1.0), 15, 15.25, 1.7, 'N', -1), # Rate (deg/s), dial limit (deg/s), center and size (inches), where 0 is on the dial, which way + turns
            'Tilt Rate': (rotation_rate(times, np.rad2deg(np.arcsin(directions[:, 2])), 1.0), 6, 17.2, 1.25, 'E', 1), # On its side, so the needle tips up and down with the sonar
        }
        gauges = []
        for name, (rate, limit, center, size, zero, sign) in rates.items():
            dial = fig.add_axes([center - size / 2, 5.65 - size / 2, size, size] / inches, projection='polar')
            dial.set(theta_zero_location=zero, theta_direction=sign, thetamin=-90, thetamax=90, ylim=(0, 1), yticks=[])
            dial.set_xticks(np.deg2rad(np.linspace(-90, 90, 7)), [f'{tick:+g}' if tick else '0' for tick in np.linspace(-limit, limit, 7)], fontsize=8)
            dial.tick_params(pad=1)
            fig.text(center / fig_width, 6.65 / fig_height, name, ha='center')
            needle, = dial.plot([], [], color='red', linewidth=3, animated=True)
            gauges.append((rate, limit, needle, fig.text(center / fig_width, 4.6 / fig_height, '', ha='center', animated=True)))

        # East/north velocity, a dot that moves away from the center
        velocity = np.column_stack([rotation_rate(times, shifted[:, k], 1.0) for k in range(2)]) # East and north (m/s), the same rate of change as the dials
        plane = fig.add_axes([18.4, 4.98, 1.35, 1.35] / inches)
        plane.set(xlim=(-0.4, 0.4), ylim=(-0.4, 0.4), xticks=[-0.4, 0.4], yticks=[-0.4, 0.4], aspect='equal') # Same limits for every cast
        plane.tick_params(labelsize=8, length=0, pad=3)
        plane.axhline(0, color='black', linewidth=0.8)
        plane.axvline(0, color='black', linewidth=0.8)
        plane.text(0.38, 0.02, 'E', fontsize=8, ha='right', va='bottom')
        plane.text(0.02, 0.38, 'N', fontsize=8, ha='left', va='top')
        fig.text(19.075 / fig_width, 6.65 / fig_height, 'East/North Velocity', ha='center')
        velocity_dot, = plane.plot([], [], 'o', color='red', markeredgecolor='white', markersize=9, animated=True)
        velocity_text = fig.text(19.075 / fig_width, 4.6 / fig_height, '', ha='center', animated=True)

        # The same points, trajectory, and arrow as the 3D panel, seen from straight above
        top = fig.add_axes([15.5, 0.85, 3.6, 3.3] / inches)
        order = np.argsort(xyz[:, 2]) # Shallowest points drawn last, so they are on top
        top.scatter(xyz[order, 0], xyz[order, 1], c=colors[order], s=1, linewidths=0)
        top.plot(path[:, 0], path[:, 1], color='black', linewidth=1.5)
        top.axvline(line[0], color='magenta', linewidth=1.5, linestyle='--', label='Center line: median easting of frame centers')
        top.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), fontsize=8) # Below the plot, so it doesn't cover the trajectory
        top.set(xlim=ax3.get_xlim(), ylim=ax3.get_ylim(), aspect='equal', xlabel='Easting (m)', ylabel='Northing (m)')
        top.set_title('Point Cloud from Above', fontsize=10)
        top_arrow = top.quiver([0], [0], [0], [0], color='red', angles='xy', scale_units='xy', scale=1, width=0.01, zorder=4, animated=True)
        top_marker, = top.plot([], [], 'o', color='red', markeredgecolor='white', markersize=9, zorder=5, animated=True)

    ax3.autoscale(False) # Keep the arrow from changing the axes

    # Draw the point cloud once, then only redraw what changes between frames on top of it
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)
    by_frame = cloud.groupby('frame').indices # Rows of the CSV for each frame
    digits = len(str(times.size - 1)) # Zero-pad file names so they sort in frame order
    for i in range(start, end + 1): # For each frame...
        image, ranges, _ = read_frame(ds, i, 0, np.inf)
        x, y = fan_coordinates(ranges[0], ranges[-1], ranges.size, beam_angle)
        mesh = ax.pcolormesh(x, y, image, cmap='viridis', vmin=0, vmax=255, animated=True)
        rows = by_frame.get(i, []) # No points if the frame was not mapped
        r, a = cloud.range.values[rows], np.deg2rad(beam_angle[cloud.beam.values[rows] - 1])
        peaks.set_data(r * np.sin(a), r * np.cos(a))
        marker.set_data_3d(*shifted[[i]].T)
        arrow = ax3.quiver(*shifted[i], *directions[i], length=6, color='red', linewidth=2, arrow_length_ratio=0.25, zorder=4, animated=True) # 6 m long
        arrow.do_3d_projection() # Only done automatically when the whole figure is drawn
        title.set_text(f'Frame {i}     {str(times[i])[:10]} {str(times[i])[11:21]} UTC     Depth {-shifted[i, 2]:.1f} m')
        artists = [mesh, peaks, title, arrow, marker]
        if args.gauges:
            for rate, limit, needle, label in gauges:
                needle.set_data([0, np.deg2rad(90) * np.clip(rate[i] / limit, -1, 1)], [0, 0.95]) # End of the dial if the rate is beyond it
                label.set_text(f'{rate[i]:+.1f} deg/s')
                artists += [needle, label]
            velocity_dot.set_data(*np.clip(velocity[[i]], -0.4, 0.4).T) # Edge of the plot if the velocity is beyond it
            velocity_text.set_text(f'E {velocity[i, 0]:+.2f}, N {velocity[i, 1]:+.2f} m/s')
            artists += [velocity_dot, velocity_text]
            top_arrow.set_offsets(shifted[i, :2])
            top_arrow.set_UVC(*(6 * directions[i, :2, np.newaxis])) # Same 6 m arrow, seen from above
            top_marker.set_data(*shifted[[i], :2].T)
            artists += [top_arrow, top_marker]

        fig.canvas.restore_region(background)
        for artist in artists:
            fig.draw_artist(artist)
        plt.imsave(args.output_dir / f'frame_{i:0{digits}d}.png', np.asarray(fig.canvas.buffer_rgba()))
        mesh.remove()
        arrow.remove()
        if (i - start) % 100 == 0:
            print(f'Frame {i}/{end}')
    print(f'Saved {end - start + 1} frames to {args.output_dir}')

# =============================

if __name__ == '__main__':
    main()
