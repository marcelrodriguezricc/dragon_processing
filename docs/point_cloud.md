# Dragon ARIS 3000 to Point Cloud & Correction — Brief Write Up

## Summary

- **Point cloud** — Sonar returns from the glacier terminus are picked out of each ARIS frame (strongest echo on each beam, after intensity and range filtering and outlier removal), and noise-like frames are thrown out. Each remaining return is placed in UTM coordinates using the platform's position, depth, and orientation from the ADCP on the Dragon (`aris_point_cloud.py`)
- **Clock offset correction** — A clock offset between the ARIS and ADCP places points with the wrong orientation, which shows up as smearing and doubling wherever the platform rotates quickly. Consecutive ARIS frames are lined up to measure how much the platform rotated between them, and the offset is the time shift that best matches that rotation to the ADCP's gyroscope. The point cloud is then rebuilt with the offset applied (`aris_clock_offset.py`)
- **Results** — Across the up and down halves of the first three casts, the estimated offset stayed within 0.07 s, averaging about 0.66 s. With the offset applied, the ARIS and gyroscope rotation rates agree well, and smearing and doubling in the point cloud are visibly reduced. The corrected clouds show detailed features at the scales we're interested in scentifically

## 1. ARIS to Point Cloud Conversion (`aris_point_cloud.py`)

### Background
- We want to build a map representing the glacier's surface to analyze that surface for morphological features of interest from the ARIS sonar.
- The ARIS sonar samples echo intensity from a 2D fan of sonic transducers repeatedly as it is descended along the glacier's terminus from the surface to the seafloor on the Dragon platform, which combine to form a 3D representation.

### Objective
- Convert ARIS NetCDF to a point cloud representative of the glacier's surface

### Inputs
- The ARIS NetCDF file exported by the `dragon_processing` package is the input for the point cloud generation script `aris_point_cloud.py` and includes data from multiple sources that allow for the geolocation of sonar measurements

- **ARIS .mat file** — raw ARIS data has been converted to a set of frames, where each frame is a 2D polar grid of intensities:
  - **Rows** — A fixed number of range bins spread evenly across the minimum and maximum range (given by the data)
  - **Columns** — Beam numbers at defined angles (given by the device specifications)
  - **Values** — The intensity of the return echo (measured by the device)
- **Dragon NetCDF file** — The platform's position and orientation have been derived from measurements given by the mounted on the same rigid frame as the ARIS device, all which are interpolated onto the ARIS dataset's time grid
    - **Orientation** —  Reported by ADCP's AHRS Sensor
    - **Position (X, Y)** — Bottom tracking from ADCP integrated over each cast and pinned to GPS position of surface vessel
    - **Depth** — ADCP pressure-sensor depth, negated so that up is positive

### Process

- **Identify returns from the terminus**
    - **Find peaks** 
        - **Intensity Filter** — High pass filter on all bins which contain intensities lower than threshold (`--threshold`)
            - Dynamic filter option which controls intensity cutoff as a function of range from the sonar
                - Echoes from farther away are weaker, so each frame's threshold is lowered the farther its median peak range is from the sonar:

                  $$
                  T_i = T_0 - a \,\big(\tilde{r}_i - r_{\min,i}\big)
                  $$

                  - $T_i$: intensity threshold of frame $i$, rounded and kept between 0 and 254
                  - $T_0$: base threshold, which applies at the sonar's minimum range (`--threshold`)
                  - $a$: intensity the threshold is lowered for each meter of range (`--dynamic-threshold-coef`, 0 turns it off)
                  - $\tilde{r}_i$: median peak range of frame $i$ (m), found using the previous frame's threshold
                  - $r_{\min,i}$: the sonar's minimum range for frame $i$ (m)
                - If a frame has no peaks, or too few for the structure test, it keeps the previous frame's threshold
                - If a frame fails the coherence or concentration test (noise-like), it keeps the threshold of the last frame that passed, for up to a user-defined number of frames (`--dynamic-threshold-hold`); after that it resets to $T_0$
        - **Range Filter** — Band pass filter on bins some given distance from sonar (`--min-range`, `--max-range`)
        - **Peak Detection** — For each beam that has at least one range that has survived filtering, find the range bin with maximum intensity
    - **Median absolute deviation (MAD) outlier removal**
        - For each frame...
            - Find the median range of all peaks for frame
            - Find the absolute value of the range of each peak subtracted by the median to get the absolute deviation of that point
            - Find the median of the absolute deviation to get the Median Absolute Deviation of the frame (MAD)
        - For each peak...
            - For user-defined number of neighbors (`--outlier-neighbors`), find distance of peak to each neighbor and find the median of all distances
            - Remove peak if the median of it's neighborhood is greater than the median of the frame plus the MAD multiplied by a user-defined scaling factor (`--outlier-mad`)
        - Also remove peaks that are above a user-defined distance away from the median for extreme outliers (`--outlier-max-from-median`)
        - As computed:

          $$
          s_k = \operatorname{median}_n \lvert r_k - r_n \rvert
          \qquad
          \text{remove peak } k \text{ if } s_k > \operatorname{median}(s) + c \cdot \mathrm{MAD}(s)
          $$

          - $r_k$: range of peak $k$ (m)
          - $r_n$: ranges of its nearest neighboring peaks by beam
          - $s_k$: score of peak $k$, small when it agrees with its neighbors
          - $c$: user-defined scaling factor (`--outlier-mad`)
    - **Test each frame to throw out those with noise like peak-point structure**
        - **Coherence** — How well neighboring peaks agree — ratio of the median neighborhood difference scores (`--structure-neighbors`) to a third of the window width
        - **Concentration** — How tightly the peak points are structured — ratio of the third quartile of differences minus the first quartile of differences divided by one half of the window width

            - Both ratios must remain under a user-defined threshold to be included in mapping (`--structure-max-coherence`, `--structure-max-concentration`)
            - For each, the ratio was determined by a test of noisy data
            - As computed:

                $$
                \text{Coherence} = \frac{\operatorname{median}(s)}{0.3\,W}
                \qquad
                \text{Concentration} = \frac{Q_3(r) - Q_1(r)}{W/2}
                $$

                - $s$: the peaks' neighbor scores, as in the MAD filter
                - $Q_1,\ Q_3$: first and third quartiles of the peak ranges
                - $W$: width of the range window peaks can fall in given by unit (m) (`--min-range`, `--max-range`)
                - The denominators are what pure noise gives, so both ratios are near 1 for noise and near 0 for a clean surface

- **Generate point cloud**
    - Get the direction of each beam in Earth coordinates based on the platform's orientation
    - Place each peak the distance away along it's given beam from the platform based on the range of it's bin
        - Each point is placed as:

          $$
          \mathbf{x} = \mathbf{p} + r\,\mathbf{R}\,\hat{\mathbf{b}}
          $$

          - $\mathbf{x}$: position of the point (m)
          - $\mathbf{p}$: position of the platform at the frame's time (m)
          - $r$: range of the peak (m)
          - $\mathbf{R}$: rotation from the instrument's axes to Earth axes, from the platform's heading, pitch, and roll at the frame's time
          - $\hat{\mathbf{b}}$: unit direction of the peak's beam in the instrument's axes
        - The beam's direction is set in the sonar's own frame, rotated into Earth coordinates using the platform's orientation at that instant, scaled by the range of the peak, and added to the platform's position at that instant.
    - Append pertinent data for analysis / correction to each point and export as CSV
        - X, Y, Z Coordinates
        - Frame Number
        - Beam Number
        - Range
        - Echo Intensity
        - Rotation rates of the frame given by the ADCP

## 2. Clock Offset Correction (`aris_clock_offset.py`)

### Background
- The orientation of the ARIS is estimated by measurements from the ADCP's AHRS sensor mounted on the same rigid frame by time-based interpolation
- A clock synchronization discrepancy between the ARIS and ADCP manifested as high-pass filter artifacts such as doubling and smearing that increased in severity along with the platform's rotational velocity

<p align="center">
  <img src="clock-offset-artifacts.png" alt="Clock offset artifacts" width="900">
  <br>
  <em>Figure 1: Downward pass of Cast 1 before clock offset correction, the Blue > Green > Yellow > Red color gradient symbolizes rate of heading rotation, where blue represents a large clockwise rate of rotation, red represents a large clockwise rate of rotation, and green / yellow represent small rates of rotation counterclockwise and clockwise respectively</em>
</p>



### Objective
- Use a frame-by-frame rigid-body iterative closest-point-based registration to estimate the heading rotation of the ARIS between frames, and compare it with the rotation reported by the gyroscope of the ADCP's AHRS unit, to find a clock offset which minimizes the error between them

    $$
    \hat{\tau} = \arg\min_{\tau} \sum_p \left( \theta_p^{\text{ARIS}} - \theta_p^{\text{ADCP}}(\tau) \right)^2
    $$

    - $\hat{\tau}$: the clock offset (s)
    - $\theta_p^{\text{ARIS}}$: rotation between the two frames of pair $p$, measured by the ARIS
    - $\theta_p^{\text{ADCP}}(\tau)$: rotation over the same interval, measured by the ADCP's gyroscope with its clock shifted by $\tau$

### Inputs

- Point cloud CSV exported by `aris_point_cloud.py`
    - Per-point timestamp
    - Spatial coordinates
    - Platform rate of rotation
    - Echo intensity

### Process

- **Grouping**
    - Create outlines from peak points
        - Connect adjacent peaks that meet the maximum allowable number of beams between peaks (`--outline-max-gap`) and maximum allowable range difference between peaks (m) (`--outline-max-jump`) conditions
        - The glacier is a continuous surface, so points are matched to outlines (point-to-line matching) to avoid the stepping which would be caused by matching peaks to peaks separated by the distance resulting from the beam angle
    - Group each frame and the subsequent frame into pairs
        - Pairs composed of frames with a time difference greater than a maximum (s) (`--max-pair-dt`) are flagged for non-use
- **Registration**
    - Initial coarse search
        - For each pair, rotate the later frame's peaks about the sonar origin in steps of 0.5°, up to a maximum angle in either direction (`--max-angle`)
            - For each rotation step...
                - Find the best shift that reduces peak distance 3 linear sleast-square steps (Gauss-Newton iteration)
                    - Match each peak of the later frame to the outline of the former frame and give the following outputs:
                        - Foot (nearest point to each peak on matched closest piece from earlier outline)
                            - Begins by using a SciPy k-d tree function to find the closest peak, delineate two pieces between that peak the neighboring peaks on either side (given that they're part of the outline), and finds the closest point on either piece 
                                - For each piece, calculate the foot position by:

                                    $$
                                    \mathbf{f} = \mathbf{a} + \frac{(\mathbf{q} - \mathbf{a}) \cdot \mathbf{d}}{\mathbf{d} \cdot \mathbf{d}}\,\mathbf{d}
                                    \qquad
                                    e = (\mathbf{q} - \mathbf{f}) \cdot \hat{\mathbf{n}}
                                    $$

                                    - $\mathbf{q}$: a peak of the later frame
                                    - $\mathbf{a}$: the nearest outline peak of the earlier frame
                                    - $\mathbf{d}$: the outline segment from $\mathbf{a}$ to the next joined peak
                                    - $\mathbf{f}$: the nearest point on the segment to $\mathbf{q}$
                                    - $\hat{\mathbf{n}}$: the segment's unit normal
                                    - $e$: the distance from the outline to the peak, which the least-squares steps drive toward zero
                                    - Clamp the foot to be within the piece's extents, and select that with the closest distance to the query point
                        - Normal (unit vector)
                            - Found by rotating the closest piece 90°
                        - Distance of foot to query point
                        - Flag marking whether query point lies beyond end of outline
                            - A peak past the end of an earlier outline used for matching would bias the registration
                        - Flag marking whether the query point is a "corner case" which lies beyond the extent of two pieces because it is where two pieces meet at an angle (still useful for matching)
                        - Signed distance along the normal from the foot to the query point
                    - Build the Jacobian matrix consisting of normals for only those points valid for use in matching (overlap outline and within cutoff distance (3 * the maximum match distance (`--max-match-dist`) for coarse search))
                        - The unit normals are the gradient of the distance of the query point to the foot, which describes the direction in which the distance increases the fastest, and how fast it increases when moved in the direction of the perpendicular

                        $$
                        \frac{\partial e_k}{\partial \Delta} = \hat{\mathbf{n}}_k
                        $$

                        - $e_k$: distance of peak $k$ from the outline (m)
                        - $\Delta$: a shift of the later frame's peaks (m)
                        - $\hat{\mathbf{n}}_k$: unit normal of peak $k$, one row of the Jacobian
                    - Down-weight outliers using Huber weights to discount large residuals scaled by the median 

                        $$
                        w_k = \min\!\left(1,\ \frac{h\,\sigma}{\lvert e_k \rvert}\right)
                        $$

                        - $w_k$: weight of peak $k$, 1 for small distances and smaller the larger the distance
                        - $\sigma$: typical size of the distances, from their median
                        - $h$: how many $\sigma$ a distance can reach before it is down-weighted (1.345)
                    - Calculate the shift that minimizes the error using least-squares

                        $$
                        \Delta = \arg\min_{\Delta} \sum_k w_k \left( e_k + \hat{\mathbf{n}}_k \cdot \Delta \right)^2
                        $$

                        - $e_k + \hat{\mathbf{n}}_k \cdot \Delta$: predicted distance of peak $k$ from the outline after the shift
                        - $\Delta$: the shift that makes the weighted sum of squared distances smallest (m), added to the current shift before the peaks are matched again
            - Compute the score for each trial rotation and return the angle and shift for the trial angle with the lowest score
    - Fine registration
        - Point-to-line matching and registration as before, but instead solving by least squares both shift and rotation together
            - Jacobian incorporates a function for how the peak moves per radian of rotation along the perpendicular that connects the sonar to the peak (tangent to the circle about the sonar with a radius that is the the range of the peak)
        - Exits at either thirty iterations or convergence by three conditions:
            - When a step changes:
                - Angle by less than 0.00006°
                - Shift by less than 1 μm
            - Only after at least 5 iterations have been attempted
    - Final match and quality / error calculation
        - Apply best fit rotation and shift from fine registration
        - Final point-to-line matching
        - Test number of matching points, if less than 6, disinclude pair
        - Calculate variance and covariance

            $$
            C = \hat{\sigma}^2 \left( J^\top W J \right)^{-1}
            $$

            - $\hat{\sigma}^2$: variance, the leftover scatter of the matched peaks about the outline (m²)
            - $J^\top W J$: how tightly the matched peaks pin down the rotation and shift
            - $C$: covariance, whose diagonal holds the uncertainty (squared) of the rotation, shift along, and shift across. The rotation's uncertainty sets each pair's weight in the offset search
        - Return the following values:
            - Per-pair registration best fit rotation and shift
            - Uncertainty of each rotational and translational component
            - Covariance between two shift errors
            - Ratio of matched peaks to total peaks
            - Root-mean-square leftover distance after the fit
    - Build a table of pairs which meet the following conditions:
        - More than 6 points used for matching
        - A residual root-mean-square leftover distance between matched frames under the user-defined threshold `--max_residual`
        - Rate of rotation exceeds user-defined threshold `--max-rate`
        - Covariance is not zero or negative, meaning covariance was able to be calculated

- **ARIS and ADCP Motion**
    - Generate a list of trial offsets from `min_offset` to `max_offset` seconds in steps of `offset_step` seconds (all defined by user)
    - Rotational motion at offset time
        - ARIS registration-based motion
            - Weight pairs based on rotational uncertainty, applying a floor to avoid overweighting pairs with small uncertainty (minimum effective uncertainty of 0.02°)
        - Gyroscope AHRS reported rotational motion
            - For each ADCP axis, integrate to find the gyroscope angle over time with the trapezoid rule:

                $$
                \Theta(t) = \int_0^{t} \omega\, dt
                \qquad
                \Delta\Theta = \Theta(t_\text{end} + \tau) - \Theta(t_\text{start} + \tau)
                $$

                - $\Theta(t)$: running angle (degrees), the total rotation about the axis since the start of the record
                - $\omega$: gyroscope rotation rate (deg/s)
                - $\Delta\Theta$: rotation over a pair's interval, shifted by the trial offset $\tau$
            - Linearly interpolate $\Theta(t_n)$ between gyroscope samples, assigning NaN if the interval falls outside of the gyroscope record or exceeds `max_gap`
        - Keep pairs with gyroscope over their interval at every trial offset so each is fit with same pairs
            - Fail the clock offset correction if fewer than 20 pairs have gyroscope rates

- **Best Fitting Clock Offset Search**
    - For each trial offset $\tau$, fit each pair's ARIS rotation with the gyroscope rotation over the same interval, shifted by the offset, and keep the offset where the weighted misfit is smallest

        $$
        \chi^2(\tau) = \sum_p w_p \left( \theta_p - s\,\Delta\Theta_p(\tau) \right)^2
        $$

        - $\chi^2(\tau)$: weighted misfit at trial offset $\tau$, smallest where the two rotations line up in time
        - $\theta_p$: rotation of pair $p$ from the registration (degrees)
        - $\Delta\Theta_p(\tau)$: gyroscope rotation over the pair's interval, shifted by $\tau$ (degrees)
        - $s$: scale factor fit at each offset (near $+1$), so the timing of the two rotations is compared rather than their size. A small constant term for gyroscope bias is fit alongside it
        - $w_p$: weight of pair $p$, from its rotation uncertainty, so precisely registered pairs count more

    - Run two searches to find offset with smallest misfit ($\chi^2(\tau)$)
        - Plain search using registration uncertainty as weight
            - Weighted-least squares rotational fit with clock offset applied to AHRS, use residuals to calculate Huber weights, and pass to next search
        - Robust search using registration uncertainty × Huber weights and return offset with lowest misfit

- **Apply Offset**
    - Apply clock offset to Dragon position and orientation data and re-interpolate heading, pitch, roll, gyroscope rates, and position onto ARIS grid
    - Re-place every point in Earth coordinates
    - Export the corrected point cloud as CSV (`point_cloud_corrected.csv`) with the following per-point attributes:
        - **Carried over from `point_cloud.csv`**
            - `time` — time of the point's frame on the sonar's clock (UTC), left unshifted
            - `frame` — index of the frame the point is from
            - `beam` — number of the beam the point is from
            - `range` — distance from the sonar (m)
            - `intensity` — echo intensity (0–255)
        - **Recomputed with the clock offset applied**
            - `x_utm`, `y_utm` — UTM coordinates (m)
            - `z` — elevation (m), positive up, so negative below the surface
            - `latitude`, `longitude` — position in degrees north and east
            - `heading_rate`, `pitch_rate`, `roll_rate` — rate of change of the platform's heading, pitch, and roll (deg/s)
            - `gyro_x`, `gyro_y`, `gyro_z` — gyroscope rates about the ADCP's axes (deg/s), if the file has them
        - **Added confidence attributes**
            - `clock_offset` — clock offset applied (s), the same for every point
            - `motion_misfit` — rotation of the point's frame seen by the sonar but not explained by the gyroscope (deg), NaN for frames that weren't registered
            - `motion_misfit_m` — the motion misfit as a distance at the point's range (m)
            - `motion_weight` — 1 if the frame fit the offset search normally, lower if it was down-weighted as a poor fit
            - `footprint_vertical` — half the beam's vertical width at the point's range (m)
            - `footprint_horizontal` — half the beam's horizontal width at the point's range (m)
            - `position_error` — combined error (m) from the motion misfit and beam footprints, a lower bound since errors shared across the cloud (compass, GPS, lever arm) are not included

## Results

- **Correction**
    - For the first three casts, splitting by the upward and downward half of the full cast trajectory, the estimated clock offset fell were in a range of 0.07 seconds from one another, with an average offset of 0.659 seconds
    - The estimated rotation rates for the ARIS sonar derived from the registration process agree well with the ADCP's AHRS reported rate after the offset has been applied to the AHRS data and platform orientation and position re-interpolated onto the ARIS timegrid
        - At the moments of most rotational velocity, the ARIS-based platform rotation rate underestimates the reported rotation
        - Mismatches alignment when high frequency rotation occurs

    <p align="center">
      <img src="clock-offset-03_up.png" alt="Clock offset search for the upward pass of Cast 3" width="900">
      <br>
      <em>Figure 2: Clock offset search for the upward pass of Cast 3, a relatively stable cast with low total rotational velocity throughout)</em>
    </p>

    - Comparing the clock-offset corrected point cloud to the original, we can see an improvement in low-pass filtering type artifacts such as smearing and doubling

    <p align="center">
      <img src="clock-offset-before-after.png" alt="Point cloud before (left) and after (right) clock offset correction, colored by roughness with up along the -Y axis (out of the ice)" width="900">
      <br>
      <em>Figure 3: Point cloud before and after clock offset correction (caption to fill in)</em>
    </p>

- **Features**
    
    - Three sections grouped by morphology at depth, across three casts split by the up-and-down halves of the platform trajectory
    - Each point is symbolized by a roughness gradient with a .75 meter search radius, with the -Y axis (out of the ice) as up
    - Casts do not share the same X-Y coordinates, so from one cast to another is a slightly different section of the glacier face

    <p align="center">
      <img src="rough-section.png" alt="Rough section of the terminus" width="900">
      <br>
      <em>Figure 4: Rough section (~15 to ~60 ft depth)</em>
    </p>

    <p align="center">
      <img src="flat-section.png" alt="Flat section of the terminus" width="900">
      <br>
      <em>Figure 5: Flat section (~50 to ~90 ft depth)</em>
    </p>

    <p align="center">
      <img src="bottom-section.png" alt="Bottom section of the terminus" width="900">
      <br>
      <em>Figure 6: Bottom section (~85 to ~125 depth)</em>
    </p>

## References

[1] N. Gelfand, L. Ikemoto, S. Rusinkiewicz, and M. Levoy, “Geometrically stable sampling for the ICP algorithm,” in Fourth International Conference on 3-D Digital Imaging and Modeling, 2003. 3DIM 2003. Proceedings., Banff, Alberta, Canada: IEEE, 2003, pp. 260–267. doi: 10.1109/IM.2003.1240258.

[2] S. Rusinkiewicz and M. Levoy, “Efficient variants of the ICP algorithm,” in Proceedings Third International Conference on 3-D Digital Imaging and Modeling, Quebec City, Que., Canada: IEEE Comput. Soc, 2001, pp. 145–152. doi: 10.1109/IM.2001.924423.

[3] A. Censi, “An ICP variant using a point-to-line metric”, doi: 10.1109/ROBOT.2008.4543181.
