import struct

import h5py
import netCDF4
import numpy as np
import xarray as xr
from .adcp import define_rotation_nortek_XYZ_to_ENU

from .utilities import (
    convert_matlab_datenum,
    decode_matlab_char,
    interp_datetime64,
    utm_epsg,
    utm_to_lat_lon,
)

# ====== Helper Functions ======

def get_beam_direction(beam_angles, heading, roll, pitch, degrees, orientation):
    # Returns the direction of ARIS beams in Earth coordinates based on the beam angles and instrument orientation, assuming orientation is reported in Nortek ADCP format.
    # Beams are first placed in Nortek instrument coordinates, assuming ARIS is oriented with negative beam angles pointed in x direction and positive beam angles oriented in -x direction, then rotated to Earth coordinates.
    # Degrees is a boolean that specifies whether the angles are in degrees (True) or radians (False).
    # Orientation is a string that specifies whether the Nortek instrument is programmed to be oriented 'up' or 'down'.
    # Note: this function assumes beam_angle is an array because ARIS beams are all at different angles.

    convert = np.pi/180 if degrees else 1 # Factor to convert beam angles to radians
    beam_directions_instrument = np.array([[np.sin(angle * convert), 0, np.cos(angle * convert)] for angle in beam_angles]) # Beam directions in Nortek instrument coordinates
    rotation_to_earth = define_rotation_nortek_XYZ_to_ENU(heading, roll,pitch, degrees = degrees, orientation = orientation)
    beam_directions_earth = np.array([rotation_to_earth.apply(beamDir) for beamDir in beam_directions_instrument])
    return beam_directions_earth

FRAME_TIME_SOURCE = 'sonarTimeStamp from each frame header of the .aris file' # Recorded on the time variable, so files with times reconstructed from the frame rate can be found and updated

def read_aris_frame_times(aris_file, n_frames, frame_samples):
    # Reads the time of every frame from the headers of a raw .aris file, the sonar's own timestamp, so uneven frame rates and missed frames are kept
    # Each frame is a 1024 byte header followed by its samples, after a 1024 byte file header. The frame index is at byte 0 and the sonar timestamp (microseconds since 1970, UTC) at byte 20 of each frame header

    frame_bytes = 1024 + frame_samples # Size of each frame in the file
    with open(aris_file, 'rb') as f: # Read only the frame headers, never the samples
        size = f.seek(0, 2) # Size of the file in bytes
        if (size - 1024) % frame_bytes or (size - 1024) // frame_bytes != n_frames: # The frames must fill the file exactly, and match the .mat export
            raise ValueError(f'{aris_file.name}: {size - 1024} bytes of frames does not hold {n_frames} frames of {frame_bytes} bytes, as the .mat header says')
        index = np.empty(n_frames, dtype='i8') # Frame index of each frame
        microseconds = np.empty(n_frames, dtype='i8') # Sonar timestamp of each frame
        for i in range(n_frames): # For each frame...
            f.seek(1024 + i * frame_bytes) # Jump to its header
            header = f.read(28) # Frame index and timestamps
            index[i] = struct.unpack_from('<I', header, 0)[0]
            microseconds[i] = struct.unpack_from('<Q', header, 20)[0]
    if not np.array_equal(index, np.arange(n_frames)): # Frames must be in order, so they line up with the frames in the .mat export
        raise ValueError(f'{aris_file.name}: frame indices are not 0 to {n_frames - 1} in order')
    times = microseconds.astype('datetime64[us]').astype('datetime64[ns]') # Convert to nanosecond datetimes
    if np.any(np.diff(times) <= np.timedelta64(0, 'ns')): # Times must increase for interpolation onto frames
        raise ValueError(f'{aris_file.name}: frame timestamps do not increase')
    return times

def convert_aris3000(mat_file_in, frequency = 3):

    attributes = {
        'beam_width_vertical' : 15,
        'beam_angle_units' : 'degrees',
        'beam_spread' : 30,

    }
    if frequency == 1.8:
        attributes['beam_width_horizontal'] = 0.3
    elif frequency == 3:
         attributes['beam_width_horizontal'] = 0.2     
    else:
        raise ValueError('frequency must be 1.8 or 3 MHz')
    
    ds = xr.Dataset()

    with h5py.File(mat_file_in,'r') as f:
        frame = f['frame']
        header = f['header']
        n_beams = int(np.squeeze(header['numbeams']))
        n_bins = int(np.squeeze(header['sampleperchannel']))
        n_frames = int(np.squeeze(header['numframes']))
        ds.coords['time'] = read_aris_frame_times(mat_file_in.with_suffix('.aris'), n_frames, n_beams * n_bins) # Time of each frame from the raw file, the frame rate is not always steady
        ds.coords['beam'] = np.arange(int(n_beams))+1
        ds.coords['bin'] = np.arange(int(n_bins))+1

        ds['min_range'] = ('time',np.full(n_frames,np.squeeze(header['minrange'])))
        ds.min_range.attrs['units'] = 'm'
        ds['max_range'] = ('time',np.full(n_frames,np.squeeze(header['maxrange'])))
        ds.max_range.attrs['units'] = 'm'
        ds['number_of_bins'] = ('time',np.full(n_frames,n_bins))

        # Frame rate differs between recordings, so it is stored per frame rather than as a global attribute
        ds['frame_rate'] = ('time',np.full(n_frames,np.squeeze(header['framerate'])))
        ds.frame_rate.attrs['units'] = 'Hz'

        # It's not necessary for the data to be float64 because all values are 0 - 255. All soundings from the .mat files will be converted to uint8 here, with a check to warn if this assumption is incorrect.
        sample = frame[:, :, :10] # Take a sample from the data
        if not np.array_equal(sample, np.round(sample)) or sample.min() < 0 or sample.max() > 255: # Check if that sample has values 0 - 255 and is safe to convert to uint8
            raise ValueError(f'{mat_file_in.name}: frame values are not 0-255 integers, uint8 is unsafe')
        data = np.squeeze(frame.astype('u1')[()]) # h5py converts to uint8 while reading, so the float64 copy is never held in memory

        known_dims = {
            'time' : n_frames,
            'beam' : n_beams,
            'bin' : n_bins
        }
        dims = [next(dim for dim, n in known_dims.items() if n==s) for s in data.shape]
        ds['frame'] = (dims,data)
        ds.coords['beam_angle'] = ('beam',np.linspace(0,30,n_beams)-15)

        attributes.update({
            'version' : int(np.squeeze(header['version'])),
            'serial_number' : int(np.squeeze(header['serialnumber'])),
            'configuration' : decode_matlab_char(header['configuration'][:]),
        })

        ds.attrs = attributes

    ds = ds.transpose('time','bin','beam')

    return ds

def read_aris_header(mat_file):
    # Reads header of an exported .mat file
    with h5py.File(mat_file,'r') as f:
        header = f['header']
        return {
            'path' : mat_file,
            'start' : convert_matlab_datenum(np.squeeze(header['datenum'])),
            'n_frames' : int(np.squeeze(header['numframes'])),
            'n_bins' : int(np.squeeze(header['sampleperchannel'])),
            'n_beams' : int(np.squeeze(header['numbeams'])),
        }

def write_aris_depth(nc,ctd):
    # Interpolates CTD depth onto the time of each frame and writes it to an open NetCDF file as 'depth'
    # Frames outside the CTD record get NaN instead of an extrapolated depth

    times = np.asarray(nc['time'][:]).astype('datetime64[ns]') # Read frame times, stored as nanoseconds since epoch
    depth = interp_datetime64(times, ctd.time.values, ctd.depth.values,left = np.nan, right = np.nan, fill_value = 'constant') # Interpolate depth at each frame time

    if 'depth' not in nc.variables: # Create the variable if this file doesn't have one yet
        var = nc.createVariable('depth','f8',('time',),fill_value=np.nan) # Set per-frame depth variable
        var.units = 'meters' # Set units
        var.notes = 'CTD depth below sea surface, linearly interpolated onto the time of each frame, NaN outside the CTD record' # Add metadata
    nc['depth'][:] = depth # Write interpolated depth to frame
    n_missing = int(np.isnan(depth).sum()) # Count frames without a depth
    if n_missing: # Throw warning if any frames have no depth
        print(f'Warning: {n_missing} of {depth.size} frames are outside the CTD record and have no depth')

def interp_value_onto_frames(times, sample_times, values, max_gap, orientation = False):
    # Interpolates values sampled at sample_times onto times, NaN outside the record or across gaps longer than max_gap seconds. Angles that wrap (e.g. 359 to 1 degrees) are interpolated circularly, through their sine and cosine, so they don't swing through 180

    if orientation: # If the values are the ADCP orientation data which are wrapping angles given in degrees...
        sin = interp_value_onto_frames(times, sample_times, np.sin(np.deg2rad(values)), max_gap) # Interpolate the sine
        cos = interp_value_onto_frames(times, sample_times,np.cos(np.deg2rad(values)), max_gap) # Interpolate the cosine
        return np.rad2deg(np.arctan2(sin, cos)) # Convert back to an angle, -180 to 180 degrees
    
    result = interp_datetime64(times, sample_times, values, left = np.nan,right = np.nan, fill_value = 'constant') # Interpolate, NaN outside the record
    after = np.searchsorted(sample_times, times).clip(1, sample_times.size - 1) # Index of the sample after each time
    gap = (sample_times[after] - sample_times[after - 1]) / np.timedelta64(1,'s') # Seconds between the samples each time falls between
    result[gap > max_gap] = np.nan # Don't interpolate across gaps in the record that exceed max_gap threshold
    return result

def write_aris_orientation(nc, adcp, max_gap = 1.0):
    # Interpolates the ADCP's heading, pitch, and roll onto the time of each frame and writes them to an open NetCDF file. Frames outside the ADCP record, or in a gap of more than max_gap seconds, get NaN

    times = np.asarray(nc['time'][:]).astype('datetime64[ns]') # Read frame times, stored as nanoseconds since epoch
    sample_times = adcp.heading_angle[adcp.heading_angle.dims[0]].values # ADCP orientation time stamps

    angles = {
        'heading': (adcp.heading_angle.values, True), # Wraps through north, so circular
        'pitch': (adcp.pitch_angle.values, False), # Stays within +-90 degrees, so linear
        'roll': (adcp.roll_angle.values, True), # Wraps through +-180 degrees, so circular
    }

    for name, (values, orientation) in angles.items(): # For each angle...
        angle = interp_value_onto_frames(times, sample_times, values,max_gap, orientation = orientation) # Interpolate onto frame times
        if name == 'heading':
            angle = angle % 360 # Keep heading 0 - 360 degrees
        if name not in nc.variables: # Create the variable if this file doesn't have one yet
            var = nc.createVariable(name, 'f8', ('time',), fill_value=np.nan) # Set per-frame variable
            var.units = 'degrees' # Set units
            var.notes = f'ADCP {name} (Nortek convention), interpolated onto the time of each frame, NaN outside the ADCP record or across gaps over {max_gap} s. This is the orientation of the ADCP, not the ARIS; the mounting rotation between them is not applied' # Add metadata
        nc[name][:] = angle # Write interpolated angle to frame
    n_missing = int(np.isnan(angle).sum()) # Count frames without an orientation
    if n_missing: # Throw warning if any frames have no orientation
        print(f'Warning: {n_missing} of {angle.size} frames are outside the ADCP record or in a gap and have no orientation')

def write_aris_gyro(nc, adcp, max_gap = 1.0):
    # Interpolates the ADCP's gyroscope rates onto the time of each frame and writes them to an open NetCDF file as 'gyro_x', 'gyro_y', and 'gyro_z'. Frames outside the ADCP record, or in a gap of more than max_gap seconds, get NaN

    if 'gyro_xyz' not in adcp: # Older processed ADCP files may not have the gyroscope
        print('Warning: no gyro_xyz in the ADCP data, not adding gyroscope rates to ARIS file')
        return
    times = np.asarray(nc['time'][:]).astype('datetime64[ns]') # Read frame times, stored as nanoseconds since epoch
    sample_times = adcp.gyro_xyz[adcp.gyro_xyz.dims[0]].values # ADCP gyroscope time stamps
    units = adcp.gyro_xyz.attrs.get('units', 'deg/sec') # Units of the gyroscope rates

    for k, axis in enumerate('xyz'): # For each instrument axis...
        rate = interp_value_onto_frames(times, sample_times, adcp.gyro_xyz.values[:, k].astype('f8'), max_gap) # Interpolate onto frame times, rates don't wrap so linear
        name = f'gyro_{axis}'
        if name not in nc.variables: # Create the variable if this file doesn't have one yet
            var = nc.createVariable(name, 'f8', ('time',), fill_value=np.nan) # Set per-frame variable
            var.units = units # Set units
            var.notes = f'ADCP gyroscope rotation rate about the instrument {axis} axis, interpolated onto the time of each frame, NaN outside the ADCP record or across gaps over {max_gap} s. These are the axes of the ADCP, not the ARIS; the mounting rotation between them is not applied' # Add metadata
        nc[name][:] = rate # Write interpolated rate to frame
    n_missing = int(np.isnan(rate).sum()) # Count frames without a rate
    if n_missing: # Throw warning if any frames have no rate
        print(f'Warning: {n_missing} of {rate.size} frames are outside the ADCP record or in a gap and have no gyroscope rate')

def write_aris_position(nc_file, dragon, max_gap = 2.0):
    # Interpolates the dragon's position at depth onto the time of each frame and appends it to an existing NetCDF file, in UTM and in latitude and longitude
    # Frames outside the casts, or in a gap of more than max_gap seconds, get NaN

    location = dragon.adcp_location.values # UTM x, y, z of the ADCP, relative to x0 and y0
    valid = np.isfinite(location).all(axis=1) # Mark valid/invalid positions as boolean
    if valid.sum() < 2: # Make sure interpolation has at least two samples
        print('Warning: fewer than 2 valid dragon positions, not adding positions to ARIS file')
        return
    sample_times = dragon.time.values[valid].astype('datetime64[ns]') # Get time stamps of the positions
    x0, y0, zone = dragon.attrs['x0'], dragon.attrs['y0'], dragon.attrs['utm_zone'] # Get UTM origin and zone
    epsg = utm_epsg(zone, np.nanmean(dragon.latitude_polly.values)) # Get ESPG from UTM

    with netCDF4.Dataset(nc_file,'a') as nc: # Open the existing file to append, without rewriting the frames
        times = np.asarray(nc['time'][:]).astype('datetime64[ns]') # Read frame times, stored as nanoseconds since epoch
        x, y, z = [interp_value_onto_frames(times, sample_times, location[valid,k], max_gap) for k in range(3)] # Interpolate onto frame times
        missing = np.isnan(x) # Frames without a position
        latitude, longitude = np.full(x.size,np.nan), np.full(x.size,np.nan) # Initialize arrays
        latitude[~missing], longitude[~missing] = utm_to_lat_lon(x[~missing], y[~missing], epsg, x0=x0, y0=y0) # Convert back to latitude and longitude and store

        positions = {
            'x_dragon':  (x, 'meters', 'UTM x coordinate, relative to x0'),
            'y_dragon': (y, 'meters', 'UTM y coordinate, relative to y0'),
            'z_dragon': (z, 'meters', 'z coordinate (positive up, so negative below the surface), from the ADCP pressure sensor,'),
            'latitude_dragon': (latitude, 'degrees_north', 'latitude'),
            'longitude_dragon': (longitude, 'degrees_east', 'longitude'),
        }

        for name, (position, units, label) in positions.items(): # For each coordinate...
            if name not in nc.variables: # Create the variable if this file doesn't have one yet
                nc.createVariable(name,'f8',('time',),fill_value=np.nan) # Set per-frame variable
            var = nc[name]
            var.units = units # Set units
            var.notes = f'{label} of the ADCP at depth (adcp_location), interpolated onto the time of each frame, NaN outside the casts or across gaps over {max_gap} s. The offset between the ADCP and the ARIS is not applied' # Add metadata
            if name in ('x_dragon','y_dragon'): # Record the projection and origin
                var.utm_zone, var.epsg, var.x0, var.y0 = zone, epsg, x0, y0
            var[:] = position # Write interpolated position to frame

    n_missing = int(missing.sum()) # Count frames without a position
    if n_missing: # Throw warning if any frames have no position
        print(f'Warning: {n_missing} of {missing.size} frames are outside the casts or in a gap and have no position')

def write_aris_netcdf(mat_paths, nc_file, frequency, batch = 256, ctd = None, adcp = None):
    # Writes every recording into one NetCDF file, one recording at a time, so only one recording is ever held in memory
    # The file is created at its final size from the headers, then each recording is written into its own time slice

    # Establish dimensionality of NetCDF file
    headers = sorted([read_aris_header(path) for path in mat_paths],key=lambda h: h['start']) # Read the headers of each file and sort them by time
    n_beams = {h['n_beams'] for h in headers} # Check number of beams
    if len(n_beams) > 1: # Check that all files have same beam count
        raise ValueError(f'Recordings have different numbers of beams {n_beams}. Exiting runtime.')
    n_beams = n_beams.pop() # Turn n_beams to a plain number
    n_time = sum(h['n_frames'] for h in headers) # Find total number of frames
    n_bins = max(h['n_bins'] for h in headers) # Get largest number of bins

    # Write to a temporary name and rename at the end, so a crash never leaves a complete-looking file behind
    partial_file = nc_file.with_name(nc_file.name + '.partial')
    print(f'writing {len(headers)} recordings ({n_time} frames, {n_bins} bins, {n_beams} beams) to {nc_file.name}')

    # Create the netCDF dataset
    with netCDF4.Dataset(partial_file,'w') as nc:

        # Create fields and establish parameters
        nc.createDimension('time',n_time)
        nc.createDimension('bin',n_bins)
        nc.createDimension('beam',n_beams)
        nc.createVariable('bin','i4',('bin',))[:] = np.arange(n_bins)+1
        nc.createVariable('beam','i4',('beam',))[:] = np.arange(n_beams)+1
        time = nc.createVariable('time','i8',('time',))
        time.units = 'nanoseconds since 1970-01-01'
        time.calendar = 'proleptic_gregorian'
        time.source = FRAME_TIME_SOURCE # Times are read from the frame headers, not reconstructed from the frame rate

        # Create frame variable with built-in zlib compression
        frame = nc.createVariable(
            'frame','u1',('time','bin','beam'),
            zlib=True,complevel=1,chunksizes=(16,n_bins,n_beams),fill_value=False,
        )
        frame.coordinates = 'beam_angle'
        frame.padding_value = 0
        frame.notes = 'bins beyond number_of_bins for a frame are padding designated by a 0, not data'

        # Fill the netCDF file with each dataset piecemeal
        attributes = None # Storage for global attributes
        i = 0 # Initialize indexing
        for h in headers: # For each recording...
            print(f'converting {h["path"].name}') # Print header to console
            ds = convert_aris3000(h['path'],frequency=frequency) # Proc ess data
            n = ds.time.size # Get frame count
            n_file_bins = ds.bin.size # Get bin count

            # Create per-frame variables from first file only
            if attributes is None:
                for name, var in ds.data_vars.items():
                    if var.dims == ('time',):
                        nc.createVariable(name,var.dtype.newbyteorder('='),('time',)).setncatts(var.attrs)
                nc.createVariable('beam_angle','f8',('beam',))[:] = ds.beam_angle.values
                attributes = dict(ds.attrs)

            # Check to make sure subsequent files have the first variables as the first, or else issue warning
            elif ds.attrs != attributes:
                differing = [k for k in attributes if ds.attrs.get(k) != attributes[k]]
                print(f'Warning: attributes {differing} differ from the first recording, keeping the first values')

            # Convert datetime to unix time but in nanoseconds since epoch instead of seconds
            nc['time'][i:i+n] = (ds.time.values - np.datetime64('1970-01-01')).astype('timedelta64[ns]').astype('i8')
            for name, var in ds.data_vars.items():
                if var.dims == ('time',):
                    nc[name][i:i+n] = var.values

            # Write the frames in batches with padding
            data = ds.frame.values
            for j in range(0,n,batch): # For each batch of frames...
                block = np.zeros((min(batch,n-j),n_bins,n_beams),dtype='u1') # Copy the data
                block[:,:n_file_bins,:] = data[j:j+batch]
                frame[i+j:i+j+block.shape[0]] = block # Write to file

            i += n # Advance file
            del ds, data # Free memory

        if ctd is not None: # If CTD data was given...
            print('adding CTD depth for each frame')
            write_aris_depth(nc,ctd) # Write depth for each frame

        if adcp is not None: # If ADCP data was given...
            print('adding ADCP heading, pitch, and roll for each frame')
            write_aris_orientation(nc,adcp) # Write orientation for each frame
            print('adding ADCP gyroscope rates for each frame')
            write_aris_gyro(nc,adcp) # Write gyroscope rates for each frame

        nc.setncatts(attributes) # Write global attributes

    partial_file.replace(nc_file) # Rewrite file name to show that it's been completely and properly compiled

def update_aris_frame_times(nc, mat_paths):
    # Replaces the frame times of an existing ARIS NetCDF file, which were reconstructed from the frame rate, with the time of each frame from the raw .aris files
    # Recordings are put in the same order as when the file was written, by the start time in each .mat header

    headers = sorted([read_aris_header(path) for path in mat_paths], key=lambda h: h['start']) # Same order as write_aris_netcdf
    times = np.concatenate([read_aris_frame_times(h['path'].with_suffix('.aris'), h['n_frames'], h['n_beams'] * h['n_bins']) for h in headers]) # Time of every frame, recording by recording
    if times.size != nc.dimensions['time'].size: # The recordings must be the ones the file was written from
        raise ValueError(f'the .aris files hold {times.size} frames but the NetCDF file has {nc.dimensions["time"].size}')
    old = np.asarray(nc['time'][:]).astype('datetime64[ns]') # Reconstructed times, to report how far they were off
    shift = np.abs((times - old) / np.timedelta64(1, 's')) # Correction of each frame (s)
    nc['time'][:] = (times - np.datetime64('1970-01-01')).astype('timedelta64[ns]').astype('i8') # Write as nanoseconds since epoch
    nc['time'].source = FRAME_TIME_SOURCE # Mark the file as updated
    print(f'updated frame times, corrections up to {shift.max():.2f} s ({(shift > 0.1).sum()} of {shift.size} frames moved more than 0.1 s)')

# ==============================

# ====== Primary Function ======

def process_deployment_aris(deployment_path, aris_frequency,overwrite = False, ctd = None, adcp = None):

    aris_paths = sorted(deployment_path.rglob('*.aris'))

    # Skips macOS metadata files that cause error
    aris_paths = [
        path for path in aris_paths
        if path.parent.name != 'files_that_are_not_parsing' and not path.name.startswith('._')
    ]

    if not aris_paths:
        print('no .aris data found')
        return None

    mat_paths = [path.with_suffix('.mat') for path in aris_paths]
    file_base = [path.name.split('_')[0] for path in aris_paths]
    if not np.unique(file_base).size == 1:
        raise ValueError('more than 1 aris file base name found. code cannot handle this')
    file_base = file_base[0]
    nc_file = mat_paths[0].parent / f'{file_base}_aris.nc'

    if not overwrite and nc_file.is_file():
        print(f'Skipping matlab conversion to {nc_file.name}, already converted')

        with netCDF4.Dataset(nc_file,'a') as nc: # Open the existing file to append, without rewriting the frames
            times_updated = getattr(nc['time'], 'source', None) != FRAME_TIME_SOURCE # Files written before frame times were read have times reconstructed from the frame rate
            if times_updated: # If so...
                print(f'replacing the frame times of {nc_file.name} with the times in the .aris frame headers')
                update_aris_frame_times(nc, mat_paths) # Read the time of each frame

            if ctd is not None: # If CTD data was given...
                if 'depth' not in nc.variables or times_updated: # If depth isn't already included, or was interpolated at the old times...
                    print(f'adding CTD depth for each frame to {nc_file.name}')
                    write_aris_depth(nc,ctd) # Write depth for each frame

            if adcp is not None: # If ADCP data was given...
                if 'heading' not in nc.variables or times_updated: # If orientation isn't already included, or was interpolated at the old times...
                    print(f'adding ADCP heading, pitch, and roll for each frame to {nc_file.name}')
                    write_aris_orientation(nc,adcp) # Write orientation for each frame
                if 'gyro_x' not in nc.variables or times_updated: # If gyroscope rates aren't already included, or were interpolated at the old times...
                    print(f'adding ADCP gyroscope rates for each frame to {nc_file.name}')
                    write_aris_gyro(nc,adcp) # Write gyroscope rates for each frame

            stale = [name for name in ('x_dragon','y_dragon','z_dragon','latitude_dragon','longitude_dragon') if name in nc.variables]
            if times_updated and stale: # Positions were interpolated at the old times, and need the dragon dataset to redo
                for name in stale:
                    nc[name][:] = np.nan # Clear them rather than leave positions at the wrong times
                print(f'Warning: cleared the dragon positions in {nc_file.name}, they were at the old frame times. Delete or overwrite the dragon NetCDF file and rerun to recompute them')

    else:

        # Check for missing .mat files
        missing = [path.name for path in mat_paths if not path.is_file()]
        if missing:
            print(f'{missing} do not exist. please process with matlab first')
            return None
        write_aris_netcdf(mat_paths,nc_file,aris_frequency,ctd=ctd,adcp=adcp)


    # The full array can be larger than memory, data is only read when accessed
    return xr.open_dataset(nc_file)

# ==============================

