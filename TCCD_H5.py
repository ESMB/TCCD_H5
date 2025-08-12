import os
import numpy as np
import h5py
from fretbursts import loader
import matplotlib.pyplot as plt
import csv
import multipletau  # Ensure this package is installed
import scipy.optimize as opt
import math
import pandas as pd



# Set the bin size for time trace data (this is multipled by bin-size saved at)
bin_size = 100


# List to store paths for analysis
pathlist = []

# The root path where results will be stored
path_root = "/Users/Mathew/Documents/Current analysis/PBS_Ab/"

# Filenmane contains

filename='1nM'

# Append the folder path to the list for processing
pathlist.append("/Users/Mathew/Documents/Current analysis/PBS_Ab/")


# Thresholds and other constants for the analysis
channelA_thresh = 14  # Threshold for Channel A (Green)
channelB_thresh = 19  # Threshold for Channel B (Red)
channelA_AF = 0  # Autofluorescence correction for Channel A
channelB_AF = 0  # Autofluorescence correction for Channel B
xtalk = 0  # Cross-talk from A to B
size_split_med = 5  # Size split for medium aggregates
size_split_lar = 20  # Size split for large aggregates


def plot_histograms():
    # Determine indices where each type of event occurs
    coincident_indices = np.where(np.logical_and(channelA_arr > channelA_thresh, channelB_arr > channelB_thresh))[0]
    channelA_only_indices = np.where(np.logical_and(channelA_arr > channelA_thresh, channelB_arr <= channelB_thresh))[0]
    channelB_only_indices = np.where(np.logical_and(channelA_arr <= channelA_thresh, channelB_arr > channelB_thresh))[0]

    # Define a helper function to create line plots for event indices
    def plot_event_line(event_indices, color, label, filename):
        counts, bin_edges = np.histogram(event_indices, bins=100)
        bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
        plt.plot(bin_centers, counts, linestyle='-', color=color, label=label)
        plt.xlabel('Row Index')
        plt.ylabel('Frequency')
        plt.title(f'Line Plot of {label}')
        plt.legend()
        plt.savefig(os.path.join(path, filename))
        plt.show()

    # Plot line plot of indices for coincident events
    plot_event_line(coincident_indices, 'purple', 'Coincident Events', 'coincident_events_line.pdf')

    # Plot line plot of indices for Channel A only events
    plot_event_line(channelA_only_indices, 'green', 'Channel A Only Events', 'channelA_only_events_line.pdf')

    # Plot line plot of indices for Channel B only events
    plot_event_line(channelB_only_indices, 'red', 'Channel B Only Events', 'channelB_only_events_line.pdf')




def maxQ():

    q_vals = np.zeros((20, 20))  # Initialize array for storing Q values

    for A in range(20):
        for B in range(20):
            # Total events for each threshold level
            channelA_only_events = channelA_arr[channelA_arr > A]
            channelB_only_events = channelB_arr[channelB_arr > B]
            # Coincident events where both channels are above thresholds
            channelA_events = channelA_arr[np.logical_and(channelA_arr > A, channelB_arr > B)]

            # Shuffle Channel B for chance event calculations
            channelB_shuffle = channelB_arr.copy()
            np.random.shuffle(channelB_shuffle)
            channelA_chance = channelA_arr[np.logical_and(channelA_arr > A, channelB_shuffle > B)]

            # Calculate Q value
            var_real_events = float(len(channelA_events))
            var_A_events = float(len(channelA_only_events))
            var_B_events = float(len(channelB_only_events))
            var_chance_events = float(len(channelA_chance))
            Q = (var_real_events - var_chance_events) / (var_A_events + var_B_events - (var_real_events - var_chance_events))

            # Store Q value
            q_vals[A][B] = Q

    # Find maximum Q and corresponding thresholds
    maximum_Q = np.amax(q_vals)
    result = np.where(q_vals == maximum_Q)
    ThresholdA, ThresholdB = result

    print(f'The maximum value of Q is {maximum_Q:.3f}, with a threshold of {ThresholdA} in channel A, and {ThresholdB} in channel B.')

    # Plot the Q values as a contour plot
    plt.contourf(q_vals, 20, origin='lower')
    cbar = plt.colorbar()
    plt.xlabel("Channel B Threshold")
    plt.ylabel("Channel A Threshold")
    cbar.ax.set_ylabel('Q')
    plt.show()

# DataFrame to store output metrics
Output_all = pd.DataFrame(columns=[
    'Path', 'Number_of_files', 'Threshold_A', 'Threshold_B', 'Events_A', 'Events_B', 'Events_coincindent',
    'Events_chance', 'Q', 'Total_Intensity_mean', 'Total_Intensity_SD', 'Total_Intensity_med', 
    'Intensity_A_mean', 'Intensity_A_SD', 'Intensity_A_med', 'Intensity_B_mean', 'Intensity_B_SD', 'Intensity_B_med',
    'Sizes_mean', 'Sizes_SD', 'Sizes_med', 'A_ave', 'B_ave', 'small', 'medium', 'large', 'monomer_in_agg'])


# Function to list all HDF5 files in the specified folder
def list_h5_files(folder_path, text):
    """
    List all .h5 files in the specified folder that contain specific text in their filename.

    Parameters:
    folder_path (str): Path to the folder containing HDF5 files.
    text (str): Specific text to look for in the filenames.

    Returns:
    list: A list of file paths for .h5 files containing the specified text.
    """
    return [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.h5') and text in f]


# Function to extract photon data from an HDF5 file
def extract_photon_data(file_name, offset=0):
    with h5py.File(file_name, 'r') as f:
        # Load detector and timestamp data
        detectors = f['photon_data/detectors'][...]
        timestamps = f['photon_data/timestamps'][...] + offset

        # Load spectral channels
        spectral_ch1 = f['photon_data/measurement_specs/detectors_specs/spectral_ch1'][0]
        spectral_ch2 = f['photon_data/measurement_specs/detectors_specs/spectral_ch2'][0]

        # Separate photon data by channel
        channel_1_data = timestamps[detectors == spectral_ch1]
        channel_2_data = timestamps[detectors == spectral_ch2]

        return channel_1_data, channel_2_data, np.max(timestamps)

    # Function to create a time trace from timestamps
def create_time_trace(timestamps, bin_size,min_time,max_time):
    
    
    # Calculate number of bins based on range and bin size
    num_bins = (max_time - min_time) // bin_size + 1
    
    # Use np.bincount for efficient counting
    indices = ((timestamps - min_time) // bin_size).astype(int)
    trace = np.bincount(indices, minlength=num_bins)
    
    # Calculate corresponding time bins
    time_bins = min_time + bin_size * np.arange(num_bins)

    return trace, time_bins

# Function to explore the contents of an HDF5 file
def explore_h5_file(filename):
    with h5py.File(filename, 'r') as f:
        def print_attrs(name, obj):
            print(f"\n{name}:")
            for key, value in obj.attrs.items():
                print(f"  Attribute: {key} = {value}")

        f.visititems(print_attrs)


for folder_name in pathlist:
    # Get list of all HDF5 files
    file_list = list_h5_files(folder_name,filename)
    num=len(file_list)
    path=folder_name
    print(file_list)
    # Initialize lists to hold all channel data
    all_channel_1_data = []
    all_channel_2_data = []
    offset = 0
    
    # Loop through each file and extract data
    for file_name in file_list:
        channel_1_data, channel_2_data, max_timestamp = extract_photon_data(file_name, offset)
        all_channel_1_data.append(channel_1_data)
        all_channel_2_data.append(channel_2_data)
        
        # Update offset for the next file
        offset = max_timestamp + 1
    
    # Concatenate all data from different files
    all_channel_1_data = np.concatenate(all_channel_1_data)
    all_channel_2_data = np.concatenate(all_channel_2_data)
    
    
    # Maximum bins
    max_ch1 = np.max(all_channel_1_data)
    max_ch2 = np.max(all_channel_2_data)

    overall_max = max(max_ch1, max_ch2)
    
    # Create time traces for each channel
    trace_ch1, time_bins_ch1 = create_time_trace(all_channel_1_data, bin_size,0,overall_max)
    trace_ch2, time_bins_ch2 = create_time_trace(all_channel_2_data, bin_size,0,overall_max)
    
    
    # Plot the time traces
    plt.figure(figsize=(12, 6))
    # Uncomment the following lines for time-based plots
    # plt.plot(time_bins_ch1, trace_ch1, label='Channel 1', alpha=0.7)
    # plt.plot(time_bins_ch2, trace_ch2, label='Channel 2', alpha=0.7)
    plt.plot(trace_ch1, label='Channel 1', alpha=0.7)
    plt.plot(trace_ch2, label='Channel 2', alpha=0.7)
    plt.xlim(0, 8000)
    plt.xlabel('Time (units)')
    plt.ylabel('Photon Count')
    plt.title('Photon Time Traces')
    plt.legend()
    plt.show()
    
    # Adjust data for autofluorescence and crosstalk
    channelB_arr = (trace_ch2 - xtalk * trace_ch1) - channelB_AF
    channelA_arr = trace_ch1 - channelA_AF
 
    # Identify events based on defined thresholds
    channelA_only_events = channelA_arr[channelA_arr > channelA_thresh]
    channelB_only_events = channelB_arr[channelB_arr > channelB_thresh]
    channelA_events = channelA_arr[np.logical_and(channelA_arr > channelA_thresh, channelB_arr > channelB_thresh)]
    channelB_events = channelB_arr[np.logical_and(channelA_arr > channelA_thresh, channelB_arr > channelB_thresh)]
 
    # Calculate non-coincident events
    channelA_only_minus_events = channelA_arr[np.logical_and(channelA_arr > channelA_thresh, channelB_arr < channelB_thresh)]
    channelB_only_minus_events = channelB_arr[np.logical_and(channelA_arr < channelA_thresh, channelB_arr > channelB_thresh)]
 
    # Calculate channel brightness
    channelA_brightness = channelA_only_minus_events.mean()
    channelB_brightness = channelB_only_minus_events.mean()
 
    # Statistical measures for coincident events in each channel
    channelA_mean = channelA_events.mean() if len(channelA_events) > 0 else 0
    channelA_SD = channelA_events.std() if len(channelA_events) > 0 else 0
    channelA_med = np.median(channelA_events) if len(channelA_events) > 0 else 0
 
    channelB_mean = channelB_events.mean() if len(channelB_events) > 0 else 0
    channelB_SD = channelB_events.std() if len(channelB_events) > 0 else 0
    channelB_med = np.median(channelB_events) if len(channelB_events) > 0 else 0
 
    # Shuffle Channel B for chance events calculation
    channelB_shuffle = channelB_arr.copy()
    np.random.shuffle(channelB_shuffle)
 
    # Chance event calculations
    channelA_chance = channelA_arr[np.logical_and(channelA_arr > channelA_thresh, channelB_shuffle > channelB_thresh)]
    channelB_chance = channelB_shuffle[np.logical_and(channelA_arr > channelA_thresh, channelB_shuffle > channelB_thresh)]
 
    # Calculate Q value
    var_real_events = float(len(channelA_events))
    var_A_events = float(len(channelA_only_events))
    var_B_events = float(len(channelB_only_events))
    var_chance_events = float(len(channelA_chance))
    Q = (var_real_events - var_chance_events) / (var_A_events + var_B_events - (var_real_events - var_chance_events))
 
    # Summary of events
    print(f'There were {var_A_events} A events, {var_B_events} B events, {var_real_events} coincidence events, and {var_chance_events} chance events. Q = {Q:.3f}.')
 
    # Logarithmic ratio of intensities
    ln_events = np.log(channelB_events / channelA_events)
    ln_chance = np.log(channelB_chance / channelA_chance)
 
    # Plot histograms of real vs chance events
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = "12"
    plt.figure(figsize=(8, 6))
    plt.hist(ln_events, bins=60, range=[-3, 3], rwidth=0.9, ec='black', color='#ff0000', alpha=0.8, label="Real Events")
    plt.hist(ln_chance, bins=60, range=[-3, 3], rwidth=0.9, ec='black', color='#cccccc', alpha=0.5, label="Chance Events")
    plt.text(0.05, 0.90, f'Q = {Q:.3f}', transform=plt.gca().transAxes)
    plt.legend(loc='upper right')
    plt.xlabel('Z=$ln(I_{B}/I_{A}$)')
    plt.ylabel('Number of events')
    plt.savefig(os.path.join(path, 'lnz.pdf'))
    plt.show()
 
    # Invert channel B for plot visualization
    channelB_arr_inv = channelB_arr * -1
 
    # Plot intensity traces for both channels
    plt.plot(channelA_arr, color='green')
    plt.plot(channelB_arr_inv, color='red')
    plt.xlabel('Bin number')
    plt.ylabel('Intensity (photons)')
    plt.xlim(0, 10000)
    plt.ylim(-50, 50)
    plt.savefig(os.path.join(path, 'example_trace.pdf'))
    plt.show()
 
    # Plot histogram of total intensity
    total_intensity = channelB_events + channelA_events
    plt.hist(total_intensity, bins=60, range=[0, 1000], rwidth=0.9, ec='black', color='#ff0000', alpha=0.8)
    plt.yscale('log')
    plt.xlabel('Total intensity (photons)')
    plt.ylabel('Number of events')
    plt.savefig(os.path.join(path, 'Intensity.pdf'))
    plt.show()
    
    
    
    # Plot histogram of red events
    total_intensity = channelA_only_minus_events 
    plt.hist(total_intensity, bins=60, range=[0, 1000], rwidth=0.9, ec='black', color='#00ff00', alpha=0.8)
    plt.yscale('log')
    plt.xlabel('Total green intensity (photons)')
    plt.ylabel('Number of events')
    plt.savefig(os.path.join(path, 'Green_Intensity.pdf'))
    plt.show()
    
    # Plot histogram of red events
    total_intensity = channelB_only_minus_events 
    plt.hist(total_intensity, bins=60, range=[0, 1000], rwidth=0.9, ec='black', color='#ff0000', alpha=0.8)
    plt.yscale('log')
    plt.xlabel('Total red intensity (photons)')
    plt.ylabel('Number of events')
    plt.savefig(os.path.join(path, 'Red_Intensity.pdf'))
    plt.show()
    
 
    # Calculate mean, standard deviation, and median of total intensity
    total_mean = total_intensity.mean() if len(total_intensity) > 0 else 0
    total_SD = total_intensity.std() if len(total_intensity) > 0 else 0
    total_med = np.median(total_intensity) if len(total_intensity) > 0 else 0
 
    # Approximate size calculation based on brightness
    sizes = channelB_events / channelB_brightness + channelA_events / channelA_brightness
    plt.hist(sizes, bins=20, range=[0, 50], rwidth=0.9, ec='black', color='#ff0000', alpha=0.8)
    plt.yscale('log')
    plt.xlabel('Approximate size (monomers)')
    plt.ylabel('Number of events')
    plt.savefig(os.path.join(path, 'Sizes.pdf'))
    plt.show()
 
    # Calculate event sizes
    events_monomer = sum(sizes)
 
    sizes_small = sizes[sizes < size_split_med]
    sizes_med = sizes[np.logical_and(sizes < size_split_lar, sizes > size_split_med)]
    sizes_large = sizes[sizes > size_split_lar]
 
    # Number of events by size category
    small_num = len(sizes_small)
    med_num = len(sizes_med)
    large_num = len(sizes_large)
 
    # Mean, standard deviation, and median of sizes
    sizes_mean = sizes.mean() if len(sizes) > 0 else 0
    sizes_SD = sizes.std() if len(sizes) > 0 else 0
    sizes_med = np.median(sizes) if len(sizes) > 0 else 0
 
    # Append processing results to DataFrame
    Output_all = pd.concat([Output_all, pd.DataFrame([{
        'Path': path, 'Number_of_files': num, 'Threshold_A': channelA_thresh,
        'Threshold_B': channelB_thresh, 'Events_A': var_A_events, 'Events_B': var_B_events,
        'Events_coincindent': var_real_events, 'Q': Q, 'Events_chance': var_chance_events,
        'Total_Intensity_mean': total_mean, 'Total_Intensity_SD': total_SD, 'Total_Intensity_med': total_med,
        'Intensity_A_mean': channelA_mean, 'Intensity_A_SD': channelA_SD, 'Intensity_A_med': channelA_med,
        'Intensity_B_mean': channelB_mean, 'Intensity_B_SD': channelB_SD, 'Intensity_B_med': channelB_med,
        'Sizes_mean': sizes_mean, 'Sizes_SD': sizes_SD, 'Sizes_med': sizes_med, 'A_ave': channelA_brightness,
        'B_ave': channelB_brightness, 'small': small_num, 'medium': med_num, 'large': large_num,
        'monomer_in_agg': events_monomer
    }])], ignore_index=True)
 
    # Save the output DataFrame to a CSV file
    Output_all.to_csv(os.path.join(path_root, 'all_metrics_green.csv'), sep='\t')
 
    # Plot a 2D histogram of Channel A and B events
    x_bins = np.linspace(10, 100, 20)
    y_bins = np.linspace(10, 200, 20)
    plt.hist2d(channelA_events, channelB_events, bins=[x_bins, y_bins], cmap=plt.cm.Greys)
    plt.colorbar()
    plt.savefig(os.path.join(path, '2D_Sizes.pdf'))
    plt.show()
    
    plot_histograms()
