"""
config.py
---------
Central configuration for the free-viewing eye-tracking pipeline.

Content
--------
1. Paths
2. Subjects
3. Screen / hardware specs
4. Preprocessing
6. Visualisation — general
7. Visualisation — main sequence
8. Visualisation — fixation duration
9. Visualisation — saccade amplitude
10. Visualisation — saccade duration
11. Visualisation — angular histogram
12. Quality measures
"""

from pathlib import Path

# 1. PATHS
# =============================================================================
# Root directory of the BIDS dataset.
DATA_ROOT = Path("/scratch/data/2024FreeViewingMSCOCO")
# DATA_ROOT = Path(
#    r"C:\Users\chris\Documents\ArbeitUni\VIS_S-CCS\FreeViewing\BIDS"
# )  # TBD: Delete later

# If the ET (or EEG+ET) events input file is within a derivative folder, specify which one
# If raw data should be used set it to None
INPUT_DERIVATIVE = "custom-preprocessing"
# INPUT_DERIVATIVE = "in"
# Name of the subdirectory containing the events.tsv file: eeg vs misc
INPUT_SUBDIR = "eeg"
# INPUT_SUBDIR = "misc"
# INPUT_SUFFIX = "et_events"
INPUT_SUFFIX = "events"

OUTPUT_DERIVATIVE = "et-preprocessing"
OUTPUT_SUBDIR = "eeg"
OUTPUT_SUFFIX = "events"

PLOTS_SUBDIR = "plots"

# BIDS specs
SESSION = "ses-001"
TASK = "freeviewing"
# RUN = None # optional: 'None' if 'run'-specs are NOT in the filename
RUN = 1

# Subjects
# =============================================================================
# Default subject list processed when no --subjects argument is given:
# Format: list of strings, e.g. ["005", "006", "007"] or ["all"] for all subjects in the dataset.
# The subject list is used to find the input files in DATA_ROOT/sub-XXX/ses-001/misc/sub-XXX_ses-001_task-freeviewing_et_events.tsv
SUBJECTS = ["all"]
# SUBJECTS = ["007","029","061"]
# ["005"]
# [ "005", "006", "007", "009", "010", "011", "013", "016", "017", "018", "021", "022", "024", "025", "029", "030", "034", "035", "038", "043", "045", "060"]
# ["all"]

# Screen / hardware specs
# =============================================================================
# For more accessible documentation in config file
SCREEN_RES = [1920, 1080]
SCREEN_SIZE_MM = [552, 307]  # in mm (width, height)
SCREEN_DIST_MM = 729  # in mm
IMAGE_SIZE_PX = [
    947,
    710,
]  # stimulus image size in px (width, height), centred on the screen

# Preprocessing
# =============================================================================
# Half-window in ms around each blink event for flagging saccades as "blink saccade" in annotate_blink_saccades_in_df().
BLINK_WINDOW_MS = 50.0

# Whether to use non-binocularity as an exclusion criterion for saccades
BINOCULARITY_CRITERION = True
BINOCULAR_MATCHING_TOLERANCE = 20  # (in ms);  maximum allowed absolute difference in both onset and end time for two events to be labelled as matching

# Minimum saccade amplitude threshold (degrees)
# s. Hooge et al. (2022), Stage 1.
A_MIN = 0.5  # Saccades smaller than this are dropped.
T_MIN_FIX = 60
TEMPORAL_MERGE_THRESHOLD = 50  # must be integer or float (in ms); only fixations with a time difference < TEMPORAL_MERGE_THRESHOLD will be merged.
SPATIAL_MERGE_THRESHOLD = 1  # must be integer of float (in °); only fixations with a spatial distance < SPATIAL_MERGE_THRESHOLD will be merged;
# will be converted to pixels in main.py

# Generate Report (boolean): creates an html report
REPORT = True


# Visualisation — general
# =============================================================================
# Eye selection for all plots. Options: "all", "left", "right", "binocular" or "both" (same as "binocular"; for compatibility with `mne.io.read_raw_eyelink` function)
BY_EYE = "right"
# Quality plots: only the accuracy plots of ACCURACY_METHOD = "largest_overlap" use
# BY_EYE ("both"/"binocular" = left and right eye);
# "gaze_contingency" only has the left eye.

# Output figure file format. Options: "svg", "pdf", "eps"
OUT_FILE_FORMAT = "svg"


# Visualisation — main sequence
# =============================================================================
# Whether to include saccades flagged as 'near a blink' in the plotting.
# TRUE = Flagged Saccades are included in the plot
# FALSE = Flagged saccades are dropped
# "highlight" = Flagges saccades are highlighted in the plot
INCLUDE_BLINK_SAC = "highlight"


# Visualisation — fixation duration
# =============================================================================
# drop implausibly short fixations. Pass 'None' for no threshold.
# FIX_DUR_MIN_MS = 60
FIX_DUR_MIN_MS = 0

# drop implausibly long fixations. Pass 'None' for no threshold.
# FIX_DUR_MAX_MS = 1000
FIX_DUR_MAX_MS = 10000


# Visualisation — saccade amplitude
# =============================================================================
# Max amplitude (deg). Pass 'None' for no threshold.
# SAC_AMP_MAX_DEG = 40
SAC_AMP_MAX_DEG = 100


# Visualisation — saccade duration
# =============================================================================
# Max duration (ms). . Pass 'None' disable clipping
# SAC_DUR_MAX_MS = 120
SAC_DUR_MAX_MS = 500


# Dropout statistics in Plotting
# =============================================================================
# If True: compute and display dropout statistics in the summary figure
DROPOUT_STATS = True

# Quality measures (et_quality)
# =============================================================================
# Input: recording with gaze channels and annotations, read with MNE:
# DATA_ROOT/derivatives/QUALITY_INPUT_DERIVATIVE/sub-XXX/SESSION/QUALITY_INPUT_SUBDIR/sub-XXX_..._{QUALITY_INPUT_SUFFIX}
QUALITY_INPUT_DERIVATIVE = "custom-preprocessing"
QUALITY_INPUT_SUBDIR = "eeg"
QUALITY_INPUT_SUFFIX = "proc-clean_raw.fif"  # file ending incl. extension (.fif, or .asc for EyeLink files)

# Output: subfolder of the et-preprocessing output derivative:
# DATA_ROOT/derivatives/OUTPUT_DERIVATIVE/QUALITY_SUBDIR/sub-XXX/SESSION/OUTPUT_SUBDIR/
# (+ quality_summary.tsv of all subjects in DATA_ROOT/derivatives/OUTPUT_DERIVATIVE/QUALITY_SUBDIR/)
QUALITY_SUBDIR = "quality"

# Which gaze data is used for the accuracy at the fixation dot. Options:
# "gaze_contingency" = samples that passed the gaze-contingency test of the experiment (left eye)
# "largest_overlap"  = fixation with the largest overlap with the fixation-dot window (both eyes)
ACCURACY_METHOD = "largest_overlap"

# trigger texts of the experiment (script.opensesame)
DOT_LABEL = (
    "Fixation dot shown"  # fixation dot (also matches "... again due to recalibration")
)
STIM_LABEL = "Stimulus image shown"  # stimulus image onset
STIM_END_LABEL = "Stimulus end"  # end of the stimulus presentation

# gaze-contingency test of the experiment (`wait_for_centre_gaze` in script.opensesame):
# the gaze must stay within GAZE_TOLERANCE_PX of the screen centre for more than GAZE_HOLD_MS
GAZE_TOLERANCE_PX = 44  # in px
GAZE_HOLD_MS = 650  # in ms

# eye-tracking channels in the Raw object (.fif or .asc read with MNE)
GAZE_CHANNELS = ["xpos_left", "ypos_left", "xpos_right", "ypos_right"]
