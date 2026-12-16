"""
Free-viewing eye-tracking pipeline. Per subject: quality measures -> preprocessing
(+ report) -> visualisation. Settings: config.py. Run from the project root:

    python -m scripts.et_preprocessing.main                          (all steps)
    python -m scripts.et_preprocessing.main --subjects 005 --overwrite
    python -m scripts.et_preprocessing.main --steps quality --subjects 005
    python -m scripts.et_preprocessing.main --steps visualisation --show_plots

--overwrite redoes preprocessing + report even if the merged TSV exists.
"""

import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mne.io

from .config import (
    SCREEN_DIST_MM,
    SCREEN_RES,
    SCREEN_SIZE_MM,
    IMAGE_SIZE_PX,
    DOT_LABEL,
    STIM_LABEL,
    STIM_END_LABEL,
    GAZE_TOLERANCE_PX,
    GAZE_HOLD_MS,
    GAZE_CHANNELS,
)
from .graphs import EYE_COLORS
from .plotting import EYE_MAPPING, GAZE_MAPPING

logger = logging.getLogger(__name__)


# Settings (derived values and labels only; adjustable settings are in config.py)
# =============================================================================
CX, CY = (
    SCREEN_RES[0] / 2,
    SCREEN_RES[1] / 2,
)  # screen centre = fixation dot, in EyeLink px

EYE_LABELS = {"L": "left eye", "R": "right eye", "binocular": "both eyes"}
PRECISION_LABELS = {"sd_deg": "SD (deg)", "rms_s2s_deg": "RMS-S2S (deg)"}


# =============================================================================
# Loading and preprocessing
# =============================================================================
def load_data(path: Path) -> mne.io.BaseRaw:
    """
    Load an eye-tracking recording as an MNE Raw object.

    Args:
        path (Path): proc-clean_raw.fif (preprocessed, 250 Hz) or EyeLink .asc file (raw, 1000 Hz).
    Returns:
        mne.io.BaseRaw: gaze/pupil channels and annotations (fixations, saccades, blinks, triggers).
    """
    path = Path(path)
    if path.suffix == ".asc":
        return mne.io.read_raw_eyelink(path, verbose="error")
    return mne.io.read_raw_fif(path, preload=False, verbose="error")


def preprocess(raw: mne.io.BaseRaw) -> pd.DataFrame:
    """
    Convert an MNE Raw object to a single DataFrame with all events and samples.

    Args:
        raw (mne.io.BaseRaw): gaze/pupil channels and annotations (fixations, saccades, blinks, triggers).
    Returns:
        pd.DataFrame: all events and samples, sorted by time, with NaN where a column does not apply.
    """

    # annotations: onset, duration, description, ch_names
    annot = pd.DataFrame(
        {
            "onset": raw.annotations.onset,
            "duration": raw.annotations.duration,
            "description": raw.annotations.description,
            "ch_names": raw.annotations.ch_names,
        }
    )

    # samples: onset, trial_type, xpos_left, ypos_left, xpos_right, ypos_right
    samples = pd.DataFrame(raw.get_data(picks=GAZE_CHANNELS).T, columns=GAZE_CHANNELS)
    samples.insert(0, "onset", raw.times + raw.first_time)
    samples.insert(1, "trial_type", "sample")

    # check for the Eye Tracking events; they carry the prefix 'ET_' (in the fif file only)
    prefix = (
        "ET_" if any(d.startswith("ET_") for d in raw.annotations.description) else ""
    )

    # triggers: block and trial numbers
    triggers = annot[annot["description"].str.startswith(prefix + "trigger=")].copy()
    triggers["block"] = (
        triggers["description"].str.extract(r"block=(\d+)", expand=False).astype(int)
    )
    triggers["trial"] = (
        triggers["description"].str.extract(r"trial=(-?\d+)", expand=False).astype(int)
    )
    triggers["trial_type"] = "trigger"

    # fixations per eye: average gaze position was already taken from samples during the fixation
    # from the annotations: trial_type, eye, onset, duration, end_time
    fixations = annot[annot["description"] == prefix + "fixation"].copy()
    fixations = fixations.drop(columns="description")
    fixations["trial_type"] = "fixation"
    fixations["eye"] = fixations["ch_names"].apply(
        lambda ch: "L" if "xpos_left" in ch else "R"
    )
    fixations["end_time"] = fixations["onset"] + fixations["duration"]
    # from the samples, compute the average gaze position during each fixation (NaN if no samples in the fixation)
    t = samples["onset"].to_numpy()
    fix_avg_x, fix_avg_y = [], []
    for fix in fixations.itertuples():
        # first sample of the fixation, and one past its last sample (t is sorted)
        i0 = np.searchsorted(t, fix.onset, side="left")
        i1 = np.searchsorted(t, fix.end_time, side="right")
        if fix.eye == "L":
            x_col, y_col = "xpos_left", "ypos_left"
        else:
            x_col, y_col = "xpos_right", "ypos_right"

        fix_avg_x.append(samples[x_col].iloc[i0:i1].mean())
        fix_avg_y.append(samples[y_col].iloc[i0:i1].mean())

    fixations["fix_avg_x"], fixations["fix_avg_y"] = fix_avg_x, fix_avg_y

    # trial windows: last fixation dot (after a possible recalibration) -> stimulus end ---
    dots = triggers[triggers["description"].str.contains(DOT_LABEL)]
    stim_ends = triggers[triggers["description"].str.contains(STIM_END_LABEL)]
    stim_ends = stim_ends.rename(columns={"onset": "window_end"})
    windows = dots.groupby(["block", "trial"], as_index=False)["onset"].max()
    windows = windows.rename(columns={"onset": "window_start"})
    windows = windows.merge(
        stim_ends[["block", "trial", "window_end"]], on=["block", "trial"]
    ).sort_values("window_start")

    def add_block_trial(df):
        """Help function to add block and trial numbers to a DataFrame of events or samples."""
        df["block"] = np.nan
        df["trial"] = np.nan
        for w in windows.itertuples(index=False):
            in_window = (df["onset"] >= w.window_start) & (df["onset"] <= w.window_end)
            df.loc[in_window, ["block", "trial"]] = [w.block, w.trial]
        return df

    samples, fixations = add_block_trial(samples), add_block_trial(fixations)

    # everything in one DataFrame (NaN where a column does not apply), sorted by time
    events = pd.concat([triggers, fixations, samples], ignore_index=True).drop(
        columns="ch_names"
    )
    events = events.sort_values("onset", kind="stable").reset_index(drop=True)
    events[["block", "trial"]] = events[["block", "trial"]].astype("Int64")
    events["trial_type"] = events["trial_type"].astype("category")
    cols = [
        "onset",
        "duration",
        "end_time",
        "trial_type",
        "eye",
        "block",
        "trial",
        "fix_avg_x",
        "fix_avg_y",
        *GAZE_CHANNELS,
        "description",
    ]
    return events[cols]


# =============================================================================
# pixels -> visual angle
# =============================================================================
def px_to_mm(x_px, y_px, screen_res=SCREEN_RES, screen_size_mm=SCREEN_SIZE_MM):
    """
    Convert EyeLink pixel coordinates (origin top-left, y down)
    to millimetres relative to the screen centre (y up).

    Returns: (x_mm, y_mm)
    """
    x_px = np.asarray(x_px, dtype=float)
    y_px = np.asarray(y_px, dtype=float)

    # shift origin to the screen centre and convert px -> mm
    x_mm = (x_px - screen_res[0] / 2) * screen_size_mm[0] / screen_res[0]
    y_mm = (screen_res[1] / 2 - y_px) * screen_size_mm[1] / screen_res[1]

    return x_mm, y_mm


def unit_vector(
    x_px,
    y_px,
    screen_res=SCREEN_RES,
    screen_size_mm=SCREEN_SIZE_MM,
    screen_dist_mm=SCREEN_DIST_MM,
):
    """
    Unit gaze-direction vector(s) for EyeLink pixel positions.
    Eye at origin, screen centre on the z-axis.

    Returns: array of shape (..., 3)
    """
    # pixel -> millimetres
    x_mm, y_mm = px_to_mm(
        x_px, y_px, screen_res=screen_res, screen_size_mm=screen_size_mm
    )

    # 3D vector (x_mm, y_mm, D) from the eye to the point on the screen
    v = np.stack([x_mm, y_mm, np.full_like(x_mm, screen_dist_mm)], axis=-1)

    # normalise to length 1
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angular_distance_deg(u, v):
    """Angle in degrees between unit vectors u and v (arrays of shape (..., 3))."""
    # dot product along the last axis, clipped to [-1, 1] (rounding can push it slightly above 1)
    dot = np.clip(np.sum(u * v, axis=-1), -1, 1)
    return np.degrees(np.arccos(dot))


def px_angular_distance_deg(x1, y1, x2, y2):
    """Angle in degrees between two screen positions given in EyeLink pixels."""
    return angular_distance_deg(unit_vector(x1, y1), unit_vector(x2, y2))


# =============================================================================
# Accuracy at the fixation dot
# =============================================================================
def fixation_dot_windows(triggers: pd.DataFrame) -> pd.DataFrame:
    """
    One window per trial: from the LAST fixation dot (after a possible recalibration) to the stimulus onset.

    Args:
        triggers (pd.DataFrame): trigger rows of `preprocess` (columns 'onset', 'description', 'block', 'trial').
    Returns:
        pd.DataFrame: one row per trial (block, trial, dot_onset, stim_onset)
    """
    dots = triggers[triggers["description"].str.contains(DOT_LABEL)].rename(
        columns={"onset": "dot_onset"}
    )
    stims = triggers[triggers["description"].str.contains(STIM_LABEL)].rename(
        columns={"onset": "stim_onset"}
    )

    # pair every fixation dot with the stimulus of the SAME block and trial
    windows = stims[["block", "trial", "stim_onset"]].merge(
        dots[["block", "trial", "dot_onset"]], on=["block", "trial"]
    )

    # several dots for one stimulus (recalibration) -> only take the last one
    windows = windows.groupby(["block", "trial", "stim_onset"], as_index=False).agg(
        dot_onset=("dot_onset", "max")
    )
    return windows[["block", "trial", "dot_onset", "stim_onset"]]


def fixation_cross_accuracy_gaze_contingency(
    samples: pd.DataFrame,
    triggers: pd.DataFrame,
    fixations: pd.DataFrame = None,
    target_x=CX,
    target_y=CY,
) -> pd.DataFrame:
    """
    Accuracy from the samples that passed the gaze-contingency test of the experiment.

    Per trial (last fixation dot -> stimulus onset): select the first set of consecutive LEFT-eye
    samples within GAZE_TOLERANCE_PX of the centre, with an aggregated duration > GAZE_HOLD_MS.
    Accuracy = angular distance (deg) between the samples mean and the fixation dot.

    Args:
        samples (pd.DataFrame): eye tracking samples.
        triggers (pd.DataFrame): trigger events.
        fixations (pd.DataFrame): fixation events (not used by this method, but needed for the function signature to match the other accuracy methods).
        target_x, target_y (float): position of the fixation dot in px. Defaults to the screen centre.

    Returns:
        pd.DataFrame: one row per trial; cols = [block, trial, dot_onset, stim_onset, eye,
            gaze_x, gaze_y, accuracy]
    """

    accuracies = []
    for block, trial, dot_onset, stim_onset in fixation_dot_windows(
        triggers
    ).itertuples(index=False):
        in_window = samples[
            (samples["onset"] > dot_onset) & (samples["onset"] < stim_onset)
        ].copy()

        # gaze contingency test: find the time when the gaze was inside the GAZE_TOLERANCE_PX radius around the center for > 650 ms
        # distance of every LEFT-eye sample to the fixation dot (the test used the left eye)
        # TODO: find a solution for the right eye. The experiment only tested the left
        #       eye, so this method only gives the left eye (see the eye loop below).
        in_window["distance"] = np.sqrt(
            (in_window["xpos_left"] - target_x) ** 2
            + (in_window["ypos_left"] - target_y) ** 2
        )
        in_window["dot_fixated"] = in_window["distance"] < GAZE_TOLERANCE_PX

        # take the time
        start_time = None
        end_time = None
        for time, dot_fixated in in_window[["onset", "dot_fixated"]].itertuples(
            index=False
        ):
            if dot_fixated:
                if start_time is None:
                    start_time = time
                elif time - start_time > GAZE_HOLD_MS / 1000:
                    end_time = time
                    acc_samples = in_window[
                        (in_window["onset"] >= start_time)
                        & (in_window["onset"] <= end_time)
                    ]

                    # accuracy = angular distance between the mean gaze position and the fixation dot,
                    # one row per eye (long format, as expected by the plots and the summary)
                    # TODO (right eye): e.g. add ("R", "xpos_right", "ypos_right")
                    # (same time window; the right eye itself was not tested)
                    for eye, x_col, y_col in [("L", "xpos_left", "ypos_left")]:
                        gaze_x = acc_samples[x_col].mean()
                        gaze_y = acc_samples[y_col].mean()
                        accuracies.append(
                            {
                                "block": block,
                                "trial": trial,
                                "dot_onset": dot_onset,
                                "stim_onset": stim_onset,
                                "eye": eye,
                                "gaze_x": gaze_x,
                                "gaze_y": gaze_y,
                                "accuracy": float(
                                    px_angular_distance_deg(
                                        gaze_x, gaze_y, target_x, target_y
                                    )
                                ),
                            }
                        )
                    break
            else:
                start_time = None

    # TBD: align with the fixations such that the accuracy is assigned to the fixation that overlaps the window (last fixation dot -> stimulus onset)

    accuracies_df = pd.DataFrame(accuracies)
    return accuracies_df


def fixation_cross_accuracy_largest_overlap(
    triggers: pd.DataFrame,
    fixations: pd.DataFrame,
    samples: pd.DataFrame = None,
    target_x=CX,
    target_y=CY,
) -> pd.DataFrame:
    """
    Accuracy from the EyeLink fixation with the largest overlap (per eye).

    Per trial and eye: the fixation that overlaps [last fixation dot, stimulus onset)
    the most.
    Accuracy = angular distance (deg) between its mean position (whole fixation) and the fixation dot.
    Not checked against the gaze contigency criterion.

    Args:
        triggers (pd.DataFrame): trigger events.
        fixations (pd.DataFrame): fixation events.
        samples (pd.DataFrame): eye tracking samples (not used by this method, but needed for the function signature to match the other accuracy methods).
        target_x, target_y (float): position of the fixation dot in px. Defaults to the screen centre.

    Returns:
        pd.DataFrame: one row per trial and eye (block, trial, dot_onset, stim_onset, eye, gaze_x, gaze_y, accuracy,
            plus onset, duration and overlap (s) of the selected fixation)
    """
    best_fixations = []
    for block, trial, dot_onset, stim_onset in fixation_dot_windows(
        triggers
    ).itertuples(index=False):
        # fixations that overlap the window [dot_onset, stim_onset)
        in_window = fixations[
            (fixations["end_time"] > dot_onset) & (fixations["onset"] < stim_onset)
        ].copy()

        # overlap (s) = part of the fixation that lies inside the window
        in_window["overlap"] = in_window["end_time"].clip(upper=stim_onset) - in_window[
            "onset"
        ].clip(lower=dot_onset)

        # per eye: keep the fixation with the largest overlap
        best = in_window.sort_values("overlap").groupby("eye").tail(1)
        if not best.empty:
            best_fixations.append(
                best.assign(
                    block=block, trial=trial, dot_onset=dot_onset, stim_onset=stim_onset
                )
            )

    if not best_fixations:
        return pd.DataFrame()
    acc = pd.concat(best_fixations, ignore_index=True)

    # same column names as the gaze-contingency method (used by the plots and the summary)
    acc = acc.rename(columns={"fix_avg_x": "gaze_x", "fix_avg_y": "gaze_y"})
    acc["accuracy"] = px_angular_distance_deg(
        acc["gaze_x"], acc["gaze_y"], target_x, target_y
    )

    cols = [
        "block",
        "trial",
        "dot_onset",
        "stim_onset",
        "eye",
        "gaze_x",
        "gaze_y",
        "accuracy",
        "onset",
        "duration",
        "overlap",
    ]
    return acc[cols].sort_values(["block", "trial", "eye"]).reset_index(drop=True)


# =============================================================================
# Accuracy: method selection (config.ACCURACY_METHOD)
# =============================================================================
# One entry per method: function, eyes it gives (used for the plots) and a short
# description for the report. To add a method: write its function above, add it here.
TOLERANCE_DEG = float(
    px_angular_distance_deg(CX, CY, CX + GAZE_TOLERANCE_PX, CY)
)  # gaze criterion in degrees

ACCURACY_METHODS = {
    "gaze_contingency": {
        "function": fixation_cross_accuracy_gaze_contingency,
        "eyes": ["left"],  # TODO: right eye (see the function)
        "description": (
            "Mean of the left-eye samples that passed the gaze test of the experiment "
            f"(within {GAZE_TOLERANCE_PX} px ≈ {TOLERANCE_DEG:.2f}° of the centre "
            f"for > {GAZE_HOLD_MS} ms), between the last fixation dot and the "
            "stimulus onset. Left eye only, as in the experiment."
        ),
    },
    "largest_overlap": {
        "function": fixation_cross_accuracy_largest_overlap,
        "eyes": ["left", "right"],
        "description": (
            "Mean position of the fixation (per eye) that overlaps most with the time "
            "between the last fixation dot and the stimulus onset. Both eyes; not "
            "checked against the gaze criterion."
        ),
    },
}


def compute_accuracy(
    events: pd.DataFrame, processed_fixations: pd.DataFrame, method: str
) -> pd.DataFrame:
    """
    Accuracy at the fixation dot with the chosen method (config.ACCURACY_METHOD).

    Args:
        events (pd.DataFrame): output of `preprocess` (samples, fixations and triggers).
        processed_fixations (pd.DataFrame): preprocessed fixation events.
        method (str): key of ACCURACY_METHODS, e.g. "gaze_contingency".

    Returns:
        pd.DataFrame: one row per trial and eye (block, trial, dot_onset, stim_onset, eye, gaze_x, gaze_y, accuracy)
    """
    if method not in ACCURACY_METHODS:
        raise ValueError(
            f"ACCURACY_METHOD must be one of: {list(ACCURACY_METHODS)}; got '{method}' instead."
        )
    else:
        logger.info(f"Computing accuracy with method '{method}'...")
        if processed_fixations is not None:
            fixations = processed_fixations
        else:
            fixations = events[events["trial_type"] == "fixation"]
        triggers = events[events["trial_type"] == "trigger"]
        samples = events[events["trial_type"] == "sample"]
    return ACCURACY_METHODS[method]["function"](
        triggers=triggers, fixations=fixations, samples=samples
    )


# =============================================================================
# Precision
# =============================================================================
def compute_precision(samples: pd.DataFrame, fixations: pd.DataFrame) -> pd.DataFrame:
    """
    Precision per fixation and eye, from the samples within each fixation (onset <= time <= end_time):
        - SD: sqrt(mean(d(sample_i, fixation average)^2))
        - RMS-S2S: sqrt(mean(d(sample_i, sample_i-1)^2))

    Args:
        samples (pd.DataFrame): samples # TBD: which columns must be present? (onset, xpos_left, ypos_left, xpos_right, ypos_right)
        fixations (pd.DataFrame): fixations #TBD: which columns must be present? (onset, end_time, eye, fix_avg_x, fix_avg_y)
    Returns:
        pd.DataFrame: fixations (incl. block, trial) with additional columns sd_deg, rms_s2s_deg
    """
    if not samples["onset"].is_monotonic_increasing:
        samples = samples.sort_values("onset").reset_index(drop=True)

    time = samples["onset"].to_numpy()
    gaze = {
        "L": (samples["xpos_left"].to_numpy(), samples["ypos_left"].to_numpy()),
        "R": (samples["xpos_right"].to_numpy(), samples["ypos_right"].to_numpy()),
    }

    sd, rms = [], []
    for fix in fixations.itertuples(index=False):
        # samples within the fixation window (onset <= time <= end_time)
        start_idx = np.searchsorted(time, fix.onset, side="left")
        end_idx = np.searchsorted(time, fix.end_time, side="right")
        x, y = gaze[fix.eye][0][start_idx:end_idx], gaze[fix.eye][1][start_idx:end_idx]

        # SD: distance to the fixation avg
        d_avg = px_angular_distance_deg(x, y, fix.fix_avg_x, fix.fix_avg_y)
        sd.append(np.sqrt(np.nanmean(d_avg**2)) if np.any(~np.isnan(d_avg)) else np.nan)

        # RMS-S2S: distance between consecutive samples (NaN pairs are skipped by nanmean)
        d_s2s = px_angular_distance_deg(x[1:], y[1:], x[:-1], y[:-1])
        rms.append(
            np.sqrt(np.nanmean(d_s2s**2)) if np.any(~np.isnan(d_s2s)) else np.nan
        )

    out = fixations.drop(
        columns=[*GAZE_CHANNELS, "description"], errors="ignore"
    )  # sample columns are empty for fixations
    out["sd_deg"] = sd
    out["rms_s2s_deg"] = rms
    return out


# =============================================================================
# Summary
# =============================================================================
def summarize_quality(acc: pd.DataFrame, prec: pd.DataFrame) -> pd.DataFrame:
    """
    Descriptive statistics per eye and measure (count, mean, std, min, 25%, 50%, 75%, max).

    Args:
        acc (pd.DataFrame): output of `compute_accuracy`
        prec (pd.DataFrame): output of `compute_precision`

    Returns:
        pd.DataFrame: one row per eye and measure; columns = [eye, measure, count, mean, std, min, 25%, 50%, 75%, max]
    """
    summaries = []
    if not acc.empty:
        summaries.append(acc.groupby("eye")[["accuracy"]].describe())
    if not prec.empty:
        summaries.append(prec.groupby("eye")[["sd_deg", "rms_s2s_deg"]].describe())
    if not summaries:
        return pd.DataFrame()

    # describe() gives one row per eye and two-level columns (measure, statistic);
    # stack the measures into rows -> one row per eye and measure (TSV-friendly).
    # Rows without values (e.g. accuracy of the right eye with "gaze_contingency") are dropped.
    summary = (
        pd.concat(summaries, axis=1)
        .stack(level=0, future_stack=True)
        .rename_axis(["eye", "measure"])
        .reset_index()
    )
    return summary.dropna(subset=["count"]).reset_index(drop=True)


# =============================================================================
# Plots
# =============================================================================
def _save(fig, out_path, file_name, title):
    """Save `fig` into `out_path` (created if missing), or log that it was not saved."""
    if out_path is not None:
        os.makedirs(out_path, exist_ok=True)
        out_file = os.path.join(out_path, file_name)
        fig.savefig(out_file, bbox_inches="tight")
        logger.info(f"{title} plot saved to '{out_file}'")
    else:
        logger.warning(f"{title} plot not saved — pass `out_path` to save.")


def _select_eyes(df: pd.DataFrame, by_eye: str) -> pd.DataFrame:
    """Rows of the chosen eye. Quality data only has 'L' and 'R', so 'all', 'both'
    and 'binocular' keep both eyes."""
    if by_eye in ("all", "both", "binocular"):
        return df
    return df[df["eye"] == EYE_MAPPING[by_eye]]


def _eyes_in_title(df: pd.DataFrame) -> str:
    """Title suffix naming the eyes that are actually in the plotted data, e.g. 'left eye' or 'left and right eyes'."""
    eyes = sorted(df["eye"].dropna().unique())
    names = {"L": "left", "R": "right", "binocular": "binocular"}
    return " and ".join(names.get(e, str(e)) for e in eyes) + (
        " eye" if len(eyes) == 1 else " eyes"
    )


def plot_fixation_dot_accuracy(
    acc_df: pd.DataFrame,
    out_path: str = None,
    out_file_format: str = "svg",
    by_eye: str = "all",
    title: str = "Fixation Dot Accuracy",
    tolerance_px: float | None = GAZE_TOLERANCE_PX,
    bin_width: float = 0.05,
):
    """
    Histogram of fixation-dot accuracy (deg), with the median per eye.

    Args:
        acc_df (pd.DataFrame): output of `compute_accuracy` (columns 'eye', 'accuracy').
        out_path (str): Directory to save the figure (created if missing). Pass None to skip saving (default).
        out_file_format (str): File extension for saving, e.g. 'svg', 'pdf'. Defaults to 'svg'.
        by_eye (str): One of: 'all', 'left', 'right', 'binocular' or 'both'. Defaults to 'all'.
        title (str): Defaults to 'Fixation Dot Accuracy'.
        tolerance_px (float, optional): gaze criterion (px from the screen centre), drawn in degrees as a
            dotted line. Pass None to omit. Defaults to GAZE_TOLERANCE_PX.
        bin_width (float): histogram bin width in degrees. Defaults to 0.05.
    """
    if by_eye not in GAZE_MAPPING:
        raise ValueError(
            f"by_eye must be one of: {list(GAZE_MAPPING)}; got '{by_eye}' instead."
        )

    # optionally filter by eye
    acc = acc_df.dropna(subset=["accuracy"])
    acc = _select_eyes(acc, by_eye)
    if acc.empty:
        raise ValueError(
            "No accuracy values to plot. Check inputs or the `by_eye` selection."
        )

    # one outline histogram per eye, median as dashed line
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(0, acc["accuracy"].max() + bin_width, bin_width)
    for eye, sub in acc.groupby("eye"):
        eye_color = EYE_COLORS.get(str(eye), "#333333")
        median = sub["accuracy"].median()
        ax.hist(
            sub["accuracy"],
            bins=bins,
            histtype="step",
            linewidth=1.8,
            color=eye_color,
            label=f"{EYE_LABELS.get(eye, eye)} (median {median:.2f}°, n = {len(sub)})",
        )
        ax.axvline(median, color=eye_color, linestyle="--", linewidth=1)

    # gaze criterion of the experiment, converted to degrees
    if tolerance_px is not None:
        tolerance_deg = float(px_angular_distance_deg(CX, CY, CX + tolerance_px, CY))
        ax.axvline(
            tolerance_deg,
            color="grey",
            linestyle=":",
            linewidth=1.2,
            label=f"gaze criterion {tolerance_px:.0f} px ≈ {tolerance_deg:.2f}°",
        )

    # Labels & title
    ax.set_xlabel("Distance to fixation dot (deg)")
    ax.set_ylabel("Number of trials")
    ax.set_title(f"{title} — {_eyes_in_title(acc)}")
    ax.legend(frameon=False)
    fig.tight_layout()

    # Save & show
    _save(
        fig,
        out_path,
        f"{title.lower().replace(' ', '_')}-{by_eye}Eyes.{out_file_format}",
        title,
    )
    plt.show()
    return fig


def plot_fixation_dot_positions(
    acc_df: pd.DataFrame,
    out_path: str = None,
    out_file_format: str = "svg",
    by_eye: str = "all",
    title: str = "Gaze Positions around Fixation Dot",
    tolerance_px: float | None = GAZE_TOLERANCE_PX,
):
    """
    Scatter plot of the gaze positions used for the accuracy (gaze_x, gaze_y) relative to the fixation dot.
    Axes in px, y inverted so that the plot looks like the screen.

    Args:
        acc_df (pd.DataFrame): output of `compute_accuracy` (columns 'eye', 'gaze_x', 'gaze_y').
        out_path (str): Directory to save the figure (created if missing). Pass None to skip saving (default).
        out_file_format (str): File extension for saving, e.g. 'svg', 'pdf'. Defaults to 'svg'.
        by_eye (str): One of: 'all', 'left', 'right', 'binocular' or 'both'. Defaults to 'all'.
        title (str): Defaults to 'Gaze Positions around Fixation Dot'.
        tolerance_px (float, optional): gaze criterion radius in px, drawn as a dotted circle.
            Pass None to omit. Defaults to GAZE_TOLERANCE_PX.
    """
    if by_eye not in GAZE_MAPPING:
        raise ValueError(
            f"by_eye must be one of: {list(GAZE_MAPPING)}; got '{by_eye}' instead."
        )

    # optionally filter by eye
    pos = acc_df.dropna(subset=["gaze_x", "gaze_y"])
    pos = _select_eyes(pos, by_eye)
    if pos.empty:
        raise ValueError(
            "No fixation positions to plot. Check inputs or the `by_eye` selection."
        )

    # positions relative to the fixation dot (screen centre)
    pos = pos.assign(dx=pos["gaze_x"] - CX, dy=pos["gaze_y"] - CY)

    # one colour per eye
    fig, ax = plt.subplots(figsize=(6, 6))
    for eye, sub in pos.groupby("eye"):
        ax.scatter(
            sub["dx"],
            sub["dy"],
            s=12,
            alpha=0.6,
            color=EYE_COLORS.get(str(eye), "#333333"),
            label=f"{EYE_LABELS.get(eye, eye)} (n = {len(sub)})",
        )

    # gaze criterion and fixation dot
    if tolerance_px is not None:
        ax.add_patch(
            plt.Circle(
                (0, 0),
                tolerance_px,
                fill=False,
                color="grey",
                linestyle=":",
                linewidth=1.2,
                label=f"gaze criterion ({tolerance_px:.0f} px)",
            )
        )
    ax.plot(
        0,
        0,
        marker="+",
        color="black",
        markersize=14,
        markeredgewidth=2,
        label="fixation dot",
    )

    # symmetric limits, y inverted (EyeLink: y points down)
    lim = max(tolerance_px or 0, pos[["dx", "dy"]].abs().max().max()) * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(lim, -lim)
    ax.set_aspect("equal")

    # Labels & title
    ax.set_xlabel("x relative to fixation dot (px)")
    ax.set_ylabel("y relative to fixation dot (px, + = down)")
    ax.set_title(f"{title} — {_eyes_in_title(pos)}")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()

    # Save & show
    _save(
        fig,
        out_path,
        f"{title.lower().replace(' ', '_')}-{by_eye}Eyes.{out_file_format}",
        title,
    )
    plt.show()
    return fig


def plot_precision_violin(
    prec_df: pd.DataFrame,
    out_path: str = None,
    out_file_format: str = "svg",
    by_eye: str = "all",
    title: str = "Precision",
    measures: tuple = ("sd_deg", "rms_s2s_deg"),
    log_scale: bool = True,
):
    """
    Violin plot of precision per fixation, one panel per measure, one violin per eye.
    Inside each violin: median (white dot) and interquartile range (black bar).

    Args:
        prec_df (pd.DataFrame): output of `compute_precision` (columns 'eye', 'sd_deg', 'rms_s2s_deg').
        out_path (str): Directory to save the figure (created if missing). Pass None to skip saving (default).
        out_file_format (str): File extension for saving, e.g. 'svg', 'pdf'. Defaults to 'svg'.
        by_eye (str): One of: 'all', 'left', 'right', 'binocular' or 'both'. Defaults to 'all'.
        title (str): Defaults to 'Precision'.
        measures (tuple): precision columns to plot, one panel each. Defaults to ('sd_deg', 'rms_s2s_deg').
        log_scale (bool): if True, the violins are computed and drawn on a log10 axis (precision values are
            right-skewed). Defaults to True.
    """
    if by_eye not in GAZE_MAPPING:
        raise ValueError(
            f"by_eye must be one of: {list(GAZE_MAPPING)}; got '{by_eye}' instead."
        )

    # optionally filter by eye
    prec = prec_df.copy()
    prec = _select_eyes(prec, by_eye)
    if prec.empty:
        raise ValueError(
            "No precision values to plot. Check inputs or the `by_eye` selection."
        )

    eyes = sorted(prec["eye"].dropna().unique())

    # one pannel per measure
    fig, axs = plt.subplots(
        1, len(measures), figsize=(4 * len(measures), 4.5), squeeze=False
    )

    for ax, measure in zip(axs[0], measures):
        data = [prec.loc[prec["eye"] == eye, measure].dropna() for eye in eyes]
        if log_scale:
            data = [d[d > 0] for d in data]
            plotting_data = [np.log10(d) for d in data]
        else:
            plotting_data = data

        # violins, coloured per eye
        parts = ax.violinplot(plotting_data, showextrema=False, widths=0.8)
        for body, eye in zip(parts["bodies"], eyes):
            body.set_facecolor(EYE_COLORS.get(str(eye), "#333333"))
            body.set_edgecolor("black")
            body.set_alpha(1)

        # median and IQR
        for i, d in enumerate(plotting_data, start=1):
            q1, median, q3 = np.percentile(d, [25, 50, 75])
            ax.vlines(i, q1, q3, color="black", linewidth=5)
            ax.scatter(i, median, color="white", s=25, zorder=3)

        # x labels with median per eye (in degrees)
        ax.set_xticks(range(1, len(eyes) + 1))
        ax.set_xticklabels(
            [
                f"{EYE_LABELS.get(eye, eye)}\nmedian {d.median():.3f}°"
                for eye, d in zip(eyes, data)
            ]
        )

        # y axis: show degrees, not log10 values
        if log_scale:
            lo, hi = ax.get_ylim()
            ticks = []
            for t in [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]:
                position = np.log10(t)  # where t lies on the log10 axis
                if lo <= position <= hi:  # if it is inside the visible range
                    ticks.append(t)  # keep it as a tick
            ax.set_yticks(np.log10(ticks))
            ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.set_ylabel(
            PRECISION_LABELS.get(measure, measure)
            + (" (log scale)" if log_scale else "")
        )

    # Labels & title
    fig.suptitle(f"{title} — {_eyes_in_title(prec)}")
    fig.tight_layout()

    # save nad show
    _save(
        fig,
        out_path,
        f"{title.lower().replace(' ', '_')}_violin-{by_eye}Eyes.{out_file_format}",
        title,
    )
    plt.show()
    return fig


def plot_precision_spatial(
    prec_df: pd.DataFrame,
    out_path: str = None,
    out_file_format: str = "svg",
    by_eye: str = "all",
    title: str = "Precision by Screen Position",
    measure: str = "rms_s2s_deg",
    cell_px: int = 120,
    min_fixations: int = 10,
    image_size_px: tuple | None = IMAGE_SIZE_PX,
):
    """
    Heat map of the median precision per screen cell, based on the fixation position (fix_avg_x, fix_avg_y).
    One panel per eye. Cells with fewer than `min_fixations` fixations stay empty. Grid centred on the screen centre.

    Args:
        prec_df (pd.DataFrame): output of `compute_precision` (columns 'eye', 'fix_avg_x', 'fix_avg_y', measure).
        out_path (str): Directory to save the figure (created if missing). Pass None to skip saving (default).
        out_file_format (str): File extension for saving, e.g. 'svg', 'pdf'. Defaults to 'svg'.
        by_eye (str): One of: 'all', 'left', 'right', 'binocular' or 'both'. Defaults to 'all'.
        title (str): Defaults to 'Precision by Screen Position'.
        measure (str): precision column to plot, 'sd_deg' or 'rms_s2s_deg'. Defaults to 'rms_s2s_deg'.
        cell_px (int): cell size in px. Defaults to 120.
        min_fixations (int): minimum number of fixations per cell. Defaults to 10.
        image_size_px (tuple, optional): size of the centred stimulus image (w, h) in px, drawn as a dashed
            rectangle. Pass None to omit. Defaults to IMAGE_SIZE_PX.
    """
    if by_eye not in GAZE_MAPPING:
        raise ValueError(
            f"by_eye must be one of: {list(GAZE_MAPPING)}; got '{by_eye}' instead."
        )

    # optionally filter by eye; keep only fixations on the screen
    prec = prec_df.dropna(subset=["fix_avg_x", "fix_avg_y", measure])
    prec = _select_eyes(prec, by_eye)
    prec = prec[
        prec["fix_avg_x"].between(0, SCREEN_RES[0])
        & prec["fix_avg_y"].between(0, SCREEN_RES[1])
    ]
    if prec.empty:
        raise ValueError(
            "No precision values to plot. Check inputs or the `by_eye` selection."
        )

    eyes = sorted(prec["eye"].unique())

    # cell index of every fixation, grid centred on the screen centre
    n_x = 2 * int(np.ceil(CX / cell_px))
    n_y = 2 * int(np.ceil(CY / cell_px))
    x0, y0 = (
        CX - n_x / 2 * cell_px,
        CY - n_y / 2 * cell_px,
    )  # top-left corner of the grid
    prec = prec.assign(
        cell_x=((prec["fix_avg_x"] - x0) // cell_px).astype(int),
        cell_y=((prec["fix_avg_y"] - y0) // cell_px).astype(int),
    )

    # median per cell and eye (only cells with enough fixations)
    cells = (
        prec.groupby(["eye", "cell_y", "cell_x"])[measure]
        .agg(["median", "count"])
        .reset_index()
    )
    cells = cells[cells["count"] >= min_fixations]
    if cells.empty:
        raise ValueError(
            f"No screen cell has ≥ {min_fixations} fixations. Lower `min_fixations` or increase `cell_px`."
        )
    vmin, vmax = cells["median"].quantile(
        [0.02, 0.98]
    )  # shared colour scale for all panels

    fig, axs = plt.subplots(1, len(eyes), figsize=(5.5 * len(eyes), 3.8), squeeze=False)

    for ax, eye in zip(axs[0], eyes):
        grid = np.full((n_y, n_x), np.nan)
        c = cells[cells["eye"] == eye]
        grid[c["cell_y"], c["cell_x"]] = c["median"]

        im = ax.imshow(
            grid,
            extent=[x0, x0 + n_x * cell_px, y0 + n_y * cell_px, y0],
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            aspect="equal",
        )

        # stimulus image area
        if image_size_px is not None:
            w, h = image_size_px
            ax.add_patch(
                plt.Rectangle(
                    (CX - w / 2, CY - h / 2),
                    w,
                    h,
                    fill=False,
                    edgecolor="black",
                    linestyle="--",
                    linewidth=1,
                )
            )

        ax.set_xlim(0, SCREEN_RES[0])
        ax.set_ylim(SCREEN_RES[1], 0)  # EyeLink y points down
        ax.set_title(
            f"{EYE_LABELS.get(eye, eye)} (n = {int(c['count'].sum())} fixations)"
        )
        ax.set_xlabel("x (px)")
        ax.set_ylabel("y (px)")

    # labels & title
    fig.colorbar(
        im,
        ax=axs[0].tolist(),
        label=f"median {PRECISION_LABELS.get(measure, measure)}",
        shrink=0.85,
    )
    fig.suptitle(
        f"{title} — {_eyes_in_title(prec)}\n(cells of {cell_px} px with ≥ {min_fixations} fixations)"
    )

    # Save & show
    _save(
        fig,
        out_path,
        f"{title.lower().replace(' ', '_')}_{measure}-{by_eye}Eyes.{out_file_format}",
        title,
    )
    plt.show()
    return fig
