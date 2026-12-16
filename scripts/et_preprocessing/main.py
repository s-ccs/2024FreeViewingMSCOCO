"""
Free-viewing eye-tracking pipeline. Per subject: quality measures -> preprocessing
(+ report) -> visualisation. Settings: config.py. Run from the project root:

    python -m scripts.et_preprocessing.main                          (all steps)
    python -m scripts.et_preprocessing.main --subjects 005 --overwrite
    python -m scripts.et_preprocessing.main --steps quality --subjects 005
    python -m scripts.et_preprocessing.main --steps visualisation --show_plots

--overwrite redoes preprocessing + report even if the merged TSV exists.
"""

import argparse
import logging
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from . import config
from .preprocessing import (
    load_subject_tsv,
    merge_fixation_candidates,
    annotate_blink_saccades_in_df,
    calculate_saccade_angle_in_df,
    deg_to_px,
)
from .plotting import (
    plot_eye_trace_pre_post_processing,
    plot_main_sequence,
    plot_fixation_duration,
    plot_saccade_amplitude,
    plot_saccade_duration,
    plot_fixation_frequency,
    plot_saccade_angles,
    plot_summary,
    plot_summary_comparison,
)
from .report import generate_report
from .et_quality import (
    ACCURACY_METHODS,
    load_data,
    preprocess,
    fixation_dot_windows,
    compute_accuracy,
    compute_precision,
    summarize_quality,
    plot_fixation_dot_accuracy,
    plot_fixation_dot_positions,
    plot_precision_violin,
    plot_precision_spatial,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Free-viewing eye-tracking pipeline: quality measures, preprocessing and visualisation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--steps",
        choices=["preprocessing", "visualisation", "all"],
        default="all",
        help=(
            "Which pipeline steps to run. "
            "'quality', 'preprocessing', 'visualisation'; default: all"
        ),
    )

    parser.add_argument(
        "--subjects",
        nargs="+",
        default=config.SUBJECTS,
        metavar="ID",
        help=(
            "subject IDs to process, e.g. --subjects 005 006 007. "
            f"Default: {config.SUBJECTS} (from config.py)."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "If set, re-run preprocessing even if a merged TSV already exists for a subject. "
            "Otherwise, processed subjects are skipped."
        ),
    )

    parser.add_argument(
        "--show_plots",
        action="store_true",
        help="If set, display figures. Otherwise figures are saved to disk silently.",
    )

    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        type=str.upper,
        metavar="LEVEL",
        help="Logging verbosity level. One of: DEBUG, INFO, WARNING, ERROR. Default: INFO.",
    )

    return parser.parse_args()


def subject_paths(subject_id: str) -> dict:
    """
    Return all relevant paths for one subject, derived from DATA_ROOT.

    EXAMPLE
    ------
    DATA_ROOT/
    └── derivatives/
        └── INPUT_DERIVATIVE/
            └── sub-XXX/
                └── ses-001/
                    └── INPUT_SUBDIR/
                        ├── sub-XXX_ses-001_task-freeviewing_run-1_{INPUT_SUFFIX}.tsv
        └── OUTPUT_DERIVATIVE/
            └── sub-XXX/
                └── ses-001/
                    └── OUTPUT_SUBDIR/
                        ├── sub-XXX_ses-001_task-freeviewing_run-1_{OUTPUT_SUFFIX}.tsv
                        └── PLOTS_SUBDIR/
            └── QUALITY_SUBDIR/
                └── sub-XXX/ses-001/OUTPUT_SUBDIR/
                        ├── sub-XXX_ses-001_task-freeviewing_run-1_accuracy.tsv / _precision.tsv / _quality.tsv
                        └── PLOTS_SUBDIR/
        └── QUALITY_INPUT_DERIVATIVE/
            └── sub-XXX/ses-001/QUALITY_INPUT_SUBDIR/
                        ├── sub-XXX_ses-001_task-freeviewing_run-1_{QUALITY_INPUT_SUFFIX}
    """
    if not config.INPUT_DERIVATIVE:
        in_dir = (
            Path(config.DATA_ROOT)
            / f"sub-{subject_id}"
            / config.SESSION
            / config.INPUT_SUBDIR
        )
    else:
        in_dir = (
            Path(config.DATA_ROOT)
            / "derivatives"
            / config.INPUT_DERIVATIVE
            / f"sub-{subject_id}"
            / config.SESSION
            / config.INPUT_SUBDIR
        )

    out_dir = (
        Path(config.DATA_ROOT)
        / "derivatives"
        / config.OUTPUT_DERIVATIVE
        / f"sub-{subject_id}"
        / config.SESSION
        / config.OUTPUT_SUBDIR
    )
    quality_in_dir = (
        Path(config.DATA_ROOT)
        / "derivatives"
        / config.QUALITY_INPUT_DERIVATIVE
        / f"sub-{subject_id}"
        / config.SESSION
        / config.QUALITY_INPUT_SUBDIR
    )
    quality_dir = (
        Path(config.DATA_ROOT)
        / "derivatives"
        / config.OUTPUT_DERIVATIVE
        / config.QUALITY_SUBDIR
        / f"sub-{subject_id}"
        / config.SESSION
        / config.OUTPUT_SUBDIR
    )

    if config.RUN:
        stem = f"sub-{subject_id}_{config.SESSION}_task-{config.TASK}_run-{config.RUN}"
    else:
        stem = f"sub-{subject_id}_{config.SESSION}_task-{config.TASK}"

    return {
        "in_dir": in_dir,
        "out_dir": out_dir,
        "in_tsv": in_dir / f"{stem}_{config.INPUT_SUFFIX}.tsv",
        "out_tsv": out_dir / f"{stem}_{config.OUTPUT_SUFFIX}.tsv",
        "plots_dir": out_dir / config.PLOTS_SUBDIR,
        "report_html": out_dir
        / f"sub-{subject_id}_report.html",  # file name as in report.generate_report
        "quality_in": quality_in_dir / f"{stem}_{config.QUALITY_INPUT_SUFFIX}",
        "quality_dir": quality_dir,
        "accuracy_tsv": quality_dir / f"{stem}_accuracy.tsv",
        "precision_tsv": quality_dir / f"{stem}_precision.tsv",
        "quality_tsv": quality_dir / f"{stem}_quality.tsv",
        "quality_plots_dir": quality_dir / config.PLOTS_SUBDIR,
    }


def run_quality(
    subject_id: str, processed_fixations: pd.DataFrame | None = None
) -> dict | None:
    """
    1. Load the recording with gaze samples + annotations (proc-clean_raw.fif, see QUALITY_INPUT_* in config.py)
    2. Accuracy at the fixation dot (method: config.ACCURACY_METHOD)
    3. Precision per fixation and eye (SD, RMS-S2S)
    4. Save accuracy, precision and summary TSVs + plots in the quality derivative

    Args:
        subject_id (str): subject ID (zero-padded)
        processed_fixations (pd.DataFrame | None): preprocessed fixations

    Returns:
        dict | None: results for the report (accuracy, precision, summary, source file, sampling frequency,
            accuracy method, number of trials), or None if the input file was not found
    """
    paths = subject_paths(subject_id)

    # 1. Load data
    if not os.path.exists(paths["quality_in"]):
        logger.error(f"No input file for the quality measures: {paths['quality_in']}")
        return None
    logger.info(f"Loading {paths['quality_in'].name} ...")
    raw = load_data(paths["quality_in"])
    sfreq = raw.info["sfreq"]
    events = preprocess(raw)
    samples = events[events["trial_type"] == "sample"]
    if processed_fixations is not None:
        fixations = processed_fixations
    else:
        fixations = events[events["trial_type"] == "fixation"]

    # 2. Accuracy
    logger.info(
        f"Computing accuracy at the fixation dot (method: {config.ACCURACY_METHOD})..."
    )
    acc = compute_accuracy(
        events, processed_fixations=fixations, method=config.ACCURACY_METHOD
    )
    n_trials = len(fixation_dot_windows(events[events["trial_type"] == "trigger"]))

    # 3. Precision (from the same file; RMS-S2S depends on its sampling frequency)
    logger.info(f"Computing precision (SD, RMS-S2S) at {sfreq:g} Hz...")
    prec = compute_precision(samples, fixations=fixations)
    summary = summarize_quality(acc, prec)

    # 4. Save
    os.makedirs(paths["quality_dir"], exist_ok=True)
    acc.to_csv(paths["accuracy_tsv"], sep="\t", index=False)
    prec.to_csv(paths["precision_tsv"], sep="\t", index=False)
    summary.to_csv(paths["quality_tsv"], sep="\t", index=False)
    logger.info(
        f"Saved accuracy ({len(acc)} rows), precision ({len(prec)} rows) and summary TSVs in: {paths['quality_dir']}"
    )

    logger.info("Plotting quality measures...")
    # accuracy plots: eye(s) from config.BY_EYE, if the accuracy method gives them
    acc_by_eye = config.BY_EYE
    method_eyes = ACCURACY_METHODS[config.ACCURACY_METHOD]["eyes"]
    if method_eyes == ["left"] and acc_by_eye != "left":
        logger.warning(
            f"BY_EYE = '{config.BY_EYE}', but ACCURACY_METHOD = "
            f"'{config.ACCURACY_METHOD}' only gives the left eye (the experiment only "
            "tested the left eye). The accuracy plots show the left eye."
        )
        acc_by_eye = "left"
    if not acc.empty:
        plot_fixation_dot_accuracy(
            acc,
            out_path=paths["quality_plots_dir"],
            out_file_format=config.OUT_FILE_FORMAT,
            by_eye=acc_by_eye,
        )
        plot_fixation_dot_positions(
            acc,
            out_path=paths["quality_plots_dir"],
            out_file_format=config.OUT_FILE_FORMAT,
            by_eye=acc_by_eye,
        )
    plot_precision_violin(
        prec,
        out_path=paths["quality_plots_dir"],
        out_file_format=config.OUT_FILE_FORMAT,
    )
    plot_precision_spatial(
        prec,
        out_path=paths["quality_plots_dir"],
        out_file_format=config.OUT_FILE_FORMAT,
    )
    plt.close("all")

    return {
        "accuracy": acc,
        "precision": prec,
        "summary": summary,
        "source_file": paths["quality_in"].name,
        "sfreq": sfreq,
        "accuracy_method": config.ACCURACY_METHOD,
        "n_trials": n_trials,
    }


def run_preprocessing(subject_id: str, overwrite: bool) -> bool:
    """
    1. Load events: sub-XXX_ses-001_task-freeviewing_et_events.tsv
    2. Annotate blink saccades
    3. Check binocular merging criterion + tolerance level
    4. Run the two-stage merge
    5. Save preprocessed events to TSV in out_dir
    6. Pre/post-merge eye trace + summary comparison figures
    7. Report generation

    Args:
        subject_id (str): subject ID (zero-padded)
        overwrite (bool): if False -> skips subs when merged.tsv exists

    Returns:
        bool: True if preprocessing ran through successfully, False otherwise
    """
    paths = subject_paths(subject_id)

    if os.path.exists(paths["out_tsv"]) and not overwrite:
        logger.info(
            f"Skipping preprocessing for {subject_id} — merged file already exists: "
            f"{paths['out_tsv']}. Use --overwrite to reprocess."
        )
        if config.REPORT:
            logger.warning(
                "The report is not regenerated, so the quality measures are not added to it. "
                "Use --overwrite to regenerate the report."
            )
        return True

    # 1. Load events
    logger.info(f"Loading events TSV from dir:{paths['in_dir']} ...")
    try:
        events_raw = load_subject_tsv(
            filepath=paths["in_tsv"],
            subject_id=subject_id,
        )
    except FileNotFoundError as e:
        logger.error(e)
        return False

    # 2. Annotate blink saccades and the saccade angle in the events dataframe
    logger.info(f"Annotating blink saccades (window={config.BLINK_WINDOW_MS} ms)")
    events_raw = annotate_blink_saccades_in_df(
        events_raw, window_ms=config.BLINK_WINDOW_MS
    )
    events_raw = calculate_saccade_angle_in_df(events_raw)

    # 3. Check binocular merging criterion + tolerance level
    if config.BINOCULARITY_CRITERION:
        if isinstance(config.BINOCULAR_MATCHING_TOLERANCE, (int, float)):
            binocular_matching_tolerance = config.BINOCULAR_MATCHING_TOLERANCE
        else:
            logger.warning(
                f"BINOCULAR_MATCHING_TOLERANCE is not a number: {type(config.BINOCULAR_MATCHING_TOLERANCE)}. BINOCULAR_MATCHING_TOLERANCE will be set to 20 ms."
            )
            binocular_matching_tolerance = 20

    # 4a. Hooge et al. (2022), Stage 1
    # Saccades which are below a certain amplitude are dropped
    # and the surrounding fixations are merged
    logger.info(
        f"Dropping saccades below amplitude a_min={config.A_MIN}° (+ using binocularity criterion = {config.BINOCULARITY_CRITERION})... "
    )
    if isinstance(config.TEMPORAL_MERGE_THRESHOLD, (int, float)):
        temporal_merge_threshold = config.TEMPORAL_MERGE_THRESHOLD
    else:
        logger.warning(
            f"TEMPORAL_MERGE_THRESHOLD is not a number: {type(config.TEMPORAL_MERGE_THRESHOLD)}. TEMPORAL_MERGE_THRESHOLD will be set to 50 ms."
        )
        temporal_merge_threshold = 50

    # Calculate pixel density for conversion from pixels to dva (take mean over x and y dimension as approximation)
    px_per_mm = np.mean(np.array(config.SCREEN_RES) / np.array(config.SCREEN_SIZE_MM))
    if isinstance(config.SPATIAL_MERGE_THRESHOLD, (int, float)):
        spatial_merge_threshold = deg_to_px(
            config.SPATIAL_MERGE_THRESHOLD, config.SCREEN_DIST_MM, px_per_mm
        )
    else:
        logger.warning(
            f"SPATIAL_MERGE_THRESHOLD is not a number: {type(config.SPATIAL_MERGE_THRESHOLD)}. SPATIAL_MERGE_THRESHOLD will be set to 1°."
        )
        spatial_merge_threshold = deg_to_px(1, config.SCREEN_DIST_MM, px_per_mm)

    logger.info(
        f"Merging surrounding fixations using the following parameters:"
        f"Temporal merge threshold (between subsequent fixations): {temporal_merge_threshold} ms, "
        f"Spatial merge threshold (Distance to first fixation in merging cluster): {spatial_merge_threshold} pixels "
    )

    if config.BINOCULARITY_CRITERION:
        events_merged = merge_fixation_candidates(
            events_raw,
            a_min=config.A_MIN,
            binocularity_criterion=True,
            binocular_matching_tolerance=binocular_matching_tolerance,
            temporal_merge_threshold=temporal_merge_threshold,
            spatial_merge_threshold=spatial_merge_threshold,
        )
    else:
        events_merged = merge_fixation_candidates(
            events_raw,
            a_min=config.A_MIN,
            binocularity_criterion=False,
            temporal_merge_threshold=temporal_merge_threshold,
            spatial_merge_threshold=spatial_merge_threshold,
        )

    # 4b. Hooge et al. (2022), Stage 2
    # Fixations shorter than the specified threshold are dropped from the events dataframe.
    if config.T_MIN_FIX is not None:
        t_min_fix_s = config.T_MIN_FIX / 1000.0
        n_fix_before = int((events_merged["trial_type"] == "fixation").sum())

        logger.info(f"Dropping fixations shorter than {config.T_MIN_FIX:.0f} ms...")

        idx_drop_fix = events_merged.index[
            (events_merged["trial_type"] == "fixation")
            & (events_merged["duration"] < t_min_fix_s)
        ]
        events_merged = events_merged.drop(idx_drop_fix).reset_index(drop=True)

        logger.info(
            f"Dropped {len(idx_drop_fix)}/{n_fix_before} fixations (sum for both eyes) with a duration below {config.T_MIN_FIX:.0f} ms."
        )

    # 5. quality measures on the merged events (precision, SD, RMS-S2S)
    quality = run_quality(
        subject_id,
        processed_fixations=events_merged[events_merged["trial_type"] == "fixation"],
    )
    if quality is not None:
        prec = quality["precision"]
        acc = quality["accuracy"]
        assert events_merged.index.is_unique, "join over index needs a unique index"
        events_merged = events_merged.join(prec[["sd_deg", "rms_s2s_deg"]])
        if (
            config.ACCURACY_METHOD == "largest_overlap"
        ):  # gaze_contingency selects no fixation
            acc = acc[["onset", "eye", "accuracy"]].assign(trial_type="fixation")
            events_merged = events_merged.merge(
                acc, on=["onset", "eye", "trial_type"], how="left"
            )
        else:
            logger.warning(
                f"Accuracy method {config.ACCURACY_METHOD} does not assign accuracy to fixation events. "
                "Use ACCURACY_METHOD = 'largest_overlap' to assign accuracy to fixation events."
            )

    # 6. Save
    os.makedirs(paths["out_dir"], exist_ok=True)
    events_merged.to_csv(paths["out_tsv"], sep="\t", index=False)
    logger.info(f"Saved merged TSV: {paths['out_tsv']}")

    # 7a. pre/post-merge eye trace comparison
    os.makedirs(paths["plots_dir"], exist_ok=True)
    logger.info("Plotting eye trace comparison...")
    plot_eye_trace_pre_post_processing(
        events_before=events_raw,
        events_after=events_merged,
        out_path=paths["plots_dir"],
        out_file_format="svg",
        title="Eye Trace Merge Comparison",
        window_size=20,
        top_n=3,
    )

    # 7b. before/after summary comparison (needs both raw + merged data)
    logger.info("Plotting before/after summary comparison...")
    fig = plot_summary_comparison(
        events_before=events_raw,
        events_after=events_merged,
        out_path=str(paths["plots_dir"]),
        out_file_format=config.OUT_FILE_FORMAT,
        by_eye=config.BY_EYE,
        fix_dur_min=config.FIX_DUR_MIN_MS,
        fix_dur_max=config.FIX_DUR_MAX_MS,
        sac_amp_max=config.SAC_AMP_MAX_DEG,
        sac_dur_max=config.SAC_DUR_MAX_MS,
        include_blink_sac=config.INCLUDE_BLINK_SAC,
    )
    plt.close(fig)

    # 8. Report generation
    if config.REPORT:
        logger.info("Generating Subject Report...")
        generate_report(
            events_raw=events_raw,
            events_merged=events_merged,
            subject_id=f"sub-{subject_id}",
            out_path=str(paths["out_dir"]),
            by_eye=config.BY_EYE,
            sac_amp_max=config.SAC_AMP_MAX_DEG,
            fix_dur_min=config.FIX_DUR_MIN_MS,
            fix_dur_max=config.FIX_DUR_MAX_MS,
            sac_dur_max=config.SAC_DUR_MAX_MS,
            include_blink_sac=config.INCLUDE_BLINK_SAC,
            quality=quality,
        )

    return True


def run_visualisation(subject_id: str) -> bool:
    """
    1. Load the merged events TSV: sub-XXX_ses-001_task-freeviewing_et_events.tsv
    2. Plot analysis figures for the subject

    Args:
        subject_id (str): subject ID (zero-padded)

    Returns:
        bool: visualisation ran through
    """
    paths = subject_paths(subject_id)

    if not os.path.exists(paths["out_tsv"]):
        logger.warning(
            f"No merged file found for {subject_id}: {paths['out_tsv'].name}. "
            f"Run --steps preprocessing first."
        )
        return False

    logger.info(f"Loading merged events from dir: {paths['out_dir']} ...")
    events = pd.read_csv(paths["out_tsv"], sep="\t")
    # Load raw via load_subject_tsv (not plain read_csv) so blink saccades get annotated;
    # the before/after comparison needs the 'blink_saccade' column to highlight them.
    events_raw = load_subject_tsv(
        filepath=paths["in_tsv"],
        subject_id=subject_id,
    )
    events_raw = annotate_blink_saccades_in_df(
        events_raw, window_ms=config.BLINK_WINDOW_MS
    )

    events_raw = calculate_saccade_angle_in_df(events_raw)

    out_path = str(paths["plots_dir"])
    os.makedirs(out_path, exist_ok=True)

    logger.info("Plotting main sequence...")
    fig = plot_main_sequence(
        events_df=events,
        out_path=out_path,
        out_file_format=config.OUT_FILE_FORMAT,
        by_eye=config.BY_EYE,
        include_blink_sac=config.INCLUDE_BLINK_SAC,
    )
    plt.close(fig)

    logger.info("Plotting fixation duration...")
    plot_fixation_duration(
        events_df=events,
        out_path=out_path,
        out_file_format=config.OUT_FILE_FORMAT,
        by_eye=config.BY_EYE,
        fix_dur_min=config.FIX_DUR_MIN_MS,
        fix_dur_max=config.FIX_DUR_MAX_MS,
    )

    logger.info("Plotting saccade amplitude...")
    plot_saccade_amplitude(
        events_df=events,
        by_eye=config.BY_EYE,
        out_path=out_path,
        out_file_format=config.OUT_FILE_FORMAT,
        sac_amp_max=config.SAC_AMP_MAX_DEG,
        include_blink_sac=config.INCLUDE_BLINK_SAC,
    )

    logger.info("Plotting saccade duration...")
    plot_saccade_duration(
        events_df=events,
        by_eye=config.BY_EYE,
        out_path=out_path,
        out_file_format=config.OUT_FILE_FORMAT,
        sac_dur_max=config.SAC_DUR_MAX_MS,
        include_blink_sac=config.INCLUDE_BLINK_SAC,
    )

    logger.info("Plotting fixation frequency...")
    fig = plot_fixation_frequency(
        events_df=events,
        by_eye=config.BY_EYE,
        out_path=out_path,
        out_file_format=config.OUT_FILE_FORMAT,
    )
    plt.close(fig)

    logger.info("Plotting saccade angular histogram...")
    plot_saccade_angles(
        events_df=events,
        out_path=out_path,
        out_file_format=config.OUT_FILE_FORMAT,
        by_eye=config.BY_EYE,
        title="Saccade Direction Histogram",
        style=None,
        include_blink_sac=config.INCLUDE_BLINK_SAC,
    )

    logger.info("Plotting summary...")
    fig = plot_summary(
        events_df=events,
        out_path=out_path,
        out_file_format=config.OUT_FILE_FORMAT,
        by_eye=config.BY_EYE,
        title="Summary",
        fix_dur_min=config.FIX_DUR_MIN_MS,
        fix_dur_max=config.FIX_DUR_MAX_MS,
        sac_amp_max=config.SAC_AMP_MAX_DEG,
        sac_dur_max=config.SAC_DUR_MAX_MS,
        include_blink_sac=config.INCLUDE_BLINK_SAC,
        dropout_stats=config.DROPOUT_STATS,
    )
    plt.close(fig)

    logger.info("Plotting summary comparison...")
    fig = plot_summary_comparison(
        events_before=events_raw,
        events_after=events,
        out_path=None,
        by_eye=config.BY_EYE,
        fix_dur_min=config.FIX_DUR_MIN_MS,
        fix_dur_max=config.FIX_DUR_MAX_MS,
        sac_amp_max=config.SAC_AMP_MAX_DEG,
        sac_dur_max=config.SAC_DUR_MAX_MS,
        include_blink_sac=config.INCLUDE_BLINK_SAC,
        dropout_stats=config.DROPOUT_STATS,
    )
    plt.close(fig)

    logger.info(f"All figures saved to: {out_path}")
    return True


# =============================================================================
# MAIN
# =============================================================================
def main():
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    # Monkey Patching: Suppress interactive display unless --show_plots is passed.
    # Replaces plt.show() GLOBALLY, also inside visualisation.py.
    if not args.show_plots:
        plt.show = lambda: None

    # Pipeline Overview
    print(f"\n{'=' * 64}")
    print(f"Pipeline steps     : {args.steps}")
    print(f"Subjects           : {args.subjects}")
    print(f"Overwrite          : {args.overwrite}")
    print(f"Show plots         : {args.show_plots}")
    print(f"Log level          : {args.log_level}")
    print(f"BIDS root          : {config.DATA_ROOT}")
    print(f"Input derivative   : .../{config.INPUT_DERIVATIVE}")
    print(f"Output derivative  : .../{config.OUTPUT_DERIVATIVE}")
    print(f"Quality input      : .../{config.QUALITY_INPUT_DERIVATIVE}")
    print(
        f"Quality output     : .../{config.OUTPUT_DERIVATIVE}/{config.QUALITY_SUBDIR}"
    )
    print(f"Accuracy method    : {config.ACCURACY_METHOD}")
    print(f"{'=' * 64}")

    n_ok = 0
    n_fail = 0

    if args.subjects == ["all"]:
        subjects = os.listdir(
            config.DATA_ROOT / "derivatives" / config.INPUT_DERIVATIVE
        )
        subjects = [m.group(1) for x in subjects if (m := re.search(r"sub-(\d+)", x))]
    else:
        subjects = args.subjects

    for subject_id in subjects:
        print(f"\n── sub-{subject_id} {'─' * (52 - len(subject_id))}")
        ok = True

        if args.steps in ("preprocessing", "all"):
            logger.info(f"Running Preprocessing...")
            success = run_preprocessing(
                subject_id,
                overwrite=args.overwrite,
            )
            ok = ok and success

        if args.steps in ("visualisation", "all"):
            logger.info(f"Running Visualisation...")
            success = run_visualisation(subject_id)
            ok = ok and success

        if ok:
            n_ok += 1
        else:
            n_fail += 1

    # Where to find the reports (last log lines)
    if config.REPORT and args.steps in ("preprocessing", "all"):
        for subject_id in subjects:
            report_html = subject_paths(subject_id)["report_html"]
            if os.path.exists(report_html):
                logger.info(f"Report sub-{subject_id}: {report_html}")
            else:
                logger.warning(
                    f"No report for sub-{subject_id} (expected: {report_html})"
                )

    # Pipeline Summary
    print(f"\n{'=' * 60}")
    print(f"Completed : {n_ok}/{len(subjects)} subject(s)")
    if n_fail:
        print(f"Failed    : {n_fail}/{len(subjects)} subject(s)")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
