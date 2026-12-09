#!/usr/bin/env python3
"""Full-cohort, class-conditional ECG amplitude distributions; no model fitting.

Reuse saved four-class membership and normalized NPYs. One pass over selected
waveforms computes full-duration and first-5s distributions. Rendering can be
repeated from saved aggregates without accessing any waveforms.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

CLASSES = ("Normal", "CD", "STTC", "HYP")
DESCRIPTIONS = ("Normal", "Conduction disturbance", "ST-T changes", "Hypertrophy")
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
DATASETS = ("PTB-XL (all splits)", "Chapman-Shaoxing", "Georgia",
            "PTB-XL train", "PTB-XL validation", "PTB-XL test")
MODES = ("full_duration", "first_5s")
COLORS = ("#2878B5", "#E58B24", "#149176")
STATS_ID = "3c968356da643758c816f492c758e79d733870e91532f570ed00354acc3ee4d5"
LOG = logging.getLogger("ecg_distributions")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def write_csv(path, rows):
    require(bool(rows), "Empty CSV: " + str(path))
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_membership(project, provenance):
    root = project / "data_normalized_500hz"
    require(read_json(root / "manifest.json")["complete"], "Normalization incomplete")
    manifest = read_json(root / "training_npz_manifest.json")
    require(manifest["complete"] and manifest["stats_id"] == STATS_ID, "Wrong training metadata")
    provenance["training_npz_manifest_sha256"] = digest(root / "training_npz_manifest.json")
    provenance["normalization_stats_sha256"] = digest(root / "normalization_stats.json")
    provenance["label_commit"] = manifest["label_commit"]
    bundles, audits, selections, exclusions = [], {}, [], []
    for k, split in enumerate(("train", "validation", "test")):
        source = "ptbxl_" + split
        # NPZ is lazy: read metadata only; do not read or hash the X member.
        with np.load(root / (split + ".npz"), allow_pickle=False) as z:
            require(z["class_names"].tolist() == list(CLASSES), "Class order differs")
            require(z["stats_id"].item() == STATS_ID, "NPZ stats differ")
            selected = [dict(record_id=str(r), original_index=int(i), y=int(y), patient_id=str(p))
                        for r, i, y, p in zip(z["record_id"], z["original_index"], z["y"], z["patient_id"])]
        expected = next(x for x in manifest["splits"] if x["split"] == split)
        require(len(selected) == expected["n_records"], "PTB cohort length differs")
        require(all(0 <= r["y"] < 4 for r in selected), "Invalid PTB class")
        audits[source] = dict(selected=len(selected), usable=manifest["source_counts"][split],
                              class_counts=expected["class_counts"], selection="existing NPZ metadata")
        bundles.append((source, (0, k + 3), selected))
    for dataset_index, (name, source) in enumerate((
            ("chapman_shaoxing", "external1_ecg_arrhythmia"), ("georgia", "external2_georgia")), 1):
        path = project / "3_benchmarking/resnet/results/seed42" / (name + "_cohort.json")
        cohort = read_json(path)
        provenance[name + "_saved_cohort_sha256"] = digest(path)
        require(cohort["audit"]["stats_id"] == STATS_ID, "External cohort stats differ")
        require(cohort["audit"]["class_names"] == list(CLASSES), "External classes differ")
        selected = [r for r in cohort["selected"] if not r["all_indicators_zero"]]
        excluded = [dict(r, exclusion_reason="all_seven_indicators_zero")
                    for r in cohort["selected"] if r["all_indicators_zero"]] + cohort["excluded"]
        require(len(selected) == cohort["audit"]["primary_records"], "External primary cohort differs")
        require(len(selected) + len(excluded) == cohort["audit"]["usable_records"], "Cohort accounting differs")
        audits[source] = dict(cohort["audit"], analysis_selected=len(selected), analysis_excluded=len(excluded))
        bundles.append((source, (dataset_index,), selected))
        exclusions.extend(dict(source=source, record_id=r["record_id"],
                               reason=r["exclusion_reason"]) for r in excluded)
    seen = set()
    for source, groups, selected in bundles:
        indices = [r["original_index"] for r in selected]
        require(len(set(indices)) == len(indices), "Repeated selected index")
        for r in selected:
            require(r["record_id"] not in seen, "Duplicate record across source sets")
            seen.add(r["record_id"])
            selections.append(dict(dataset=DATASETS[groups[0]], source=source,
                                   record_id=r["record_id"], original_index=r["original_index"],
                                   class_name=CLASSES[r["y"]], y=r["y"]))
    require(len(selections) == 35070, "Unexpected existing four-class primary cohort size")
    return root, bundles, audits, selections, exclusions


def accumulate(project, output, width):
    provenance = {}
    root, bundles, audits, selections, exclusions = load_membership(project, provenance)
    write_csv(output / "included_records.csv", selections)
    write_csv(output / "external_exclusions.csv", exclusions)
    lower, upper = -24.0, 24.0
    nb = int(round((upper - lower) / width))
    require(np.isclose(nb * width, upper - lower), "Bin width must divide 48")
    edges = np.linspace(lower, upper, nb + 1)
    # Two extra bins contain all lower/upper overflow. No amplitude is discarded.
    hist_count = np.zeros((2, 6, 4, 12, nb + 2), dtype=np.int64)
    hist_weight = np.zeros_like(hist_count, dtype=np.float64)
    records = np.zeros((6, 4), dtype=np.int64)
    points = np.zeros((2, 6, 4), dtype=np.int64)
    mean_sum = np.zeros((2, 6, 4, 12), dtype=np.float64)
    second_sum = np.zeros_like(mean_sum)
    point_sum = np.zeros_like(mean_sum)
    point_square_sum = np.zeros_like(mean_sum)
    min_value = np.full_like(mean_sum, np.inf)
    max_value = np.full_like(mean_sum, -np.inf)
    outside_view = np.zeros_like(mean_sum)
    per_record = {k: [] for k in ("record_id", "dataset", "y", "n_samples", "mean", "std", "rms")}
    lead_offset = np.arange(12, dtype=np.int64)[None, :] * (nb + 2)
    t0 = time.monotonic()
    count = 0
    for source, groups, selected in bundles:
        directory = root / source
        manifest = read_json(directory / "manifest.json")
        require(manifest["complete"] and manifest["stats_id"] == STATS_ID, "Incomplete/inconsistent source")
        require(tuple(manifest["canonical_leads"]) == LEADS and manifest["sampling_rate"] == 500, "Lead/rate mismatch")
        provenance[source] = {"manifest_sha256": digest(directory / "manifest.json"),
                              "historical_waveform_sha256_not_rescanned": manifest["sha256"]["signals.npy"],
                              "records_sha256": digest(directory / "records.jsonl")}
        require(provenance[source]["records_sha256"] == manifest["sha256"]["records.jsonl"], "Metadata changed")
        metadata = [json.loads(line) for line in (directory / "records.jsonl").open()]
        signals = np.load(directory / "signals.npy", mmap_mode="r", allow_pickle=False)
        offsets = np.load(directory / "offsets.npy", mmap_mode="r", allow_pickle=False)
        require(signals.dtype == np.float32 and tuple(signals.shape) == tuple(manifest["shape"]), "Signal layout differs")
        require(offsets.shape == (len(metadata) + 1,), "Offset count differs")
        LOG.info("READ %s selected=%d total=%d shape=%s", source, len(selected), len(metadata), signals.shape)
        for j, item in enumerate(selected):
            i, y = item["original_index"], item["y"]
            require(metadata[i]["record_id"] == item["record_id"], "Saved cohort index/ID differs")
            a, b = int(offsets[i]), int(offsets[i + 1])
            require(b - a == metadata[i]["n_samples"] and b - a >= 2500, "Record length differs")
            x = np.asarray(signals[a:b], dtype=np.float64)
            require(np.isfinite(x).all(), "Nonfinite selected record: " + item["record_id"])
            for g in groups:
                records[g, y] += 1
            for mode in range(2):
                v = x if mode == 0 else x[:2500]
                n = len(v)
                # Clip only the BIN INDEX calculation; retain original values for
                # moments, min/max and tail mass. Overflow bins retain tail counts.
                bins = np.floor((np.clip(v, lower - width, upper) - lower) / width).astype(np.int64) + 1
                np.clip(bins, 0, nb + 1, out=bins)
                h = np.bincount((bins + lead_offset).ravel(), minlength=12 * (nb + 2)).reshape(12, nb + 2)
                mu = v.mean(axis=0)
                sq = np.square(v).mean(axis=0)
                tail = ((v < -6) | (v > 6)).mean(axis=0)
                vmin, vmax = v.min(axis=0), v.max(axis=0)
                for g in groups:
                    hist_count[mode, g, y] += h
                    hist_weight[mode, g, y] += h / n
                    points[mode, g, y] += n
                    mean_sum[mode, g, y] += mu
                    second_sum[mode, g, y] += sq
                    point_sum[mode, g, y] += mu * n
                    point_square_sum[mode, g, y] += sq * n
                    min_value[mode, g, y] = np.minimum(min_value[mode, g, y], vmin)
                    max_value[mode, g, y] = np.maximum(max_value[mode, g, y], vmax)
                    outside_view[mode, g, y] += tail
                if mode == 0:
                    per_record["record_id"].append(item["record_id"])
                    per_record["dataset"].append(groups[0])
                    per_record["y"].append(y)
                    per_record["n_samples"].append(n)
                    per_record["mean"].append(mu)
                    per_record["std"].append(np.sqrt(np.maximum(sq - mu * mu, 0)))
                    per_record["rms"].append(np.sqrt(sq))
            count += 1
            if (j + 1) % 1000 == 0 or j + 1 == len(selected):
                LOG.info("PROGRESS %s %d/%d overall=%d elapsed_s=%.1f", source, j + 1,
                         len(selected), count, time.monotonic() - t0)
        del signals, offsets, metadata
    require(np.all(records > 0), "Empty class")
    require(np.array_equal(hist_count.sum(axis=-1), np.broadcast_to(points[..., None], (2, 6, 4, 12))), "Histogram sample mass mismatch")
    require(np.allclose(hist_weight.sum(axis=-1), records[None, :, :, None], rtol=1e-10), "Record-weight mass mismatch")
    require(np.array_equal(points[1], records * 2500), "First5 sample counts differ")
    require(np.array_equal(records[0], records[3:].sum(axis=0)), "PTB split counts do not reconcile")
    require(np.array_equal(records[1], [5616, 1145, 1239, 795]), "Chapman class counts differ")
    require(np.array_equal(records[2], [3641, 1137, 2225, 1483]), "Georgia primary class counts differ")
    # No RNG, waveform subsampling, refitted normalization, or extra finite sweep.
    np.savez_compressed(output / "distributions.npz", edges=edges, hist_count=hist_count,
                        hist_weight=hist_weight, records=records, points=points,
                        mean_sum=mean_sum, second_sum=second_sum, point_sum=point_sum,
                        point_square_sum=point_square_sum, min_value=min_value,
                        max_value=max_value, outside_view=outside_view,
                        dataset_names=np.asarray(DATASETS), class_names=np.asarray(CLASSES),
                        lead_names=np.asarray(LEADS), modes=np.asarray(MODES))
    np.savez_compressed(output / "record_features.npz", **{k: np.asarray(v) for k, v in per_record.items()})
    write_json(output / "cohort_audit.json", audits)
    write_json(output / "provenance.json", provenance)
    LOG.info("AGGREGATION_COMPLETE records=%d full_timepoints=%d elapsed_s=%.1f", count,
             int(points[0, :3].sum()), time.monotonic() - t0)


def render(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#344054", "text.color": "#172B4D",
                         "axes.titleweight": "bold", "pdf.fonttype": 42, "ps.fonttype": 42})
    with np.load(output / "distributions.npz", allow_pickle=False) as z:
        a = {key: z[key] for key in z.files}
    n = a["records"]
    edges = a["edges"]
    centers = (edges[:-1] + edges[1:]) / 2
    width = edges[1] - edges[0]
    mass = a["hist_weight"] / n[None, :, :, None, None]
    density = mass[..., 1:-1] / width
    view = (centers >= -6) & (centers <= 6)
    handles = [Line2D([0], [0], color=c, lw=2, label=DATASETS[i]) for i, c in enumerate(COLORS)]
    summary = []
    for mode in range(2):
        for d in range(6):
            for k in range(4):
                for lead in range(12):
                    mu = a["mean_sum"][mode, d, k, lead] / n[d, k]
                    second = a["second_sum"][mode, d, k, lead] / n[d, k]
                    pmu = a["point_sum"][mode, d, k, lead] / a["points"][mode, d, k]
                    psecond = a["point_square_sum"][mode, d, k, lead] / a["points"][mode, d, k]
                    summary.append(dict(mode=MODES[mode], dataset=DATASETS[d], class_name=CLASSES[k],
                        lead=LEADS[lead], n_records=int(n[d, k]), n_timepoints=int(a["points"][mode, d, k]),
                        record_weighted_mean=float(mu), record_weighted_std=float(np.sqrt(max(0, second-mu*mu))),
                        timepoint_weighted_mean=float(pmu), timepoint_weighted_std=float(np.sqrt(max(0, psecond-pmu*pmu))),
                        min=float(a["min_value"][mode, d, k, lead]), max=float(a["max_value"][mode, d, k, lead]),
                        record_weighted_fraction_outside_plot=float(a["outside_view"][mode, d, k, lead] / n[d, k]),
                        lower_overflow_mass=float(mass[mode, d, k, lead, 0]),
                        upper_overflow_mass=float(mass[mode, d, k, lead, -1])))
    write_csv(output / "distribution_summary.csv", summary)
    counts = [dict(dataset=DATASETS[d], class_name=CLASSES[k], n_records=int(n[d, k]),
                   fraction=float(n[d, k] / n[d].sum())) for d in range(6) for k in range(4)]
    write_csv(output / "class_counts.csv", counts)
    # Histogram total variation is descriptive, not a significance test, and
    # ignores temporal order and cross-lead dependence.
    distances = []
    for mode in range(2):
        for external in (1, 2):
            for k in range(4):
                for lead in range(12):
                    p, q = mass[mode, 0, k, lead], mass[mode, external, k, lead]
                    distances.append(dict(mode=MODES[mode], reference=DATASETS[0], external=DATASETS[external],
                         class_name=CLASSES[k], lead=LEADS[lead],
                         histogram_total_variation=float(0.5 * np.abs(p-q).sum())))
    write_csv(output / "amplitude_shift_descriptive.csv", distances)

    def panel(ax, mode, k, lead, groups=(0, 1, 2)):
        for color, d in zip(COLORS, groups):
            ax.plot(centers[view], density[mode, d, k, lead, view], color=color, lw=1.3, alpha=0.95)
        ax.set_xlim(-6, 6)
        ax.set_ylim(bottom=0)
        ax.axvline(0, color="#A0A6B0", lw=0.65, ls="--", zorder=0)
        ax.grid(axis="y", color="#DDE2E9", alpha=0.6, lw=0.5)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(3))

    def overview(mode, groups=(0, 1, 2), suffix=""):
        fig, axes = plt.subplots(12, 4, figsize=(18, 27), sharex=True)
        for lead in range(12):
            for k in range(4):
                ax = axes[lead, k]
                panel(ax, mode, k, lead, groups)
                ax.tick_params(labelsize=8)
                if k == 0:
                    ax.set_ylabel(LEADS[lead] + "\nDensity", fontsize=10)
                if lead == 0:
                    ax.set_title(CLASSES[k] + "\n" + " / ".join(f"{int(n[d,k]):,}" for d in groups) + " records", fontsize=12, pad=12)
                if lead == 11:
                    ax.set_xlabel("Normalized amplitude (PTB-XL train z-score)", fontsize=8)
        title = "ECG amplitude distributions | 4 classes x 12 leads"
        subtitle = "Full stored recordings" if mode == 0 else "First 5 seconds per recording (model-input sensitivity)"
        if suffix:
            subtitle += " | PTB-XL train reference only"
        fig.suptitle(title, fontsize=21, y=0.984, fontweight="bold")
        fig.text(0.5, 0.967, subtitle + "; all eligible records, no waveform subsampling", ha="center", fontsize=12)
        legend = [Line2D([0],[0],color=c,lw=2,label=DATASETS[d]) for c,d in zip(COLORS,groups)]
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5,0.959), ncol=3, frameon=False, fontsize=12)
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.055, top=0.919, hspace=0.31, wspace=0.24)
        fig.text(0.5,0.018,"Each recording contributes equally. Bin width = 0.05; displayed range = [-6, 6].\n"
                 "Tail mass is retained in statistics; curves are not renormalized to this view. Amplitude distributions do not preserve rhythm or temporal shape.",
                 ha="center",fontsize=10,color="#586579")
        stem = "overview_" + MODES[mode] + suffix
        fig.savefig(output / (stem + ".png"), dpi=170, facecolor="white")
        return fig

    with PdfPages(output / "ecg_signal_distributions.pdf") as pdf:
        fig = overview(0)
        pdf.savefig(fig)
        plt.close(fig)
        for k in range(4):
            fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), sharex=True)
            for lead, ax in enumerate(axes.ravel()):
                panel(ax, 0, k, lead)
                ax.set_title(LEADS[lead], loc="left", fontsize=12)
                if lead % 4 == 0:
                    ax.set_ylabel("Probability density")
                if lead >= 8:
                    ax.set_xlabel("Normalized amplitude (z-score)")
            fig.suptitle(CLASSES[k] + " | " + DESCRIPTIONS[k] + " | 12 leads", fontsize=20, y=0.975, fontweight="bold")
            labels = [f"{DATASETS[d]}: n={n[d,k]:,}" for d in range(3)]
            fig.legend(handles=handles, labels=labels, loc="upper center", bbox_to_anchor=(0.5,0.937), ncol=3, frameon=False, fontsize=11)
            fig.subplots_adjust(left=0.07,right=0.985,bottom=0.12,top=0.85,hspace=0.35,wspace=0.25)
            fig.text(0.5,0.035,"All stored timepoints of every eligible record; equal recording weights; fixed PTB-XL train normalization.\n"
                     "Bin width 0.05; tails outside [-6,6] remain in the full statistics. No smoothing, no re-normalization, no beat alignment.",
                     ha="center",fontsize=10,color="#586579")
            fig.savefig(output / ("class_" + CLASSES[k] + ".png"), dpi=170, facecolor="white")
            pdf.savefig(fig)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 6.5))
        x = np.arange(4)
        for d, color in enumerate(COLORS):
            bars = ax.bar(x + (d-1)*0.25, n[d]/n[d].sum()*100, width=0.23, color=color, label=DATASETS[d])
            ax.bar_label(bars, labels=[f"{100*v/n[d].sum():.1f}%\nn={v:,}" for v in n[d]], fontsize=9, padding=4)
        ax.set_xticks(x, CLASSES)
        ax.set_ylim(0, 76)
        ax.set_ylabel("Percent of eligible four-class recordings")
        ax.set_title("Class proportions differ across the three datasets", pad=20, fontsize=16)
        ax.legend(frameon=False, loc="upper right")
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        fig.text(0.5,0.035,"Existing harmonized single-label cohorts; PTB-XL combines train/validation/test for descriptive analysis only.",ha="center",fontsize=9)
        fig.subplots_adjust(bottom=0.12,top=0.88,left=0.09,right=0.98)
        fig.savefig(output / "class_proportions.png", dpi=170, facecolor="white")
        pdf.savefig(fig)
        plt.close(fig)
        for mode, groups, suffix in ((1, (0,1,2), ""), (0, (3,1,2), "_train_reference")):
            fig = overview(mode,groups,suffix)
            pdf.savefig(fig)
            plt.close(fig)
    # Retain a compact machine-readable, input-independent rendering manifest.
    LOG.info("RENDER_COMPLETE matplotlib=%s", matplotlib.__version__)
    return counts, distances, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bin-width", type=float, default=0.05)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    require(args.bin_width == 0.05, "Current publication layout requires bin width 0.05")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(output / "execution.log")])
    start = now()
    LOG.info("START %s command=%r render_only=%s", start, sys.argv, args.render_only)
    environment = dict(python=sys.version, numpy=np.__version__, platform=platform.platform(),
                       executable=sys.executable, job_id=os.environ.get("SLURM_JOB_ID"),
                       node=os.environ.get("SLURMD_NODENAME"),
                       code_sha256=digest(__file__))
    LOG.info("ENVIRONMENT %s", json.dumps(environment))
    try:
        if not args.render_only:
            require(not (output / "distributions.npz").exists(), "Aggregates already exist; use --render-only or a new run directory")
            write_json(output / "run_status.json", dict(complete=False, start_utc=start, environment=environment))
            accumulate(args.project_root, output, args.bin_width)
        counts, distances, summary = render(output)
        if args.render_only:
            prior = read_json(output / "run_status.json")
            prior.setdefault("render_history", []).append(dict(start_utc=start,end_utc=now(),environment=environment))
            status = prior
        else:
            status = dict(start_utc=start, environment=environment)
        status.update(complete=True,end_utc=now(),exit_code=0,classes=CLASSES,leads=LEADS,
                      primary_records=sum(r["n_records"] for r in counts if r["dataset"] in DATASETS[:3]),
                      bin_width=args.bin_width,bin_bounds=[-24,24],plot_bounds=[-6,6],
                      primary_weighting="equal per record, all stored timepoints within each record",
                      preprocessing="reuse normalized values; no refitting, clipping, filtering or resampling",
                      scope="descriptive analysis; no training, tuning, or causal attribution")
        status["outputs_sha256"] = {p.name:digest(p) for p in output.iterdir() if p.is_file()
                                     and p.suffix in (".png",".pdf",".csv",".npz")}
        write_json(output / "run_status.json", status)
        LOG.info("COMPLETE records=%d end=%s exit=0", status["primary_records"], status["end_utc"])
    except Exception:
        LOG.exception("FAILED end=%s exit=1; partial outputs retained", now())
        raise


if __name__ == "__main__":
    main()
