#!/usr/bin/env python3
"""Reassess fixed-model errors under shift, imbalance and cross-source labels.

One CPU, Python standard library (optional figures require Matplotlib).
Reuse and verify archived, reproducible audits;
independently recount their main results from joined records and original Dx.
No relabelling, waveform inference, training, or new confidence intervals.
"""
import argparse
import ast
import collections
import csv
import datetime as dt
import hashlib
import json
import os
import platform
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT / "subgroup_analysis"
COHORTS = ("test", "chapman_shaoxing", "georgia")
NAMES = {"test": "PTB-XL", "chapman_shaoxing": "Chapman", "georgia": "Georgia"}
CLASSES = ("Normal", "CD", "STTC", "HYP")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def fraction(k, n):
    return f"{k:,}/{n:,} ({100*k/n:.2f}%)" if n else "NA (n=0)"


def input_path(name):
    path = ROOT / name
    if name == "data/manifests/ptbxl_database.csv" and not path.exists():
        path = ROOT / "data/1.data/physionet.org/files/ptb-xl/1.0.3/ptbxl_database.csv"
    return path


def check_hashes(items):
    for name, digest in items.items():
        assert sha(input_path(name)) == digest, "Input changed: " + name


def render_label_figure(data):
    """Render verified mapping rules and descriptive record-level evidence."""
    os.environ.setdefault("MPLCONFIGDIR", str(TASK / "logs/matplotlib_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    print("OPTIONAL_PLOT_ENV matplotlib=" + matplotlib.__version__, flush=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.4),
                             gridspec_kw={"width_ratios": [1.1, 1.18, 1.18]})
    colors = {"CD": "#0072B2", "STTC": "#8064A2", "Normal": "#009E73", "Other": "#686D73"}
    ax = axes[0]; ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("(a) Same code, different mapping rules", loc="left", fontsize=11, pad=14)
    columns = [.01, .51, .71, .92]
    for x, label in zip(columns, ["Diagnosis / code", "PTB-XL", "Chapman", "Georgia"]):
        ax.text(x, .91, label, ha="left" if x == .01 else "center", weight="bold", fontsize=9.6)
    ax.hlines([.86, .11], 0, 1, color="#333333", lw=.9)
    for y, row in zip([.72, .49, .26], data["mapping_rules"]):
        ax.text(.01, y, row["display_name"] + "\n" + row["code"], va="center", fontsize=10, linespacing=1.7)
        for x, source in zip(columns[1:], ["ptbxl", "cs", "ga"]):
            label = " + ".join(row["classes"][source])
            ax.text(x, y, label, ha="center", va="center", weight="bold", color=colors.get(label, "black"))
    ax = axes[1]; ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("(b) E07455: one Georgia recording", loc="left", fontsize=11, pad=14)
    ax.text(.5, .91, "Original diagnoses: IVCD + sinus tachycardia", ha="center", fontsize=10)
    for y, heading, values, edge in [
            (.61, "PTB-XL rules applied hypothetically", "Normal + CD", "#0072B2"),
            (.29, "Actual Georgia rules", "Normal + Other", "#686D73")]:
        ax.add_patch(FancyBboxPatch((.035, y), .93, .225, boxstyle="round,pad=0.012", fc="white", ec=edge, lw=1.1))
        ax.text(.5, y+.16, heading, ha="center", fontsize=9.7)
        ax.text(.5, y+.065, values, ha="center", weight="bold", fontsize=12, color=edge)
    ax.text(.5, .135, "Frozen target: Normal     Prediction: CD", ha="center", fontsize=10, weight="bold")
    ax = axes[2]
    ax.set_title("(c) Georgia: CD prediction errors", loc="left", fontsize=11, pad=14)
    for i, row in enumerate(data["ivcd_comparison_by_true_class"]):
        y = 2-i
        for offset, group, color, label in [
                (.17, "mapping_difference", "#D55E00", "IVCD mapping conflict"),
                (-.17, "comparator", "#9199A1", "No CD mapping conflict")]:
            entry = row[group]; rate = 100*entry["k"]/entry["n"]
            ax.barh(y+offset, rate, height=.29, color=color, label=label if i == 0 else None)
            ax.text(rate+.9, y+offset, f'{rate:.1f}% ({entry["k"]}/{entry["n"]:,})', va="center", fontsize=9)
    ax.set_yticks([2, 1, 0], [r["true_class"] for r in data["ivcd_comparison_by_true_class"]])
    ax.set_ylabel("Frozen true class"); ax.set_xlabel("Records predicted CD (%)")
    ax.set_xlim(0, 66); ax.set_ylim(-.57, 2.57); ax.set_xticks([0, 20, 40, 60])
    ax.grid(axis="x", alpha=.18); ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.24), frameon=False, fontsize=9, borderaxespad=0)
    fig.subplots_adjust(left=.025, right=.99, top=.85, bottom=.24, wspace=.29)
    outputs = []
    for suffix in ("png", "pdf", "svg"):
        path = TASK / "figures" / ("13_label_differences_evidence_paper." + suffix)
        fig.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
        outputs.append(path)
    plt.close(fig)
    text_path = TASK / "figures/13_label_differences_evidence_paper.txt"
    text_path.write_text("Title: " + data["title"] + "\n\nCaption: " + data["caption"] + "\n")
    outputs.append(text_path)
    manifest = {"status": "complete", "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "environment": {"python": sys.version, "matplotlib": matplotlib.__version__},
                "source_sha256": sha(Path(__file__)),
                "data_sha256": sha(TASK / "results/label_differences_figure_data.json"),
                "outputs_sha256": {str(p.relative_to(TASK)): sha(p) for p in outputs}}
    path = TASK / "figures/13_label_differences_plot_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("LABEL_FIGURE_COMPLETE; panels=3; formats=png,pdf,svg; paired_cross_dataset_ECGs=none", flush=True)
    return manifest


def main(make_figures=False):
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    audit_paths = {
        "distribution": TASK / "logs/distribution_failure_audit_20261208.json",
        "labels": TASK / "results/failure_label_mapping_audit.json",
        "imbalance": TASK / "logs/imbalance_failure_audit_20261209T020112Z_41493.json",
    }
    audits = {k: json.loads(p.read_text()) for k, p in audit_paths.items()}
    frozen = json.loads((TASK / "results/manifest.json").read_text())
    for name, digest in frozen["outputs"].items():
        assert sha(TASK / name) == digest, "Frozen output changed: " + name
    source_verification = {}
    for name, digest in frozen["sources"].items():
        current = sha(ROOT / name)
        source_verification[name] = {"frozen_sha256": digest, "working_sha256": current}
        if current != digest:
            # The submission wrapper is not executed or used by this analysis.
            # Preserve concurrent launcher fixes; verify the production version
            # from its original archive instead of overwriting the working file.
            assert name == "subgroup_analysis/run_analysis.slurm", "Analysis source changed: " + name
            archive = TASK / "logs/source_snapshot_20261208T085731Z.tar.gz"
            with tarfile.open(archive) as stream:
                archived = stream.extractfile(name).read()
            assert hashlib.sha256(archived).hexdigest() == digest
            source_verification[name].update({"production_source_verified_in": str(archive.relative_to(ROOT)),
                                             "archive_sha256": sha(archive),
                                             "note": "Working submission wrapper differs; unused by this reassessment."})
            print("PROVENANCE_NOTE working submission wrapper differs; production source verified in original archive", flush=True)
    check_hashes(audits["distribution"]["input_sha256"])
    check_hashes(audits["distribution"]["svtac_diagnostic_subtype_shift"]["source_sha256"])
    check_hashes(audits["labels"]["input_sha256"])
    check_hashes(audits["imbalance"]["sources_sha256"])
    print("INPUT_HASHES_PASS; fixed original outputs=30; fixed sources=4", flush=True)
    records = read_csv(TASK / "results/joined_records.csv")
    cohorts = {d: [r for r in records if r["dataset"] == d and r["primary"] == "True"] for d in COHORTS}
    assert [len(cohorts[d]) for d in COHORTS] == [1798, 8795, 8486]
    maps = audits["labels"]["mappings"]
    metadata = ROOT / "data/manifests/original/data_normalized_500hz"
    dx = {}
    for d, dirname in [("chapman_shaoxing", "external1_ecg_arrhythmia"), ("georgia", "external2_georgia")]:
        wanted = {r["record_id"] for r in cohorts[d]}
        with (metadata / dirname / "records.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["record_id"] in wanted:
                    comments = [v.split(":", 1)[1] for v in row["header_comments"] if v.startswith("Dx:")]
                    assert len(comments) == 1
                    dx[row["record_id"]] = {v.strip() for v in comments[0].split(",")}
        assert wanted <= dx.keys()
    def mapped(codes, source):
        return set().union(*(set(maps[source].get(code, {}).get("classes", [])) for code in codes))
    mapping_errors, derived = {}, {}
    for d, source in [("chapman_shaoxing", "cs"), ("georgia", "ga")]:
        errors = []
        assert not audits["labels"]["cohorts"][d]["header_to_frozen_all7_indicator_mismatches"]
        for r in cohorts[d]:
            codes = dx[r["record_id"]]
            external, training = mapped(codes, source), mapped(codes, "ptbxl")
            for c in CLASSES:
                assert int(r["indicator_"+c]) == int(c.lower() in external)
            derived[r["record_id"]] = {"external": sorted(external), "ptb": sorted(training)}
            if r["error"] == "1" and r["predicted_class"].lower() in training - external:
                errors.append({"record_id": r["record_id"], "true_class": r["true_class"],
                               "predicted_class": r["predicted_class"], "dx_codes": sorted(codes)})
        assert len(errors) == audits["labels"]["cohorts"][d]["mapping_supported_error_n"]
        mapping_errors[d] = errors
    # Recount the class-matched Georgia comparator; both arms exclude original CD.
    ivcd_comparison = []
    for c in ("Normal", "STTC", "HYP"):
        groups = {"mapping_difference": [], "comparator": []}
        for r in cohorts["georgia"]:
            if r["true_class"] != c or r["indicator_CD"] != "0":
                continue
            group = "mapping_difference" if "cd" in derived[r["record_id"]]["ptb"] else "comparator"
            groups[group].append(r)
            if group == "mapping_difference":
                assert "698252002" in dx[r["record_id"]]
        summary = {"true_class": c}
        saved = next(x for x in audits["labels"]["cohorts"]["georgia"]["comparisons"]
                     if x["true_class"] == c and x["predicted_class"] == "CD")
        for group, key in [("mapping_difference", "mapping_disagreement"),
                           ("comparator", "remaining_with_external_target_indicator_negative")]:
            rows = groups[group]; k = sum(r["predicted_class"] == "CD" for r in rows)
            summary[group] = {"k": k, "n": len(rows)}
            assert (k, len(rows)) == (saved[key]["directed_errors"], saved[key]["n"])
        ivcd_comparison.append(summary)
    # Recount SVT-code presence within benchmark CD and its error concentration.
    label_path = ROOT / "data/manifests/original/1_data_check/normalization_input_audit/benchmd_labels/ptbxl_splits.csv"
    labels = {r["patient"]: r for r in read_csv(label_path)}
    train_cd = train_svt_cd = 0
    for r in read_csv(input_path("data/manifests/ptbxl_database.csv")):
        label = labels["HR"+r["ecg_id"].zfill(5)]
        if int(r["strat_fold"]) <= 8 and label["label"] == "1":
            train_cd += 1
            train_svt_cd += "SVTAC" in ast.literal_eval(r["scp_codes"])
    assert (train_svt_cd, train_cd) == (8, 1383)
    svt = audits["distribution"]["svtac_diagnostic_subtype_shift"]
    for d in ("chapman_shaoxing", "georgia"):
        for group, present in [("cd_code", True), ("cd_without_code", False)]:
            rows = [r for r in cohorts[d] if r["true_class"] == "CD" and
                    ("426761007" in dx[r["record_id"]]) == present]
            saved = svt["external"][d][group]
            assert len(rows) == saved["n"]
            assert sum(r["predicted_class"] == "STTC" for r in rows) == saved["n_sttc_prediction"]
            single = [r for r in rows if r["label_multiplicity"] == "single_target"]
            assert (len(single), sum(r["predicted_class"] == "STTC" for r in single)) == (
                saved["by_multiplicity"]["single_target"]["n"], saved["by_multiplicity"]["single_target"]["sttc_predictions"])
    for source in ("ptbxl", "cs", "ga"):
        assert maps[source]["426761007"]["classes"] == ["cd"]
    for d in COHORTS:
        saved = audits["imbalance"]["cohorts"][d]
        assert sum(r["predicted_class"] == "Normal" for r in cohorts[d]) == saved["predicted_Normal_n"]
        for c in ("CD", "STTC", "HYP"):
            rows = [r for r in cohorts[d] if r["true_class"] == c]
            s = saved["by_class"][c]["all"]
            assert (len(rows), sum(r["predicted_class"] == "Normal" for r in rows)) == (s["n"], s["predicted_Normal_n"])
    print("INDEPENDENT_RECOUNT_PASS; external primary records=17281; mapping-compatible errors=73", flush=True)
    mapping_rules = []
    display_classes = {"cd": "CD", "sttc": "STTC", "normal": "Normal", "other": "Other"}
    for code, name in [("698252002", "IVCD"), ("111975006", "Prolonged QT"),
                       ("427084000", "Sinus tachycardia")]:
        mapping_rules.append({"code": code, "display_name": name,
                              "source_names": {s: maps[s][code]["source_name"] for s in ("ptbxl", "cs", "ga")},
                              "classes": {s: [display_classes[c] for c in maps[s][code]["classes"]]
                                          for s in ("ptbxl", "cs", "ga")}})
    example_id = "georgia/g8/E07455"
    assert sum(r["record_id"] == example_id for r in cohorts["georgia"]) == 1
    example_record = next(r for r in cohorts["georgia"] if r["record_id"] == example_id)
    assert dx[example_id] == {"698252002", "427084000"}
    assert derived[example_id] == {"external": ["normal", "other"], "ptb": ["cd", "normal"]}
    assert (example_record["true_class"], example_record["predicted_class"]) == ("Normal", "CD")
    coverage = []
    for d, expected in [("chapman_shaoxing", (5, 3675)), ("georgia", (68, 4170))]:
        count = len(mapping_errors[d]); all_errors = sum(r["error"] == "1" for r in cohorts[d])
        assert (count, all_errors) == expected
        coverage.append({"dataset": d, "display_name": NAMES[d], "mapping_compatible_errors": count,
                         "all_errors": all_errors, "error_fraction": count/all_errors})
    source_path = TASK / "logs/benchmd_generate_labels_2d1fe922.py"
    assert sha(source_path) == audits["labels"]["source"]["sha256"]
    figure_data = {
        "title": "Cross-dataset label-mapping differences and associated prediction errors.",
        "caption": "Panel (a) compares the frozen benchmark mappings of the same diagnosis codes across datasets. "
                   "Panel (b) applies two rule sets to the two diagnosis codes from one Georgia recording, E07455; "
                   "the PTB-XL mapping is hypothetical, and no paired PTB-XL recording or shared patient has been identified. "
                   "Georgia assigns Normal + Other, retains Normal in the four-class task, and the model predicts CD. "
                   "Panel (c) compares CD prediction rates within each frozen true class in Georgia, restricting both groups "
                   "to records with an original Georgia CD indicator of zero. The IVCD conflict group is CD-positive under "
                   "PTB rules; the comparator is CD-negative under both rule sets. Labels give percentages and error counts "
                   "over group sizes. These descriptive, unadjusted associations do not establish causality or clinical correctness. "
                   "Across all verified mapping differences, the strict rule-matching criterion identifies 5/3,675 Chapman "
                   "and 68/4,170 Georgia errors; these are observed subsets, not causal fractions.",
        "mapping_rules": mapping_rules,
        "example": {"record_id": example_id, "observed_dataset": "Georgia", "observed_record_count_for_id": 1,
                    "diagnosis_codes": sorted(dx[example_id]), "original_diagnosis_count": 2,
                    "actual_external_classes": ["Normal", "Other"], "actual_external_positive_class_count": 2,
                    "retained_four_class_labels": ["Normal"], "frozen_target": example_record["true_class"],
                    "model_prediction": example_record["predicted_class"],
                    "hypothetical_ptb_rule_classes": ["Normal", "CD"],
                    "identified_paired_ptb_record": None, "cross_dataset_patient_link": None,
                    "patient_other_record_counts": "unknown; record ID does not identify all ECGs of a person"},
        "ivcd_comparison_by_true_class": ivcd_comparison,
        "comparison_definition": "Both groups have original Georgia CD=0. Within the same frozen true class, compare "
                                 "records with PTB-rule CD=1 due to IVCD versus records with PTB-rule CD=0. "
                                 "All displayed CD predictions are errors against the frozen true class.",
        "strict_mapping_compatible_error_coverage": coverage,
        "strict_error_definition": "Frozen prediction is wrong and its predicted class is positive under PTB rules "
                                   "but negative under the record's actual external-source rules, applied to the same Dx codes.",
        "uncertainty": "Exploratory descriptive counts; no new confidence intervals, causal control, or multiplicity adjustment.",
        "source": audits["labels"]["source"],
        "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in
                         [audit_paths["labels"], source_path, TASK / "results/joined_records.csv",
                          metadata / "external1_ecg_arrhythmia/records.jsonl",
                          metadata / "external2_georgia/records.jsonl"]},
        "source_sha256": sha(Path(__file__)), "all_17281_external_original_indicator_rows_verified": True,
        "data_and_model_changes": "none"}
    data_path = TASK / "results/label_differences_figure_data.json"
    data_path.write_text(json.dumps(figure_data, indent=2) + "\n")
    figure_manifest = render_label_figure(figure_data) if make_figures else None
    findings = {
        "distribution_shift": {"pattern": "Chapman CD -> STTC in SVT-coded records",
            "status": "diagnosis-code composition shift within benchmark CD and associated errors supported; no clinical-subtype or causal claim",
            "train_subtype_cd": {"k": train_svt_cd, "n": train_cd}, "details": svt},
        "label_differences": {"pattern": "Georgia non-CD -> CD with IVCD mapping discordance",
            "status": "actual source-specific mapping differences verified; corresponding errors and associations observed",
            "ivcd_by_true_class": ivcd_comparison, "mapping_compatible_errors": mapping_errors,
            "strict_error_coverage": coverage, "figure_data_sha256": sha(data_path),
            "source": audits["labels"]["source"]},
        "class_imbalance": {"pattern": "HYP -> Normal",
            "status": "recurring errors verified; attribution to class imbalance remains unconfirmed",
            "details": audits["imbalance"]["cohorts"], "training_review": audits["imbalance"]["class_weights_review"]}}
    lines = ["# Failure modes under distribution shift, class imbalance, and label differences", "",
        "Fixed V2, seed 44, epoch 11. This reassessment follows the user's definitions: label differences mean cross-dataset diagnosis-to-class mapping differences, rather than within-record label overlap. Results are exploratory associations, not controlled causal estimates.", "",
        "## 1. Distribution shift: SVT-code prevalence differs within the benchmark CD class", "",
        "The diagnosis code 426761007 is named SVTAC in the PTB mapping and SVT in Chapman. The frozen BenchMD rules map it to CD in all three sources. In the official PTB-XL taxonomy, SVTAC is a rhythm statement, not a CD diagnostic subclass. These groups therefore describe diagnosis-code composition within the benchmark CD label, not clinical CD subtypes. This example has no cross-source disagreement in the SVT-to-CD mapping.", "",
        "| Evidence | PTB training | PTB test | Chapman | Georgia |", "|---|---:|---:|---:|---:|",
        "| SVT-coded records within frozen CD | 8/1,383 (0.58%) | 1/176 (0.57%) | 508/1,145 (44.37%) | 16/1,137 (1.41%) |",
        "| SVT-coded CD predicted STTC | Not evaluated | 0/1 | 284/508 (55.91%) | 8/16 (50.00%) |",
        "| All CD predicted STTC | Not evaluated | 39/176 (22.16%) | 500/1,145 (43.67%) | 212/1,137 (18.65%) |", "",
        "In Chapman, CD-labeled records carrying this code account for 284/500 (56.8%) CD-to-STTC errors. The error rate is 55.91% with the code versus 33.91% without it. Among records with only one positive target class, the difference persists: 237/437 (54.23%) versus 49/172 (28.49%). Only 33 of the 284 errors in this code-defined group originally include STTC, so label overlap does not account for most of them.", "",
        "Interpretation: training coverage of CD-labeled records carrying this code is limited while it comprises nearly half of Chapman CD records. Across all four training classes, 18 records contain SVTAC; 8 have frozen target CD. This is direct evidence of diagnosis-code composition shift within the benchmark CD class associated with a recurring error. PTB test n=1 and Georgia n=16 are too small to characterize code-defined group performance reliably; no controlled retraining establishes a causal effect. PTB counts use SCP code presence, including SVTAC values recorded as 0.0, without interpreting those values as clinical probabilities. This analysis measures diagnosis-code composition, not waveform-feature shift; source-specific annotation practices may also affect code prevalence.", "",
        "## 2. Label differences: the same diagnosis maps to different benchmark classes", "",
        "A focused report and separate figure are available in [LABEL_DIFFERENCES.md](LABEL_DIFFERENCES.md). Numeric figure data and source hashes are saved in results/label_differences_figure_data.json.", "",
        "| Diagnosis code | PTB mapping | External mapping | Corresponding error |", "|---|---|---|---|",
        "| 698252002, IVCD | CD | Georgia: Other | Non-CD records predicted CD |",
        "| 111975006, prolonged QT | STTC | Chapman/Georgia: Other | Non-STTC records predicted STTC |", "",
        "These rules are present in the fixed benchmark implementation, not inferred from its confusion matrix. All seven indicators reconstructed from the original headers match the saved external labels for all 17,281 primary records. In PTB training, 470 IVCD-coded records have CD indicators (196 frozen CD targets); 82 LNGQT-coded records have STTC indicators (40 frozen STTC targets).", "",
        "For Georgia, the following comparison restricts both groups to records whose original external CD indicator is zero:", "",
        "| Frozen true class | IVCD mapping disagreement: predicted CD | Comparator without PTB-positive/CD-negative mapping disagreement: predicted CD |",
        "|---|---:|---:|"]
    for row in ivcd_comparison:
        a, b = row["mapping_difference"], row["comparator"]
        lines.append(f"| {row['true_class']} | {fraction(a['k'],a['n'])} | {fraction(b['k'],b['n'])} |")
    a = {k: sum(r["mapping_difference"][k] for r in ivcd_comparison) for k in ("k", "n")}
    b = {k: sum(r["comparator"][k] for r in ivcd_comparison) for k in ("k", "n")}
    lines += [f"| All three classes | {fraction(a['k'],a['n'])} | {fraction(b['k'],b['n'])} |", "",
        "Example: E07455 is one observed Georgia ECG recording, with two original diagnosis codes: sinus tachycardia and IVCD. Applying PTB rules counterfactually to these same Georgia codes yields Normal+CD; its actual Georgia mapping is Normal+Other. Only Normal remains among the four target classes; its frozen target is Normal and the model predicts CD. This compares mapping rules, not ECGs from a person shared across datasets. No cross-dataset patient link is available; the number and labels of this person's PTB ECGs, or other Georgia ECGs, are unknown. Normal is a benchmark category rather than a clinical declaration. This is a concrete cross-source label-definition conflict, not simply another positive label in the external record.", "",
        "Across all verified mapping differences (including additional ischemia codes beyond the two examples above), strictly requiring an erroneous predicted class to be positive under PTB rules but negative under external rules identifies 5/3,675 Chapman errors and 68/4,170 Georgia errors (73 distinct records). These are 0.14% and 1.63% of the corresponding total errors, not estimated causal fractions. The mapping mechanism is real, but waveform feature reliance and clinical correctness are not established. Comparisons are exploratory, unadjusted for co-diagnoses or demographics, and have no newly estimated intervals.", "",
        "## 3. Class imbalance: recurring misses exist, but the causal explanation is not established", "",
        "| Cohort | HYP predicted Normal | Predicted Normal prevalence | True Normal prevalence |", "|---|---:|---:|---:|"]
    for d in COHORTS:
        c = audits["imbalance"]["cohorts"][d]; h = c["by_class"]["HYP"]["all"]
        lines.append(f"| {NAMES[d]} | {fraction(h['predicted_Normal_n'],h['n'])} | {100*c['predicted_Normal_n']/c['n']:.2f}% | {100*c['true_Normal_n']/c['n']:.2f}% |")
    lines += ["", "Training Normal prevalence is 65.12%, but the model does not overpredict Normal globally. Original Normal indicators are also present in 62/65 PTB, 222/257 Chapman, and 76/299 Georgia HYP-to-Normal errors. Among single-target HYP records, the rates are 2/11, 22/112, and 177/584 respectively; PTB support is sparse. The model already uses class weights [1,2,5,2]. The archived search lacks an unweighted comparison, and the comparable stronger-weight run lacks stored class-specific predictions. Thus HYP-to-Normal is a real failure mode, but attributing it to class imbalance is not supported by the available controls.", "",
        "## Methods, limits and reproducibility", "",
        "No prediction, label, normalization, model selection, or frozen result changed. No training, inference, waveform review, or bootstrap was repeated. Cohorts remain PTB fold10=1,798, Chapman=8,795, Georgia primary=8,486. Existing overall directed-error intervals are available in results/confusion_rates.csv; newly inspected diagnosis subsets are descriptive counts without uncertainty intervals. The full audits retain all inspected contrasts, including single-factor age/sex/label-multiplicity standardization and small-cell limitations. They do not form a preregistered or independently held-out causal study.", "",
        "Run `PYTHON_BIN=python3 bash subgroup_analysis/run_failure_causes.sh` from the project root. The standard-library entry verifies the archived source audits and original input hashes, independently recounts the core findings from records/headers, and builds this report plus results/failure_cause_reassessment.json. PTB metadata resolves to the local data/manifests copy or the existing server data/1.data/physionet.org/files/ptb-xl/1.0.3 original; both must match the archived input hash. Original audit logs include their full reproduction commands; logs/audit_imbalance_failure_modes_20261208.sh is the archived imbalance audit entry. Resources: one CPU, no GPU, suggested 4 GB / 10 minutes.", "",
        "Add `--figures` to generate the separate label-differences figure with Matplotlib; NumPy and Matplotlib versions are logged by the Bash wrapper. English title/caption are separate from the PNG/PDF/SVG. The focused report, numeric plot data, and output provenance are generated by this same main program.", "",
        "Archived audits: results/failure_label_mapping_audit.json; logs/cross_dataset_label_mapping_audit_20261208.log; logs/distribution_failure_audit_20261208.{json,log}; logs/imbalance_failure_audit_20261209T020112Z_41493.{json,log}.", "",
        "Source: [BenchMD label-generation rules at the exact frozen commit]("+audits["labels"]["source"]["url"]+"). The source was inspected via AST; its label-generation code was not executed. Official taxonomy: [PTB-XL 1.0.3 SCP statements](https://physionet.org/content/ptb-xl/1.0.3/scp_statements.csv). Historical audit keys containing subtype are retained for compatibility; they do not establish clinical subtype membership.", ""]
    (TASK / "FAILURE_CAUSES.md").write_text("\n".join(lines))
    focused = ["# Cross-dataset label differences", "",
               "The same diagnosis code can map to different benchmark classes. This analysis verifies the rules and links them to actual prediction errors. It does not compare paired ECG recordings of the same patient across datasets or establish causal error attribution.", "",
               "## Mapping rules", "", "| Original diagnosis / code | PTB-XL rules | Chapman rules | Georgia rules |", "|---|---|---|---|"]
    for r in mapping_rules:
        focused.append("| " + r["display_name"] + " / " + r["code"] + " | " + " | ".join(
            " + ".join(r["classes"][s]) for s in ("ptbxl", "cs", "ga")) + " |")
    focused += ["", "These are the fixed BenchMD mappings used by the experiment; they are not a clinical re-interpretation of the ECG. All seven original external indicators were verified against the diagnosis headers for 17,281 primary records.", "",
                "## E07455: one observed Georgia record", "",
                "E07455 has two original diagnoses (IVCD and sinus tachycardia), two positive Georgia benchmark classes (Normal and Other), and one retained four-class target (Normal). Its model prediction is CD. Applying PTB-XL rules to the same diagnosis codes would produce Normal + CD. That application is hypothetical: no matching PTB-XL ECG or shared patient has been identified, and the number or labels of this person's other recordings are unknown. Normal denotes a benchmark category, not clinical normality.", "",
                "## Observed Georgia errors", "",
                "Both comparison groups below have an original Georgia CD indicator of zero. The IVCD conflict group is positive for CD under PTB-XL rules; the comparator is negative for CD under both rule sets. Comparison is within the same frozen true class.", "",
                "| Frozen true class | IVCD conflict: predicted CD | No CD mapping conflict: predicted CD |", "|---|---:|---:|"]
    for row in ivcd_comparison:
        a, b = row["mapping_difference"], row["comparator"]
        focused.append(f"| {row['true_class']} | {fraction(a['k'],a['n'])} | {fraction(b['k'],b['n'])} |")
    focused += ["", "The higher CD prediction rate in each conflict group is consistent with a contribution from mapping differences. These groups are small and unadjusted for other diagnoses or demographics; the model's use of specific waveform features and causal attribution remain unverified.", "",
                "Across all diagnosis-code mapping differences, a strict criterion requires an actual error whose predicted class is positive under PTB-XL rules but negative under the external rules. It identifies **5/3,675 Chapman errors (0.14%)** and **68/4,170 Georgia errors (1.63%)**. These 73 observed errors are mapping-compatible; the percentages are not estimated fractions caused by labeling differences.", "",
                "## Figure", "", "**" + figure_data["title"] + "**", ""]
    if make_figures or (TASK / "figures/13_label_differences_evidence_paper.png").exists():
        focused += ["![Label-mapping differences](figures/13_label_differences_evidence_paper.png)", ""]
    focused += [figure_data["caption"], "", "## Reproduction", "",
                "Run `PYTHON_BIN=/path/to/python bash subgroup_analysis/run_failure_causes.sh --figures` from the project root. Python >=3.9, NumPy and Matplotlib; one CPU, 4 GB RAM, 10 minutes, no GPU. Omit `--figures` for the standard-library audit and reports. No training, inference, relabeling, or new bootstrap is performed.", "",
                "Numeric data and input hashes: results/label_differences_figure_data.json. Figure outputs: figures/13_label_differences_evidence_paper.{png,pdf,svg,txt}; figure provenance: figures/13_label_differences_plot_manifest.json. Timestamped run logs retain commands, environment, source hashes, progress, errors, and exit status. All 30 frozen subgroup outputs are checked before and after execution.", "",
                "Source: [BenchMD rules at the frozen commit](" + audits["labels"]["source"]["url"] + "). The archived code is inspected as data and is never executed.", ""]
    focused_path = TASK / "LABEL_DIFFERENCES.md"
    focused_path.write_text("\n".join(focused))
    for name, digest in frozen["outputs"].items():
        assert sha(TASK / name) == digest
    result = {"status": "complete", "started_utc": started, "ended_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "environment": {"python": sys.version, "platform": platform.platform()},
              "source_sha256": {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))},
              "resolved_ptb_metadata": str(input_path("data/manifests/ptbxl_database.csv")),
              "audits_sha256": {str(p.relative_to(ROOT)): sha(p) for p in audit_paths.values()},
              "frozen_outputs_unchanged": len(frozen["outputs"]), "production_source_verification": source_verification,
              "findings": findings,
              "label_report_sha256": sha(focused_path), "label_figure_data_sha256": sha(data_path),
              "label_figure_generated": make_figures, "label_figure_manifest": figure_manifest,
              "report_sha256": sha(TASK / "FAILURE_CAUSES.md"), "exit_status": 0}
    (TASK / "results/failure_cause_reassessment.json").write_text(json.dumps(result, indent=2)+"\n")
    print("COMPLETE report=FAILURE_CAUSES.md; shift=supported association; labels=verified differences; imbalance=unconfirmed; exit_status=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="Render the separate label-differences evidence figure (requires Matplotlib).")
    main(make_figures=parser.parse_args().figures)
