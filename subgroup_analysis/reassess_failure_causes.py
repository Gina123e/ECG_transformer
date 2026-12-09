#!/usr/bin/env python3
"""Reassess fixed-model errors under shift, imbalance and cross-source labels.

One CPU, Python standard library. Reuse and verify archived, reproducible audits;
independently recount their main results from joined records and original Dx.
No relabelling, waveform inference, training, or new confidence intervals.
"""
import ast
import collections
import csv
import datetime as dt
import hashlib
import json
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


def main():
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
    # Recount the training diagnosis subtype and its external error concentration.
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
    findings = {
        "distribution_shift": {"pattern": "Chapman CD -> STTC in SVT-coded records",
            "status": "specific subtype shift and associated error concentration supported; causal isolation absent",
            "train_subtype_cd": {"k": train_svt_cd, "n": train_cd}, "details": svt},
        "label_differences": {"pattern": "Georgia non-CD -> CD with IVCD mapping discordance",
            "status": "actual source-specific mapping differences verified; corresponding errors and associations observed",
            "ivcd_by_true_class": ivcd_comparison, "mapping_compatible_errors": mapping_errors,
            "source": audits["labels"]["source"]},
        "class_imbalance": {"pattern": "HYP -> Normal",
            "status": "recurring errors verified; attribution to class imbalance remains unconfirmed",
            "details": audits["imbalance"]["cohorts"], "training_review": audits["imbalance"]["class_weights_review"]}}
    lines = ["# Failure modes under distribution shift, class imbalance, and label differences", "",
        "Fixed V2, seed 44, epoch 11. This reassessment follows the user's definitions: label differences mean cross-dataset diagnosis-to-class mapping differences, rather than within-record label overlap. Results are exploratory associations, not controlled causal estimates.", "",
        "## 1. Distribution shift: a rare training subtype is common among Chapman CD records", "",
        "The diagnosis code 426761007 is named SVTAC in the PTB mapping and SVT in Chapman. It maps to CD in all three sources. Therefore this example concerns within-class diagnostic composition, not a mapping disagreement.", "",
        "| Evidence | PTB training | PTB test | Chapman | Georgia |", "|---|---:|---:|---:|---:|",
        "| SVT-coded records within frozen CD | 8/1,383 (0.58%) | 1/176 (0.57%) | 508/1,145 (44.37%) | 16/1,137 (1.41%) |",
        "| SVT-coded CD predicted STTC | Not evaluated | 0/1 | 284/508 (55.91%) | 8/16 (50.00%) |",
        "| All CD predicted STTC | Not evaluated | 39/176 (22.16%) | 500/1,145 (43.67%) | 212/1,137 (18.65%) |", "",
        "In Chapman, this subtype accounts for 284/500 (56.8%) CD-to-STTC errors. The error rate is 55.91% with the code versus 33.91% without it. Among records with only one positive target class, the difference persists: 237/437 (54.23%) versus 49/172 (28.49%). Only 33 of the 284 subtype errors originally include STTC, so label overlap does not account for most of them.", "",
        "Interpretation: training coverage of this CD subtype is limited while it comprises nearly half of Chapman CD records. Across all four training classes, 18 records contain SVTAC; 8 have frozen target CD. This is direct evidence of coded subtype distribution shift associated with a recurring error. PTB test n=1 and Georgia n=16 are too small to characterize subtype performance reliably; no controlled retraining establishes a causal effect. PTB counts use SCP code presence, including SVTAC values recorded as 0.0, without interpreting those values as clinical probabilities. This analysis measures diagnosis-code composition, not waveform-feature shift; source-specific annotation practices may also affect code prevalence.", "",
        "## 2. Label differences: the same diagnosis maps to different benchmark classes", "",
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
        "Example: Georgia E07455 has original codes for sinus tachycardia and IVCD. PTB rules yield Normal+CD; Georgia rules yield Normal+Other. Its frozen target is Normal and the model predicts CD. This is a concrete cross-source label-definition conflict, not simply another positive label in the external record.", "",
        "Across all verified mapping differences (including additional ischemia codes beyond the two examples above), strictly requiring the predicted class to be positive under PTB rules but negative under external rules identifies 5 Chapman and 68 Georgia errors (73 distinct records). These are 0.14% and 1.63% of the corresponding total errors, not estimated causal fractions. The mapping mechanism is real, but waveform feature reliance and clinical correctness are not established. Comparisons are exploratory, unadjusted for co-diagnoses or demographics, and have no newly estimated intervals.", "",
        "## 3. Class imbalance: recurring misses exist, but the causal explanation is not established", "",
        "| Cohort | HYP predicted Normal | Predicted Normal prevalence | True Normal prevalence |", "|---|---:|---:|---:|"]
    for d in COHORTS:
        c = audits["imbalance"]["cohorts"][d]; h = c["by_class"]["HYP"]["all"]
        lines.append(f"| {NAMES[d]} | {fraction(h['predicted_Normal_n'],h['n'])} | {100*c['predicted_Normal_n']/c['n']:.2f}% | {100*c['true_Normal_n']/c['n']:.2f}% |")
    lines += ["", "Training Normal prevalence is 65.12%, but the model does not overpredict Normal globally. Original Normal indicators are also present in 62/65 PTB, 222/257 Chapman, and 76/299 Georgia HYP-to-Normal errors. Among single-target HYP records, the rates are 2/11, 22/112, and 177/584 respectively; PTB support is sparse. The model already uses class weights [1,2,5,2]. The archived search lacks an unweighted comparison, and the comparable stronger-weight run lacks stored class-specific predictions. Thus HYP-to-Normal is a real failure mode, but attributing it to class imbalance is not supported by the available controls.", "",
        "## Methods, limits and reproducibility", "",
        "No prediction, label, normalization, model selection, or frozen result changed. No training, inference, waveform review, or bootstrap was repeated. Cohorts remain PTB fold10=1,798, Chapman=8,795, Georgia primary=8,486. Existing overall directed-error intervals are available in results/confusion_rates.csv; newly inspected diagnosis subsets are descriptive counts without uncertainty intervals. The full audits retain all inspected contrasts, including single-factor age/sex/label-multiplicity standardization and small-cell limitations. They do not form a preregistered or independently held-out causal study.", "",
        "Run `PYTHON_BIN=python3 bash subgroup_analysis/run_failure_causes.sh` from the project root. The standard-library entry verifies the archived source audits and original input hashes, independently recounts the core findings from records/headers, and builds this report plus results/failure_cause_reassessment.json. PTB metadata resolves to the local data/manifests copy or the existing server data/1.data/physionet.org/files/ptb-xl/1.0.3 original; both must match the archived input hash. Original audit logs include their full reproduction commands; logs/audit_imbalance_failure_modes_20261208.sh is the archived imbalance audit entry. Resources: one CPU, no GPU, suggested 4 GB / 10 minutes.", "",
        "Archived audits: results/failure_label_mapping_audit.json; logs/cross_dataset_label_mapping_audit_20261208.log; logs/distribution_failure_audit_20261208.{json,log}; logs/imbalance_failure_audit_20261209T020112Z_41493.{json,log}.", "",
        "Source: [BenchMD label-generation rules at the exact frozen commit]("+audits["labels"]["source"]["url"]+"). The source was inspected via AST; its label-generation code was not executed.", ""]
    (TASK / "FAILURE_CAUSES.md").write_text("\n".join(lines))
    for name, digest in frozen["outputs"].items():
        assert sha(TASK / name) == digest
    result = {"status": "complete", "started_utc": started, "ended_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
              "environment": {"python": sys.version, "platform": platform.platform()},
              "source_sha256": {str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))},
              "resolved_ptb_metadata": str(input_path("data/manifests/ptbxl_database.csv")),
              "audits_sha256": {str(p.relative_to(ROOT)): sha(p) for p in audit_paths.values()},
              "frozen_outputs_unchanged": len(frozen["outputs"]), "production_source_verification": source_verification,
              "findings": findings,
              "report_sha256": sha(TASK / "FAILURE_CAUSES.md"), "exit_status": 0}
    (TASK / "results/failure_cause_reassessment.json").write_text(json.dumps(result, indent=2)+"\n")
    print("COMPLETE report=FAILURE_CAUSES.md; shift=supported association; labels=verified differences; imbalance=unconfirmed; exit_status=0")


if __name__ == "__main__":
    main()
