"""Step 0: Extract CMS-HCC V28 reference data from the hccinfhir package.

Bypasses CMS/CDC download entirely by extracting bundled V28 data from
the hccinfhir Python package into the CSV files the pipeline expects.
"""

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    try:
        from hccinfhir.defaults import (
            coefficients_default,
            dx_to_cc_default,
            hierarchies_default,
            labels_default,
        )
    except ImportError:
        print("ERROR: hccinfhir not installed. Run: pip install hccinfhir")
        sys.exit(1)

    ref_dir = PROJECT_ROOT / "data" / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)

    model = "CMS-HCC Model V28"

    # ── 1. ICD-10 → CC Mapping ──────────────────────────────────────────
    v28_dx = {k[0]: v for k, v in dx_to_cc_default.items() if k[1] == model}
    v28_labels = {k[0]: v for k, v in labels_default.items() if k[1] == model}

    # All 115 CCs in V28 are payment HCCs
    payment_ccs = set(v28_labels.keys())

    rows = []
    for icd_code, cc_set in sorted(v28_dx.items()):
        # Format ICD code with dot (e.g., E1165 -> E11.65)
        icd_formatted = icd_code
        if len(icd_code) > 3 and "." not in icd_code:
            icd_formatted = icd_code[:3] + "." + icd_code[3:]

        for cc_num in sorted(cc_set):
            cc_label = v28_labels.get(cc_num, "")
            is_payment = cc_num in payment_ccs
            rows.append({
                "icd10_code": icd_formatted,
                "cc_number": cc_num,
                "hcc_code": f"HCC {cc_num}",
                "cc_label": cc_label,
                "is_payment_hcc": str(is_payment),
            })

    icd_path = ref_dir / "v28_icd_to_hcc.csv"
    with open(icd_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["icd10_code", "cc_number", "hcc_code", "cc_label", "is_payment_hcc"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] v28_icd_to_hcc.csv: {len(rows)} rows, {len(v28_dx)} unique ICD-10 codes, {len(payment_ccs)} payment HCCs")

    # ── 2. ICD-10 Descriptions (minimal from code formatting) ───────────
    desc_rows = []
    for icd_code in sorted(v28_dx.keys()):
        icd_formatted = icd_code
        if len(icd_code) > 3 and "." not in icd_code:
            icd_formatted = icd_code[:3] + "." + icd_code[3:]

        cc_set = v28_dx[icd_code]
        cc_labels = [v28_labels.get(cc, "") for cc in cc_set]
        desc = "; ".join(filter(None, cc_labels)) or icd_formatted
        category = icd_formatted[:3] if len(icd_formatted) >= 3 else icd_formatted

        desc_rows.append({
            "icd10_code": icd_formatted,
            "short_desc": desc,
            "long_desc": desc,
            "description": desc,
            "category_code": category,
            "category_desc": "",
            "includes": "",
            "excludes1": "",
            "excludes2": "",
            "code_first": "",
            "use_additional": "",
            "is_billable": "True",
            "is_chronic": "True",
        })

    desc_path = ref_dir / "icd10_descriptions.csv"
    with open(desc_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "icd10_code", "short_desc", "long_desc", "description",
            "category_code", "category_desc", "includes", "excludes1",
            "excludes2", "code_first", "use_additional", "is_billable", "is_chronic",
        ])
        writer.writeheader()
        writer.writerows(desc_rows)
    print(f"[OK] icd10_descriptions.csv: {len(desc_rows)} codes")

    # ── 3. HCC Coefficients ─────────────────────────────────────────────
    # Parse coefficient keys like "cna_hcc1", "cfa_hcc37", etc.
    v28_coeff = {k[0]: v for k, v in coefficients_default.items() if k[1] == model}

    coeff_rows = []
    segment_map = {
        "cna": "Community_NonDual_Aged",
        "cnd": "Community_NonDual_Disabled",
        "cfa": "Community_FullDual_Aged",
        "cfd": "Community_FullDual_Disabled",
        "ins": "Institutional",
        "ne": "New_Enrollee",
        "snp_ne": "SNP_New_Enrollee",
    }

    for key, coeff_val in sorted(v28_coeff.items()):
        parts = key.split("_hcc")
        if len(parts) == 2:
            segment_prefix = parts[0]
            hcc_num = parts[1].split("_")[0]  # Handle suffixes
            if hcc_num.isdigit():
                segment = segment_map.get(segment_prefix, segment_prefix)
                hcc_code = f"HCC {hcc_num}"
                coeff_rows.append({
                    "hcc_code": hcc_code,
                    "segment": segment,
                    "coefficient": coeff_val,
                    "coefficient_community_nondual_aged": coeff_val if segment_prefix == "cna" else "",
                    "hcc_description": v28_labels.get(hcc_num, ""),
                })

    coeff_path = ref_dir / "v28_coefficients.csv"
    with open(coeff_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "hcc_code", "segment", "coefficient",
            "coefficient_community_nondual_aged", "hcc_description",
        ])
        writer.writeheader()
        writer.writerows(coeff_rows)
    print(f"[OK] v28_coefficients.csv: {len(coeff_rows)} rows")

    # ── 4. HCC Hierarchies ──────────────────────────────────────────────
    v28_hier = {k[0]: v for k, v in hierarchies_default.items() if k[1] == model}

    hier_rows = []
    for parent_cc, children in sorted(v28_hier.items()):
        for child_cc in sorted(children):
            hier_rows.append({
                "parent_hcc": f"HCC {parent_cc}",
                "child_hcc": f"HCC {child_cc}",
                "hcc_code": f"HCC {parent_cc}",
            })

    hier_path = ref_dir / "v28_hierarchies.csv"
    with open(hier_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["parent_hcc", "child_hcc", "hcc_code"])
        writer.writeheader()
        writer.writerows(hier_rows)
    print(f"[OK] v28_hierarchies.csv: {len(hier_rows)} hierarchy pairs")

    # ── 5. Interactions (extract from coefficient keys) ─────────────────
    interaction_rows = []
    for key, coeff_val in sorted(v28_coeff.items()):
        # Patterns like "cna_hcc85_hcc96" or "cna_chr_lung_card_resp_fail"
        if key.count("_hcc") >= 2:
            parts = key.split("_hcc")
            segment_prefix = parts[0]
            segment = segment_map.get(segment_prefix, segment_prefix)
            hcc_nums = []
            for p in parts[1:]:
                num = p.split("_")[0]
                if num.isdigit():
                    hcc_nums.append(num)
            if len(hcc_nums) == 2:
                interaction_rows.append({
                    "hcc_1": f"HCC {hcc_nums[0]}",
                    "hcc_2": f"HCC {hcc_nums[1]}",
                    "segment": segment,
                    "interaction_coefficient": coeff_val,
                })

    inter_path = ref_dir / "v28_interactions.csv"
    with open(inter_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "hcc_1", "hcc_2", "segment", "interaction_coefficient",
        ])
        writer.writeheader()
        writer.writerows(interaction_rows)
    print(f"[OK] v28_interactions.csv: {len(interaction_rows)} interaction terms")

    # ── 6. HuggingFace placeholder ──────────────────────────────────────
    hf_path = ref_dir / "hf_icd10_pairs.csv"
    if not hf_path.exists():
        with open(hf_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["icd10_code", "description", "source"])
            writer.writeheader()
        print(f"[OK] hf_icd10_pairs.csv: empty placeholder")
    else:
        print(f"[OK] hf_icd10_pairs.csv: already exists")

    print(f"\nAll reference files written to: {ref_dir}")
    print("You can now run: python scripts/02_build_label_space.py")


if __name__ == "__main__":
    main()
