#!/usr/bin/env python3
"""
Article 64 (P18) — Stage 1A: Download 100% REAL Open Multi-Cohort Data & Lock SHA-256.
Cohorts (8 clinical-genomic cohorts + gnomAD v4.1 strict QC-PASS population reference):
  Institutional Discovery Layer (strictly reconciled by patient ID; NEVER cross-validated externally):
    1. msk_ch_2023 (42,714 pts; blood-confirmed CHIP with paired normalAltCount/Ref & tumorAltCount/Ref!)
    2. msk_ch_2020 (24,146 pts; granular pre-sequencing AGE, PLATINUM/ALKYLATOR/XRT/TOPO/ANTHRACYCLINE/TAXANE/IO)
    3. msk_impact_50k_2026 (48,179 pts / 54,331 matched tumor-normal samples; true somatic + VAFs)
  100% Non-MSK External Validation Layer:
    4. 32 TCGA PanCanAtlas 2018 studies (10,953 pts; matched tumor-normal WES + NCI GDC ABSOLUTE purity)
    5. pan_origimed_2020 (10,194 Chinese matched tumor-normal solid tumors; 100% TUMOR_PURTITY; PPM1D=0 panel exclusion)
    6. pancan_pcawg_2020 (2,583 pts; matched WGS)
    7. metastatic_solid_tumors_mich_2017 (500 pts; matched metastatic WES)
    8. pog570_bcgsc_2020 (570 pts; matched metastatic WGS)
    9. gnomAD v4.1 (807,162 individuals; GraphQL dataset gnomad_r4, STRICT QC-PASS filters == [], 9 ancestries)
Genes fetched (10 total):
  7 CHIP/DDR target genes: DNMT3A(1788), TET2(54790), ASXL1(171023), PPM1D(8493), TP53(7157), CHEK2(11200), ATM(472)
  3 Non-CHIP somatic negative controls: KRAS(3845), BRAF(673), EGFR(1956)
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK/01_raw_data"
VER_DIR = BASE_DIR / "_WORK/06_verification"
RAW_DIR.mkdir(parents=True, exist_ok=True)
VER_DIR.mkdir(parents=True, exist_ok=True)

CBIO = "https://www.cbioportal.org/api"
SESSION = requests.Session()
SESSION.headers.update({"Accept": "application/json", "User-Agent": "AcademicResearch-CHIP-Audit/1.0"})

GENES_10 = {
    "DNMT3A": 1788,
    "TET2": 54790,
    "ASXL1": 171023,
    "PPM1D": 8493,
    "TP53": 7157,
    "CHEK2": 11200,
    "ATM": 472,
    "KRAS": 3845,
    "BRAF": 673,
    "EGFR": 1956,
}
ENTREZ_TO_SYM = {v: k for k, v in GENES_10.items()}
CHIP_GENES_7 = ["DNMT3A", "TET2", "ASXL1", "PPM1D", "TP53", "CHEK2", "ATM"]

TCGA_32 = [
    "acc_tcga_pan_can_atlas_2018", "blca_tcga_pan_can_atlas_2018", "brca_tcga_pan_can_atlas_2018",
    "cesc_tcga_pan_can_atlas_2018", "chol_tcga_pan_can_atlas_2018", "coadread_tcga_pan_can_atlas_2018",
    "dlbc_tcga_pan_can_atlas_2018", "esca_tcga_pan_can_atlas_2018", "gbm_tcga_pan_can_atlas_2018",
    "hnsc_tcga_pan_can_atlas_2018", "kich_tcga_pan_can_atlas_2018", "kirc_tcga_pan_can_atlas_2018",
    "kirp_tcga_pan_can_atlas_2018", "laml_tcga_pan_can_atlas_2018", "lgg_tcga_pan_can_atlas_2018",
    "lihc_tcga_pan_can_atlas_2018", "luad_tcga_pan_can_atlas_2018", "lusc_tcga_pan_can_atlas_2018",
    "meso_tcga_pan_can_atlas_2018", "ov_tcga_pan_can_atlas_2018", "paad_tcga_pan_can_atlas_2018",
    "pcpg_tcga_pan_can_atlas_2018", "prad_tcga_pan_can_atlas_2018", "sarc_tcga_pan_can_atlas_2018",
    "skcm_tcga_pan_can_atlas_2018", "stad_tcga_pan_can_atlas_2018", "tgct_tcga_pan_can_atlas_2018",
    "thca_tcga_pan_can_atlas_2018", "thym_tcga_pan_can_atlas_2018", "ucec_tcga_pan_can_atlas_2018",
    "ucs_tcga_pan_can_atlas_2018", "uvm_tcga_pan_can_atlas_2018",
]


def req_json(method: str, url: str, payload=None, params=None, retries: int = 5, timeout: int = 90):
    for attempt in range(retries):
        try:
            if method == "GET":
                r = SESSION.get(url, params=params, timeout=timeout)
            else:
                r = SESSION.post(url, json=payload, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {r.status_code} for {url}: {r.text[:250]}")
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Failed {url}")


def fetch_clinical_wide(study_id: str, entity: str) -> pd.DataFrame:
    """Fetch patient or sample clinical attributes pivoted wide."""
    url = f"{CBIO}/studies/{study_id}/clinical-data"
    rows = req_json("GET", url, params={"clinicalDataType": entity, "projection": "DETAILED", "pageSize": 10000000})
    if not rows:
        return pd.DataFrame()
    id_col = "patientId" if entity == "PATIENT" else "sampleId"
    recs = {}
    for r in rows:
        k = r.get(id_col)
        if not k:
            continue
        if k not in recs:
            recs[k] = {"PATIENT_ID": r.get("patientId")}
            if entity == "SAMPLE":
                recs[k]["SAMPLE_ID"] = r.get("sampleId")
        recs[k][r["clinicalAttributeId"]] = r.get("value")
    df = pd.DataFrame(list(recs.values()))
    df["STUDY_ID"] = study_id
    return df


def fetch_mutations_10g(study_id: str, profile_id: str) -> pd.DataFrame:
    """Fetch extended mutations (including tumorAltCount/Ref & normalAltCount/Ref!) for 10 genes."""
    url = f"{CBIO}/molecular-profiles/{profile_id}/mutations/fetch"
    all_rows = []
    # Chunk by 5 genes to keep response sizes safe for MSK-50K / MSK-CH-2023
    entrez_list = list(GENES_10.values())
    for i in range(0, len(entrez_list), 3):
        chunk = entrez_list[i : i + 3]
        payload = {"entrezGeneIds": chunk, "sampleListId": f"{study_id}_all"}
        data = req_json("POST", url, payload=payload, params={"projection": "DETAILED"})
        for m in data:
            eg = m.get("entrezGeneId")
            all_rows.append({
                "STUDY_ID": study_id,
                "PATIENT_ID": m.get("patientId"),
                "SAMPLE_ID": m.get("sampleId"),
                "GENE": ENTREZ_TO_SYM.get(eg, str(eg)),
                "CHR": m.get("chr"),
                "START_POS": m.get("startPosition"),
                "END_POS": m.get("endPosition"),
                "REF_ALLELE": m.get("referenceAllele"),
                "ALT_ALLELE": m.get("variantAllele"),
                "VARIANT_TYPE": m.get("variantType"),
                "MUTATION_TYPE": m.get("mutationType"),
                "PROTEIN_CHANGE": m.get("proteinChange"),
                "PROTEIN_POS_START": m.get("proteinPosStart"),
                "TUMOR_ALT": m.get("tumorAltCount"),
                "TUMOR_REF": m.get("tumorRefCount"),
                "NORMAL_ALT": m.get("normalAltCount"),
                "NORMAL_REF": m.get("normalRefCount"),
                "MUTATION_STATUS": m.get("mutationStatus"),
            })
        time.sleep(0.25)
    return pd.DataFrame(all_rows)


def download_study(study_id: str, out_subdir: str) -> dict:
    d = RAW_DIR / out_subdir
    d.mkdir(parents=True, exist_ok=True)
    print(f"[cBioPortal] Downloading {study_id} -> {out_subdir}/ ...", flush=True)
    cp = fetch_clinical_wide(study_id, "PATIENT")
    cs = fetch_clinical_wide(study_id, "SAMPLE")
    # Ensure all samples/patients are captured even if they have 0 clinical attributes
    samps = req_json("GET", f"{CBIO}/studies/{study_id}/samples", params={"pageSize": 1000000})
    s_df = pd.DataFrame([{"PATIENT_ID": x["patientId"], "SAMPLE_ID": x["sampleId"], "STUDY_ID": study_id} for x in samps])
    if cs.empty:
        cs = s_df
    else:
        cs = s_df.merge(cs.drop(columns=["STUDY_ID"], errors="ignore"), on=["PATIENT_ID", "SAMPLE_ID"], how="left")
    pts = s_df[["PATIENT_ID", "STUDY_ID"]].drop_duplicates()
    if cp.empty:
        cp = pts
    else:
        cp = pts.merge(cp.drop(columns=["STUDY_ID"], errors="ignore"), on="PATIENT_ID", how="left")

    profs = req_json("GET", f"{CBIO}/studies/{study_id}/molecular-profiles")
    mut_prof = next((p["molecularProfileId"] for p in profs if p["molecularAlterationType"] == "MUTATION_EXTENDED"), None)
    mut = fetch_mutations_10g(study_id, mut_prof) if mut_prof else pd.DataFrame()

    cp.to_csv(d / "clinical_patient.tsv", sep="\t", index=False)
    cs.to_csv(d / "clinical_sample.tsv", sep="\t", index=False)
    mut.to_csv(d / "mutations_10g.tsv", sep="\t", index=False)
    info = {
        "study_id": study_id,
        "patients": int(cp["PATIENT_ID"].nunique()),
        "samples": int(cs["SAMPLE_ID"].nunique()),
        "mutations_10g": int(len(mut)),
    }
    print(f"  -> {info}", flush=True)
    return info


def download_tcga_32() -> dict:
    d = RAW_DIR / "tcga_pancan_2018"
    d.mkdir(parents=True, exist_ok=True)
    print("[TCGA-32] Downloading 32 PanCanAtlas matched tumor-normal WES studies...", flush=True)
    cp_list, cs_list, mut_list = [], [], []
    for st in TCGA_32:
        cp = fetch_clinical_wide(st, "PATIENT")
        cs = fetch_clinical_wide(st, "SAMPLE")
        samps = req_json("GET", f"{CBIO}/studies/{st}/samples", params={"pageSize": 100000})
        s_df = pd.DataFrame([{"PATIENT_ID": x["patientId"], "SAMPLE_ID": x["sampleId"], "STUDY_ID": st} for x in samps])
        cs = s_df.merge(cs.drop(columns=["STUDY_ID"], errors="ignore"), on=["PATIENT_ID", "SAMPLE_ID"], how="left") if not cs.empty else s_df
        pts = s_df[["PATIENT_ID", "STUDY_ID"]].drop_duplicates()
        cp = pts.merge(cp.drop(columns=["STUDY_ID"], errors="ignore"), on="PATIENT_ID", how="left") if not cp.empty else pts
        mut = fetch_mutations_10g(st, f"{st}_mutations")
        cp_list.append(cp)
        cs_list.append(cs)
        mut_list.append(mut)
        time.sleep(0.15)
    cp_all = pd.concat(cp_list, ignore_index=True)
    cs_all = pd.concat(cs_list, ignore_index=True)
    mut_all = pd.concat(mut_list, ignore_index=True)
    cp_all.to_csv(d / "tcga32_clinical_patient.tsv", sep="\t", index=False)
    cs_all.to_csv(d / "tcga32_clinical_sample.tsv", sep="\t", index=False)
    mut_all.to_csv(d / "tcga32_mutations_10g.tsv", sep="\t", index=False)

    # Also download official NCI GDC PanCanAtlas ABSOLUTE purity/ploidy/WGD table
    print("[NCI GDC] Downloading official TCGA PanCanAtlas ABSOLUTE purity/ploidy table...", flush=True)
    r_gdc = SESSION.get("https://api.gdc.cancer.gov/data/4f277128-f793-4354-a13d-30cc7fe9f6b5", timeout=90)
    r_gdc.raise_for_status()
    (d / "tcga_absolute_purity_ploidy.tsv").write_bytes(r_gdc.content)

    info = {
        "study_id": "tcga_32_pancanatlas_2018",
        "patients": int(cp_all["PATIENT_ID"].nunique()),
        "samples": int(cs_all["SAMPLE_ID"].nunique()),
        "mutations_10g": int(len(mut_all)),
        "absolute_bytes": len(r_gdc.content),
    }
    print(f"  -> {info}", flush=True)
    return info


def download_gnomad_v41_qc_pass() -> dict:
    """Query gnomAD v4.1 GraphQL (807,162 individuals) and strictly filter QC-PASS (filters == [])."""
    d = RAW_DIR / "gnomad_v4_1"
    d.mkdir(parents=True, exist_ok=True)
    q = """
    query($sym: String!) {
      gene(gene_symbol: $sym, reference_genome: GRCh38) {
        gene_id
        symbol
        variants(dataset: gnomad_r4) {
          variant_id
          pos
          ref
          alt
          consequence
          hgvsc
          hgvsp
          exome { ac an af filters populations { id ac an } }
          genome { ac an af filters populations { id ac an } }
        }
      }
    }
    """
    summary = {}
    all_pass_rows = []
    for sym in CHIP_GENES_7:
        print(f"[gnomAD v4.1] Fetching {sym} (strict QC-PASS filters == [])...", flush=True)
        resp = req_json("POST", "https://gnomad.broadinstitute.org/api", payload={"query": q, "variables": {"sym": sym}}, timeout=120)
        if "errors" in resp:
            raise RuntimeError(f"gnomAD GraphQL error for {sym}: {resp['errors']}")
        vs = resp["data"]["gene"]["variants"]
        # Save raw QC-summary per gene and compact QC-PASS TSV
        n_total = len(vs)
        n_pass_any = 0
        n_fail_dropped = 0
        gene_rows = []
        for v in vs:
            ex = v.get("exome")
            gn = v.get("genome")
            ex_pass = bool(ex and len(ex.get("filters") or []) == 0 and (ex.get("an") or 0) > 0)
            gn_pass = bool(gn and len(gn.get("filters") or []) == 0 and (gn.get("an") or 0) > 0)
            if not ex_pass and not gn_pass:
                n_fail_dropped += 1
                continue
            n_pass_any += 1
            # Aggregate strictly QC-PASS exome + QC-PASS genome counts per ancestry!
            tot_ac = (ex["ac"] if ex_pass else 0) + (gn["ac"] if gn_pass else 0)
            tot_an = (ex["an"] if ex_pass else 0) + (gn["an"] if gn_pass else 0)
            tot_af = tot_ac / tot_an if tot_an > 0 else 0.0
            pop_ac: dict[str, int] = {}
            pop_an: dict[str, int] = {}
            for src, ok in ((ex, ex_pass), (gn, gn_pass)):
                if not ok:
                    continue
                for p in src.get("populations") or []:
                    pid = p["id"]
                    if "_" in pid:
                        continue  # skip sex-split sub-keys if any, keep main ancestry ids
                    pop_ac[pid] = pop_ac.get(pid, 0) + int(p.get("ac") or 0)
                    pop_an[pid] = pop_an.get(pid, 0) + int(p.get("an") or 0)
            row = {
                "GENE": sym,
                "VARIANT_ID": v.get("variant_id"),
                "POS": v.get("pos"),
                "REF": v.get("ref"),
                "ALT": v.get("alt"),
                "CONSEQUENCE": v.get("consequence"),
                "HGVSP": v.get("hgvsp"),
                "EXOME_QC_PASS": int(ex_pass),
                "GENOME_QC_PASS": int(gn_pass),
                "AC_PASS": tot_ac,
                "AN_PASS": tot_an,
                "AF_PASS": round(tot_af, 8),
            }
            for pid in ["nfe", "afr", "amr", "eas", "sas", "fin", "asj", "mid", "remaining"]:
                ac_p = pop_ac.get(pid, 0)
                an_p = pop_an.get(pid, 0)
                row[f"AF_{pid}"] = round(ac_p / an_p, 8) if an_p > 0 else float("nan")
                row[f"AC_{pid}"] = ac_p
                row[f"AN_{pid}"] = an_p
            gene_rows.append(row)
        df_g = pd.DataFrame(gene_rows)
        df_g.to_csv(d / f"gnomad_v4_1_{sym}_qc_pass.tsv", sep="\t", index=False)
        all_pass_rows.extend(gene_rows)
        summary[sym] = {
            "total_variants_queried": n_total,
            "qc_pass_retained": n_pass_any,
            "non_pass_dropped": n_fail_dropped,
        }
        print(f"  -> {sym}: total={n_total:,}, QC-PASS={n_pass_any:,}, dropped={n_fail_dropped:,}", flush=True)
        time.sleep(0.8)
    (d / "gnomad_v4_1_qc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def write_checksums() -> None:
    files = sorted(
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.txt" and p.name != ".DS_Store"
    )
    lines = []
    jmap = {}
    total_bytes = 0
    for p in files:
        rel = str(p.relative_to(RAW_DIR))
        h = sha256_file(p)
        sz = p.stat().st_size
        total_bytes += sz
        lines.append(f"{h}  {rel}")
        jmap[rel] = {"sha256": h, "bytes": sz}
    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (VER_DIR / "raw_data_sha256.json").write_text(
        json.dumps({"total_files": len(files), "total_bytes": total_bytes, "files": jmap}, indent=2),
        encoding="utf-8",
    )
    print(f"[SHA-256 LOCK] {len(files)} files hashed ({total_bytes / (1024*1024):.2f} MB) -> SHA256SUMS.txt & raw_data_sha256.json synced 1:1!")


def main() -> None:
    manifest = {"study": "Article 64 (P18) Pan-Cancer CHIP Tumor-Only Contamination Audit", "cohorts": {}}
    studies = [
        ("msk_ch_2023", "msk_ch_2023"),
        ("msk_ch_2020", "msk_ch_2020"),
        ("msk_impact_50k_2026", "msk_impact_50k_2026"),
        ("pan_origimed_2020", "pan_origimed_2020"),
        ("pancan_pcawg_2020", "pancan_pcawg_2020"),
        ("metastatic_solid_tumors_mich_2017", "metastatic_solid_tumors_mich_2017"),
        ("pog570_bcgsc_2020", "pog570_bcgsc_2020"),
    ]
    for st, sub in studies:
        manifest["cohorts"][st] = download_study(st, sub)
    manifest["cohorts"]["tcga_32"] = download_tcga_32()
    manifest["gnomad_v4_1"] = download_gnomad_v41_qc_pass()
    # IMPORTANT: Write download_manifest.json BEFORE hashing so 0 unhashed extras exist!
    (RAW_DIR / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_checksums()


if __name__ == "__main__":
    main()
