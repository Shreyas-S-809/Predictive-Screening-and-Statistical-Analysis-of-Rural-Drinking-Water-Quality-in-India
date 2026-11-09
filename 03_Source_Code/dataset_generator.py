"""Synthetic JJM Water Source Water Quality dataset generator.

Generates a statistically realistic 15,240-row raw dataset modeled after the
AIKosh 'JJM Water Source Water Quality Data' (Department of Drinking Water and
Sanitation, Ministry of Jal Shakti, Government of India) and calibrated to
BIS IS 10500:2012 drinking water quality limits.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


SEED = 42
N_BASE_RECORDS = 15_000
N_EXACT_DUPLICATES = 180
N_NEAR_DUPLICATES = 60

# Authentic Indian States, LGD Codes, Districts, and regional hydrogeological biases
STATE_PROFILES = {
    "Karnataka": {
        "lgd": 29,
        "weight": 0.12,
        "districts": {
            "Mandya": ["Srirangapatna", "Maddur", "Malavalli"],
            "Mysuru": ["Nanjangud", "Hunsur", "T. Narasipura"],
            "Kolar": ["Bangarapet", "Mulbagal", "Malur"],
            "Tumakuru": ["Pavagada", "Sira", "Gubbi"],
        },
        "ph_mean": 7.55,
        "tds_scale": 540,
        "fluoride_mult": 1.45,
        "arsenic_mult": 0.15,
        "iron_mult": 0.45,
        "nitrate_mult": 1.10,
    },
    "Rajasthan": {
        "lgd": 8,
        "weight": 0.11,
        "districts": {
            "Jaipur": ["Amber", "Chomu", "Sanganer"],
            "Jodhpur": ["Bilara", "Osian", "Phalodi"],
            "Nagaur": ["Makrana", "Merta", "Didwana"],
            "Barmer": ["Balotra", "Chohtan", "Siwana"],
        },
        "ph_mean": 7.95,
        "tds_scale": 980,
        "fluoride_mult": 2.15,
        "arsenic_mult": 0.12,
        "iron_mult": 0.35,
        "nitrate_mult": 1.35,
    },
    "Bihar": {
        "lgd": 10,
        "weight": 0.11,
        "districts": {
            "Patna": ["Danapur", "Barh", "Masaurhi"],
            "Vaishali": ["Hajipur", "Mahnar", "Raghopur"],
            "Bhojpur": ["Arrah", "Koilwar", "Shahpur"],
        },
        "ph_mean": 7.35,
        "tds_scale": 390,
        "fluoride_mult": 0.65,
        "arsenic_mult": 3.40,
        "iron_mult": 1.75,
        "nitrate_mult": 1.05,
    },
    "West Bengal": {
        "lgd": 19,
        "weight": 0.10,
        "districts": {
            "Murshidabad": ["Berhampore", "Lalgola", "Domkal"],
            "Nadia": ["Krishnanagar", "Ranaghat", "Chakdaha"],
            "Malda": ["English Bazar", "Kaliachak", "Gazole"],
        },
        "ph_mean": 7.25,
        "tds_scale": 410,
        "fluoride_mult": 0.70,
        "arsenic_mult": 3.80,
        "iron_mult": 1.85,
        "nitrate_mult": 0.90,
    },
    "Assam": {
        "lgd": 18,
        "weight": 0.08,
        "districts": {
            "Kamrup": ["Rangia", "Hajo", "Boko"],
            "Jorhat": ["Titabor", "Teok", "Majuli"],
            "Nagaon": ["Kaliabor", "Raha", "Lanka"],
        },
        "ph_mean": 6.62,
        "tds_scale": 250,
        "fluoride_mult": 0.85,
        "arsenic_mult": 1.65,
        "iron_mult": 2.85,
        "nitrate_mult": 0.65,
    },
    "Uttar Pradesh": {
        "lgd": 9,
        "weight": 0.13,
        "districts": {
            "Varanasi": ["Pindra", "Chiraigaon", "Arajiline"],
            "Prayagraj": ["Soraon", "Phulpur", "Karchhana"],
            "Agra": ["Fatehabad", "Kheragarh", "Etmadpur"],
        },
        "ph_mean": 7.60,
        "tds_scale": 520,
        "fluoride_mult": 1.25,
        "arsenic_mult": 1.20,
        "iron_mult": 0.90,
        "nitrate_mult": 1.40,
    },
    "Maharashtra": {
        "lgd": 27,
        "weight": 0.10,
        "districts": {
            "Pune": ["Baramati", "Shirur", "Junnar"],
            "Nagpur": ["Kamptee", "Hingna", "Ramtek"],
            "Jalna": ["Ambad", "Bhokardan", "Partur"],
        },
        "ph_mean": 7.50,
        "tds_scale": 490,
        "fluoride_mult": 0.90,
        "arsenic_mult": 0.15,
        "iron_mult": 0.55,
        "nitrate_mult": 1.20,
    },
    "Odisha": {
        "lgd": 21,
        "weight": 0.08,
        "districts": {
            "Cuttack": ["Athagarh", "Banki", "Salipur"],
            "Koraput": ["Jeypore", "Semiliguda", "Pottangi"],
            "Mayurbhanj": ["Baripada", "Rairangpur", "Karanjia"],
        },
        "ph_mean": 6.82,
        "tds_scale": 300,
        "fluoride_mult": 0.80,
        "arsenic_mult": 0.25,
        "iron_mult": 2.35,
        "nitrate_mult": 0.85,
    },
    "Tamil Nadu": {
        "lgd": 33,
        "weight": 0.09,
        "districts": {
            "Madurai": ["Melur", "Thirumangalam", "Usilampatti"],
            "Coimbatore": ["Pollachi", "Sulur", "Mettupalayam"],
            "Cuddalore": ["Chidambaram", "Panruti", "Vriddhachalam"],
        },
        "ph_mean": 7.65,
        "tds_scale": 720,
        "fluoride_mult": 1.05,
        "arsenic_mult": 0.15,
        "iron_mult": 0.50,
        "nitrate_mult": 1.25,
    },
    "Madhya Pradesh": {
        "lgd": 23,
        "weight": 0.08,
        "districts": {
            "Bhopal": ["Berasia", "Phanda"],
            "Jhabua": ["Petlawad", "Thandla", "Meghnagar"],
            "Dhar": ["Kukshi", "Manawar", "Badnawar"],
        },
        "ph_mean": 7.58,
        "tds_scale": 510,
        "fluoride_mult": 1.60,
        "arsenic_mult": 0.18,
        "iron_mult": 0.65,
        "nitrate_mult": 1.15,
    },
}

SOURCE_TYPES = [
    "Hand Pump",
    "Tube Well / Borewell",
    "Piped Water Supply (PWS)",
    "Open Well",
    "Surface / Spring",
]
SOURCE_WEIGHTS = [0.34, 0.28, 0.24, 0.09, 0.05]

SAMPLE_LOCATIONS = [
    "Source",
    "Household Tap",
    "School",
    "Anganwadi Centre",
    "Public Standpost",
]

PANCHAYAT_SUFFIXES = ["Gram Panchayat", "GP"]
VILLAGE_PREFIXES = [
    "Rampur", "Shivpur", "Keshavpur", "Nandigram", "Devipur", "Gopalpur",
    "Lakshmipur", "Madhavpur", "Chandanpur", "Haripur", "Suryapur", "Bhimpur",
    "Belawadi", "Huliyur", "Kaveripura", "Krishnapur", "Ambedkar Nagar", "Shantinagar",
]


def _month_to_season(month: int) -> str:
    if month in (3, 4, 5):
        return "Pre-Monsoon"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    if month in (10, 11):
        return "Post-Monsoon"
    return "Winter"


def _date_to_fy(dt: pd.Timestamp) -> str:
    if dt.month >= 4:
        return f"{dt.year}-{str(dt.year + 1)[-2:]}"
    return f"{dt.year - 1}-{str(dt.year)[-2:]}"


def generate_jjm_water_quality_dataset(n_records: int = N_BASE_RECORDS, seed: int = SEED) -> pd.DataFrame:
    """Create raw synthetic JJM Water Source Water Quality records with realistic noise."""
    rng = np.random.default_rng(seed)

    states = list(STATE_PROFILES.keys())
    state_probs = np.array([STATE_PROFILES[s]["weight"] for s in states])
    state_probs /= state_probs.sum()

    chosen_states = rng.choice(states, size=n_records, p=state_probs)
    state_lgd_codes = np.array([STATE_PROFILES[s]["lgd"] for s in chosen_states])

    districts = []
    blocks = []
    gps = []
    villages = []
    for st in chosen_states:
        dist_map = STATE_PROFILES[st]["districts"]
        dist = rng.choice(list(dist_map.keys()))
        blk = rng.choice(dist_map[dist])
        v_base = rng.choice(VILLAGE_PREFIXES)
        suffix_num = int(rng.integers(1, 25))
        districts.append(dist)
        blocks.append(blk)
        gps.append(f"{blk} {v_base} {rng.choice(PANCHAYAT_SUFFIXES)}")
        villages.append(f"{v_base}-{suffix_num:02d}")

    # Dates spanning April 2023 to March 2026 (FY 2023-24, 2024-25, 2025-26)
    start_ts = pd.Timestamp("2023-04-01")
    day_offsets = rng.integers(0, 1095, size=n_records)
    dates = pd.to_datetime(start_ts) + pd.to_timedelta(day_offsets, unit="D")
    seasons = np.array([_month_to_season(d.month) for d in dates])
    financial_years = np.array([_date_to_fy(d) for d in dates])

    source_types = rng.choice(SOURCE_TYPES, size=n_records, p=SOURCE_WEIGHTS)

    sample_locations = []
    source_depth = np.zeros(n_records)
    for i, src in enumerate(source_types):
        if src == "Piped Water Supply (PWS)":
            sample_locations.append(
                rng.choice(
                    ["Household Tap", "School", "Anganwadi Centre", "Public Standpost", "Source"],
                    p=[0.48, 0.16, 0.14, 0.14, 0.08],
                )
            )
            source_depth[i] = np.clip(rng.normal(70, 22), 15, 145)
        elif src == "Tube Well / Borewell":
            sample_locations.append(
                rng.choice(["Source", "School", "Public Standpost", "Anganwadi Centre"], p=[0.55, 0.15, 0.20, 0.10])
            )
            source_depth[i] = np.clip(rng.normal(85, 28), 30, 180)
        elif src == "Hand Pump":
            sample_locations.append(
                rng.choice(["Source", "Public Standpost", "School", "Anganwadi Centre"], p=[0.62, 0.20, 0.10, 0.08])
            )
            source_depth[i] = np.clip(rng.normal(36, 12), 12, 75)
        elif src == "Open Well":
            sample_locations.append(rng.choice(["Source", "Public Standpost"], p=[0.85, 0.15]))
            source_depth[i] = np.clip(rng.normal(11, 4.2), 3, 25)
        else:  # Surface / Spring
            sample_locations.append(rng.choice(["Source", "Public Standpost"], p=[0.80, 0.20]))
            source_depth[i] = np.clip(rng.normal(2.2, 1.1), 0.5, 6.0)

    # Vectorized hydrogeological features
    ph_base = np.array([STATE_PROFILES[s]["ph_mean"] for s in chosen_states])
    tds_scale = np.array([STATE_PROFILES[s]["tds_scale"] for s in chosen_states])
    fl_mult = np.array([STATE_PROFILES[s]["fluoride_mult"] for s in chosen_states])
    as_mult = np.array([STATE_PROFILES[s]["arsenic_mult"] for s in chosen_states])
    fe_mult = np.array([STATE_PROFILES[s]["iron_mult"] for s in chosen_states])
    no3_mult = np.array([STATE_PROFILES[s]["nitrate_mult"] for s in chosen_states])

    is_monsoon = (seasons == "Monsoon").astype(float)
    is_post_monsoon = (seasons == "Post-Monsoon").astype(float)
    is_pre_monsoon = (seasons == "Pre-Monsoon").astype(float)
    is_pws = (source_types == "Piped Water Supply (PWS)").astype(float)
    is_open_well = (source_types == "Open Well").astype(float)
    is_surface = (source_types == "Surface / Spring").astype(float)
    is_borewell = (source_types == "Tube Well / Borewell").astype(float)
    is_handpump = (source_types == "Hand Pump").astype(float)

    # Shared latent geochemical & anthropogenic risk factors (couple field measurements to lab outcomes)
    mineral_factor = rng.normal(0, 1, size=n_records)
    runoff_factor = rng.normal(0, 1, size=n_records)
    redox_factor = rng.normal(0, 1, size=n_records)

    # 1. pH (BIS acceptable 6.5 - 8.5)
    ph = (
        ph_base
        + 0.10 * mineral_factor
        - 0.12 * is_monsoon
        + 0.08 * is_borewell
        - 0.06 * is_surface
        + rng.normal(0, 0.30, size=n_records)
    )
    ph = np.clip(np.round(ph, 2), 5.4, 9.4)

    # 2. TDS (mg/L) - log-normal skewed right
    tds_log = (
        np.log(tds_scale)
        + 0.32 * mineral_factor
        + 0.15 * is_pre_monsoon
        - 0.12 * is_monsoon
        + 0.16 * (source_depth / 100.0)
        - 0.25 * is_surface
        + rng.normal(0, 0.28, size=n_records)
    )
    tds = np.clip(np.round(np.exp(tds_log), 1), 45.0, 3400.0)

    # 3. Turbidity (NTU) - elevated in Monsoon, Open Wells, Surface water, and high runoff
    turb_log = (
        -0.75
        + 0.78 * is_monsoon
        + 0.25 * is_post_monsoon
        + 1.05 * is_open_well
        + 1.35 * is_surface
        - 0.55 * is_pws
        + 0.62 * runoff_factor
        + rng.normal(0, 0.36, size=n_records)
    )
    turbidity = np.clip(np.round(np.exp(turb_log), 2), 0.1, 24.0)

    # 4. Total Hardness (mg/L as CaCO3) - strongly tied to TDS & mineral factor
    hardness = (
        0.33 * tds
        + 30.0 * mineral_factor
        + 24.0 * is_borewell
        + rng.normal(0, 34.0, size=n_records)
    )
    hardness = np.clip(np.round(hardness, 1), 20.0, 980.0)

    # 5. Total Alkalinity (mg/L as CaCO3) - tied to TDS, pH, and hardness
    alkalinity = (
        0.28 * tds
        + 32.0 * (ph - 7.0)
        + 16.0 * mineral_factor
        + rng.normal(0, 28.0, size=n_records)
    )
    alkalinity = np.clip(np.round(alkalinity, 1), 18.0, 880.0)

    # 6. Chloride (mg/L) - strongly correlated with TDS in arid/coastal belts
    chloride = (
        0.27 * tds
        + 26.0 * mineral_factor
        + 32.0 * is_pre_monsoon
        + rng.normal(0, 32.0, size=n_records)
    )
    chloride = np.clip(np.round(chloride, 1), 8.0, 1450.0)

    # 7. Residual Chlorine (mg/L) - higher in well-treated PWS, drops when turbidity/runoff high
    res_cl = np.where(
        is_pws > 0.5,
        np.clip(0.34 - 0.045 * turbidity + rng.normal(0, 0.09, size=n_records), 0.0, 1.2),
        np.clip(0.02 + rng.exponential(0.025, size=n_records) - 0.01 * is_open_well, 0.0, 0.30),
    )
    res_cl = np.round(res_cl, 2)

    # 8. Nitrate (mg/L, BIS limit 45 mg/L) - tied to shallow depth, open wells, runoff, turbidity, TDS
    nitrate_log = (
        np.log(9.5 * no3_mult)
        + 0.52 * is_open_well
        + 0.25 * is_handpump
        + 0.28 * is_monsoon
        + 0.20 * is_post_monsoon
        - 0.38 * (source_depth / 100.0)
        + 0.34 * np.log1p(turbidity)
        + 0.22 * (tds / 1000.0)
        + 0.42 * runoff_factor
        - 0.60 * res_cl
        + rng.normal(0, 0.38, size=n_records)
    )
    nitrate = np.clip(np.round(np.exp(nitrate_log), 2), 0.5, 135.0)

    # 9. Fluoride (mg/L, BIS acceptable 1.0, permissible 1.5) - deeper alkaline aquifers
    fluoride_log = (
        np.log(0.29 * fl_mult)
        + 0.48 * (ph - 7.3)
        + 0.34 * (alkalinity / 300.0)
        + 0.26 * (source_depth / 100.0)
        + 0.24 * is_borewell
        + 0.24 * mineral_factor
        + rng.normal(0, 0.34, size=n_records)
    )
    fluoride = np.clip(np.round(np.exp(fluoride_log), 2), 0.05, 4.2)

    # 10. Iron (mg/L, BIS limit 1.0 mg/L per Amend. 1) - lateritic/alluvial low-pH & reducing aquifers
    iron_log = (
        np.log(0.18 * fe_mult)
        - 0.55 * (ph - 7.2)
        + 0.36 * is_handpump
        + 0.20 * is_monsoon
        + 0.40 * redox_factor
        + 0.22 * np.log1p(turbidity)
        + rng.normal(0, 0.42, size=n_records)
    )
    iron = np.clip(np.round(np.exp(iron_log), 2), 0.02, 5.5)

    # 11. Arsenic (mg/L, BIS limit 0.01 mg/L) - alluvial reductive dissolution (Bihar, WB, Assam)
    arsenic_log = (
        np.log(0.0014 * as_mult)
        + 0.48 * redox_factor
        + 0.34 * np.log1p(iron)
        + 0.30 * is_handpump
        + 0.24 * ((source_depth >= 15) & (source_depth <= 65)).astype(float)
        + rng.normal(0, 0.46, size=n_records)
    )
    arsenic = np.clip(np.round(np.exp(arsenic_log), 4), 0.0005, 0.18)

    # 12. E. coli (MPN/100 mL, BIS safe = 0) - strongly linked to high turbidity, low residual Cl, shallow sources, monsoon
    ecoli_logit = (
        -3.15
        + 0.85 * np.log1p(turbidity)
        - 4.10 * res_cl
        + 1.05 * is_monsoon
        + 0.40 * is_post_monsoon
        + 1.15 * is_open_well
        + 1.35 * is_surface
        - 0.80 * is_pws
        - 0.75 * (source_depth / 100.0)
        + 0.65 * runoff_factor
        + 0.40 * np.abs(ph - 7.3)
        + rng.normal(0, 0.40, size=n_records)
    )
    ecoli_prob = 1.0 / (1.0 + np.exp(-ecoli_logit))
    has_ecoli = rng.random(n_records) < ecoli_prob
    ecoli_counts = np.where(
        has_ecoli,
        np.clip(rng.poisson(lam=np.clip(4.0 + 3.0 * turbidity, 2, 45)), 1, 120),
        0,
    )

    # BIS IS 10500:2012 Contamination Determination
    is_contaminated = (
        (ecoli_counts > 0)
        | (arsenic > 0.01)
        | (fluoride > 1.5)
        | (nitrate > 45.0)
        | (iron > 1.0)
        | (ph < 6.5)
        | (ph > 8.5)
        | (tds > 2000.0)
        | (turbidity > 5.0)
        | (chloride > 1000.0)
        | (hardness > 600.0)
        | (alkalinity > 600.0)
    ).astype(int)

    contamination_status = np.where(is_contaminated == 1, "Contaminated", "Safe")

    df = pd.DataFrame(
        {
            "sample_id": [f"JJM-{dates[i].year}-{i + 1:06d}" for i in range(n_records)],
            "financial_year": financial_years,
            "test_date": [d.strftime("%Y-%m-%d") for d in dates],
            "season": seasons,
            "state_name": chosen_states,
            "state_lgd_code": state_lgd_codes,
            "district_name": districts,
            "block_name": blocks,
            "gram_panchayat": gps,
            "village_name": villages,
            "source_type": source_types,
            "sample_location": sample_locations,
            "source_depth_m": np.round(source_depth, 1),
            "ph": ph,
            "tds_mg_l": tds,
            "turbidity_ntu": turbidity,
            "hardness_mg_l": hardness,
            "alkalinity_mg_l": alkalinity,
            "chloride_mg_l": chloride,
            "nitrate_mg_l": nitrate,
            "fluoride_mg_l": fluoride,
            "iron_mg_l": iron,
            "arsenic_mg_l": arsenic,
            "residual_chlorine_mg_l": res_cl,
            "ecoli_mpn_100ml": ecoli_counts,
            "contamination_status": contamination_status,
        }
    )

    # Inject realistic raw data quality issues for Task 2 Data Preparation
    df_raw = df.copy()

    # 1. Missing values across numeric and categorical columns (~1.5% - 3.5%)
    missing_rates = {
        "ph": 0.020,
        "tds_mg_l": 0.024,
        "turbidity_ntu": 0.018,
        "hardness_mg_l": 0.022,
        "alkalinity_mg_l": 0.020,
        "chloride_mg_l": 0.016,
        "nitrate_mg_l": 0.025,
        "fluoride_mg_l": 0.021,
        "iron_mg_l": 0.023,
        "arsenic_mg_l": 0.028,
        "residual_chlorine_mg_l": 0.026,
        "source_depth_m": 0.032,
        "sample_location": 0.012,
    }
    for col, rate in missing_rates.items():
        mask = rng.random(n_records) < rate
        df_raw.loc[mask, col] = np.nan

    # 2. Invalid / sentinel out-of-range sensor entries (~0.3% across key numeric fields)
    n_invalid = 35
    bad_ph_idx = rng.choice(n_records, size=n_invalid, replace=False)
    df_raw.loc[bad_ph_idx[:18], "ph"] = rng.choice([-1.2, 0.0, 15.8, 17.4], size=18)
    df_raw.loc[bad_ph_idx[18:], "tds_mg_l"] = rng.choice([-120.0, -45.0, 99999.0], size=17)
    bad_turb_idx = rng.choice(n_records, size=20, replace=False)
    df_raw.loc[bad_turb_idx, "turbidity_ntu"] = rng.choice([-2.5, -0.8], size=20)
    bad_depth_idx = rng.choice(n_records, size=18, replace=False)
    df_raw.loc[bad_depth_idx, "source_depth_m"] = -15.0

    # 3. Formatting inconsistencies in categorical strings and dates
    messy_src_idx = rng.choice(n_records, size=220, replace=False)
    df_raw.loc[messy_src_idx[:80], "source_type"] = df_raw.loc[messy_src_idx[:80], "source_type"].str.lower()
    df_raw.loc[messy_src_idx[80:160], "source_type"] = " " + df_raw.loc[messy_src_idx[80:160], "source_type"] + " "
    df_raw.loc[messy_src_idx[160:], "season"] = df_raw.loc[messy_src_idx[160:], "season"].str.lower() + " "

    messy_date_idx = rng.choice(n_records, size=240, replace=False)
    parsed_dates = pd.to_datetime(df_raw.loc[messy_date_idx, "test_date"])
    df_raw.loc[messy_date_idx, "test_date"] = parsed_dates.dt.strftime("%d/%m/%Y")

    # 4. Inject 180 exact duplicate records + 60 near-duplicate whitespace records
    exact_dups = df_raw.sample(n=N_EXACT_DUPLICATES, random_state=seed)
    near_dups = df_raw.sample(n=N_NEAR_DUPLICATES, random_state=seed + 1).copy()
    near_dups["village_name"] = near_dups["village_name"] + " "
    df_raw = pd.concat([df_raw, exact_dups, near_dups], ignore_index=True)

    # Shuffle raw dataset so duplicates and date formats are distributed realistically
    df_raw = df_raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df_raw


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "01_Dataset" / "raw_dataset.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df_raw = generate_jjm_water_quality_dataset()
    df_raw.to_csv(raw_path, index=False)
    print(f"Generated raw dataset at {raw_path} with shape {df_raw.shape}")
    print("Target distribution (raw):")
    print(df_raw["contamination_status"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
