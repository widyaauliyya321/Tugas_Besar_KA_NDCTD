
# ==========================================================
# FEATURE GROUPING - NDCTD-45K
# ==========================================================

feature_groups = {
    "Demografi": [
        "Age", "Sex", "Height", "Weight", "BMI",
        "Education_Level", "Occupation", "Marital_Status",
        "Ethnicity", "Residence_Type", "Socioeconomic_Status"
    ],

    "Gaya_Hidup": [
        "Smoking_Status", "Alcohol_Consumption",
        "Physical_Activity_Level", "Diet_Quality",
        "Sleep_Duration", "Sleep_Quality", "Water_Intake",
        "Caffeine_Intake", "Exercise_Frequency_Weekly",
        "Stress_Level", "Social_Engagement"
    ],

    "Riwayat_Kesehatan": [
        "Family_History_Alzheimer", "Family_History_Parkinson",
        "Family_History_ALS", "Family_History_Dementia",
        "Family_History_Neurological_Disorders",
        "Hypertension", "Diabetes", "Hyperlipidemia",
        "Stroke", "Heart_Disease", "Depression", "Anxiety",
        "Thyroid_Disorder", "Head_Injury", "Autoimmune_Disease"
    ],

    "Gejala_Kognitif": [
        "Memory_Loss", "Forgetfulness", "Confusion",
        "Executive_Dysfunction", "Attention_Deficit",
        "Language_Impairment", "Personality_Change",
        "Mood_Changes", "Hallucinations"
    ],

    "Gejala_Motorik_Non_Motorik": [
        "Tremor", "Bradykinesia", "Rigidity",
        "Gait_Instability", "Balance_Problems",
        "Muscle_Weakness", "Muscle_Atrophy",
        "Speech_Difficulty", "Swallowing_Difficulty",
        "REM_Sleep_Behavior_Disorder", "Constipation",
        "Loss_of_Smell", "Fatigue"
    ],

    "Pemeriksaan_Klinis_Laboratorium": [
        "Systolic_BP", "Diastolic_BP", "Heart_Rate",
        "Respiratory_Rate", "Temperature", "Oxygen_Saturation",
        "MMSE_Score", "MoCA_Score",
        "ADL_Score", "IADL_Score",
        "Grip_Strength_kg", "Walking_Speed_ms",
        "Hemoglobin", "RBC", "WBC", "Platelets",
        "Fasting_Glucose", "HbA1c", "Creatinine", "Urea",
        "Sodium", "Potassium", "AST", "ALT", "Albumin",
        "Total_Cholesterol", "HDL", "LDL", "Triglycerides",
        "Vitamin_B12", "Vitamin_D", "TSH", "CRP", "ESR",
        "Amyloid_Beta", "Total_Tau", "Phosphorylated_Tau",
        "Neurofilament_Light", "Alpha_Synuclein", "GFAP",
        "Reflex_Score", "Muscle_Tone", "Coordination",
        "Eye_Movement", "Cranial_Nerve_Function",
        "Sensory_Function", "Cognitive_Orientation",
        "Symptom_Duration_Months"
    ],

    "Genetik": [
        "APOE_e4", "SNCA", "LRRK2",
        "MAPT", "HTT_Expansion", "C9orf72"
    ]
}

# Kolom yang tidak digunakan sebagai fitur prediksi
excluded_columns = [
    "Patient_ID",
    "Diagnosis",
    "Disease_Stage",
    "Disease_Severity",
    "Medication_Count",
    "Hospitalizations_Last_Year",
    "Hoehn_Yahr_Stage",
    "UPDRS_Score",
    "ALSFRS_R_Score",
    "CDR_Score"
]

# Menampilkan jumlah fitur setiap kelompok
print("PEMETAAN KELOMPOK FITUR NDCTD-45K")
print("=" * 50)

for group, columns in feature_groups.items():
    print(f"{group}: {len(columns)} fitur")

print("=" * 50)

total_features = sum(len(columns) for columns in feature_groups.values())
print(f"Total fitur yang dikelompokkan: {total_features}")
print(f"Kolom yang dikecualikan sementara: {len(excluded_columns)}")


import pandas as pd
from pathlib import Path
from collections import Counter

# Membaca dataset
folder = Path(__file__).parent
df = pd.read_csv(folder / "NDCTD-45K.csv", sep=";")

# Menggabungkan seluruh fitur dari kelompok
grouped_columns = [
    column
    for columns in feature_groups.values()
    for column in columns
]

# Menggabungkan fitur dan kolom yang dikecualikan
all_assigned = grouped_columns + excluded_columns

# Memeriksa kolom yang terduplikasi
duplicates = [
    column for column, count in Counter(all_assigned).items()
    if count > 1
]

# Memeriksa kolom yang belum terpetakan
missing_columns = sorted(set(df.columns) - set(all_assigned))

# Memeriksa nama kolom yang tidak ditemukan di dataset
unknown_columns = sorted(set(all_assigned) - set(df.columns))

print("\nVALIDASI PEMETAAN FITUR")
print("=" * 50)
print(f"Jumlah kolom dataset       : {len(df.columns)}")
print(f"Jumlah kolom terpetakan    : {len(all_assigned)}")
print(f"Kolom duplikat             : {duplicates}")
print(f"Kolom belum terpetakan     : {missing_columns}")
print(f"Kolom tidak ditemukan      : {unknown_columns}")

if not duplicates and not missing_columns and not unknown_columns:
    print("\nVALIDASI BERHASIL: Seluruh kolom sudah terpetakan!")
else:
    print("\nVALIDASI BELUM BERHASIL: Periksa kembali pemetaan.")
