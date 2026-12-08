
# =====================================================
# TUGAS BESAR KECERDASAN ARTIFISIAL
# EDA - NDCTD-45K
# =====================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -----------------------------------------------------
# 1. PERSIAPAN
# -----------------------------------------------------

folder = Path(__file__).resolve().parent

data_path = folder / "NDCTD-45K.csv"
dictionary_path = folder / "data_dictionary.csv"

output_folder = folder / "hasil_eda"
output_folder.mkdir(exist_ok=True)

# -----------------------------------------------------
# 2. MEMBACA DATASET
# -----------------------------------------------------
df = pd.read_csv(data_path, sep=";", engine="python")
dictionary = pd.read_csv(dictionary_path, sep=None, engine="python")

print("=" * 60)
print("PEMERIKSAAN DATASET NDCTD-45K")
print("=" * 60)

print("\nUkuran dataset:")
print(f"Jumlah baris : {df.shape[0]}")
print(f"Jumlah kolom : {df.shape[1]}")

print("\nLima data pertama:")
print(df.head())

# -----------------------------------------------------
# 3. INFORMASI STRUKTUR DATA
# -----------------------------------------------------

print("\nInformasi dataset:")
df.info()

print("\nTipe data:")
print(df.dtypes.value_counts())

print("\nJumlah nilai unik setiap kolom:")
print(df.nunique())

# -----------------------------------------------------
# 4. STATISTIK DESKRIPTIF
# -----------------------------------------------------

print("\nStatistik deskriptif:")
print(df.describe(include="all").T)

df.describe(include="all").T.to_csv(
    output_folder / "statistik_deskriptif.csv"
)

# -----------------------------------------------------
# 5. PEMERIKSAAN MISSING VALUES
# -----------------------------------------------------

missing = df.isnull().sum()

missing_summary = pd.DataFrame({
    "Kolom": missing.index,
    "Jumlah_Missing": missing.values,
    "Persentase_Missing": (
        missing.values / len(df) * 100
    )
})

missing_summary = missing_summary[
    missing_summary["Jumlah_Missing"] > 0
].sort_values(
    by="Jumlah_Missing",
    ascending=False
)

print("\nKolom yang memiliki missing values:")
print(missing_summary)

print("\nTotal missing values:", df.isnull().sum().sum())

missing_summary.to_csv(
    output_folder / "missing_values.csv",
    index=False
)

# Bandingkan dengan data dictionary
dictionary_check = dictionary.merge(
    missing_summary,
    left_on="Column_Name",
    right_on="Kolom",
    how="left"
)

dictionary_check["Jumlah_Missing"] = (
    dictionary_check["Jumlah_Missing"].fillna(0)
)

dictionary_check.to_csv(
    output_folder / "perbandingan_missing_dictionary.csv",
    index=False
)

# -----------------------------------------------------
# 6. PEMERIKSAAN DATA DUPLIKAT
# -----------------------------------------------------

print("\nJumlah baris duplikat:")
print(df.duplicated().sum())

print("\nJumlah Patient_ID duplikat:")
print(df["Patient_ID"].duplicated().sum())

# -----------------------------------------------------
# 7. DISTRIBUSI DIAGNOSIS
# -----------------------------------------------------

print("\nDistribusi diagnosis:")
print(df["Diagnosis"].value_counts())

diagnosis_order = ["HC", "AD", "PD", "FTD", "LBD", "ALS"]

plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="Diagnosis",
    order=diagnosis_order
)

plt.title("Distribusi Kelas Diagnosis NDCTD-45K")
plt.xlabel("Diagnosis")
plt.ylabel("Jumlah Data")
plt.tight_layout()

plt.savefig(output_folder / "distribusi_diagnosis.png")
plt.show()

# -----------------------------------------------------
# 8. DISTRIBUSI USIA
# -----------------------------------------------------

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="Age",
    bins=30,
    kde=True
)

plt.title("Distribusi Usia Pasien")
plt.xlabel("Usia (Tahun)")
plt.ylabel("Frekuensi")
plt.tight_layout()

plt.savefig(output_folder / "distribusi_usia.png")
plt.show()

# -----------------------------------------------------
# 9. DISTRIBUSI JENIS KELAMIN
# -----------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Sex"
)

plt.title("Distribusi Jenis Kelamin")
plt.xlabel("Jenis Kelamin")
plt.ylabel("Jumlah Data")
plt.tight_layout()

plt.savefig(output_folder / "distribusi_jenis_kelamin.png")
plt.show()

# -----------------------------------------------------
# 10. BMI BERDASARKAN DIAGNOSIS
# -----------------------------------------------------

plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df,
    x="Diagnosis",
    y="BMI",
    order=diagnosis_order
)

plt.title("Distribusi BMI Berdasarkan Diagnosis")
plt.xlabel("Diagnosis")
plt.ylabel("BMI")
plt.tight_layout()

plt.savefig(output_folder / "bmi_berdasarkan_diagnosis.png")
plt.show()

# -----------------------------------------------------
# 11. VISUALISASI MISSING VALUES
# -----------------------------------------------------

if not missing_summary.empty:

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=missing_summary,
        x="Jumlah_Missing",
        y="Kolom"
    )

    plt.title("Jumlah Missing Values pada Dataset")
    plt.xlabel("Jumlah Data Kosong")
    plt.ylabel("Nama Kolom")
    plt.tight_layout()

    plt.savefig(output_folder / "visualisasi_missing_values.png")
    plt.show()


# -----------------------------------------------------
# 11A. USIA BERDASARKAN DIAGNOSIS
# -----------------------------------------------------

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="Diagnosis",
    y="Age",
    order=["HC", "AD", "PD", "FTD", "LBD", "ALS"]
)

plt.title("Distribusi Usia Berdasarkan Diagnosis")
plt.xlabel("Diagnosis")
plt.ylabel("Usia (Tahun)")
plt.tight_layout()

plt.savefig(
    output_folder / "usia_berdasarkan_diagnosis.png"
)
plt.show()


# -----------------------------------------------------
# 11B. JENIS KELAMIN BERDASARKAN DIAGNOSIS
# -----------------------------------------------------

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    x="Diagnosis",
    hue="Sex",
    order=["HC", "AD", "PD", "FTD", "LBD", "ALS"]
)

plt.title("Jenis Kelamin Berdasarkan Diagnosis")
plt.xlabel("Diagnosis")
plt.ylabel("Jumlah Data")
plt.legend(title="Jenis Kelamin")
plt.tight_layout()

plt.savefig(
    output_folder / "jenis_kelamin_per_diagnosis.png"
)
plt.show()


# -----------------------------------------------------
# 11C. RINGKASAN USIA PER DIAGNOSIS
# -----------------------------------------------------

age_summary = df.groupby("Diagnosis")["Age"].agg(
    ["count", "mean", "median", "min", "max"]
)

print("\nRingkasan usia berdasarkan diagnosis:")
print(age_summary)

age_summary.to_csv(
    output_folder / "ringkasan_usia_diagnosis.csv"
)


# -----------------------------------------------------
# 12. DAFTAR LENGKAP KOLOM DATASET
# -----------------------------------------------------

print("\n" + "=" * 60)
print("DAFTAR LENGKAP 123 KOLOM DATASET")
print("=" * 60)

column_info = pd.DataFrame({
    "Nama_Kolom": df.columns,
    "Tipe_Data": df.dtypes.astype(str).values,
    "Missing_Values": df.isnull().sum().values,
    "Jumlah_Unik": df.nunique().values
})

print(column_info.to_string(index=False))

column_info.to_csv(
    output_folder / "daftar_lengkap_kolom.csv",
    index=False
)

print("\nFile berhasil disimpan:")
print("hasil_eda/daftar_lengkap_kolom.csv")


# -----------------------------------------------------
# 13. SELESAI
# -----------------------------------------------------

print("\n" + "=" * 60)
print("EDA AWAL SELESAI")
print("=" * 60)

print("Hasil analisis tersimpan di folder:", output_folder)