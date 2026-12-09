
import os
import pandas as pd

# ==========================================================
# DATA LEAKAGE CHECK - NDCTD-45K
#
# Tujuan:
# Mengidentifikasi fitur yang berpotensi menyebabkan
# data leakage sebelum proses pemodelan Machine Learning.
#
# Catatan:
# Pemeriksaan ini merupakan analisis awal.
# Hubungan kuat dengan Diagnosis tidak otomatis membuktikan
# bahwa suatu fitur mengalami data leakage.
# ==========================================================


# ==========================================================
# 1. MEMBACA DATASET
# ==========================================================

DATA_PATH = "NDCTD-45K.csv"
OUTPUT_DIR = "hasil_data_leakage"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH, sep=";", engine="python")

print("=" * 65)
print("DATA LEAKAGE CHECK - NDCTD-45K")
print("=" * 65)

print(f"\nJumlah baris dataset : {df.shape[0]}")
print(f"Jumlah kolom dataset : {df.shape[1]}")

# Memastikan kolom target tersedia
TARGET = "Diagnosis"

if TARGET not in df.columns:
    raise ValueError(f"Kolom target '{TARGET}' tidak ditemukan!")

if df[TARGET].isnull().any():
    raise ValueError(
        f"Kolom target '{TARGET}' memiliki nilai kosong!"
    )


# ==========================================================
# 2. DAFTAR FITUR YANG PERLU DITINJAU
# ==========================================================

suspected_features = {
    "Disease_Stage": (
        "Tahapan penyakit yang mungkin baru diketahui "
        "setelah diagnosis ditetapkan."
    ),

    "Disease_Severity": (
        "Tingkat keparahan penyakit yang mungkin berkaitan "
        "langsung dengan diagnosis."
    ),

    "Medication_Count": (
        "Jumlah obat yang digunakan dan berpotensi "
        "mencerminkan penanganan setelah diagnosis."
    ),

    "Hospitalizations_Last_Year": (
        "Jumlah rawat inap yang mungkin dipengaruhi "
        "oleh kondisi atau penanganan penyakit."
    ),

    "Hoehn_Yahr_Stage": (
        "Skala tahapan klinis yang secara khusus berkaitan "
        "dengan penyakit Parkinson."
    ),

    "UPDRS_Score": (
        "Skor pemeriksaan yang berkaitan dengan gejala "
        "dan tingkat keparahan Parkinson."
    ),

    "ALSFRS_R_Score": (
        "Skor fungsi yang secara khusus berkaitan "
        "dengan kondisi ALS."
    ),

    "CDR_Score": (
        "Skor penilaian tingkat gangguan kognitif."
    )
}


# ==========================================================
# 3. MEMERIKSA KETERSEDIAAN FITUR
# ==========================================================

print("\n[1] PEMERIKSAAN KETERSEDIAAN FITUR")

review_rows = []

for column, reason in suspected_features.items():

    available = column in df.columns

    if available:

        missing = int(df[column].isnull().sum())
        unique = int(df[column].nunique())
        constant = bool(unique <= 1)
        data_type = str(df[column].dtype)

    else:

        missing = None
        unique = None
        constant = None
        data_type = "-"

    review_rows.append({
        "Feature": column,
        "Available": available,
        "Data_Type": data_type,
        "Missing_Values": missing,
        "Unique_Values": unique,
        "Constant": constant,
        "Initial_Reason": reason
    })

    status = "DITEMUKAN" if available else "TIDAK DITEMUKAN"

    print(f"- {column}: {status}")

review_df = pd.DataFrame(review_rows)

review_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "daftar_fitur_kandidat.csv"
    ),
    index=False
)


# ==========================================================
# 4. ANALISIS FITUR NUMERIK BERDASARKAN DIAGNOSIS
# ==========================================================

print("\n[2] ANALISIS FITUR NUMERIK BERDASARKAN DIAGNOSIS")

numeric_features = [
    column
    for column in suspected_features
    if column in df.columns
    and pd.api.types.is_numeric_dtype(df[column])
]

numeric_summary = []

for column in numeric_features:

    summary = df.groupby(TARGET)[column].agg(
        ["count", "mean", "median", "std", "min", "max"]
    ).reset_index()

    summary.insert(0, "Feature", column)

    numeric_summary.append(summary)

    print(f"\nFitur: {column}")
    print(summary.to_string(index=False))

if numeric_summary:

    numeric_result = pd.concat(
        numeric_summary,
        ignore_index=True
    )

    numeric_result.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "analisis_numerik_per_diagnosis.csv"
        ),
        index=False
    )

else:

    print("Tidak ditemukan fitur numerik yang dapat dianalisis.")


# ==========================================================
# 5. ANALISIS FITUR KATEGORIKAL BERDASARKAN DIAGNOSIS
# ==========================================================

print("\n[3] ANALISIS FITUR KATEGORIKAL BERDASARKAN DIAGNOSIS")

categorical_features = [
    column
    for column in suspected_features
    if column in df.columns
    and not pd.api.types.is_numeric_dtype(df[column])
]

for column in categorical_features:

    print(f"\nFitur: {column}")

    cross_tab = pd.crosstab(
        df[column],
        df[TARGET],
        margins=True
    )

    print(cross_tab.to_string())

    cross_tab.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"distribusi_{column}.csv"
        )
    )

if not categorical_features:

    print("Tidak ditemukan fitur kategorikal yang dapat dianalisis.")


# ==========================================================
# 6. PEMERIKSAAN DISTRIBUSI FITUR TERHADAP TARGET
# ==========================================================

print("\n[4] PEMERIKSAAN DISTRIBUSI FITUR TERHADAP TARGET")

for column in suspected_features:

    if column not in df.columns:
        continue

    print(f"\nFitur: {column}")

    if pd.api.types.is_numeric_dtype(df[column]):

        print(
            df.groupby(TARGET)[column]
            .median()
            .to_string()
        )

    else:

        distribution = pd.crosstab(
            df[column],
            df[TARGET],
            normalize="columns"
        ) * 100

        print(
            distribution.round(2).to_string()
        )


# ==========================================================
# 7. ANALISIS KORELASI NUMERIK TAMBAHAN
# ==========================================================

print("\n[5] ANALISIS KORELASI NUMERIK TAMBAHAN")

# Mengubah kategori Diagnosis menjadi kode angka.
# Korelasi ini hanya pemeriksaan tambahan, bukan bukti leakage.

diagnosis_encoded = df[TARGET].astype("category").cat.codes

correlation_rows = []

for column in numeric_features:

    valid_data = pd.DataFrame({
        "Feature": df[column],
        "Diagnosis_Code": diagnosis_encoded
    }).dropna()

    if (
        len(valid_data) > 1
        and valid_data["Feature"].nunique() > 1
        and valid_data["Diagnosis_Code"].nunique() > 1
    ):

        correlation = valid_data["Feature"].corr(
            valid_data["Diagnosis_Code"]
        )

    else:

        correlation = None

    correlation_rows.append({
        "Feature": column,
        "Correlation_with_Diagnosis_Code": correlation
    })

    if correlation is not None:

        print(f"{column}: {correlation:.4f}")

    else:

        print(f"{column}: Tidak dapat dihitung")

correlation_df = pd.DataFrame(correlation_rows)

correlation_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "korelasi_fitur_diagnosis.csv"
    ),
    index=False
)


# ==========================================================
# 8. RINGKASAN FITUR KANDIDAT
# ==========================================================

print("\n[6] RINGKASAN PEMERIKSAAN")

print("\nFitur yang ditemukan:")

for column in suspected_features:

    if column in df.columns:

        print(f"- {column}")

print("\nFitur yang tidak ditemukan:")

missing_features = []

for column in suspected_features:

    if column not in df.columns:

        missing_features.append(column)
        print(f"- {column}")

if not missing_features:

    print("Tidak ada. Seluruh fitur kandidat ditemukan.")


# ==========================================================
# 9. KESIMPULAN AWAL
# ==========================================================

print("\n[7] KESIMPULAN AWAL")

print(
    "Seluruh fitur kandidat telah diperiksa berdasarkan "
    "ketersediaan, tipe data, missing values, distribusi, "
    "dan hubungannya dengan Diagnosis."
)

print(
    "\nHasil pemeriksaan digunakan untuk mengidentifikasi "
    "fitur yang perlu ditinjau lebih lanjut sebelum pemodelan."
)

print(
    "\nHubungan yang kuat antara suatu fitur dan Diagnosis "
    "tidak otomatis membuktikan terjadinya data leakage."
)

print(
    "\nKeputusan akhir penggunaan fitur perlu mempertimbangkan "
    "konteks, waktu pengukuran, dan ketersediaan informasi "
    "pada saat prediksi dilakukan."
)


# ==========================================================
# 10. MENYIMPAN DAN MENAMPILKAN HASIL
# ==========================================================

print("\n" + "=" * 65)
print("DATA LEAKAGE CHECK SELESAI")
print("=" * 65)

print(f"\nSeluruh hasil pemeriksaan tersimpan di: {OUTPUT_DIR}")

print("\nFile yang dihasilkan:")
print("- daftar_fitur_kandidat.csv")
print("- analisis_numerik_per_diagnosis.csv")
print("- distribusi_Disease_Stage.csv (jika kategorikal)")
print("- distribusi_Disease_Severity.csv (jika kategorikal)")
print("- korelasi_fitur_diagnosis.csv")

print("\nPemeriksaan selesai tanpa menghapus kolom dari dataset.")
print("=" * 65)
