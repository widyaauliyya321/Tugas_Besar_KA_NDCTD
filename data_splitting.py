
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================================
# 1. MEMUAT DATASET
# ==========================================================

DATA_PATH = "NDCTD-45K.csv"
OUTPUT_DIR = "hasil_data_splitting"

df = pd.read_csv(DATA_PATH, sep=";", engine="python")

print("=" * 60)
print("DATA SPLITTING NDCTD-45K")
print("=" * 60)

print(f"Jumlah baris dataset : {df.shape[0]}")
print(f"Jumlah kolom dataset : {df.shape[1]}")


# ==========================================================
# 2. MENENTUKAN KOLOM YANG DIKECUALIKAN
# ==========================================================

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

# Memastikan seluruh kolom yang dikecualikan tersedia
missing_columns = [
    col for col in excluded_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Kolom berikut tidak ditemukan: {missing_columns}"
    )

# Memastikan target tidak memiliki nilai kosong
if df["Diagnosis"].isnull().any():
    raise ValueError("Kolom Diagnosis memiliki nilai kosong.")

# Memisahkan fitur dan target
X = df.drop(columns=excluded_columns)
y = df["Diagnosis"]

print("\nINFORMASI FITUR")
print("-" * 60)
print(f"Jumlah fitur prediksi : {X.shape[1]}")
print(f"Jumlah variabel target: {y.name}")
print(f"Kolom dikecualikan    : {len(excluded_columns)}")


# ==========================================================
# 3. MEMBAGI DATA TRAINING DAN DATA SEMENTARA
# ==========================================================

# 70% untuk training dan 30% untuk validation + testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# ==========================================================
# 4. MEMBAGI DATA VALIDATION DAN TESTING
# ==========================================================

# Data sementara dibagi sama rata menjadi 15% dan 15%
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)


# ==========================================================
# 5. MENAMPILKAN HASIL PEMBAGIAN DATA
# ==========================================================

print("\nHASIL DATA SPLITTING")
print("=" * 60)

print(f"Data Training   : {len(X_train):,} baris")
print(f"Data Validation : {len(X_val):,} baris")
print(f"Data Testing    : {len(X_test):,} baris")

print("-" * 60)
print(f"Total data      : {len(X_train) + len(X_val) + len(X_test):,} baris")


# ==========================================================
# 6. MEMERIKSA DISTRIBUSI KELAS
# ==========================================================

print("\nDISTRIBUSI KELAS PADA SETIAP DATA")
print("=" * 60)

class_distribution = pd.DataFrame({
    "Training": y_train.value_counts(),
    "Validation": y_val.value_counts(),
    "Testing": y_test.value_counts()
}).fillna(0).astype(int)

class_distribution = class_distribution.sort_index()

print(class_distribution)


# ==========================================================
# 7. MEMERIKSA KESESUAIAN JUMLAH DATA
# ==========================================================

assert len(X_train) + len(X_val) + len(X_test) == len(df)

assert len(X_train) == 31500
assert len(X_val) == 6750
assert len(X_test) == 6750

# Memastikan tidak ada indeks data yang tumpang tindih
assert set(X_train.index).isdisjoint(X_val.index)
assert set(X_train.index).isdisjoint(X_test.index)
assert set(X_val.index).isdisjoint(X_test.index)

print("\nVALIDASI DATA SPLITTING")
print("=" * 60)
print("Jumlah data sesuai       : BERHASIL")
print("Tidak ada data tumpang tindih: BERHASIL")
print("Pembagian kelas          : STRATIFIED")
print("Persentase pembagian     : 70% : 15% : 15%")


# ==========================================================
# 8. MENYIMPAN HASIL DATA SPLITTING
# ==========================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Menggabungkan kembali fitur dan target
train_data = X_train.copy()
train_data["Diagnosis"] = y_train

validation_data = X_val.copy()
validation_data["Diagnosis"] = y_val

test_data = X_test.copy()
test_data["Diagnosis"] = y_test

# Menyimpan ke file CSV
train_data.to_csv(
    os.path.join(OUTPUT_DIR, "train.csv"),
    index=False
)

validation_data.to_csv(
    os.path.join(OUTPUT_DIR, "validation.csv"),
    index=False
)

test_data.to_csv(
    os.path.join(OUTPUT_DIR, "test.csv"),
    index=False
)

# Menyimpan distribusi kelas
class_distribution.to_csv(
    os.path.join(OUTPUT_DIR, "distribusi_kelas.csv")
)

print("\nPENYIMPANAN FILE")
print("=" * 60)
print("File berhasil disimpan ke folder:", OUTPUT_DIR)
print("- train.csv")
print("- validation.csv")
print("- test.csv")
print("- distribusi_kelas.csv")

print("\nDATA SPLITTING SELESAI!")
