import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_data(file_path):
    """
    Memuat dataset dari path yang diberikan.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File tidak ditemukan di: {file_path}")
    
    print(f"[INFO] Memuat data dari {file_path}...")
    df = pd.read_csv(file_path)
    return df

def clean_data(df):
    """
    Membersihkan data: 
    1. Menghapus kolom Id.
    2. Menyeragamkan nama kolom.
    3. Menghapus missing values/duplikat.
    """
    print("[INFO] Membersihkan data...")
    
    # 1. Hapus kolom ID jika ada (bawaan Kaggle)
    if 'Id' in df.columns:
        df = df.drop(columns=['Id'])
        
    # 2. Rename Kolom agar seragam (huruf kecil)
    # Ini penting agar saat serving nanti nama fiturnya konsisten
    df.columns = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
    
    # 3. Hapus Missing Values & Duplikat
    initial_shape = df.shape
    df = df.dropna()
    df = df.drop_duplicates()
    
    print(f"      Data awal: {initial_shape}, Data setelah cleaning: {df.shape}")
    return df

def feature_engineering(df):
    """
    Melakukan rekayasa fitur: Encoding Target.
    Iris-setosa -> 0, Iris-versicolor -> 1, dst.
    """
    print("[INFO] Melakukan feature engineering (Label Encoding)...")
    
    # Inisialisasi LabelEncoder
    le = LabelEncoder()
    
    # Mengubah kolom 'species' menjadi angka
    df['species'] = le.fit_transform(df['species'])
    
    # Menampilkan mapping agar kita tahu angka 0 itu bunga apa
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"      Mapping Kelas: {mapping}")
    
    # Memisahkan Fitur (X) dan Target (y)
    X = df.drop(columns=['species'])
    y = df['species']
    
    return X, y

def split_data(X, y):
    """
    Membagi data menjadi train/test (80:20).
    Catatan: Kita tidak melakukan Scaling di sini agar data tetap orisinil 
    saat masuk ke Random Forest (Tree-based model tidak wajib scaling).
    """
    print("[INFO] Membagi data (Split 80:20)...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test

def save_data(X_train, X_test, y_train, y_test, output_folder):
    """
    Menyimpan data yang sudah diproses ke format CSV.
    """
    print(f"[INFO] Menyimpan data ke folder {output_folder}...")
    
    # Buat folder jika belum ada
    os.makedirs(output_folder, exist_ok=True)
    
    # Simpan file
    X_train.to_csv(os.path.join(output_folder, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(output_folder, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(output_folder, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(output_folder, "y_test.csv"), index=False)
    
    print("[SUCCESS] Semua data berhasil disimpan!")

def main():
    # --- KONFIGURASI PATH ---
    
    # 1. Lokasi script ini (folder 'preprocessing')
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 2. Folder Induk (Eksperimen_SML_CutRifaSalsabil)
    parent_dir = os.path.dirname(current_dir)
    
    # 3. Path Input: Ambil dari folder 'iris_raw'
    # Pastikan nama folder dan file sesuai dengan yang Anda buat
    input_path = os.path.join(parent_dir, "dataset_raw", "Iris.csv")
    
    # 4. Path Output: Simpan ke 'iris_preprocessing'
    output_folder = os.path.join(current_dir, "iris_preprocessing")
    
    # --- EKSEKUSI ---
    try:
        # Cek input
        if not os.path.exists(input_path):
            print(f"[ERROR] Input tidak ditemukan: {input_path}")
            print("Cek apakah folder 'iris_raw' dan file 'Iris.csv' sudah ada.")
            return

        # Proses Pipeline
        df = load_data(input_path)
        df_clean = clean_data(df)
        X, y = feature_engineering(df_clean)
        X_train, X_test, y_train, y_test = split_data(X, y)
        save_data(X_train, X_test, y_train, y_test, output_folder)
        
    except Exception as e:
        print(f"[ERROR] Terjadi kesalahan: {e}")

if __name__ == "__main__":
    main()