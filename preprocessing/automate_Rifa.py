import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    """
    Memuat dataset Stellar dari path yang diberikan.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File tidak ditemukan di: {file_path}")
    
    print(f"[INFO] Memuat data dari {file_path}...")
    # Dataset Kaggle Stellar biasanya bernama '6 class csv.csv'
    df = pd.read_csv(file_path)
    return df

def clean_data(df):
    """
    Membersihkan data Stellar: 
    1. Menyeragamkan nama kolom (menghapus satuan/spasi).
    2. Menghapus missing values/duplikat.
    3. Memilih hanya fitur numerik utama.
    """
    print("[INFO] Membersihkan data Stellar...")
    
    # 1. Rename Kolom agar bersih dan konsisten (Tanpa spasi/satuan)
    # Mapping dari kolom asli Kaggle ke nama standar
    new_cols = {
        'Temperature (K)': 'Temperature',
        'Luminosity(L/Lo)': 'Luminosity',
        'Radius(R/Ro)': 'Radius',
        'Absolute magnitude(Mv)': 'Abs_Magnitude',
        'Star type': 'Star_Type'
    }
    
    # Jika kolom menggunakan nama asli Kaggle, kita rename
    df = df.rename(columns=new_cols)
    
    # 2. Ambil hanya kolom numerik yang dibutuhkan untuk monitoring
    target = 'Star_Type'
    features = ['Temperature', 'Luminosity', 'Radius', 'Abs_Magnitude']
    
    df = df[features + [target]]
    
    # 3. Hapus Missing Values & Duplikat
    initial_shape = df.shape
    df = df.dropna()
    df = df.drop_duplicates()
    
    print(f"      Data awal: {initial_shape}, Data setelah cleaning: {df.shape}")
    return df

def feature_engineering(df):
    """
    Melakukan rekayasa fitur: Standarisasi (Scaling).
    Catatan: Bintang memiliki rentang nilai Temperature yang sangat jauh (ribuan) 
    dibandingkan Abs_Magnitude (satuan), sehingga Scaling sangat disarankan.
    """
    print("[INFO] Melakukan feature engineering (Standard Scaling)...")
    
    X = df.drop(columns=['Star_Type'])
    y = df['Star_Type']
    
    # Inisialisasi Scaler
    scaler = StandardScaler()
    
    # Scaling pada fitur (X)
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    return X_scaled, y

def split_data(X, y):
    """
    Membagi data menjadi train/test (80:20).
    """
    print("[INFO] Membagi data (Split 80:20)...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    return X_train, X_test, y_train, y_test

def save_data(X_train, X_test, y_train, y_test, output_folder):
    """
    Menyimpan data Stellar yang sudah diproses ke folder stellar_preprocessed.
    """
    print(f"[INFO] Menyimpan data ke folder {output_folder}...")
    
    os.makedirs(output_folder, exist_ok=True)
    
    # Simpan file CSV
    X_train.to_csv(os.path.join(output_folder, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(output_folder, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(output_folder, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(output_folder, "y_test.csv"), index=False)
    
    print("[SUCCESS] Data Stellar berhasil diproses dan disimpan!")

def main():
    # --- KONFIGURASI PATH ---
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Jalur ke dataset mentah (Ganti '6 class csv.csv' jika nama filenya berbeda)
    input_path = os.path.join(current_dir, "6 class csv.csv")
    
    # Folder output disesuaikan dengan dataset baru
    output_folder = os.path.join(current_dir, "stellar_preprocessed")
    
    try:
        # Eksekusi Pipeline
        df = load_data(input_path)
        df_clean = clean_data(df)
        X, y = feature_engineering(df_clean)
        X_train, X_test, y_train, y_test = split_data(X, y)
        save_data(X_train, X_test, y_train, y_test, output_folder)
        
    except Exception as e:
        print(f"[ERROR] Terjadi kesalahan: {e}")

if __name__ == "__main__":
    main()