# Zomato Delivery Operations Analytics — EDA & Dashboard

Proyek analisis data *end-to-end* untuk studi kasus **"From Data to Insight: Exploratory Data Analysis for Decision Making"** (Machine Learning Assignment — GDG on Campus Unsri) oleh **Zaki Yamani Quthub**.

Analisis mengikuti kerangka kerja **CRISP-DM** untuk memahami faktor operasional dan eksternal yang memengaruhi durasi pengiriman makanan (`Time_taken (min)`), dilengkapi model regresi pendukung (**Linear Regression** & **Random Forest Regressor**) serta dashboard interaktif berbasis **Streamlit**.

## Tautan Proyek

- **Repository GitHub:** `https://github.com/kaita937/ML_Zomato_Delivery_EDA.git`
- **Live Dashboard (Streamlit):** `https://zomato-delivery-eda-zaki.streamlit.app/`
- **Dataset:** [Zomato Delivery Operations Analytics Dataset (Kaggle)](https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset)

## Struktur Folder

```text
ML_Zomato_Delivery_EDA/
├── .streamlit/
│   └── config.toml                 # Tema kustom dashboard Streamlit
├── assets/                         # Grafik hasil analisis & screenshot dashboard
├── dashboard/
│   ├── dashboard.py                # Aplikasi dashboard Streamlit utama
│   ├── main_data.csv               # Data bersih hasil notebook (45.493 baris)
│   └── model_results.csv           # Metrik evaluasi & feature importance model
├── data/
│   └── Zomato Dataset.csv          # Dataset mentah Kaggle (45.584 baris × 20 kolom)
├── ML_ZakiYamaniQuthub.ipynb       # Notebook analisis end-to-end + landasan teori
├── requirements.txt                # Daftar dependensi Python (versi di-pin)
├── .gitignore
└── README.md
```

## Cara Menjalankan Proyek

### 1. Siapkan Environment & Instalasi Library

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1    # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Menjalankan Jupyter Notebook

Jika ingin menjalankan ulang notebook dari awal, instal dependensi opsional (`pip install jupyter ipykernel nbformat`) lalu jalankan:

```powershell
jupyter notebook ML_ZakiYamaniQuthub.ipynb
```

### 3. Menjalankan Dashboard Streamlit (Lokal)

```powershell
streamlit run dashboard/dashboard.py
```

Aplikasi akan terbuka secara otomatis di browser pada alamat `http://localhost:8501`.

> **Catatan Deploy Streamlit Community Cloud:** saat melakukan deploy di [share.streamlit.io](https://share.streamlit.io), arahkan **Main file path** ke `dashboard/dashboard.py`. File `dashboard/main_data.csv`, `dashboard/model_results.csv`, dan `.streamlit/config.toml` sudah disertakan di dalam repository sehingga aplikasi langsung berjalan tanpa perlu mengunduh data ulang.

## Ringkasan Kualitas Data & Pembersihan

- **Dataset awal:** 45.584 baris × 20 kolom (0 duplikat).
- **Anomali dihapus (91 baris):** 53 baris `Age = 50, Rating = 6.0` (di luar skala 1–5) dan 38 baris `Age = 15, Rating = 1.0`. Tersisa **45.493 baris bersih** (99,80%).
- **Format waktu tidak seragam:** lebih dari 4.000 nilai `Time_Orderd`/`Time_Order_picked` tersimpan sebagai pecahan hari Excel serta 880 nilai `24:xx:xx`; seluruhnya berhasil dikonversi menghasilkan `prep_time_min` tepat **5, 10, atau 15 menit**.
- **Imputasi kontekstual:** seluruh *missing value* `Delivery_person_Age` & `Delivery_person_Ratings` dipulihkan memakai median milik `Delivery_person_ID` yang sama; `multiple_deliveries` diisi `0`; `Festival` diisi `'No'`; `City`, `Weather_conditions`, dan `Road_traffic_density` diisi `'Unknown'`.
- **Koordinat:** tanda minus pada lintang/bujur restoran diperbaiki dengan `abs()`, sementara **3.630 baris** berkoordinat restoran `(0, 0)` ditandai (`valid_coords = False`) agar tidak muncul di peta geografis.

## Ringkasan Insight Utama

| Topik | Temuan Kunci |
|---|---|
| **Ringkasan Umum** | Rata-rata waktu kirim **26,30 menit** (median 26 menit, rentang 10–54 menit); **29,86%** pengiriman melebihi 30 menit. |
| **Kondisi Eksternal** | **Hari Festival** melonjak ke **45,52 menit** vs **25,91 menit** normal (**+19,61 menit**). Lalu lintas **`Jam`** (**31,18 menit**) lebih lambat **+9,91 menit** dibanding `Low` (**21,27 menit**). Cuaca **`Cloudy` (28,92)** dan **`Fog` (28,91)** paling lambat; kombinasi terburuk **`Jam` × `Fog`** mencapai **36,81 menit** (vs `Jam` × `Sunny` 23,08 menit). |
| **Pola Waktu** | Puncak makan malam (**19:00–21:59**) rata-rata **31,06 menit** vs pagi (**08:00–10:59**) **19,52 menit**. Pukul **22:00–23:59**, volume tetap tinggi (~4.700 order/jam) tetapi durasi turun ke **23,15 dan 22,45 menit** seiring turunnya lalu lintas `Jam` dari **99,03% → 0,00%**. |
| **Kurir & Armada** | ***Multiple deliveries*** menggandakan waktu kirim: **22,87 mnt** (0) → **26,86 mnt** (1) → **40,46 mnt** (2) → **47,82 mnt** (3). Kendaraan kondisi `0` (**30,07 mnt**) lebih lambat ~5,7 menit dibanding kondisi `1–2`. `scooter`/`electric_scooter` (**24,48 mnt**) lebih cepat ~3,1 menit dari `motorcycle` (**27,61 mnt**). Pada rating ≤ 4,0 seluruh kelompok usia > 35 menit (35,35–36,32 mnt); pada rating 4,6–5,0 kurir usia 20–25 tahun tercepat (21,60–22,15 mnt). |
| **Wilayah & Tipe Order** | **`Semi-Urban`** paling kritis (**49,73 menit**, 100% > 30 menit, jarak rata-rata 12,99 km) dibanding `Metropolitian` (**27,32 mnt**) dan `Urban` (**22,99 mnt**). `Type_of_order` tidak berpengaruh signifikan (*p* = 0,357). |

## Performa Model Regresi (`Time_taken (min)`)

| Model | MAE (menit) | RMSE (menit) | R² |
|---|---:|---:|---:|
| Linear Regression (Baseline) | 4,769 | 6,000 | 0,5926 |
| **Random Forest (n=200)** | **3,095** | **3,906** | **0,8273** |

**Fitur paling berpengaruh (Random Forest):** `Delivery_person_Ratings` (21,8%), `Weather_conditions` (17,4%), `Road_traffic_density` (14,4%), `multiple_deliveries` (13,0%), `distance_km` (12,4%), `Delivery_person_Age` (9,3%), dan `Vehicle_condition` (7,4%).

## Rekomendasi Operasional

1. **Batasi *multiple deliveries* maksimal 1 trip tambahan** saat jam sibuk (19:00–21:59), lalu lintas `Jam`, dan cuaca `Fog`/`Cloudy`.
2. **Terapkan ETA dinamis & insentif shift** — tambahkan buffer ETA pada hari Festival (+15–20 menit) dan wilayah `Semi-Urban`.
3. **Prioritaskan pemeliharaan kendaraan** dengan skor kondisi `0`.
4. **Optimasi armada & pelatihan** — utamakan `scooter`/`electric_scooter` di area padat serta *mentoring* untuk kurir dengan rating ≤ 4,0.

## Screenshot Dashboard

![Ringkasan Dashboard](assets/dashboard_ringkasan.png)

![Kondisi Eksternal](assets/dashboard_eksternal.png)

![Peta Pengiriman](assets/dashboard_peta.png)

![Model Prediksi & Simulator](assets/dashboard_model.png)
