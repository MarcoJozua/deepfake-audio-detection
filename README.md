# Deteksi Suara Deepfake Berbasis Mel-Spectrogram (Hybrid ConvNeXt–Self-Attention)

**Mata Kuliah:** IS794 – Deep Learning (Kelas C, Universitas Multimedia Nusantara)  
**Tim:** Kelompok 3 — Marco Jozua Fabiano, Julius Marselinus, Sebastian Wolfgang Kleine Kaizer, Muhammad Zidane, Calvin Okta  
**Aplikasi Live:** [is794-kelompok3-deepfake-audio-detections.streamlit.app](https://is794-kelompok3-deepfake-audio-detections.streamlit.app/)

---

## Ringkasan Model Produksi
- **Arsitektur:** Model Hybrid `M3` (ConvNeXt tahap awal + Self-Attention grid `16×16` tahap akhir), **`0,45M` parameter** (`5,48 MB` per seed; total `16,45 MB` untuk 3 seed).
- **Mode Inferensi:** **Gabungan 3 Model `M3` (3-Seed Logit Ensemble)** (`seed 42, 102, 202`) dengan kalibrasi **Temperature Scaling (`T = 0,7522`, ambang terkalibrasi `0,314`)** pada input Log-Mel Spectrogram `(128×128)` `16 kHz` berdurasi `4 detik` + CMVN.
- **Kinerja Utama (3-Seed Ensemble `M3`):**
  - **Lapis 1 (`n = 3.515`):** EER **`5,43%`** | ROC-AUC **`0,9890`** | Akurasi 4 kondisi bersih/kotor **`99,5%–100%`**.
  - **Lapis 2 Eksternal (`n = 859`):** EER **`15,72%`** (di luar *Common Voice*: **`9,75%`**) | *Expresso* **`93,9%`** | *Meta MMS-TTS* **`93,5%`** | *Google FLEURS* **`91,3%`** | *ElevenLabs* **`85,8%`**.
- **Interpretabilitas:** Dilengkapi peta panas **Grad-CAM `16×16`** pada `last_conv_map` dan berjalan di CPU biasa.

---

## Struktur Repositori Deploy

```text
deploy_IS794_kelompok3_deepfake-audio-detection/
├── README.md
├── requirements.txt                         # Dependensi Python (CPU-only untuk Streamlit Cloud)
├── packages.txt                             # ffmpeg & libsndfile1 (untuk decoding MP3/M4A/OGG)
├── .gitignore
├── app/
│   └── streamlit_app.py                     # Entry point utama Streamlit Cloud (upload + Grad-CAM)
├── model/
│   ├── m3_seed42.keras                      # Bobot M3 seed 42 (5,48 MB)
│   ├── m3_seed102.keras                     # Bobot M3 seed 102 (5,48 MB)
│   ├── m3_seed202.keras                     # Bobot M3 seed 202 (5,48 MB)
│   ├── convnext_attention_hybrid.keras      # Checkpoint cadangan tunggal (5,48 MB)
│   └── inference_config.json                # Konfigurasi prapemrosesan, 3-seed, & kalibrasi T=0,7522
└── data_metadata/
    └── sample_demo_audio/                   # 10 klip audio siap demo (5 Human + 5 AI)
```

---

## Cara Menjalankan Lokal & Deploy Streamlit Cloud

### 1. Lokal
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

### 2. Streamlit Community Cloud
- **Repository:** `MarcoJozua/deepfake-audio-detection`
- **Branch:** `main`
- **Main file path:** `app/streamlit_app.py`
- `requirements.txt` dan `packages.txt` di root repositori terdeteksi otomatis.
