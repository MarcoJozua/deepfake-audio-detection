# Deteksi Suara Deepfake Berbasis Mel-Spectrogram (Hybrid Audio-ConvNeXt & Dual-Axis Self-Attention)

**Mata Kuliah:** IS794 – Deep Learning (Semester 5, Universitas Multimedia Nusantara)  
**Tim:** Kelompok 3  
**Metodologi:** CRISP-DM (*Business Understanding → Data Understanding → Data Preparation → Modeling → Evaluation → Deployment*)

---

## 1. Ringkasan Proyek & Hasil Utama (3-Seed Mean ± Std)

Proyek ini membangun model klasifikasi suara **Human (`bonafide`) vs AI-Generated (`spoof`)** untuk mencegah penipuan berbasis suara (*voice phishing*). Model utama **`M3` (Hybrid Audio-ConvNeXt + Dual-Axis Self-Attention + Local–Global Skip-Fusion, `668.129` parameter)** dibandingkan secara adil (*parameter-matched*, selisih `< 5%`) terhadap **`M0` (Baseline CNN)**, **`M1` (Audio-ConvNeXt)**, dan **`M2` (Self-Attention Only)** lintas 3 random seed (`42, 102, 202`):

| Lapis Evaluasi | M0 (CNN) EER / AUC | M1 (ConvNeXt) EER / AUC | M2 (Self-Attn) EER / AUC | **M3 (Hybrid) EER / AUC** |
|---|---|---|---|---|
| **1. Test Seen Multi-Source** *(5.386 klip)* | 10,78% / 0,9598 | **9,31% / 0,9649** | 18,65% / 0,8995 | **9,94% / 0,9639** |
| **2. ASVspoof 2021 DF Only** *(2.039 klip)* | 16,30% / 0,9151 | **14,55% / 0,9256** | 30,41% / 0,7733 | **15,50% / 0,9247** |
| **3. 17 Unseen Generators** *(3.456 klip)* | 18,48% / 0,8927 | 17,76% / 0,9039 | 19,49% / 0,8802 | **17,34% / 0,9057 *(Terbaik)*** |
| **4a. Primary Commercial All** *(567 klip)* | 19,03% / 0,9120 | **17,23% / 0,9223** | 33,50% / 0,7326 | 21,99% / 0,8734 *(`M3_seed202`: **17,48%** / **0,9220**)* |
| **4b. Primary Balanced 1:1** *(160 klip)* | 12,71% / 0,9655 | **11,04% / 0,9629** | 26,67% / 0,8038 | 16,25% / 0,9260 *(`M3_seed202`: **14,37%** / **0,9602**)* |

- **Uji Signifikansi Paired Bootstrap (95% CI, 1.000 resampel):** `M3` unggul **signifikan** atas `M0` di *test seen* (`prob = 98,1%`) dan *unseen generators* (`prob = 100,0%`), serta unggul **signifikan di seluruh 4 lapis uji** atas `M2` (`prob = 99,4%–100%`).
- **Checkpoint Deploy (`M3_seed202`, `val_AUC = 0,9530`, $\tau_{\text{EER,val}} = 0{,}5619$):** meraih akurasi **100,0%** pada **ElevenLabs**, **90,9%** pada **Listenme**, **90,0%** pada **Speechma**, dan **92,0%** pada suara manusia non-studio **Common Voice**.

---

## 2. Struktur Folder

```text
Submission_Kelompok3_IS794/
├── README.md
├── requirements.txt                         # Dependensi Python (lokal & Streamlit Cloud)
├── packages.txt                             # ffmpeg & libsndfile1 (untuk Streamlit Cloud)
├── app/
│   └── streamlit_app.py                     # Aplikasi web 1-langkah upload + Grad-CAM
├── model/
│   ├── M3_hybrid.keras                      # Checkpoint terbaik M3_seed202 (8,36 MB, float32)
│   └── preproc_config.json                  # Parameter prapemrosesan & threshold 0,5619
├── notebook/
│   └── Deepfake_Audio_Detection_Kelompok3.ipynb  # Notebook CRISP-DM lengkap beserta output run
├── results/
│   ├── tables/                              # Tabel CSV hasil 3-seed, Bootstrap, breakdown & Shortcut Probe
│   └── figures/                             # 7 visualisasi grafik & Grad-CAM PNG
├── data_metadata/
│   ├── splits/                              # Daftar split bebas kebocoran pembicara/teks & manifest unseen gen
│   ├── primary_metadata/                    # Metadata & audit QC data primer eksternal
│   └── sample_demo_audio/                   # 10 klip audio siap demo (5 Human + 5 AI)
└── laporan_dan_slide/                       # Tempat menyimpan file PPT & PDF laporan final
```

---

## 3. Cara Menjalankan Aplikasi Web Demo

### A. Lokal (Windows / macOS / Linux)
```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```
Cukup unggah file audio dari `data_metadata/sample_demo_audio/` (atau rekaman `.wav`/`.mp3`/`.m4a` sendiri) — sistem langsung memprediksi Human vs AI secara otomatis.

### B. Streamlit Community Cloud
1. Unggah isi folder ini ke repositori GitHub.
2. Di **Streamlit Community Cloud**, atur **Main file path** menjadi `app/streamlit_app.py` (`requirements.txt` dan `packages.txt` di root akan terdeteksi otomatis).

---

## 4. Sumber Dataset Publik (Tidak Dibundel di ZIP karena Ukuran ~12 GB)

Sesuai standar reproduksibilitas akademis, file manifest split disertakan di `data_metadata/splits/`, sementara korpus audio publik dapat diunduh dari sumber resminya:
- **ASVspoof 2021 Deepfake (`eval part00`):** Zenodo / ASVspoof Consortium ([asvspoof.org](https://www.asvspoof.org/index2021.html))
- **MLAAD-tiny (English, CC BY-NC 4.0):** Hugging Face `mueller91/MLAAD-tiny`
- **Common Voice Scripted Speech 5.0 (CC-0) & LibriSpeech `dev-clean` (CC BY 4.0):** Mozilla Common Voice / OpenSLR SLR12
- **TTS Open-Source *Text-Matched*:** `microsoft/speecht5_tts`, `Piper TTS`, dan `facebook/mms-tts-eng`
- **Data Primer AI Komersial:** Dihasilkan melalui platform **Speechma**, **ElevenLabs**, dan **Listenme**.
