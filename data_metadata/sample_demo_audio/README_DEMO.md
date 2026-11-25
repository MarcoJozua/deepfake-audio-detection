# Sampel Audio untuk Demo Langsung (Aplikasi Web Streamlit)

Folder ini berisi **10 klip audio uji eksternal terverifikasi** (`16 kHz Mono PCM-16`) yang dapat langsung diunggah ke aplikasi [streamlit_app.py](../../app/streamlit_app.py) untuk mendemonstrasikan deteksi **Suara Manusia Asli** vs **Suara AI / Deepfake**.

Ambang keputusan aktif model **`M3_seed202`** (`model/M3_hybrid.keras`) adalah **$\tau_{\text{EER,val}} = 0{,}5619$** (jika `P(Human) >= 0,5619` → **Suara Manusia Asli**, jika `< 0,5619` → **Suara AI / Deepfake**).

| Nama File | Sumber Korpus / Platform | Label Sebenarnya | Skor `P(Human)` Model |
|---|---|---|---:|
| `human_common_voice_01.wav` | Common Voice SS 5.0 (`human_0129`) | Human (`1`) | 0,9901 (**99,0%**) |
| `human_common_voice_02.wav` | Common Voice SS 5.0 (`human_0230`) | Human (`1`) | 0,9883 (**98,8%**) |
| `human_common_voice_03.wav` | Common Voice SS 5.0 (`human_0041`) | Human (`1`) | 0,9876 (**98,8%**) |
| `human_librispeech_01.wav` | LibriSpeech `dev-clean` (`human_0426`) | Human (`1`) | 0,9825 (**98,3%**) |
| `human_librispeech_02.wav` | LibriSpeech `dev-clean` (`human_0452`) | Human (`1`) | 0,9817 (**98,2%**) |
| `ai_elevenlabs_01.wav` | ElevenLabs (`elevenlabs_011`) | AI / Spoof (`0`) | 0,0565 (**94,4% AI**) |
| `ai_elevenlabs_02.wav` | ElevenLabs (`elevenlabs_001`) | AI / Spoof (`0`) | 0,0597 (**94,0% AI**) |
| `ai_speechma_01.wav` | Speechma (`speechma_005`) | AI / Spoof (`0`) | 0,0128 (**98,7% AI**) |
| `ai_speechma_02.wav` | Speechma (`speechma_020`) | AI / Spoof (`0`) | 0,0211 (**97,9% AI**) |
| `ai_listenme_01.wav` | Listenme (`listenme_002`) | AI / Spoof (`0`) | 0,0350 (**96,5% AI**) |
