"""Aplikasi Web Streamlit 1-Langkah — Deteksi Suara Deepfake (16x16 Hybrid ConvNeXt-Self-Attention).
IS794 Deep Learning — Kelompok 3 — Universitas Multimedia Nusantara.
Seluruh parameter pemrosesan audio disinkronkan 100% dengan notebook pelatihan final.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import keras
from keras import layers
import librosa
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_CONFIG_PATH = PROJECT_ROOT / "model" / "inference_config.json"
OUTPUTS_CONFIG_PATH = PROJECT_ROOT / "outputs" / "configs_16x16" / "inference_config.json"

# Konstanta Audio & Mel-Spectrogram default (identik dengan notebook pelatihan)
SR = 16000
DURATION = 4.0
N_SAMPLES = int(SR * DURATION)          # 64.000 sampel
N_FFT = 1024
HOP_LENGTH = 500
N_MELS = 128
FMAX = 8000
N_FRAMES = 128                          # matriks persegi (128, 128, 1)
TOP_DB_TRIM = 30
MIN_DUR_SEC = 1.0
SILENT_PEAK_THR = 1e-4

st.set_page_config(
    page_title="Deteksi Suara Deepfake (ConvNeXt-Self-Attention)",
    page_icon="🎙️",
    layout="centered",
)


# ===== Custom Layers Keras (100% identik dengan CELL 4.2 notebook pelatihan) =====
@keras.utils.register_keras_serializable(package="deepfake")
class PosEmbed2D(layers.Layer):
    """Factorized 2D positional embedding (frekuensi + waktu) untuk grid HxW token."""

    def __init__(self, height: int, width: int, dim: int, **kwargs):
        super().__init__(**kwargs)
        self.height = int(height)
        self.width = int(width)
        self.dim = int(dim)

    def build(self, input_shape):
        self.pos_f = self.add_weight(
            name="pos_f",
            shape=(1, self.height, 1, self.dim),
            initializer=keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
        )
        self.pos_t = self.add_weight(
            name="pos_t",
            shape=(1, 1, self.width, self.dim),
            initializer=keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        x = x + tf.cast(self.pos_f, x.dtype) + tf.cast(self.pos_t, x.dtype)
        return tf.reshape(x, (tf.shape(x)[0], self.height * self.width, self.dim))

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.height * self.width, self.dim)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"height": self.height, "width": self.width, "dim": self.dim})
        return cfg


@keras.utils.register_keras_serializable(package="deepfake")
class LayerScale(layers.Layer):
    """Per-channel learnable residual scaling (Touvron et al., 2021; Liu et al., 2022)."""

    def __init__(self, dim: int, init_value: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.init_value = float(init_value)

    def build(self, input_shape):
        self.gamma = self.add_weight(
            name="gamma",
            shape=(self.dim,),
            initializer=keras.initializers.Constant(self.init_value),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        return x * tf.cast(self.gamma, x.dtype)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"dim": self.dim, "init_value": self.init_value})
        return cfg


@keras.utils.register_keras_serializable(package="deepfake")
class DropPath(layers.Layer):
    """Stochastic Depth per-sample pada jalur residual (Huang et al., 2016; Liu et al., 2022)."""

    def __init__(self, rate: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.rate = float(rate)

    def call(self, x, training=None):
        if self.rate <= 0.0:
            return x

        def _drop():
            keep_prob = 1.0 - self.rate
            shape = (tf.shape(x)[0],) + (1,) * (len(x.shape) - 1)
            mask = tf.floor(keep_prob + tf.random.uniform(shape, dtype=tf.float32))
            return x * tf.cast(mask / keep_prob, x.dtype)

        if isinstance(training, bool) or training is None:
            return _drop() if training else x
        return tf.cond(tf.cast(training, tf.bool), _drop, lambda: x)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"rate": self.rate})
        return cfg


@keras.utils.register_keras_serializable(package="deepfake")
class PosEmbed(layers.Layer):
    """Kompatibilitas mundur positional embedding 1D."""

    def __init__(self, n_tokens: int, dim: int, **kwargs):
        super().__init__(**kwargs)
        self.n_tokens = int(n_tokens)
        self.dim = int(dim)

    def build(self, input_shape):
        self.pos = self.add_weight(
            name="pos",
            shape=(1, self.n_tokens, self.dim),
            initializer=keras.initializers.RandomNormal(stddev=0.02),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        return x + tf.cast(self.pos, x.dtype)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"n_tokens": self.n_tokens, "dim": self.dim})
        return cfg


CUSTOM_OBJECTS = {
    "PosEmbed2D": PosEmbed2D,
    "LayerScale": LayerScale,
    "DropPath": DropPath,
    "PosEmbed": PosEmbed,
    "deepfake>PosEmbed2D": PosEmbed2D,
    "deepfake>LayerScale": LayerScale,
    "deepfake>DropPath": DropPath,
    "deepfake>PosEmbed": PosEmbed,
}


def load_preproc_config() -> dict:
    """Memuat konfigurasi preprocessing & ambang keputusan terkalibrasi dari hasil pelatihan."""
    for cfg_path in (MODEL_CONFIG_PATH, OUTPUTS_CONFIG_PATH):
        if cfg_path.is_file():
            with open(cfg_path, "r", encoding="utf-8") as f:
                return json.load(f)
    return {
        "SR": SR,
        "DURATION": DURATION,
        "N_SAMPLES": N_SAMPLES,
        "N_FFT": N_FFT,
        "HOP_LENGTH": HOP_LENGTH,
        "N_MELS": N_MELS,
        "FMAX": FMAX,
        "N_FRAMES": N_FRAMES,
        "TOP_DB_TRIM": TOP_DB_TRIM,
        "MIN_DUR_SEC": MIN_DUR_SEC,
        "decision_threshold": 0.5,
        "calibrated_threshold": 0.5,
        "temperature_T": 1.0,
        "borderline_margin": 0.08,
        "ensemble_enabled": False,
        "best_model_relpath": "model/convnext_attention_hybrid.keras",
    }


def resolve_model_paths(cfg: dict) -> list[Path]:
    """Menentukan daftar model aktif (3-Seed Ensemble jika tersedia, atau fallback single checkpoint)."""
    if cfg.get("ensemble_enabled"):
        ens_list = cfg.get("ensemble_model_relpaths") or cfg.get("ensemble_models") or []
        ens_paths = [PROJECT_ROOT / p for p in ens_list]
        existing = [p for p in ens_paths if p.is_file()]
        if len(existing) >= 2:
            return existing

    candidates = [
        PROJECT_ROOT / "model" / "convnext_attention_hybrid.keras",
        PROJECT_ROOT / cfg.get("best_model_relpath", "model/convnext_attention_hybrid.keras"),
    ]
    for p in candidates:
        if p.is_file():
            return [p]
    return []


@st.cache_resource(show_spinner="Memuat model 16x16 Hybrid ConvNeXt-Self-Attention...")
def load_trained_models(model_paths_tuple: tuple[str, ...]) -> list[keras.Model]:
    return [
        keras.models.load_model(p, custom_objects=CUSTOM_OBJECTS, compile=False)
        for p in model_paths_tuple
    ]


def fix_length(y: np.ndarray, n_samples: int = N_SAMPLES) -> np.ndarray:
    """Penyeragaman durasi 4,0 detik: center crop (panjang) atau repeat-padding (pendek)."""
    if len(y) >= n_samples:
        start = (len(y) - n_samples) // 2
        return np.asarray(y[start : start + n_samples], dtype=np.float32)
    reps = int(np.ceil(n_samples / max(1, len(y))))
    return np.asarray(np.tile(y, reps)[:n_samples], dtype=np.float32)


def extract_windows(y_trim: np.ndarray, n_samples: int = N_SAMPLES, max_windows: int = 5) -> tuple[list[np.ndarray], np.ndarray]:
    """Membuat jendela 4,0 dtk non-sirkular: 1 jendela jika <= 4 dtk, atau hingga 5 jendela merata jika > 4 dtk."""
    center_win = fix_length(y_trim, n_samples=n_samples)
    if len(y_trim) <= int(1.15 * n_samples):
        return [center_win], center_win

    max_start = len(y_trim) - n_samples
    n_win = min(max_windows, max(2, int(np.ceil(len(y_trim) / (0.65 * n_samples)))))
    starts = np.linspace(0, max_start, n_win, dtype=int)
    windows = [np.asarray(y_trim[s : s + n_samples], dtype=np.float32) for s in starts]
    return windows, center_win


def waveform_to_log_mel(
    y: np.ndarray,
    sr: int = SR,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    n_mels: int = N_MELS,
    fmax: int = FMAX,
    n_frames: int = N_FRAMES,
) -> np.ndarray:
    """Konversi waveform 16 kHz menjadi matriks Log-Mel Spectrogram (128, 128)."""
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, fmax=fmax
    )
    mel_db = librosa.power_to_db(S, ref=np.max).astype(np.float32)
    if mel_db.shape[1] > n_frames:
        mel_db = mel_db[:, :n_frames]
    elif mel_db.shape[1] < n_frames:
        mel_db = np.pad(mel_db, ((0, 0), (0, n_frames - mel_db.shape[1])), mode="edge")
    return mel_db


def cmvn_per_utterance(mel: np.ndarray) -> np.ndarray:
    """Normalisasi mean=0 dan std=1 per klip secara independen (CMVN)."""
    return ((mel - float(np.mean(mel))) / (float(np.std(mel)) + 1e-6)).astype(np.float32)


def preprocess_audio_file(path: str | Path, cfg: dict):
    """Pipeline identik dengan notebook: mono 16 kHz -> trim 30 dB -> jendela 4 dtk -> Log-Mel -> CMVN."""
    sr = int(cfg.get("SR", SR))
    n_samples = int(cfg.get("N_SAMPLES", N_SAMPLES))
    n_fft = int(cfg.get("N_FFT", N_FFT))
    hop_length = int(cfg.get("HOP_LENGTH", HOP_LENGTH))
    n_mels = int(cfg.get("N_MELS", N_MELS))
    fmax = int(cfg.get("FMAX", FMAX))
    n_frames = int(cfg.get("N_FRAMES", N_FRAMES))
    top_db = int(cfg.get("TOP_DB_TRIM", TOP_DB_TRIM))
    min_dur = float(cfg.get("MIN_DUR_SEC", MIN_DUR_SEC))

    try:
        y, _ = librosa.load(str(path), sr=sr, mono=True)
        y = np.asarray(y, dtype=np.float32)
    except Exception:
        return None, None, None, "corrupt", 0.0

    if len(y) == 0 or not np.isfinite(y).all():
        return None, None, None, "empty_or_nan", 0.0

    y_trim, _ = librosa.effects.trim(y, top_db=top_db)
    dur_active = float(len(y_trim) / sr)
    if dur_active < min_dur:
        return None, None, None, "too_short", dur_active

    windows, center_win = extract_windows(y_trim, n_samples=n_samples)
    if float(np.max(np.abs(center_win))) < SILENT_PEAK_THR:
        return None, None, None, "silent", dur_active

    mels = []
    for w in windows:
        m = cmvn_per_utterance(
            waveform_to_log_mel(
                w, sr=sr, n_fft=n_fft, hop_length=hop_length,
                n_mels=n_mels, fmax=fmax, n_frames=n_frames,
            )
        )
        mels.append(m[..., np.newaxis])

    center_mel = cmvn_per_utterance(
        waveform_to_log_mel(
            center_win, sr=sr, n_fft=n_fft, hop_length=hop_length,
            n_mels=n_mels, fmax=fmax, n_frames=n_frames,
        )
    )[..., np.newaxis]

    return np.stack(mels, axis=0).astype(np.float32), center_mel.astype(np.float32), center_win, "ok", dur_active


def predict_ensemble_calibrated(
    models: list[keras.Model],
    mel_windows: np.ndarray,
    temperature_T: float = 1.0,
) -> tuple[float, float]:
    """Menghitung rata-rata logit lintas seed & jendela, lalu menerapkan Temperature Scaling."""
    eps = 1e-6
    x_t = tf.convert_to_tensor(mel_windows, dtype=tf.float32)
    logits_all = []
    for mod in models:
        p = np.clip(mod(x_t, training=False).numpy().ravel().astype(np.float64), eps, 1.0 - eps)
        logits_all.append(np.log(p / (1.0 - p)))
    mean_logit = float(np.mean(logits_all))
    p_raw = float(1.0 / (1.0 + np.exp(-np.clip(mean_logit, -30.0, 30.0))))
    T = max(float(temperature_T), 1e-3)
    p_cal = float(1.0 / (1.0 + np.exp(-np.clip(mean_logit / T, -30.0, 30.0))))
    return p_raw, p_cal


def compute_gradcam(
    model: keras.Model,
    mel_batch: np.ndarray,
    target_class: int = 1,
    conv_layer_name: str = "last_conv_map",
) -> np.ndarray:
    """Menghitung peta panas Grad-CAM (Selvaraju et al., 2017) pada last_conv_map (16x16)."""
    layer_names = {l.name for l in model.layers}
    if conv_layer_name not in layer_names:
        convs = [l.name for l in model.layers if isinstance(l, layers.Conv2D)]
        if not convs:
            raise ValueError("Model tidak memiliki lapisan Conv2D untuk Grad-CAM.")
        conv_layer_name = convs[-1]

    in_tensor = model.inputs[0] if isinstance(model.inputs, (list, tuple)) else model.inputs
    out_tensor = model.output[0] if isinstance(model.output, (list, tuple)) else model.output
    grad_model = keras.Model(
        inputs=in_tensor,
        outputs=[model.get_layer(conv_layer_name).output, out_tensor],
    )
    x_t = tf.convert_to_tensor(mel_batch, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x_t, training=False)
        p = tf.clip_by_value(tf.cast(preds[:, 0], tf.float32), 1e-6, 1.0 - 1e-6)
        score = tf.math.log(p / (1.0 - p)) if target_class == 1 else -tf.math.log(p / (1.0 - p))

    grads = tf.cast(tape.gradient(score, conv_out), tf.float32)
    conv_f32 = tf.cast(conv_out, tf.float32)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * conv_f32, axis=-1)).numpy()
    resized = tf.image.resize(cam[..., np.newaxis], (mel_batch.shape[1], mel_batch.shape[2])).numpy()[..., 0]
    mx = float(np.max(resized[0]))
    if mx > 1e-8:
        resized[0] = resized[0] / mx
    return resized[0].astype(np.float32)


def main():
    st.title("🎙️ Deteksi Suara Deepfake")
    st.caption(
        "Model 16x16 Hybrid ConvNeXt-Self-Attention Berbasis Mel-Spectrogram (128x128) — "
        "Proyek Akhir IS794 Deep Learning, Kelompok 3, Universitas Multimedia Nusantara."
    )

    cfg = load_preproc_config()
    model_paths = resolve_model_paths(cfg)
    if not model_paths:
        st.warning(
            "Berkas model belum ditemukan di folder `model/`. "
            "Pastikan checkpoint `.keras` hasil pelatihan sudah tersedia."
        )
        st.stop()

    models = load_trained_models(tuple(str(p) for p in model_paths))
    is_ensemble = len(models) > 1
    temperature_T = float(cfg.get("temperature_T", 1.0)) if is_ensemble else 1.0
    thr_raw = float(cfg.get("decision_threshold", 0.5)) if is_ensemble else float(cfg.get("single_seed_threshold", cfg.get("decision_threshold", 0.5)))
    thr_cal = float(cfg.get("calibrated_threshold", thr_raw)) if is_ensemble else thr_raw
    margin = float(cfg.get("borderline_margin", 0.08))

    uploaded = st.file_uploader(
        "Unggah rekaman suara (.wav, .mp3, .flac, .ogg, .m4a)",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
    )

    if uploaded is None:
        st.info(
            "Unggah file audio ucapan berbahasa Inggris (minimal 1 detik ucapan aktif). "
            f"Mode aktif: **{'3-Seed Ensemble (M3)' if is_ensemble else model_paths[0].name}**."
        )
        return

    st.audio(uploaded)
    suffix = Path(uploaded.name).suffix.lower() or ".wav"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = tmp.name

    try:
        with st.spinner("Memproses sinyal audio dan menjalankan deteksi..."):
            mel_windows, center_mel, y_center, status, dur_active = preprocess_audio_file(tmp_path, cfg)
            if status != "ok" or mel_windows is None or center_mel is None:
                msg_map = {
                    "corrupt": "File audio tidak dapat dibaca atau rusak.",
                    "empty_or_nan": "Sinyal audio kosong atau tidak valid.",
                    "too_short": f"Durasi ucapan aktif terlalu pendek ({dur_active:.2f} dtk; minimal {cfg.get('MIN_DUR_SEC', 1.0):.1f} dtk).",
                    "silent": "Audio terlalu senyap untuk dianalisis.",
                }
                st.error(msg_map.get(status, f"Gagal memproses audio ({status})."))
                return

            _, p_human = predict_ensemble_calibrated(models, mel_windows, temperature_T=temperature_T)
            p_ai = 1.0 - p_human
            is_human = p_human >= thr_cal
            is_borderline = abs(p_human - thr_cal) <= margin
            pred_class = 1 if is_human else 0

        if is_borderline:
            st.warning(
                f"**Hasil Skrining: Perlu Verifikasi Tambahan (Zona Ragu)** — "
                f"Skor mendekati ambang batas (Manusia: **{p_human * 100:.1f}%**, AI: **{p_ai * 100:.1f}%**). "
                "Lakukan konfirmasi ulang langsung kepada pemilik suara."
            )
        elif is_human:
            st.success(f"**Hasil Deteksi: Suara Manusia Asli (Human Voice)** — Probabilitas Manusia: **{p_human * 100:.1f}%**")
        else:
            st.error(f"**Hasil Deteksi: Terindikasi Suara AI / Deepfake** — Probabilitas AI: **{p_ai * 100:.1f}%**")

        c1, c2, c3 = st.columns(3)
        c1.metric("Prob. Manusia", f"{p_human * 100:.1f}%")
        c2.metric("Prob. AI / Deepfake", f"{p_ai * 100:.1f}%")
        c3.metric("Ambang Terkalibrasi", f"{thr_cal:.3f}")

        with st.expander("🔍 Detail Audit Teknis (Waveform, Log-Mel Spectrogram, & Grad-CAM 16x16)"):
            x_center = center_mel[np.newaxis, ...].astype(np.float32)
            cam = compute_gradcam(models[0], x_center, target_class=pred_class, conv_layer_name="last_conv_map")

            fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
            t_axis = np.linspace(0, float(cfg.get("DURATION", DURATION)), len(y_center))
            axes[0].plot(t_axis, y_center, color="#1f77b4", lw=0.7)
            axes[0].set_title("Waveform (jendela 4,0 dtk)")
            axes[0].set_xlabel("Waktu (detik)")
            axes[0].set_ylabel("Amplitudo")

            axes[1].imshow(center_mel[:, :, 0], origin="lower", aspect="auto", cmap="magma")
            axes[1].set_title("Log-Mel Spectrogram (128x128)")
            axes[1].set_xlabel("Frame Waktu")
            axes[1].set_ylabel("Mel Bin")

            axes[2].imshow(center_mel[:, :, 0], origin="lower", aspect="auto", cmap="gray")
            axes[2].imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.5)
            axes[2].set_title("Grad-CAM Overlay (16x16)")
            axes[2].set_xlabel("Frame Waktu")
            axes[2].set_ylabel("Mel Bin")

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            mode_desc = f"3-Seed Ensemble ({len(models)} model M3, Temperature T={temperature_T:.2f})" if is_ensemble else model_paths[0].name
            st.markdown(
                f"- **Durasi ucapan aktif pasca-trim (`top_db={cfg.get('TOP_DB_TRIM', TOP_DB_TRIM)}`):** `{dur_active:.2f}` detik (`{len(mel_windows)}` jendela 4 dtk dianalisis)\n"
                f"- **Model aktif:** `{mode_desc}` | **Input:** `(128, 128, 1)` + CMVN per klip\n"
                "- **Catatan Keterbatasan:** Sistem ini merupakan alat bantu skrining awal berbasis ucapan Bahasa Inggris (pita lebar 16 kHz) "
                "dan bukan alat bukti forensik hukum mutlak. Rekaman telepon pita sempit (8 kHz), kompresi ekstrem, atau generator suara baru "
                "dapat memengaruhi akurasi deteksi."
            )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    main()
