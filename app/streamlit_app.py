"""Standalone Streamlit deployment app for Hybrid ConvNeXt-Self-Attention Deepfake Audio Detection."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "model" / "preproc_config.json"
FALLBACK_CONFIG_PATH = PROJECT_ROOT / "outputs" / "configs" / "preproc_config.json"

# Default constants (kept in sync with the main project notebook)
SR = 16000
DURATION = 4.0
N_SAMPLES = int(SR * DURATION)  # 64,000 samples
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
FMAX = 8000
N_FRAMES = 1 + N_SAMPLES // HOP_LENGTH  # 126 frames
TOP_DB_TRIM = 30
MIN_DUR_SEC = 1.0
SILENT_PEAK_THR = 1e-4

VARIANTS = {
    "standard": {"nama": "Standar", "trim": False, "pad": "zero"},
    "controlled": {"nama": "Terkontrol", "trim": True, "pad": "repeat"},
}

st.set_page_config(
    page_title="Deteksi Suara Deepfake (ConvNeXt–Self-Attention)",
    page_icon="🎙️",
    layout="centered",
)


@keras.utils.register_keras_serializable(package="deepfake")
class PosEmbed(layers.Layer):
    """Learnable 1D positional embedding added to sequence tokens."""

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

    def call(self, x):
        return x + tf.cast(self.pos, x.dtype)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"n_tokens": self.n_tokens, "dim": self.dim})
        return cfg


@keras.utils.register_keras_serializable(package="deepfake")
class LayerScale(layers.Layer):
    """Learnable channel-wise scaling layer supporting both 3D and 4D tensors."""

    def __init__(self, dim: int, init_values: float = 1e-2, **kwargs):
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.init_values = float(init_values)

    def build(self, input_shape):
        shape = [1] * (len(input_shape) - 1) + [self.dim]
        self.gamma = self.add_weight(
            name="gamma",
            shape=shape,
            initializer=keras.initializers.Constant(self.init_values),
            trainable=True,
        )

    def call(self, x):
        return x * tf.cast(self.gamma, x.dtype)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"dim": self.dim, "init_values": self.init_values})
        return cfg


def load_preproc_config() -> dict:
    """Load exported deployment/preprocessing config."""
    for cfg_path in (DEFAULT_CONFIG_PATH, FALLBACK_CONFIG_PATH):
        if cfg_path.is_file():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            rel_model = cfg.get("best_model_relpath", "")
            if rel_model and (PROJECT_ROOT / rel_model).is_file():
                return cfg
            return cfg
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
        "VARIANTS": VARIANTS,
        "variant_for_deploy": "controlled",
        "decision_threshold": 0.5619282722473145,
        "best_model_relpath": "model/M3_hybrid.keras",
    }


def load_audio(path: str | Path, sr: int = SR) -> np.ndarray:
    """Load audio file as mono float32 waveform resampled to sr."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return np.asarray(y, dtype=np.float32)


def fix_length(y: np.ndarray, n_samples: int = N_SAMPLES, pad_mode: str = "repeat") -> np.ndarray:
    """Deterministic center crop or padding to exact n_samples."""
    if len(y) >= n_samples:
        start = (len(y) - n_samples) // 2
        return np.asarray(y[start : start + n_samples], dtype=np.float32)
    if pad_mode == "repeat":
        reps = int(np.ceil(n_samples / max(1, len(y))))
        return np.asarray(np.tile(y, reps)[:n_samples], dtype=np.float32)
    return np.asarray(np.pad(y, (0, n_samples - len(y))), dtype=np.float32)


def waveform_to_log_mel(
    y: np.ndarray,
    sr: int = SR,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    n_mels: int = N_MELS,
    fmax: int = FMAX,
    n_frames: int = N_FRAMES,
) -> np.ndarray:
    """Compute (n_mels, n_frames) float32 Log-Mel spectrogram in decibels."""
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
    """Per-utterance mean/variance normalization."""
    return ((mel - float(np.mean(mel))) / (float(np.std(mel)) + 1e-6)).astype(np.float32)


def preprocess_audio_file(
    path: str | Path,
    cfg: dict,
    variant: str = "controlled",
) -> tuple[np.ndarray | None, str, float]:
    """Load, validate, trim/pad, convert to Log-Mel + CMVN -> (128, 126, 1) float32."""
    sr = int(cfg.get("SR", SR))
    n_samples = int(cfg.get("N_SAMPLES", N_SAMPLES))
    n_fft = int(cfg.get("N_FFT", N_FFT))
    hop_length = int(cfg.get("HOP_LENGTH", HOP_LENGTH))
    n_mels = int(cfg.get("N_MELS", N_MELS))
    fmax = int(cfg.get("FMAX", FMAX))
    n_frames = int(cfg.get("N_FRAMES", N_FRAMES))
    top_db = int(cfg.get("TOP_DB_TRIM", TOP_DB_TRIM))
    min_dur = float(cfg.get("MIN_DUR_SEC", MIN_DUR_SEC))
    v_cfg = cfg.get("VARIANTS", VARIANTS)[variant]

    try:
        y = load_audio(path, sr=sr)
    except Exception:
        return None, "corrupt", float("nan")

    if len(y) == 0 or not np.isfinite(y).all():
        return None, "empty_or_nan", float("nan")

    if v_cfg["trim"]:
        y, _ = librosa.effects.trim(y, top_db=top_db)

    dur = float(len(y) / sr)
    if dur < min_dur:
        return None, "too_short", dur

    y = fix_length(y, n_samples=n_samples, pad_mode=v_cfg["pad"])
    if float(np.max(np.abs(y))) < SILENT_PEAK_THR:
        return None, "silent", dur

    mel = cmvn_per_utterance(
        waveform_to_log_mel(
            y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, fmax=fmax, n_frames=n_frames
        )
    )
    return mel[..., np.newaxis], "ok", dur


def compute_gradcam(
    model: keras.Model,
    mel_batch: np.ndarray,
    target_class: int = 1,
    conv_layer_name: str = "last_conv_map",
) -> np.ndarray:
    """Compute normalized Grad-CAM heatmaps (N, H, W) on a target 2D convolutional layer."""
    layer_names = {l.name for l in model.layers}
    if conv_layer_name not in layer_names:
        conv_candidates = [l.name for l in model.layers if isinstance(l, layers.Conv2D)]
        if not conv_candidates:
            raise ValueError("Model does not contain any Conv2D layer for Grad-CAM.")
        conv_layer_name = conv_candidates[-1]

    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(conv_layer_name).output, model.output],
    )
    x_tensor = tf.convert_to_tensor(mel_batch, dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(x_tensor, training=False)
        conv_out = tf.cast(conv_out, tf.float32)
        p = tf.clip_by_value(tf.cast(preds[:, 0], tf.float32), 1e-6, 1.0 - 1e-6)
        log_odds = tf.math.log(p / (1.0 - p))
        score = log_odds if target_class == 1 else -log_odds

    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * conv_out, axis=-1)).numpy()
    resized = tf.image.resize(cam[..., np.newaxis], (mel_batch.shape[1], mel_batch.shape[2])).numpy()[..., 0]
    for i in range(len(resized)):
        mx = float(np.max(resized[i]))
        if mx > 1e-8:
            resized[i] = resized[i] / mx
    return resized.astype(np.float32)


@st.cache_resource
def load_detector_model(model_path_str: str):
    """Load trained Keras model with registered custom PosEmbed and LayerScale layers."""
    return keras.models.load_model(
        model_path_str,
        custom_objects={"PosEmbed": PosEmbed, "LayerScale": LayerScale},
        compile=False,
    )


def main() -> None:
    st.title("🎙️ Deteksi Suara Deepfake")
    st.caption(
        "Unggah rekaman suara untuk memeriksa apakah suara berasal dari manusia asli atau buatan AI — "
        "Kelompok 3 (IS794 Deep Learning)"
    )

    cfg = load_preproc_config()
    model_rel = cfg.get("best_model_relpath", "model/M3_hybrid.keras")
    threshold = float(cfg.get("decision_threshold", 0.5619282722473145))
    variant = cfg.get("variant_for_deploy", "controlled")
    sr = int(cfg.get("SR", SR))

    model_path = (PROJECT_ROOT / model_rel).resolve()
    if not model_path.is_file():
        st.error(
            "Model deteksi belum ditemukan di `model/M3_hybrid.keras`. "
            "Pastikan file model dan `model/preproc_config.json` tersedia di repositori ini."
        )
        st.stop()

    with st.spinner("Menyiapkan model deteksi..."):
        model = load_detector_model(str(model_path))

    uploaded = st.file_uploader(
        "Unggah rekaman suara (.wav, .mp3, .flac, .ogg, .m4a)",
        type=["wav", "mp3", "flac", "ogg", "m4a"],
    )

    if uploaded is None:
        st.info("Unggah file audio ucapan (minimal 1 detik). Sistem akan langsung mendeteksi secara otomatis.")
        return

    suffix = Path(uploaded.name).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    try:
        st.audio(tmp_path)
        with st.spinner("Menganalisis rekaman suara..."):
            mel_tensor, status, dur_trim = preprocess_audio_file(tmp_path, cfg=cfg, variant=variant)
            if status != "ok" or mel_tensor is None:
                st.error(
                    "Audio tidak dapat diproses atau durasi ucapan efektif kurang dari 1 detik. "
                    "Pastikan rekaman berisi ucapan yang jelas dan tidak rusak."
                )
                return

            x_batch = mel_tensor[np.newaxis, ...]  # (1, 128, 126, 1)
            p_bona = float(model.predict(x_batch, verbose=0).ravel()[0])
            p_spoof = 1.0 - p_bona
            is_human = p_bona >= threshold

            if is_human:
                st.success("✅ **Hasil Deteksi: Suara Manusia Asli (Human Voice)**")
            else:
                st.error("⚠️ **Hasil Deteksi: Terindikasi Suara AI / Deepfake**")

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Kemungkinan Suara Manusia", f"{100.0 * p_bona:.1f}%")
            with col2:
                st.metric("Kemungkinan Suara AI / Deepfake", f"{100.0 * p_spoof:.1f}%")

            confidence = p_bona if is_human else p_spoof
            st.progress(min(max(confidence, 0.0), 1.0))
            st.caption(f"Durasi ucapan yang dianalisis: **{dur_trim:.1f} detik** (diproses otomatis pada 4 detik tengah).")

            with st.expander("🔍 Lihat Detail Analisis Visual (Spektrogram & Grad-CAM)", expanded=False):
                y_raw = load_audio(tmp_path, sr=sr)
                fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))

                t_axis = np.linspace(0, len(y_raw) / sr, num=len(y_raw))
                axes[0].plot(t_axis, y_raw, linewidth=0.6, color="#1f77b4")
                axes[0].set_title("Waveform (16 kHz Mono)")
                axes[0].set_xlabel("Waktu (detik)")
                axes[0].set_ylabel("Amplitudo")

                axes[1].imshow(mel_tensor[:, :, 0], origin="lower", aspect="auto", cmap="magma")
                axes[1].set_title("Log-Mel-Spectrogram")
                axes[1].set_xlabel("Frame Waktu")
                axes[1].set_ylabel("Mel Bin")

                target_cls = 1 if is_human else 0
                cam = compute_gradcam(
                    model, x_batch, target_class=target_cls, conv_layer_name="last_conv_map"
                )[0]
                axes[2].imshow(mel_tensor[:, :, 0], origin="lower", aspect="auto", cmap="gray")
                axes[2].imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.5)
                axes[2].set_title("Grad-CAM (Fokus Model)")
                axes[2].set_xlabel("Frame Waktu")
                axes[2].set_ylabel("Mel Bin")

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.markdown(
                    "- **Waveform:** bentuk gelombang suara asli sepanjang waktu.\n"
                    "- **Log-Mel-Spectrogram:** pola energi frekuensi suara yang dibaca oleh model AI.\n"
                    "- **Grad-CAM:** area merah menandai bagian frekuensi dan waktu yang paling memengaruhi keputusan model."
                )

            with st.expander("ℹ️ Tentang Sistem & Batasan", expanded=False):
                st.markdown(
                    "- Menggunakan arsitektur **Hybrid Audio-ConvNeXt & Dual-Axis Self-Attention** "
                    "yang dilatih pada gabungan dataset multi-sumber (ASVspoof 2021 DF, MLAAD-tiny EN, "
                    "Common Voice, LibriSpeech, serta TTS SpeechT5 & Piper).\n"
                    "- Telah diuji lintas pembicara baru, 17 generator TTS baru, dan suara AI komersial "
                    "(Speechma, ElevenLabs, Listenme).\n"
                    "- **Batasan:** akurasi dapat menurun pada bacaan studio yang sangat datar (audiobook bersih), "
                    "kompresi MP3 bitrate rendah, bahasa non-Inggris, kebisingan latar berat, serta generator audio-LLM "
                    "generasi terbaru. Hasil ini bersifat skrining pendukung, bukan bukti forensik final."
                )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if __name__ == "__main__":
    main()
