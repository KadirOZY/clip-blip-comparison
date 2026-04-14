"""
app.py — CLIP vs BLIP Karşılaştırma Arayüzü

İki multimodal modelin farklı görevlerini interaktif olarak karşılaştırır:
- CLIP: Resim-metin eşleştirme (contrastive learning)
- BLIP: Resimden metin üretme (conditional generation)
"""

import streamlit as st
from PIL import Image
import io

from src.models import (
    load_clip, load_blip,
    clip_similarity, blip_caption, blip_conditional_caption
)


# ── Model Yükleme (cache ile bir kez yüklenir) ────────────────────

@st.cache_resource
def init_models():
    """Her iki modeli de yükler. İlk çalıştırmada indirme gerekebilir."""
    clip = load_clip()
    blip = load_blip()
    return clip, blip


# ── Arayüz ─────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="CLIP vs BLIP", layout="wide")
    st.title("Multimodal Model Karşılaştırması: CLIP vs BLIP")

    st.markdown(
        "CLIP bir **eşleştirici** (verilen metinlerden hangisi resme daha uygun?), "
        "BLIP bir **üretici** (resme bakarak sıfırdan metin üretir). "
        "Aynı resmi her iki modele de verin ve farkı görün."
    )

    # Modelleri yükle
    with st.spinner("Modeller yükleniyor..."):
        (clip_model, clip_proc), (blip_model, blip_proc) = init_models()

    st.divider()

    # Resim yükleme
    uploaded = st.file_uploader("Bir resim yükleyin", type=["jpg", "jpeg", "png"])

    if uploaded is None:
        st.info("Başlamak için bir resim yükleyin.")
        return

    image = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
    st.image(image, caption="Yüklenen görsel", width=400)
    st.divider()

    # İki sekme
    tab_clip, tab_blip = st.tabs(["CLIP — Eşleştirme", "BLIP — Üretme"])

    # ── CLIP Sekmesi ───────────────────────────────────────────────
    with tab_clip:
        st.subheader("Resim-Metin Benzerlik Analizi")
        st.caption(
            "Aday metinler girin. CLIP her birinin resme ne kadar uyduğunu puanlayacak. "
            "Metadata burada bir GİRDİDİR — model dışarıdan verilen metinleri değerlendirir."
        )

        col1, col2, col3 = st.columns(3)
        with col1:
            t1 = st.text_input("Aday 1", "a photo of a cat")
        with col2:
            t2 = st.text_input("Aday 2", "a photo of a dog")
        with col3:
            t3 = st.text_input("Aday 3", "a photo of a building")

        if st.button("Eşleştir", key="clip_btn"):
            texts = [t1, t2, t3]
            with st.spinner("CLIP analiz ediyor..."):
                results = clip_similarity(image, texts, clip_model, clip_proc)

            # Bar chart
            chart_data = {r["text"]: r["score"] * 100 for r in results}
            st.bar_chart(chart_data)

            # En yüksek skor
            best = results[0]
            st.success(f"En yüksek benzerlik: **{best['text']}** — %{best['score']*100:.1f}")

    # ── BLIP Sekmesi ───────────────────────────────────────────────
    with tab_blip:
        st.subheader("Resimden Altyazı Üretimi")
        st.caption(
            "BLIP resme bakarak sıfırdan bir açıklama üretir. "
            "Metadata burada bir ÇIKTIDIR — model kendi metnini oluşturur."
        )

        mode = st.radio(
            "Üretim modu:",
            ["Serbest üretim", "Koşullu üretim (prompt ile)"],
            horizontal=True
        )

        if mode == "Koşullu üretim (prompt ile)":
            prompt = st.text_input("Başlangıç metni:", "this is a photo of")
        else:
            prompt = None

        if st.button("Altyazı Üret", key="blip_btn"):
            with st.spinner("BLIP üretiyor..."):
                if prompt:
                    caption = blip_conditional_caption(image, prompt, blip_model, blip_proc)
                else:
                    caption = blip_caption(image, blip_model, blip_proc)

            st.success(f"Üretilen altyazı: **{caption}**")

    # ── Karşılaştırma Tablosu ──────────────────────────────────────
    st.divider()
    st.subheader("Model Karşılaştırması")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**CLIP (Eşleştirici)**")
        st.markdown("- Görev: Resim-metin benzerliği puanlama")
        st.markdown("- Metadata rolü: Girdi")
        st.markdown("- Çıktı: Benzerlik skorları")
        st.markdown("- Kullanım: Arama, sınıflandırma, doğrulama")

    with col_b:
        st.markdown("**BLIP (Üretici)**")
        st.markdown("- Görev: Resimden metin üretme")
        st.markdown("- Metadata rolü: Çıktı")
        st.markdown("- Çıktı: Doğal dilde altyazı")
        st.markdown("- Kullanım: Captioning, erişilebilirlik, içerik üretimi")


if __name__ == "__main__":
    main()
