# Multimodal Model Karşılaştırması: CLIP vs BLIP

CLIP (eşleştirme) ve BLIP (üretme) modellerini aynı görsel üzerinde karşılaştıran interaktif Streamlit uygulaması. Multimodal AI'da iki temel yaklaşım arasındaki farkı görselleştirir.

## Temel Fark

| Özellik | CLIP (Eşleştirici) | BLIP (Üretici) |
|---------|-------------------|-----------------|
| Görev | Resim-metin benzerliği puanlama | Resimden altyazı üretme |
| Metadata rolü | Girdi — dışarıdan metin verilir | Çıktı — model kendi metnini üretir |
| Mimari | Contrastive learning (çift encoder) | Encoder-decoder (koşullu üretim) |
| Kullanım alanı | Arama, sınıflandırma, doğrulama | Captioning, erişilebilirlik, içerik üretimi |

## Proje Yapısı

```
├── src/
│   ├── __init__.py
│   └── models.py        # Model yükleme ve analiz fonksiyonları
│
├── app.py               # Streamlit arayüzü
├── requirements.txt
├── .gitignore
└── README.md
```

## Teknolojiler

| Teknoloji | Kullanım Amacı |
|-----------|----------------|
| CLIP (openai/clip-vit-base-patch32) | Resim-metin eşleştirme |
| BLIP (Salesforce/blip-image-captioning-base) | Resimden altyazı üretme |
| Hugging Face Transformers | Model yükleme ve inference |
| Streamlit | Interaktif web arayüzü |
| PyTorch | Tensor işlemleri ve model çalıştırma |

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/KadirOZY/clip-blip-comparison.git
cd clip-blip-comparison

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt

streamlit run app.py
```

Modeller ilk çalıştırmada otomatik indirilir (~1 GB).

## Kullanım

1. Bir resim yükleyin
2. **CLIP sekmesinde:** 3 aday metin girin, model her birinin resme benzerlik skorunu gösterir
3. **BLIP sekmesinde:** Serbest veya koşullu modda altyazı üretin

### CLIP Çıktısı
Resim yüklenir, aday metinler girilir. Model her metin için benzerlik skoru hesaplar ve bar chart ile gösterir. En yüksek skorlu metin resme en uygun eşleşmedir.

### BLIP Çıktısı
Serbest modda model resme bakarak sıfırdan bir açıklama üretir. Koşullu modda bir başlangıç metni verilir (örn: "this is a photo of") ve model bu metni tamamlar.

## Mimari Kararlar

**Modüler yapı:** Model yükleme ve analiz fonksiyonları `src/models.py`'de ayrı tutulur. Streamlit arayüzü sadece sonuçları gösterir — iş mantığına karışmaz.

**Cache kullanımı:** `@st.cache_resource` ile modeller bir kez yüklenir. Sayfa yenilendiğinde tekrar indirme yapılmaz.

**Koşullu üretim:** BLIP'in sadece serbest captioning değil, prompt ile yönlendirilebilen üretim modunu da gösteriyoruz. Bu, modelin encoder-decoder mimarisinin esnekliğini ortaya koyar.
