"""
models.py — CLIP ve BLIP Model Yönetimi

CLIP (Eşleştirici): Resim ile metin arasındaki benzerliği puanlar.
BLIP (Üretici): Resimden sıfırdan altyazı üretir.
"""

import torch
import numpy as np
from transformers import (
    AutoProcessor,
    AutoModel,
    BlipForConditionalGeneration,
    BlipProcessor,
)
from PIL import Image


# Model isimleri — merkezi tanım
CLIP_MODEL = "openai/clip-vit-base-patch32"
BLIP_MODEL = "Salesforce/blip-image-captioning-base"


def load_clip():
    """CLIP modelini ve processor'ını yükler."""
    processor = AutoProcessor.from_pretrained(CLIP_MODEL)
    model = AutoModel.from_pretrained(CLIP_MODEL)
    model.eval()
    return model, processor


def load_blip():
    """BLIP modelini ve processor'ını yükler."""
    processor = BlipProcessor.from_pretrained(BLIP_MODEL)
    model = BlipForConditionalGeneration.from_pretrained(BLIP_MODEL)
    model.eval()
    return model, processor


def clip_similarity(image: Image.Image, texts: list[str], model, processor) -> list[dict]:
    """
    CLIP ile resim-metin benzerlik analizi.

    Resmi ve aday metinleri aynı vektör uzayına yansıtır,
    softmax ile olasılık dağılımına çevirir.

    Returns:
        [{"text": "a cat", "score": 0.85}, ...]
    """
    inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = outputs.logits_per_image.softmax(dim=1).cpu().numpy()[0]

    results = []
    for text, score in zip(texts, probs):
        results.append({"text": text, "score": float(score)})

    # skora göre azalan sırala
    results.sort(key=lambda x: x["score"], reverse=True)
    return results


def blip_caption(image: Image.Image, model, processor, max_tokens: int = 50) -> str:
    """
    BLIP ile resimden altyazı üretir.

    Resmi encoder'dan geçirir, decoder ile token token
    metin üretir (autoregressive generation).
    """
    inputs = processor(image, return_tensors="pt")

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_tokens)

    caption = processor.decode(output_ids[0], skip_special_tokens=True)
    return caption


def blip_conditional_caption(image: Image.Image, prompt: str, model, processor, max_tokens: int = 50) -> str:
    """
    BLIP ile koşullu altyazı üretir.

    Bir başlangıç metni (prompt) verilir, model bu metni
    devam ettirerek altyazı üretir.
    Örnek: prompt="this is a photo of" → "this is a photo of a golden retriever"
    """
    inputs = processor(image, text=prompt, return_tensors="pt")

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=max_tokens)

    caption = processor.decode(output_ids[0], skip_special_tokens=True)
    return caption
