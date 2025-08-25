# Görüntü İşleme Projesi - Maske Tespiti

Bu proje, görüntü işleme teknikleri kullanarak maske tespiti yapan bir Python uygulamasıdır.

## Özellikler

- Yüz tespiti
- Maske tespiti
- Gerçek zamanlı video işleme
- OpenCV ve Haar Cascade kullanımı

## Kurulum

1. Python 3.7+ yüklü olduğundan emin olun
2. Gerekli paketleri yükleyin:
   ```bash
   pip install -r requirements.txt
   ```

## Kullanım

Ana uygulamayı çalıştırmak için:
```bash
python mask_detection.py
```

## Gereksinimler

- OpenCV
- NumPy
- Diğer gereksinimler `requirements.txt` dosyasında listelenmiştir

## Proje Yapısı

```
├── mask_detection.py          # Ana uygulama dosyası
├── requirements.txt           # Python bağımlılıkları
├── haarcascade_frontalface_default.xml  # Yüz tespit modeli
├── FMD_DATASET/              # Veri seti (git'e dahil edilmez)
└── venv/                     # Sanal ortam (git'e dahil edilmez)
```

## Lisans

Bu proje eğitim amaçlı geliştirilmiştir. 