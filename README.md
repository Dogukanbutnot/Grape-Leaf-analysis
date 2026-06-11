<div align="center">

# 🍇 Grape Leaf Disease Classification

**KNN · SVM · VGG16 Transfer Learning**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Latest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

*Asma yaprağı hastalıklarının görüntü tabanlı sınıflandırılması — makine öğrenmesi ve derin öğrenme karşılaştırmalı analizi*

</div>

---

## 📌 Proje Özeti

Bu proje, **PlantVillage** veri tabanından alınan asma yaprağı görüntüleri üzerinde dört farklı sınıfı tespit etmek için üç model geliştirmekte ve karşılaştırmaktadır:

- 🌿 **Healthy** — Sağlıklı yaprak
- 🦠 **Black Rot** — Guignardia bidwellii kaynaklı fungal hastalık
- 🟡 **Esca (Black Measles)** — Damar boyunca ilerleyen kompleks fungal hastalık
- 🍂 **Leaf Blight** — Isariopsis Leaf Spot; kenardan başlayan nekroz

Projenin ayırt edici özellikleri:
- **3 modelin aynı metrikler üzerinden karşılaştırılması** (KNN, SVM, VGG16)
- **8 farklı performans metriği** (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, MCC ve diğerleri)
- **Kapsamlı hata analizi** (yanlış tahminler, güven dağılımı, normalize confusion matrix)
- **XAI entegrasyonu** — LIME (SVM) ve Grad-CAM (VGG16) ile model kararlarının görselleştirilmesi

---

## 🗂️ Veri Seti

[![Kaggle](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/yusufmurtaza01/grape-leaf-diseases?resource=download)

Veri seti **YOLO formatında** etiketlenmiş olup `train` ve `val` bölümlerine ayrılmıştır.

| Sınıf | ID | Görsel Belirti |
|-------|----|----------------|
| Black Rot | 0 | Dairesel kahverengi lekeler, siyah peritesyumlar |
| Esca (Black Measles) | 1 | Sarı-kahve renk değişimi, damar nekrozu |
| Leaf Blight | 2 | Kenardan başlayan kahverengileşme |
| Healthy | 3 | Homojen yeşil doku, düzgün damar yapısı |

> ⚠️ `data.yaml` dosyasındaki class sırasını kontrol ederek notebook'un 2. hücresindeki `CLASS_MAP` ile eşleştirin.

---

## 🏗️ Proje Yapısı

```
grape-leaf-classification/
├── 📓 grape_leaf_analysis.ipynb    ← Ana Jupyter Notebook (14 bölüm)
├── 📄 README.md
└── 📁 grape/
    ├── 📁 images/
    │   ├── train/                  ← Eğitim görüntüleri (.jpg)
    │   └── val/                    ← Validasyon görüntüleri (.jpg)
    ├── 📁 labels/
    │   ├── train/                  ← YOLO etiketleri (.txt)
    │   └── val/                    ← YOLO etiketleri (.txt)
    └── data.yaml
```

---

## 🔬 Metodoloji

### Pipeline Genel Bakışı

```
Ham Görüntüler (YOLO)
        │
        ▼
  Veri Yükleme & Kalite Kontrol
        │
        ├──────────────────────────────────┐
        │  ML Branch                       │  DL Branch
        ▼                                  ▼
  Resize (64×64)                    Resize (224×224)
        │                                  │
        ▼                                  ▼
  HOG Özellik Çıkarımı              VGG16 preprocess_input
        │                                  │
        ▼                                  ▼
  StandardScaler + PCA(100)         Data Augmentation
        │                                  │
        ├──────────────┐                   ▼
        ▼              ▼             VGG16 (ImageNet)
       KNN            SVM            Phase 1 + Fine-tune
        │              │                   │
        └──────────────┴───────────────────┘
                       │
                       ▼
          Değerlendirme (8 Metrik)
                       │
              ┌────────┴────────┐
              ▼                 ▼
         Hata Analizi       XAI (LIME + Grad-CAM)
```

### Modeller

| Model | Tür | Giriş | Özellikler |
|-------|-----|-------|-----------|
| **KNN** | Makine Öğrenmesi | HOG + PCA (100 boyut) | Optimal k: CV ile seçilir (1–20) |
| **SVM** | Makine Öğrenmesi | HOG + PCA (100 boyut) | RBF kernel, C=10, gamma=scale |
| **VGG16** | Derin Öğrenme | 224×224 RGB | 2 fazlı eğitim, EarlyStopping |

### Train / Test Split

```
Tüm Veri  ──────────────────────────────────────
          │   %75 Train (Stratified)  │  %25 Test │
          ──────────────────────────────────────
```

Stratified split ile her sınıfın oranı her iki kümede de korunur. Scaler ve PCA yalnızca eğitim kümesine fit edilir (veri sızıntısı önlemi).

---

## 📊 Değerlendirme Metrikleri

Projede 8 farklı metrik kullanılmaktadır:

| Metrik | Neden? |
|--------|--------|
| Accuracy | Genel başarı oranı |
| Precision (macro) | Yanlış pozitif duyarlılığı |
| Recall (macro) | Yanlış negatif duyarlılığı |
| F1-Score (macro/weighted) | Precision-Recall dengesi |
| ROC-AUC | Sınıflandırma eşiğinden bağımsız performans |
| PR-AUC | Dengesiz sınıflar için ROC'dan daha bilgilendirici |
| MCC | Tüm confusion matrix hücrelerini dengeli kullanan korelasyon |

---

## 🧠 XAI — Açıklanabilirlik

### LIME (SVM için)
Her sınıftan bir örnek üzerinde süper-piksel bazlı yerel açıklama üretilir.
- 🟢 Yeşil bölgeler → Karara pozitif katkıda bulunan alanlar
- 🔴 Kırmızı bölgeler → Kararı olumsuz etkileyen alanlar

### Grad-CAM (VGG16 için)
Son konvolüsyon katmanının gradyanlarından uzamsal aktivasyon haritası üretilir.
- 🔴 Kırmızı → Yüksek aktivasyon (model bu bölgeye odaklandı)
- 🔵 Mavi → Düşük aktivasyon

---

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu klonlayın
```bash
git clone https://github.com/kullanici-adi/grape-leaf-classification.git
cd grape-leaf-classification
```

### 2. Bağımlılıkları kurun
```bash
pip install "numpy<2"
pip install tensorflow scikit-learn opencv-python scikit-image matplotlib seaborn pandas lime jupyter
```

> `numpy<2` zorunludur — NumPy 2.x OpenCV ile uyumsuzluk yaratmaktadır.

### 3. Veri setini indirin
[Kaggle linki](https://www.kaggle.com/datasets/yusufmurtaza01/grape-leaf-diseases?resource=download) üzerinden indirin ve `grape/` klasörünü proje dizinine koyun.

### 4. Notebook'u başlatın
```bash
python -m jupyter notebook grape_leaf_analysis.ipynb
```

### 5. Tüm hücreleri çalıştırın
```
Kernel → Restart & Run All
```

---

## 📦 Gereksinimler

```
tensorflow>=2.10
scikit-learn
opencv-python
scikit-image
matplotlib
seaborn
pandas
numpy<2
lime
jupyter
```

---

## 📓 Notebook Bölümleri

| # | Bölüm | İçerik |
|---|-------|--------|
| 1 | Kütüphane Yükleme | Import, seed sabitleme, GPU kontrolü |
| 2 | Veri Yükleme | YOLO format okuma, CLASS_MAP konfigürasyonu |
| 3 | EDA | Sınıf dağılımı, örnek görüntüler, kanal histogramları |
| 4 | HOG Özellik Çıkarımı | Görselleştirme + tüm veri seti için çıkarım |
| 5 | Train/Test Split | %75/%25 stratified, scaler, PCA |
| 6 | KNN | CV ile k seçimi, eğitim, değerlendirme |
| 7 | SVM | Kernel karşılaştırması, RBF final model |
| 8 | VGG16 | 2 fazlı eğitim, augmentation, eğitim grafikleri |
| 9 | Confusion Matrix | 3 model yan yana |
| 10 | Model Karşılaştırma | Metrik tablosu + bar chart |
| 11 | Genişletilmiş Metrikler | ROC, PR eğrileri, Radar chart, MCC |
| 12 | Hata Analizi | Yanlış tahminler, güven dağılımı, normalize CM |
| 13 | XAI | LIME (SVM) + Grad-CAM (VGG16) |
| 14 | Nihai Karşılaştırma | Final tablo, en iyi model |

---

## ⚙️ Önemli Notlar

- **`CLASS_MAP`** — `data.yaml` dosyasındaki class sırasıyla birebir eşleşmelidir. Yanlış eşleşme tüm etiketlerin karışmasına neden olur.
- **Bellek** — PCA `n_components=100` olarak ayarlanmıştır. Bellek hatası alınırsa bu değer düşürülebilir.
- **VGG16 süresi** — GPU olmadan eğitim uzun sürebilir. `EarlyStopping` erken sonlandırabilir; bu normaldir.
- **LIME** — İlk çalıştırmada otomatik kurulur.

---

## 🛠️ Kullanılan Teknolojiler

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=flat-square)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

---

## 📄 Lisans

Bu proje [MIT Lisansı](LICENSE) kapsamındadır.

---

<div align="center">

**Dataset:** [Grape Leaf Diseases — Kaggle](https://www.kaggle.com/datasets/yusufmurtaza01/grape-leaf-diseases?resource=download)

</div>
