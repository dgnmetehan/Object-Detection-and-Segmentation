# YZM521 · Nesne Tespiti ve Segmentasyon

İstanbul Medeniyet Üniversitesi · Makine Öğrenmesi ve Bilgisayar Görmesi

Erdi Karaboğa-Metehan Doğan
## 1 · Kurulum ve açılış (Windows)

1. Projeyi `C:\YZM521-ML-Lab` gibi yazılabilir bir klasöre çıkarın. `.streamlit`, `assets` ve `weights` klasörlerini koruyun.
2. [Python 3.11 veya 3.12’nin 64 bit sürümünü](https://www.python.org/downloads/) kurun. Windows kurulumunda Python Launcher ve PATH seçeneklerini etkinleştirin.
3. İlk kurulum için internet bağlantısı varken **`kurulum.bat`** dosyasına çift tıklayın. Betik sanal ortamı ve bağımlılıkları kurar, eksik model ve veri dosyalarını indirir, ardından kontrolleri çalıştırır.
4. **`baslat.bat`** dosyasına çift tıklayın. Tarayıcı otomatik açılmazsa [yerel uygulamayı](http://127.0.0.1:8501) açın. Sunucuyu kapatmak için terminalde Ctrl+C tuşlarına basın.

Uygulama koyu temada, ortalanmış düzende **Nesne Tespiti → E3** ile açılır. Sol menüde **Nesne Tespiti**, **Segmentasyon** ve **Karşılaştırma** bulunur. İlk iki bölümde **Deney** listesinden başka bir çalışma seçebilirsiniz. Segmentasyon M5 ile açılır.

- **Ortak görsel** listesinde _Otobüs ve yayalar_ ile COCO8-seg doğrulama kümesinden _Şemsiyeli kişi_, _Köpek_, _Atlar ve kalabalık_ ve _Filler ve insanlar_ örnekleri bulunur. **Kendi görselimi yükle** ile JPG, PNG veya WebP fotoğrafı seçebilirsiniz.
- **E3, E4, M5, M6 ve Karşılaştırma** ekranları görseli veya tahmin ayarlarını değiştirdiğinizde otomatik güncellenir. Uygulama aynı girdiler için önbellekteki sonucu kullanır. Maske opaklığı yalnızca görünümü değiştirir.
- **E1, E2 ve E5** sayısal örnekler, **M4** sentetik şekiller kullanır. **M7**’deki etiketli deney için fotoğrafı ve referans maskesini deney içinde seçip **DeepLabv3 tahminini referansla karşılaştır** düğmesine basın.
- **Varsayılan ayarlara dön** açık bölüm ve deneyi korur. Deneyin ayarlarını sıfırlar, ortak görseli _Otobüs ve yayalar_ ve donanımı _Otomatik_ yapar. Yüklenen dosyaları ve önceki hesapları oturumdan temizler.
- **Donanım ve dosyalar** bölümünde etkin cihazı ve eksik dosyaları kontrol edebilirsiniz. **Sonuçları yenile** önbellekteki sonuçları temizler.

### VS Code veya PowerShell ile elle kurulum

Proje klasöründe aşağıdaki komutları kullanın. Python 3.12 yüklüyse ilk satırda `py -3.12` yazın.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# CPU için
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
# NVIDIA GPU için yukarıdaki CPU komutu yerine
# .\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe app.py --prepare
.\.venv\Scripts\python.exe app.py --check
.\.venv\Scripts\python.exe app.py --smoke
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Linux ve macOS’ta `python3.11 -m venv .venv` ile ortamı oluşturup `source .venv/bin/activate` ile etkinleştirin. [PyTorch kurulum seçeneklerinden](https://pytorch.org/get-started/previous-versions/) sisteminize uygun torch 2.7.1 ve torchvision 0.22.1 sürümlerini seçin. Kalan komutlarda `.\.venv\Scripts\python.exe` yerine `python` kullanın.

| Komut                     | İşlevi                                                                                                                                                                               |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `python app.py --prepare` | Eksik YOLO ve DeepLabv3 ağırlıklarını `weights/` altına, COCO8-seg arşivini `assets/etiketli_ornek/` altına indirir.                                                                 |
| `python app.py --check`   | Matematik, görüntü işleme, etiket dönüşümü ve paketli U-Net kontrollerini çevrimdışı çalıştırır. Model ve veri dosyalarının durumunu listeler.                                       |
| `python app.py --smoke`   | Beş YOLO modelinin tahminlerini, NMS etkisini, maske boyutlarını ve dört etiketli örnekte DeepLabv3 piksel metriklerini kontrol eder. Model dosyalarını ve veri arşivini gerektirir. |

## 2 · Proje dosyaları

| Dosya                                 | Görevi                                                     |
| ------------------------------------- | ---------------------------------------------------------- |
| `kurulum.bat`, `baslat.bat`           | Windows kurulumu ve başlatma                               |
| `app.py`                              | Bölüm seçimi, donanım, ortak görüntü ve kontroller         |
| `tespit.py`, `segmentasyon.py`        | Deneyler ve ayarların etkileri                             |
| `ortak.py`                            | Model yükleme, görüntü işleme ve karşılaştırma             |
| `yolo_olcum.py`                       | COCO8-seg referanslarıyla kutu ve maske eşleştirme         |
| `etiketler.py`                        | Türkçe sınıf adları, COCO ve VOC eşleştirmesi              |
| `YZM521_Deneyler.ipynb`               | Çalıştırılabilir deneyler ve kaydedilmiş sonuçlar          |
| `unet.py`                             | U-Net, sentetik veri üretimi, kayıp ve eğitim              |
| `.streamlit/config.toml`, `sunum.css` | Koyu tema ve sunum düzeni                                  |
| `assets/`, `weights/`                 | Örnekler, kayıtlı sonuçlar, etiketler ve model ağırlıkları |
| `requirements.txt`                    | Sabitlenmiş paket sürümleri                                |

Deneylerdeki kod bölümleri kullanılan işlevleri gösterir. Bazı örnekler uygulama içinde tanımlanan değişkenlere başvurur. Görselleri PNG olarak, desteklenen sonuç tablolarını CSV olarak kaydedebilirsiniz.
