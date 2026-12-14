# YZM521 · Nesne Tespiti ve Segmentasyon

İstanbul Medeniyet Üniversitesi · Makine Öğrenmesi ve Bilgisayar Görmesi

**Nesne Tespiti ve Segmentasyon** sunumunun sonunda aynı fotoğraf üzerinde kutu, piksel sınıfı ve nesne maskesini karşılaştırın. Uygulama yerel olarak Streamlit ile çalışır. Notebook veya Colab açmanız gerekmez.

## 1 · Kurulum ve açılış (Windows)

1. Projeyi `C:\YZM521-ML-Lab` gibi yazılabilir bir klasöre çıkarın. `.streamlit`, `assets` ve `weights` klasörlerini koruyun.
2. [Python 3.11 veya 3.12’nin 64 bit sürümünü](https://www.python.org/downloads/) kurun. Windows kurulumunda Python Launcher ve PATH seçeneklerini etkinleştirin.
3. İlk kurulum için internet bağlantısı varken **`kurulum.bat`** dosyasına çift tıklayın. Betik sanal ortamı ve bağımlılıkları kurar, eksik model ve veri dosyalarını indirir, ardından kontrolleri çalıştırır.
4. **`baslat.bat`** dosyasına çift tıklayın. Tarayıcı otomatik açılmazsa [yerel uygulamayı](http://127.0.0.1:8501) açın. Sunucuyu kapatmak için terminalde Ctrl+C tuşlarına basın.

Uygulama koyu temada, ortalanmış düzende **Nesne Tespiti → E3** ile açılır. Sol menüde **Nesne Tespiti**, **Segmentasyon** ve **Karşılaştırma** bulunur. İlk iki bölümde **Deney** listesinden başka bir çalışma seçebilirsiniz. Segmentasyon M5 ile açılır.

- **Ortak görsel** listesinde *Otobüs ve yayalar* ile COCO8-seg doğrulama kümesinden *Şemsiyeli kişi*, *Köpek*, *Atlar ve kalabalık* ve *Filler ve insanlar* örnekleri bulunur. **Kendi görselimi yükle** ile JPG, PNG veya WebP fotoğrafı seçebilirsiniz.
- **E3, E4, M5, M6 ve Karşılaştırma** ekranları görseli veya tahmin ayarlarını değiştirdiğinizde otomatik güncellenir. Uygulama aynı girdiler için önbellekteki sonucu kullanır. Maske opaklığı yalnızca görünümü değiştirir.
- **E1, E2 ve E5** sayısal örnekler, **M4** sentetik şekiller kullanır. **M7**’deki etiketli deney için fotoğrafı ve referans maskesini deney içinde seçip **DeepLabv3 tahminini referansla karşılaştır** düğmesine basın.
- **Varsayılan ayarlara dön** açık bölüm ve deneyi korur. Deneyin ayarlarını sıfırlar, ortak görseli *Otobüs ve yayalar* ve donanımı *Otomatik* yapar. Yüklenen dosyaları ve önceki hesapları oturumdan temizler.
- **Donanım ve dosyalar** bölümünde etkin cihazı ve eksik dosyaları kontrol edebilirsiniz. **Sonuçları yenile** önbellekteki sonuçları temizler.

### YOLO sürümlerini karşılaştırma

**Karşılaştırma** bölümünde ortak görsel olarak *Atlar ve kalabalık* örneğini seçin. **YOLO · Tespit** görünümünde üç modelin kutularını, **YOLO · Segmentasyon** görünümünde iki modelin maskelerini yan yana inceleyin. Güven eşiğini 0,25’ten 0,50’ye yükseltip kaç tahminin referansla eşleştiğine bakın. Tabloyu CSV, her görseli PNG olarak indirebilirsiniz.

| Görünüm | Kullanılan modeller |
|---|---|
| YOLO · Tespit | YOLO11n, YOLO12n, YOLO26n |
| YOLO · Segmentasyon | YOLO11n-seg, YOLO26n-seg |
| Dört yöntem | Seçtiğiniz YOLO tespit ve segmentasyon modelleri, Otsu ve DeepLabv3 |

**Dört yöntem** ekranında iki YOLO modelini sol menüdeki **Karşılaştırma ayarları** bölümünden bağımsız olarak seçebilirsiniz. Tek bir modeli ayrıntılı incelemek için E3, E4 veya M6’yı açın. Bu deneyler ders örnekleriyle uyumlu olması için YOLO11n ailesiyle başlar.

Modeller aynı cihazı, görseli, güven ve NMS IoU eşiklerini kullanır. Girdi boyutu ayarı `imgsz=640` değerindedir. [YOLO26](https://docs.ultralytics.com/models/yolo26/) için de NMS açıktır. [YOLO12](https://docs.ultralytics.com/models/yolo12/) için Ultralytics yalnızca hazır tespit ağırlıkları yayımladı. Önceki kurulumdan geçiyorsanız açık sunucuyu kapatıp `kurulum.bat` ile paketleri ve ağırlıkları güncelleyin.

COCO8-seg görsellerinde **Eşleşen** sütunu, aynı sınıfta IoU değeri en az 0,50 olan eşleşmeleri sayar. Tahminler yüksek güvenden düşüğe sıralanır. Her tahmin, henüz eşleşmemiş referanslar arasından en yüksek IoU değerine sahip olanı alır. Tespitte referans kutuyu poligonun uç koordinatlarından elde ederiz. Segmentasyonda doğrudan maske piksellerini karşılaştırırız. **Alan (%)** en az bir maskenin kapladığı görüntü yüzdesidir. **Çıkarım (ms)** Ultralytics’in son ileri geçiş için bildirdiği süredir. Bu küçük denemeden genel başarı veya hız sıralaması çıkarılamaz.

### Deney notebook’u

[YZM521_Deneyler.ipynb](YZM521_Deneyler.ipynb) dosyasında E1–E5, M1–M7, dört yöntemin karşılaştırması ve YOLO sürümlerinin aynı görseldeki sonuçları yer alır. Kaydedilmiş çıktıları dosyayı açarak inceleyebilirsiniz. Deneyleri yeniden çalıştırmak için notebook’u proje klasöründe tutun ve Jupyter veya VS Code’da projenin `.venv` Python çekirdeğini seçin. Yeni bir ortamda çekirdek eksikse `.\.venv\Scripts\python.exe -m pip install ipykernel` komutuyla kurabilirsiniz.

İlk hücre ortak işlevleri ve görüntüyü hazırlar. Ardından istediğiniz deneyin hücrelerini sırayla çalıştırın. Eşik, adım, opaklık gibi değerleri ilgili hücrede değiştirebilirsiniz. Notebook, uygulamayla aynı Python dosyalarını, `assets/` ve `weights/` klasörlerini kullanır. Streamlit sunucusunu başlatmanız gerekmez.

### Sunumdan önce

Proje klasöründe PowerShell açıp `.\.venv\Scripts\python.exe app.py --smoke` komutunu çalıştırın. Ardından tarayıcıda üç bölümü de açın. İlk tahmin, modelin belleğe yüklenmesi nedeniyle daha uzun sürebilir. Kurulum tamamlandığında indirilmiş modellerle çevrimdışı çalışabilirsiniz.

Uygulama CUDA desteğini küçük bir işlemle kontrol eder ve uygun bir GPU bulamazsa CPU kullanır. CUDA paketi birkaç GB yer kaplayabilir. Kurulum için Windows Komut İstemi’nde CPU seçmek isterseniz `set CVLAB_CPU=1`, CUDA seçmek isterseniz `set CVLAB_CUDA=1` yazıp ardından `kurulum.bat` çalıştırın.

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

| Komut | İşlevi |
|---|---|
| `python app.py --prepare` | Eksik YOLO ve DeepLabv3 ağırlıklarını `weights/` altına, COCO8-seg arşivini `assets/etiketli_ornek/` altına indirir. |
| `python app.py --check` | Matematik, görüntü işleme, etiket dönüşümü ve paketli U-Net kontrollerini çevrimdışı çalıştırır. Model ve veri dosyalarının durumunu listeler. |
| `python app.py --smoke` | Beş YOLO modelinin tahminlerini, NMS etkisini, maske boyutlarını ve dört etiketli örnekte DeepLabv3 piksel metriklerini kontrol eder. Model dosyalarını ve veri arşivini gerektirir. |

## 2 · Dört dakikalık kapanış örneği

| Süre | Ekran | Sınıfta gösterilecek nokta |
|---|---|---|
| 0–1 dk | E3 ve E4 | Otobüs fotoğrafında bir yayanın kutusunu, sınıfını ve güven skorunu gösterin. NMS IoU eşiğini 0,70’te tutup güven eşiğini 0,25’ten 0,90’a yükseltin. Hangi kutular kayboldu? |
| 1–2 dk | M5 ve M6 | Aynı fotoğraftaki yayalara bakın. DeepLabv3 hepsine aynı sınıf rengini verir. YOLO11n-seg tespit ettiği her yaya için ayrı bir maske üretir. |
| 2–3 dk | Karşılaştırma → Dört yöntem | Şemsiyeli kişi örneğini açın. Şemsiyeyi hangi model kendi adıyla etiketleyebilir? **Hangi etiketler var?** tablosundan iki modelin sınıflarını kontrol edin. |
| 3–4 dk | M7 | Yatay kaymayı 4’ten 8’e çıkarın. Ortak piksel sayısı azalırken IoU ve Dice değerlerinin nasıl değiştiğini gösterin. |

Süre kısaysa ilk üç adımı uygulayın. Fazladan bir dakikanız varsa M7’de etiketli bir görüntü seçip ortalamaya arka planı eklemenin mIoU’ya etkisini gösterin.

## 3 · Deneyler ve sunumdaki karşılıkları

Slayt numaraları 70 slaytlık **Nesne Tespiti ve Segmentasyon** sunumuna aittir.

| Deney | Slaytlar | Ne gözlemliyoruz? |
|---|---|---|
| E1 · Kutu ve IoU | 7, 9 | Köşe, merkez ve normalize YOLO koordinatlarını karşılaştırın. Tahmini kaydırıp IoU’nun 0,50 sınırını geçtiği konumu bulun. |
| E2 · NMS | 28 | IoU eşiğini 1,00’dan 0,50’ye indirin. Farklı sınıftan bir kutu ekleyip sınıf bazlı elemenin etkisini izleyin. |
| E3 · YOLO | 6, 20–21 | Aynı nesneye ait sınıf, güven skoru ve kutu koordinatlarını okuyun. |
| E4 · Eşik karşılaştırması | 28–29 | Güven deneyinde NMS IoU 0,70’te kalır. NMS deneyinde güven 0,05’te kalır. Soldaki NMS IoU 1,00 iken örtüşme nedeniyle hiçbir kutu elenmez. Sağdaki eşiği 0,50’ye indirip kutu sayısını karşılaştırın. |
| E5 · Kesinlik, duyarlılık ve AP | 29–30 | Beş gerçek nesne ve sekiz tahminde güven eşiğini değiştirin. AP@0,5 yaklaşık 0,683 kalır. C tahminini doğru sayınca eğri ve AP değişir. |
| M1 · Klasik yöntemler | 42 | Otsu’yu kapatıp parlaklık eşiğini yükseltin. K-means ile renkleri gruplamanın neden nesne sınıfı vermediğini tartışın. |
| M2 · Kayan pencere ve havuzlama | 43–46 | Adımı küçültünce taranan konum sayısının artışını, havuzlama alanı büyüyünce ayrıntı kaybını inceleyin. |
| M3 · Büyütme | 48–51 | En yakın komşu ve bilineer ara değerlemeyi karşılaştırın. Transpoze evrişimde [2, 3] girdisi, [1, 2, 1] çekirdeği, adım 2 ve sıfır dolgu ile [2, 4, 5, 6, 3] elde edilir. |
| M4 · U-Net | 52–54, 58–60 | Kaydedilmiş eğitim eğrilerini ve doğrulama örneğini inceleyin. Olasılık eşiğini değiştirerek ön plan maskesini ve Dice skorunu izleyin. |
| M5 · DeepLabv3 | 36–37, 41, 55–57 | Her pikselin en yüksek skorlu sınıfını, sınıf renklerini ve arka planı inceleyin. |
| M6 · YOLO-seg | 38, 65–66 | Aynı sınıftaki nesnelerin ayrı kimliklerini gösterin. İki tahmin için kutu ve maske IoU değerlerini karşılaştırın. |
| M7 · IoU, Dice ve mIoU | 61–62 | Kayma 4 pikselken TP = 60, FP = 20, FN = 40, IoU = 0,50 ve Dice ≈ 0,667. Ardından gerçek etiketli örnekte arka planın ortalamaya etkisini gösterin. |
| Karşılaştırma | 3, 36, 42, 67 | YOLO sürümlerinin kutularını ve maskelerini inceleyin. **Dört yöntem** ile YOLO çıktılarını Otsu ikili maskesi ve DeepLabv3 sınıf haritasıyla karşılaştırın. |

## 4 · Modeller, etiketler ve ölçüm sınırları

**YOLO modelleri** COCO’nun 80 nesne sınıfını kullanır. Şemsiye bu listede yer alır, geyik yer almaz. Eşiği düşürmek yeni bir sınıf öğretmez. Her iki segmentasyon modeli de `retina_masks=True` ile maskeleri çalışma görüntüsünün boyutuna hizalar. Örtüşen piksellerde görselleştirme en yüksek güvenli maskeye öncelik verir. İki tahminin IoU değeri aralarındaki örtüşmeyi ölçer. Başarı ölçümü için referans etiket gerekir.

**DeepLabv3 MobileNetV3-Large** COCO’nun bir alt kümesinde PASCAL VOC etiketleriyle eğitilmiştir. `DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT` ağırlıklarında 20 nesne sınıfı ve arka plan vardır. Kişi sınıfının kimliği YOLO’da 0, VOC’de 15’tir. Şemsiye, yol ve gökyüzü için ayrı çıktı kanalı yoktur. Uygulama sınıf skorlarını bilineer ara değerlemeyle görüntü boyutuna getirir. Ardından `argmax` her pikselde en yüksek skorlu sınıfı seçer.

**Görüntüler ve etiketler.** `bus.jpg` 1080 × 810 piksel boyutundadır (yükseklik × genişlik). Paket bu fotoğrafın referans maskesini içermez. Ortak görsel olarak yüklediğiniz fotoğraflarda uzun kenar 1600 pikseli geçiyorsa uygulama en ve boy oranını koruyarak görüntüyü küçültür. `assets/kayitli_*.png` dosyalarında ders notebook’undaki önceki sonuçlar bulunur. Bunlar güncel ayarlarla değişmez. [COCO8-seg arşivi](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip) dört eğitim ve dört doğrulama fotoğrafı içerir. Bu küçük küme veri akışını denemek için kullanılır. Örnekler modelin ön eğitiminde yer almış olabilir.

**M7’de referans maske.** Uygulama COCO poligonlarını 20 ortak VOC sınıfına dönüştürür. Poligon dışındaki pikseller arka plan olur. VOC dışında kalan nesneler ve farklı sınıfların çakıştığı pikseller ölçümden çıkarılır (255). Kendi örneğiniz için aynı boyutta RGB fotoğraf ve sınıf indeksli PNG maske yükleyin. P veya L modundaki maskede 0 arka planı, 1–20 nesne sınıflarını, 255 ölçüm dışı alanları gösterir. mIoU ve ortalama Dice hesabına referansta veya tahminde bulunan sınıflar katılır. Arka planı ortalamadan çıkarabilirsiniz. Piksel doğruluğu tüm geçerli pikselleri kullanır.

**Yorumlama.** Tek bir fotoğrafın puanları ve bilgisayarınızdaki tek çalışmanın süresi modelin genel performansını göstermez. Özellikle birden fazla kişinin aynı renkte görünmesi anlamsal segmentasyonun görev tanımından kaynaklanır. Kişileri saymak için nesne kutuları veya ayrı maskeler gerekir.

**Paketli U-Net.** `weights/unet_demo.pt` içindeki küçük ağ iki havuzlama katmanı ve atlamalı bağlantılar kullanır. Eğitimde 192, doğrulamada 48 farklı 64 × 64 sentetik şekil kullanılmıştır. Ağ, 16 örneklik gruplarla 12 tur eğitilmiştir. Kayıp fonksiyonu BCE ile Soft Dice toplamıdır. Adam eniyileyicisinin öğrenme oranı 0,003’tür. Son turdaki ortalama doğrulama Dice skoru 0,5 eşiğinde yaklaşık 0,9877’dir. `--check` bu değeri yeniden hesaplar. Skor yalnızca sentetik şekillere aittir.

M4 kayıtlı ağırlıkları kullanır. İsteğe bağlı yeni bir sentetik eğitim için sunum dışında PowerShell’de şu komutu çalıştırabilirsiniz. Komut `weights/unet_local.pt` dosyasını oluşturur veya üzerine yazar. Paketli ağırlık korunur.

```powershell
.\.venv\Scripts\python.exe -c "import unet; unet.train_unet(save_path=unet.LOCAL)"
```

## 5 · Proje dosyaları

| Dosya | Görevi |
|---|---|
| `kurulum.bat`, `baslat.bat` | Windows kurulumu ve başlatma |
| `app.py` | Bölüm seçimi, donanım, ortak görüntü ve kontroller |
| `tespit.py`, `segmentasyon.py` | Deneyler ve ayarların etkileri |
| `ortak.py` | Model yükleme, görüntü işleme ve karşılaştırma |
| `yolo_olcum.py` | COCO8-seg referanslarıyla kutu ve maske eşleştirme |
| `etiketler.py` | Türkçe sınıf adları, COCO ve VOC eşleştirmesi |
| `YZM521_Deneyler.ipynb` | Çalıştırılabilir deneyler ve kaydedilmiş sonuçlar |
| `unet.py` | U-Net, sentetik veri üretimi, kayıp ve eğitim |
| `.streamlit/config.toml`, `sunum.css` | Koyu tema ve sunum düzeni |
| `assets/`, `weights/` | Örnekler, kayıtlı sonuçlar, etiketler ve model ağırlıkları |
| `requirements.txt` | Sabitlenmiş paket sürümleri |

Deneylerdeki kod bölümleri kullanılan işlevleri gösterir. Bazı örnekler uygulama içinde tanımlanan değişkenlere başvurur. Görselleri PNG olarak, desteklenen sonuç tablolarını CSV olarak kaydedebilirsiniz.

## 6 · Kaynaklar

- YZM521, *Nesne Tespiti ve Segmentasyon*, Erdi Karaboğa ve Metehan Doğan. Ortak ders notebook’u, §1–6.
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/), [segmentasyon](https://docs.ultralytics.com/tasks/segment/), [tahmin parametreleri](https://docs.ultralytics.com/modes/predict/), [COCO8-seg](https://docs.ultralytics.com/datasets/segment/coco8-seg/). `bus.jpg`, ders sunumunda da kullanılan Ultralytics örneğidir. Dağıtımdan önce Ultralytics (AGPL-3.0 veya Enterprise) ve veri lisanslarının koşullarını kontrol edin.
- [Torchvision DeepLabv3 MobileNetV3](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html), [Torchvision ops](https://docs.pytorch.org/vision/stable/ops.html), [PyTorch interpolate](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.interpolate.html), [ConvTranspose2d](https://docs.pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html).
- Long, Shelhamer, Darrell, FCN (2015) · https://arxiv.org/abs/1411.4038
- Ronneberger, Fischer, Brox, U-Net (2015) · https://arxiv.org/abs/1505.04597
- Chen vd., DeepLabv3 (2017) · https://arxiv.org/abs/1706.05587
- Stanford CS231n Lecture 9 (2022) · https://cs231n.stanford.edu/slides/2022/lecture_9_jiajun.pdf



