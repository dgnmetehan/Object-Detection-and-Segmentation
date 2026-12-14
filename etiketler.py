"""Ders sırasında kullanılacak sınıf sözlüğü ve model kapsamı."""
from collections import Counter

import pandas as pd

# Sıra, kullanılan YOLO modellerindeki 0 tabanlı COCO sınıf kimlikleridir.
COCO = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair drier', 'toothbrush',
)
COCO_TR = (
    'kişi', 'bisiklet', 'araba', 'motosiklet', 'uçak', 'otobüs', 'tren', 'kamyon', 'tekne', 'trafik ışığı',
    'yangın musluğu', 'dur levhası', 'parkmetre', 'bank', 'kuş', 'kedi', 'köpek', 'at', 'koyun', 'inek',
    'fil', 'ayı', 'zebra', 'zürafa', 'sırt çantası', 'şemsiye', 'el çantası', 'kravat', 'bavul', 'frizbi',
    'kayak', 'snowboard', 'top', 'uçurtma', 'beyzbol sopası', 'beyzbol eldiveni', 'kaykay', 'sörf tahtası',
    'tenis raketi', 'şişe', 'şarap kadehi', 'fincan', 'çatal', 'bıçak', 'kaşık', 'kâse', 'muz', 'elma',
    'sandviç', 'portakal', 'brokoli', 'havuç', 'sosisli sandviç', 'pizza', 'donut', 'pasta', 'sandalye',
    'kanepe', 'saksı bitkisi', 'yatak', 'yemek masası', 'tuvalet', 'televizyon', 'dizüstü bilgisayar',
    'fare', 'kumanda', 'klavye', 'cep telefonu', 'mikrodalga fırın', 'fırın', 'ekmek kızartma makinesi',
    'lavabo', 'buzdolabı', 'kitap', 'saat', 'vazo', 'makas', 'oyuncak ayı', 'saç kurutma makinesi', 'diş fırçası',
)
VOC_NAMES = ['__background__', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
             'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike',
             'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']
COCO_TO_VOC = {0:15, 1:2, 2:7, 3:14, 4:1, 5:6, 6:19, 8:4, 14:3, 15:8,
               16:12, 17:13, 18:17, 19:10, 39:5, 56:9, 57:18, 58:16, 60:11, 62:20}
VOC_TR = ['arka plan'] + [COCO_TR[i] for i in sorted(COCO_TO_VOC, key=COCO_TO_VOC.get)]


def counts_text(classes):
    return ', '.join(f'{n} {COCO_TR[i]}' for i, n in Counter(classes).most_common())


def scope(st, task):
    """Sahnedeki etiketlerle modelin üretebileceği sınıfları ayrı göster."""
    reference = st.session_state.get('example_classes', ())
    missing = sorted(set(reference) - COCO_TO_VOC.keys())
    if task in ('semantic', 'compare'):
        if missing and task == 'compare':
            st.caption('Bir sınıf eğitim etiketlerinde yoksa model o nesneyi atlayabilir '
                       'veya bildiği başka bir sınıfa atayabilir. Eşik ayarları yeni bir sınıf öğretmez.')
        elif missing:
            names = ', '.join(COCO_TR[i] for i in missing)
            st.markdown(f'**Bu fotoğraftaki kapsam farkı**  ·  {names} için COCO’da etiket var. '
                        'DeepLabv3 bu piksellere yalnızca başka bir VOC sınıfı veya arka plan atayabilir.')
        else:
            st.markdown('**Kapsamı sınayın.** Şemsiyeli kişi örneğini seçin. YOLO’nun sınıfları arasında '
                        'şemsiye var. Bu DeepLabv3 modelinde yol, gökyüzü ve şemsiye için ayrı etiket yok.')
    elif task == 'instance':
        st.markdown('**Maskesiz bölgeler** yol veya gökyüzü gibi alanları da kapsayabilir. '
                    'YOLO yalnızca tanıdığı nesnelere maske verir. İnce kenarları kaçırabilir.')
    else:
        st.markdown('**Modelin sınırı**  ·  COCO’da inek ve at var, geyik yok. '
                    'Eşiği düşürseniz de model bir geyiği atlayabilir veya başka bir sınıfa atayabilir.')

    with st.expander('Hangi etiketler var?  ·  COCO ve PASCAL VOC'):
        st.write('Buradaki YOLO modelleri COCO 2017’nin 80 nesne sınıfını kullanır. '
                 'Tespit modelleri kutu, segmentasyon modelleri her nesne için ayrıca maske üretir. '
                 'DeepLabv3 MobileNetV3-Large, COCO’nun bir alt kümesinde PASCAL VOC etiketleriyle eğitildi. '
                 'Her piksel için 20 nesne sınıfından birini ya da arka planı (0) seçer.')
        st.markdown('**Aynı sınıfın numarası değişebilir.** Kişi YOLO’da 0, VOC’de 15’tir. '
                    'Tablodaki çizgi, bu DeepLabv3 modelinde o etiketin bulunmadığını gösterir.')
        rows = []
        for i, name in enumerate(COCO):
            v = COCO_TO_VOC.get(i)
            rows.append({'Türkçe': COCO_TR[i], 'YOLO / COCO': f'{i} · {name}',
                         'DeepLab / VOC': f'{v} · {VOC_NAMES[v]}' if v else '—'})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=315)
        st.caption('Numaralar modellerin çıktı sırasını gösterir. COCO8-seg’in 8 fotoğrafı '
                   '(4 eğitim, 4 doğrulama) veri akışını denemeye yarar. Bu küçük küme genel başarıyı ölçmez.')
        st.markdown('[YOLO11](https://docs.ultralytics.com/models/yolo11/) · '
                    '[YOLO12](https://docs.ultralytics.com/models/yolo12/) · '
                    '[YOLO26](https://docs.ultralytics.com/models/yolo26/) · '
                    '[COCO8-seg](https://docs.ultralytics.com/datasets/segment/coco8-seg/) · '
                    '[DeepLabv3 ağırlıkları](https://docs.pytorch.org/vision/stable/models/generated/'
                    'torchvision.models.segmentation.deeplabv3_mobilenet_v3_large.html)')
