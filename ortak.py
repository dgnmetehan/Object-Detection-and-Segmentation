"""Ortak görüntü, model yükleme, çıkarım ve görselleştirme; kapanış ekranı."""
from pathlib import Path
from functools import lru_cache
from io import BytesIO
import hashlib
import logging
import time
import urllib.request
import zipfile
import colorsys
import numpy as np
import cv2
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
import pandas as pd
from etiketler import COCO, COCO_TR, COCO_TO_VOC, VOC_NAMES, VOC_TR, counts_text, scope

ROOT = Path(__file__).resolve().parent
(ROOT / 'logs').mkdir(exist_ok=True)
logging.basicConfig(filename=ROOT / 'logs' / 'app-errors.log', level=logging.ERROR,
                    format='%(asctime)s %(levelname)s %(message)s', encoding='utf-8')
ASSETS = ROOT / 'assets'
WEIGHTS = ROOT / 'weights'
DATA = ASSETS / 'etiketli_ornek' / 'coco8-seg.zip'
DATA_URL = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip'
# Ultralytics, YOLO12 için yalnızca tespit ağırlıkları yayımladı.
YOLO_FILES = {
    'detect': {'YOLO11n': 'yolo11n.pt', 'YOLO12n': 'yolo12n.pt', 'YOLO26n': 'yolo26n.pt'},
    'segment': {'YOLO11n': 'yolo11n-seg.pt', 'YOLO26n': 'yolo26n-seg.pt'},
}
YOLO_NAMES = tuple(name for files in YOLO_FILES.values() for name in files.values())
# PASCAL ile COCO ad farkları; ortak sınıfların renkleri aynı.
ALIASES = {'airplane':'aeroplane', 'motorcycle':'motorbike', 'dining table':'diningtable',
           'potted plant':'pottedplant', 'couch':'sofa', 'tv':'tvmonitor'}
TEAL, ORANGE, NAVY, PURPLE = '#52DEC8', '#FFA964', '#102039', '#BD9AFF'


def configure_plots():
    import matplotlib as mpl
    mpl.rcParams.update({
        'figure.facecolor': 'black', 'savefig.facecolor': 'black',
        'axes.facecolor': 'black', 'axes.edgecolor': '#A5B5CC',
        'text.color': 'white', 'axes.labelcolor': 'white',
        'xtick.color': 'white', 'ytick.color': 'white',
        'grid.color': '#C9D9F2', 'legend.facecolor': 'black',
        'legend.edgecolor': '#71849A', 'font.size': 11,
    })


@lru_cache(maxsize=1)
def auto_device():
    if torch.cuda.is_available():
        try:
            x = torch.ones(1, device='cuda:0')
            _ = (x+1).item()
            return 'cuda:0'
        except Exception:
            logging.exception('CUDA probe failed; falling back to CPU')
            pass
    return 'cpu'


def configure_threads():
    torch.set_num_threads(min(4, torch.get_num_threads()))


def read_rgb(source):
    with Image.open(source) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB')).copy()
    if rgb.shape[0] * rgb.shape[1] > 6_000_000:
        raise ValueError('Bellek güvenliği için en fazla 6 milyon piksel içeren bir görüntü seçin.')
    return rgb


def read_index_mask(source):
    # Paletli PNG'nin renklerini değil gerçek sınıf indekslerini okuruz.
    with Image.open(source) as im:
        if im.mode not in ('P', 'L', 'I', 'I;16'):
            raise ValueError('GT, renkli RGB değil; VOC sınıf indeksli P/L PNG olmalı.')
        mask = np.asarray(im).copy()
    if mask.ndim != 2 or not np.isin(mask, [*range(21), 255]).all():
        raise ValueError('Geçerli etiketler 0–20 ve void=255 olmalı.')
    return mask.astype(np.uint8)


def png_bytes(array):
    a = np.asarray(array)
    if a.dtype == bool:
        a = a.astype(np.uint8)*255
    a = a.astype(np.uint8)
    b = BytesIO()
    Image.fromarray(a).save(b, format='PNG')
    return b.getvalue()


def color_for(name):
    name = ALIASES.get(str(name), str(name))
    if name == 'bus': return (26, 223, 191)
    if name == 'person': return (255, 146, 58)
    if name == 'umbrella': return (47, 196, 255)
    if name == '__background__': return (25, 30, 40)
    h = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) / 0xffffffff
    return tuple(round(x*255) for x in colorsys.hsv_to_rgb(h, .67, .9))


def instance_color(i):
    return tuple(round(x*255) for x in colorsys.hsv_to_rgb((.12+i*.61803398875)%1, .72, .93))


def voc_colorize(mask):
    palette = np.zeros((256,3), dtype=np.uint8)
    for i, name in enumerate(VOC_NAMES): palette[i] = color_for(name)
    palette[255] = (145, 148, 154)
    return palette[np.asarray(mask, dtype=np.uint8)]


def overlay(rgb, colored, valid, alpha=.48):
    out = rgb.copy()
    valid = np.asarray(valid, bool)
    out[valid] = np.round((1-alpha)*rgb[valid]+alpha*colored[valid]).astype(np.uint8)
    return out


def semantic_overlay(rgb, labels, alpha=.48):
    return overlay(rgb, voc_colorize(labels), (labels != 0) & (labels != 255), alpha)


def box_plot_rgb(rgb, boxes, names, scores, colors=None, indices=None):
    result = rgb.copy()
    thickness = max(2, round(max(rgb.shape[:2])/260))
    fs = max(.45, max(rgb.shape[:2])/920)
    stroke = max(1, thickness // 2)
    occupied = []
    captions = []
    for i, (b, name, score) in enumerate(zip(boxes, names, scores)):
        x1,y1,x2,y2 = np.rint(b).astype(int)
        c = tuple(map(int, colors[i] if colors is not None else color_for(name)))
        cv2.rectangle(result, (x1,y1), (x2,y2), (10,19,33), thickness+2)
        cv2.rectangle(result, (x1,y1), (x2,y2), c, thickness)
        # At very loose NMS thresholds, labels would cover the entire scene.
        if len(boxes) > 15:
            continue
        number = i+1 if indices is None else indices[i]+1
        text = str(number) if len(boxes) > 7 else f'{number} {name} {score:.2f}'
        (tw,th),bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, stroke)
        width, height = tw+14, th+bl+10
        x = max(0, min(x1, rgb.shape[1]-width))
        for candidate in (y1-height, y1, y2-height, y2):
            y = max(0, min(candidate, rgb.shape[0]-height))
            if not any(x < r and x+width > l and y < btm and y+height > top
                       for l,top,r,btm in occupied):
                break
        occupied.append((x,y,x+width,y+height))
        captions.append((x, y, width, height, th, text, c))
    # Kutu çizgileri daha önceki nesnelerin yazılarının üzerine gelmesin.
    for x, y, width, height, th, text, c in captions:
        cv2.rectangle(result, (x,y), (x+width,y+height), (10,19,33), -1)
        cv2.rectangle(result, (x,y), (x+4,y+height), c, -1)
        cv2.putText(result,text,(x+9,y+th+5),cv2.FONT_HERSHEY_SIMPLEX,fs,(255,255,255),stroke,cv2.LINE_AA)
    return result


def otsu_segment(rgb, manual=None, morph=0):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if manual is None:
        threshold, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    else:
        threshold, mask = cv2.threshold(gray, int(manual), 255, cv2.THRESH_BINARY)
    if morph:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph,morph))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
    return gray, threshold, mask


def weights_status():
    from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights
    filename = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT.url.rsplit('/',1)[-1]
    return {**{name:(WEIGHTS/name).is_file() for name in YOLO_NAMES},
            'DeepLabv3':(WEIGHTS/filename).is_file(), 'COCO8-seg':DATA.is_file(),
            'U-Net':(WEIGHTS/'unet_demo.pt').is_file()}


def prepare_assets():
    """Explicit online step; normal inference never initiates a download."""
    WEIGHTS.mkdir(exist_ok=True)
    errors = []
    for name in YOLO_NAMES:
        try:
            from ultralytics import YOLO
            path = WEIGHTS/name
            if not path.is_file():
                print(f'Preparing {name} ...', flush=True)
                # Ultralytics downloads the official named asset to this path.
                YOLO(str(path))
            if not path.is_file():
                raise FileNotFoundError(path)
        except Exception as exc:
            logging.exception('Model preparation failed: %s', name)
            errors.append((name,str(exc)))
    try:
        from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights
        w = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
        name = w.url.rsplit('/',1)[-1]
        if not (WEIGHTS/name).is_file():
            print('Preparing DeepLabv3 ...',flush=True)
            torch.hub.load_state_dict_from_url(w.url, model_dir=str(WEIGHTS), map_location='cpu', check_hash=True, progress=True)
    except Exception as exc:
        logging.exception('DeepLabv3 preparation failed')
        errors.append(('DeepLabv3',str(exc)))
    try:
        DATA.parent.mkdir(parents=True,exist_ok=True)
        if not DATA.is_file():
            print('Preparing COCO8-seg annotations ...',flush=True)
            tmp = DATA.with_suffix('.tmp')
            with urllib.request.urlopen(DATA_URL, timeout=45) as r, tmp.open('wb') as f:
                while chunk := r.read(1024*128): f.write(chunk)
            with zipfile.ZipFile(tmp) as z:
                if z.testzip() is not None: raise ValueError('Corrupt data archive')
            tmp.replace(DATA)
        if not coco_examples(): raise ValueError('No image/label pairs found in val split.')
    except Exception as exc:
        logging.exception('COCO8-seg preparation failed')
        errors.append(('COCO8-seg',str(exc)))
    print('Assets:', weights_status())
    for name, err in errors: print(f'MISSING: {name}: {err}',flush=True)
    return not errors


def yolo_models(segment=False):
    return tuple(YOLO_FILES['segment' if segment else 'detect'])


def yolo_file(model, segment=False):
    files = YOLO_FILES['segment' if segment else 'detect']
    if model not in files:
        raise ValueError(f'{model} bu görev için kullanılamıyor. Seçenekler: {", ".join(files)}.')
    return files[model]


@lru_cache(maxsize=2 * len(YOLO_NAMES))
def load_yolo(name, device='cpu'):
    # Ultralytics, model ile birlikte çıkarım cihazını da bellekte tutar.
    if name not in YOLO_NAMES: raise ValueError('Beklenmeyen model adı.')
    path = WEIGHTS/name
    if not path.is_file():
        raise FileNotFoundError(f'{name} yok. Kurulum dosyasını veya python app.py --prepare komutunu çalıştırın.')
    from ultralytics import YOLO, __version__
    # Eski paket YOLO26 kutularını hata vermeden yanlış yorumlayabilir.
    if name.startswith('yolo26') and tuple(map(int, __version__.split('.')[:2])) < (8, 4):
        raise RuntimeError(f'Ultralytics {__version__} YOLO26 desteklemiyor. '
                           'Kurulum.bat ile güncelleyin ve uygulamayı yeniden başlatın.')
    model = YOLO(str(path))
    if name not in YOLO_FILES.get(model.task, {}).values():
        raise ValueError(f'{name} içindeki model beklenen göreve uygun değil.')
    if model.names != dict(enumerate(COCO)):
        raise ValueError('Ağırlık dosyasının sınıfları COCO sırasıyla uyuşmuyor.')
    return model


def synchronize(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)


def yolo_predict(rgb, device='cpu', conf=.25, iou=.7, segment=False, *, model='YOLO11n'):
    predictor = load_yolo(yolo_file(model, segment), device)
    synchronize(device)
    start = time.perf_counter()
    # Ultralytics ndarray girdisini BGR kabul eder; retina_masks orijinal H,W'ye hizalar.
    kwargs = {'retina_masks': True} if segment else {}
    # Ultralytics 8.4.238'de nms=None, YOLO26'da da IoU eşiğiyle harici NMS uygular.
    result = predictor.predict(source=rgb[:,:,::-1].copy(), imgsz=640, conf=conf, iou=iou,
                               nms=None, device=device, verbose=False, **kwargs)[0]
    synchronize(device)
    elapsed = (time.perf_counter()-start)*1000
    boxes = result.boxes.xyxy.detach().cpu().numpy().astype(np.float32)
    scores = result.boxes.conf.detach().cpu().numpy().astype(np.float32)
    classes = result.boxes.cls.detach().cpu().numpy().astype(int)
    names = [result.names[int(i)] for i in classes]
    masks = None
    if segment:
        if result.masks is None and len(boxes)==0:
            masks = np.empty((0,*rgb.shape[:2]),dtype=bool)
        elif result.masks is None:
            raise RuntimeError('Tespit var fakat maske yok.')
        else:
            masks = result.masks.data.detach().cpu().numpy() > .5
        if masks.shape != (len(boxes),*rgb.shape[:2]):
            raise RuntimeError(f'Maske hizası beklenmeyen boyutta: {masks.shape}; retina_masks kontrol edilmeli.')
    return {'boxes':boxes,'scores':scores,'classes':classes,'names':names,
            'masks':masks,'elapsed':elapsed,'speed':dict(result.speed),'model': model + ('-seg' if segment else '')}


def instance_maps(result):
    """Örtüşmede yüksek güven öncelikli. 0=tespit edilmemiş, sınıf+1 kodları."""
    masks = result['masks']; h,w = masks.shape[1:]
    instance = np.zeros((h,w),np.int32)
    class_ids = np.zeros((h,w),np.int32)
    instance_rgb = np.zeros((h,w,3),np.uint8)+25
    class_rgb = instance_rgb.copy()
    # Stable ascending order: highest score is painted last.
    for i in np.argsort(result['scores'],kind='stable'):
        m = masks[i]
        instance[m] = i+1
        class_ids[m] = result['classes'][i]+1
        instance_rgb[m] = instance_color(i)
        class_rgb[m] = color_for(result['names'][i])
    return instance, class_ids, instance_rgb, class_rgb


def result_table(result, segment=False):
    rows = []
    for i, (b,c,s) in enumerate(zip(result['boxes'],result['names'],result['scores'])):
        x1,y1,x2,y2=map(float,b)
        row = {'ID':i+1,'Sınıf':c,'Güven':round(float(s),3),'x1':round(x1,1),'y1':round(y1,1),'x2':round(x2,1),'y2':round(y2,1)}
        if segment:
            area=max(0.,x2-x1)*max(0.,y2-y1); ma=int(result['masks'][i].sum())
            row.update({'Maske px':ma,'Kutu px²':round(area,1),'Doluluk':round(ma/area,3) if area>0 else np.nan})
        rows.append(row)
    return pd.DataFrame(rows,columns=['ID','Sınıf','Güven','x1','y1','x2','y2']+(['Maske px','Kutu px²','Doluluk'] if segment else []))


@lru_cache(maxsize=2)
def load_deeplab(device):
    from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large, DeepLabV3_MobileNet_V3_Large_Weights
    w = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
    path = WEIGHTS / w.url.rsplit('/',1)[-1]
    if not path.is_file():
        raise FileNotFoundError('DeepLabv3 ağırlığı yok. python app.py --prepare çalıştırın.')
    if list(w.meta['categories']) != VOC_NAMES:
        raise ValueError('Model sınıf indeksleri beklenen VOC sırasıyla eşleşmiyor.')
    model = deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=len(VOC_NAMES), aux_loss=True)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.to(device).eval(), w.transforms()


def semantic_predict(rgb, device='cpu'):
    model, transform = load_deeplab(device)
    synchronize(device); start=time.perf_counter()
    x = transform(Image.fromarray(rgb)).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(x)['out']
        # Resize scores, not class indices, to original image coordinates.
        resized = F.interpolate(logits,size=rgb.shape[:2],mode='bilinear',align_corners=False)
        labels = resized.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    synchronize(device)
    return {'labels':labels,'input_shape':tuple(x.shape),'logits_shape':tuple(logits.shape),
            'resized_shape':tuple(resized.shape),'elapsed':(time.perf_counter()-start)*1000}


def sample_name(image):
    names = {36: 'Şemsiyeli kişi', 42: 'Köpek', 49: 'Atlar ve kalabalık', 61: 'Filler ve insanlar'}
    stem = Path(image).stem
    return names.get(int(stem), stem) if stem.isdigit() else stem


def coco_examples(path=DATA):
    if not Path(path).is_file(): return []
    with zipfile.ZipFile(path) as z:
        names=set(z.namelist()); pairs=[]
        for n in sorted(names):
            if '/images/val/' not in '/'+n or not n.lower().endswith(('.jpg','.jpeg','.png')): continue
            label=str(Path(n.replace('images/val/','labels/val/')).with_suffix('.txt')).replace('\\','/')
            if label in names: pairs.append((n,label))
        return pairs


def coco_polygons(text, shape):
    """COCO sınıflarını ve özgün nesne sınırlarını piksel koordinatlarında tut."""
    h, w = shape
    objects = []
    for line in text.splitlines():
        if not line.strip(): continue
        vals=np.array([float(x) for x in line.split()]); c=int(vals[0]); pts=vals[1:]
        if vals[0]!=c or not 0<=c<80 or len(pts)<6 or len(pts)%2 or not np.isfinite(vals).all() or np.any((pts<0)|(pts>1)):
            raise ValueError('Geçersiz YOLO poligon etiketi.')
        objects.append((c, pts.reshape(-1, 2) * [w, h]))
    return objects


def polygons_to_voc(text, shape):
    """COCO polygons -> shared VOC classes; unsupported classes/cross-class overlaps are void."""
    from yolo_olcum import polygon_mask
    gt = np.zeros(shape, np.uint8)
    ignore = np.zeros(shape, bool)
    for c, pts in coco_polygons(text, shape):
        m = polygon_mask(pts, shape)
        if c not in COCO_TO_VOC:
            ignore |= m
        else:
            v=COCO_TO_VOC[c]
            ignore |= m & (gt!=0) & (gt!=v)
            gt[m]=v
    gt[ignore]=255
    return gt


def read_coco_example(pair, path=DATA):
    with zipfile.ZipFile(path) as z:
        rgb=read_rgb(BytesIO(z.read(pair[0])))
        gt=polygons_to_voc(z.read(pair[1]).decode('utf-8'),rgb.shape[:2])
    return rgb,gt


def image_key(rgb):
    return hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest()


def lesson_header(st, section, title, slides):
    # All three strings are fixed lesson text, never filenames or user input.
    st.html(f'<div class="chapter">{section}<span>Slayt {slides}</span></div>'
            f'<h1 class="lesson">{title}</h1>')


def show_images(st, panels, prefix):
    """Görüntüleri yan yana göster. İndirilen PNG tam çözünürlüktedir."""
    with st.container(key=f'panels_{prefix}'):
        columns = st.columns(len(panels))
        for i, (col, (caption, img)) in enumerate(zip(columns, panels)):
            with col:
                st.download_button(caption, png_bytes(img), f'{prefix}_{i+1}.png', 'image/png',
                                   key=f'{prefix}_png_{i}', type='tertiary', icon=':material/download:',
                                   help='Tam çözünürlükte PNG indir', on_click='ignore')
                st.image(img, use_container_width=True, clamp=True)


def predict(st, key, signature, operation):
    """Cache only the current input/settings per experiment, within this session."""
    name = f'result_{key}'
    saved = st.session_state.get(name)
    if saved is None or saved[0] != signature:
        try:
            with st.spinner('Model görüntüyü işliyor…'):
                saved = (signature, operation())
            st.session_state[name] = saved
        except Exception as exc:
            logging.exception('Çıkarım hatası %s', key)
            st.error(f'Tahmin alınamadı. {exc}')
            return None
    return saved[1]


def control_key(name):
    """Sıfırlamada yeni anahtarlar, dinamik aralıklar ve yüklemeler dahil ilk değerleri geri getirir."""
    import streamlit as st
    version = st.session_state.get('control_version', 0)
    return f'{name}_{version}' if version else name


def yolo_selector(st, key, segment=False):
    model = st.radio('YOLO modeli', yolo_models(segment), horizontal=True,
                     format_func=lambda name: name + ('-seg' if segment else ''),
                     key=control_key(key + '_model'))
    if model == 'YOLO26n':
        st.caption('YOLO26 için NMS açık. IoU eşiğini diğer sürümlerdeki gibi değiştirebilirsiniz.')
    return model


def yolo_result(st, rgb, device, conf, iou, model, segment=False, *, reference=False):
    # Her ağırlık ve E4'teki sabit eşikler için son tahmini ayrı tut.
    key = yolo_file(model, segment) + ('_ref' if reference else '')
    return predict(st, key, (image_key(rgb), device, conf, iou),
                   lambda: yolo_predict(rgb, device, conf, iou, segment, model=model))


def yolo_code(model, device, conf, iou, segment=False):
    options = 'retina_masks=True, ' if segment else ''
    code = f"""from ultralytics import YOLO
model = YOLO("weights/{yolo_file(model, segment)}")
# Ultralytics, NumPy dizisindeki kanalları BGR sırasıyla okur.
sonuc = model.predict(rgb[:, :, ::-1].copy(), imgsz=640, device={device!r},
                      conf={conf}, iou={iou}, nms=None, {options}verbose=False)[0]
print(sonuc.boxes.xyxy, sonuc.boxes.conf, sonuc.boxes.cls)"""
    if segment:
        code += '\nif sonuc.masks is not None:\n    print(sonuc.masks.data.shape)'
    return code


def yolo_controls(st, key, *, opacity=False, stacked=False):
    columns = [st]*3 if stacked else st.columns(3 if opacity else 2)
    conf = columns[0].slider('Güven eşiği', .05, .95, .25, .05,
                             key=control_key(key+'_conf'), help='Düşük skorlu adayları eler. Yüksek eşikte gerçek nesneler de kaçabilir.')
    iou = columns[1].slider('NMS IoU eşiği', .05, 1., .70, .05, key=control_key(key+'_iou'),
                            help='Aynı sınıftan iki kutunun örtüşmesi bu sınırı aşarsa düşük skorlu kutu elenir.')
    if opacity:
        return conf, iou, opacity_control(columns[2], key)
    return conf, iou


def opacity_control(st, key):
    return st.slider('Maske opaklığı', .1, .9, .5, .05, key=control_key(key+'_alpha'),
                     help='Yalnızca renk katmanının görünürlüğü değişir. Model tekrar çalışmaz.')


def yolo_guide(st, *, masks=False):
    with st.expander('Güven ve NMS eşikleri neyi değiştirir?'):
        st.markdown('**Güven eşiği** düşük skorlu adayları eler. Otobüs örneğinde 0,25’ten 0,90’a çıkın. '
                    'Zayıf yanlış alarmlarla birlikte gerçek yayalar da kaybolabilir.')
        st.markdown('**NMS IoU eşiği** aynı sınıftaki kutuların ne kadar örtüşebileceğini belirler. '
                    'Güveni 0,05’te sabitleyin. NMS eşiğini 1,00’dan 0,50’ye indirin. '
                    'Bir nesneye çizilen tekrarlı kutular azalabilir. Çok düşük eşik yan yana iki nesneden birini de eleyebilir.')
        if masks:
            st.markdown('YOLO-seg önce kutuları eler. Kalan her aday için ayrı maske üretir. '
                        '**Opaklık** yalnızca renkleri fotoğrafla karıştırır, piksel sayısını değiştirmez.')
        st.caption('Güven, modelin tahmine verdiği skordur. Kesinlik ve duyarlılık hesabı için '
                   'tahminleri referans etiketlerle eşleştirmek gerekir.')


def prediction_summary(result):
    if not len(result['classes']):
        return 'Bu eşiklerde aday kalmadı. Güven eşiğini düşürmeyi deneyin.'
    text = counts_text(result['classes']) + '.'
    if len(result['classes']) > 7 and result['masks'] is None:
        text += ' Kalabalık görüntülerde sınıf ve skorları tabloda bulabilirsiniz.'
    return text


def show_code(st, code):
    with st.expander('Python kodunu göster'):
        st.code(code,language='python')


def show_explanation(st, text, title='Kontroller ne işe yarar?'):
    """Keep short, experiment-specific parameter guidance next to the controls."""
    with st.expander(title):
        st.markdown(text)


def show_figure(st, fig, prefix=None):
    import matplotlib.pyplot as plt
    st.pyplot(fig,use_container_width=True)
    if prefix:
        b=BytesIO(); fig.savefig(b,format='png',dpi=220,bbox_inches='tight')
        st.download_button('Grafiği PNG indir',b.getvalue(),f'{prefix}.png','image/png',key=f'{prefix}_figure')
    plt.close(fig)


def run_button(st, key, signature, operation, label='Çalıştır'):
    """One result per experiment; changed parameters never show a stale result."""
    if st.button(label,key=f'run_{key}',type='primary'):
        st.session_state.pop(f'result_{key}',None)
        try:
            with st.spinner('Hesaplanıyor…'):
                value=operation()
            st.session_state[f'result_{key}']=(signature,value)
        except Exception as exc:
            logging.exception('Deney %s başarısız', key)
            st.error(f'İşlem tamamlanamadı: {exc}')
    saved=st.session_state.get(f'result_{key}')
    if saved is None: return None
    if saved[0]!=signature:
        st.info('Girdi/parametre değişti. Yeni sonuç için yeniden Çalıştır düğmesine basın.')
        return None
    return saved[1]


def show_recorded(st, rgb, segmentation=False):
    """Original notebook cell PNGs: explicitly historical, never substitute for current inference."""
    if image_key(rgb) != image_key(read_rgb(ASSETS/'bus.jpg')):
        return
    files = [('YOLO11n-seg kayıtlı çıktı · hücre 30', 'kayitli_segmentasyon.png'),
             ('Sınıf/örnek haritası · hücre 31', 'kayitli_sinif_ornek.png')] if segmentation else [('YOLO11n kayıtlı çıktı · hücre 16', 'kayitli_tespit.png')]
    with st.expander('Önceki dersten kayıtlı sonuçlar'):
        st.caption('Bu yedekler bus.jpg için önceden kaydedildi. Ekrandaki eşikler değiştiğinde aynı kalırlar.')
        for title, name in files:
            path = ASSETS/name
            if path.exists():
                st.image(str(path),caption=title,use_container_width=True)


def render(st, rgb, device):
    lesson_header(st, 'KARŞILAŞTIRMA', 'Aynı görselde farklı modeller', '3, 36, 42, 67')
    mode = st.radio('Karşılaştırma türü', ['Dört temel görev', 'Üç segmentasyon türü', 'Üç temel görev', 'YOLO · Tespit', 'YOLO · Segmentasyon', 'Klasik yöntem dahil'],
                    horizontal=True, label_visibility='collapsed', key=control_key('compare_mode'))
    if mode in ('Dört temel görev', 'Üç segmentasyon türü'):
        render_panoptic_comparison(st, rgb, device, mode == 'Dört temel görev')
    elif mode in ('Üç temel görev', 'Klasik yöntem dahil'):
        render_methods(st, rgb, device, include_otsu=mode == 'Klasik yöntem dahil')
    else:
        render_yolo_comparison(st, rgb, device, segment=mode == 'YOLO · Segmentasyon')


def render_yolo_comparison(st, rgb, device, segment):
    from yolo_olcum import match_count
    conf, iou, *opacity = yolo_controls(st, 'versions', opacity=segment)
    references = st.session_state.example_objects
    unit = 'Maske' if segment else 'Kutu'
    task = 'segmentasyon' if segment else 'tespit'
    panels, rows = [], []
    for model in yolo_models(segment):
        result = yolo_result(st, rgb, device, conf, iou, model, segment)
        if result is None:
            continue
        n = len(result['boxes'])
        row = {'Model': result['model'], unit: n}
        if references:
            row['Eşleşen'] = match_count(result, references)
        row['Tahminler'] = counts_text(result['classes']) or 'Tahmin yok'
        if segment:
            ids, _, colors, _ = instance_maps(result)
            picture = overlay(rgb, colors, ids > 0, opacity[0])
            row['Alan (%)'] = round(100 * np.count_nonzero(ids) / ids.size, 1)
        else:
            picture = box_plot_rgb(rgb, result['boxes'], result['names'], result['scores'])
        row['Çıkarım (ms)'] = round(result['speed']['inference'], 1)
        panels.append((f"{result['model']} · {n} {unit.lower()}", picture))
        rows.append(row)

    if not panels:
        st.image(rgb, caption='Ortak girdi', width=240)
        return
    show_images(st, panels, f'yolo_{task}')
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, use_container_width=True, column_config={
        'Tahminler': st.column_config.TextColumn(width='medium'),
        unit: st.column_config.NumberColumn(width='small'),
        'Eşleşen': st.column_config.NumberColumn(width='small'),
        'Alan (%)': st.column_config.NumberColumn(width='small'),
    })
    if references:
        st.markdown(f'**{len(references)} referans nesne**  ·  {counts_text(st.session_state.example_classes)}')
        st.caption(f'Eşleşen sütunu, aynı sınıftan bir referansla {unit.lower()} IoU değeri en az 0,50 olan '
                   'tahminleri sayar. En yüksek skordan başlarız ve her referansı bir kez kullanırız.')
    else:
        st.caption('Bu görselde referans etiket yok. Eşleşme sayılarını görmek için “Atlar ve kalabalık” '
                   'gibi etiketli bir örnek seçin.')
    if segment:
        st.caption('Renkler her modelin kendi nesne sırasını gösterir. Alan, en az bir maskenin kapladığı '
                   'görüntü yüzdesidir. YOLO12 için hazır segmentasyon ağırlığı yayımlanmadı.')
    st.caption('Tüm modeller aynı görseli ve eşikleri kullanır. YOLO26’da da NMS açık. '
               'Çıkarım süresi modelin son ileri geçişine aittir. Tek görselle genel başarı ölçülmez.')
    st.download_button('Tabloyu CSV olarak indir', table.to_csv(index=False).encode('utf-8-sig'),
                       f'yolo_{task}.csv', 'text/csv', on_click='ignore')
    yolo_guide(st, masks=segment)
    show_code(st, f"""from ortak import yolo_models, yolo_predict, counts_text
for model in yolo_models(segment={segment}):
    sonuc = yolo_predict(rgb, {device!r}, conf={conf}, iou={iou}, segment={segment}, model=model)
    print(sonuc['model'], len(sonuc['boxes']), counts_text(sonuc['classes']))""")


def render_methods(st, rgb, device, include_otsu=False):
    outside = sorted(set(st.session_state.example_classes) - COCO_TO_VOC.keys())
    if outside:
        st.markdown(f'**{COCO_TR[outside[0]].capitalize()}** hangi modellerin sınıf listesinde var? Tahminleri karşılaştırın.')
    else:
        st.markdown('Bir nesneyi **saymak**, **yerini bulmak** ve **sınırını çizmek** için hangi çıktılar yeterli?')
    with st.sidebar.expander('Karşılaştırma ayarları'):
        detector = st.selectbox('Tespit modeli', yolo_models(), key=control_key('co_detector'))
        segmenter = st.selectbox('Segmentasyon modeli', yolo_models(segment=True),
                                 format_func=lambda m: m + '-seg', key=control_key('co_segmenter'))
        conf, iou, alpha = yolo_controls(st, 'co', opacity=True, stacked=True)
    sig = image_key(rgb), device
    det = yolo_result(st, rgb, device, conf, iou, detector)
    sem = predict(st, 'semantic', sig, lambda: semantic_predict(rgb, device))
    seg = yolo_result(st, rgb, device, conf, iou, segmenter, segment=True)
    panels = [('Orijinal görüntü', rgb)]
    rows = []
    if include_otsu:
        start = time.perf_counter()
        _, threshold, binary = otsu_segment(rgb)
        elapsed = (time.perf_counter()-start)*1000
    if det is not None:
        picture = box_plot_rgb(rgb, det['boxes'], det['names'], det['scores'])
        panels.append((f"{det['model']} · {len(det['boxes'])} kutu", picture))
        rows.append((det['model'], prediction_summary(det), det['elapsed']))
    if include_otsu:
        panels.append((f'Otsu · Parlaklık eşiği {threshold:.0f}', binary))
        rows.append(('Otsu', 'İkili parlaklık maskesi', elapsed))
    if sem is not None:
        labels = sem['labels']
        names = [VOC_TR[i] for i in np.unique(labels) if i]
        summary = ', '.join(names) if names else 'Arka plan'
        if len(summary) > 22:
            summary = f'{len(names)} nesne sınıfı'
        panels.append((f'DeepLabv3 · {summary}', semantic_overlay(rgb, labels, alpha)))
        rows.append(('DeepLabv3', ', '.join(names) or 'Yalnızca arka plan', sem['elapsed']))
    if seg is not None:
        ids, _, colors, _ = instance_maps(seg)
        panels.append((f"{seg['model']} · {len(seg['boxes'])} maske", overlay(rgb, colors, ids>0, alpha)))
        rows.append((seg['model'], prediction_summary(seg), seg['elapsed']))
    for j in range(0, len(panels), 2):
        show_images(st, panels[j:j+2], f'compare_{j}')

    if outside and det is not None and seg is not None:
        c = outside[0]
        boxes = np.count_nonzero(det['classes'] == c)
        masks = np.count_nonzero(seg['classes'] == c)
        st.markdown(f"**{COCO_TR[c].capitalize()}** için {det['model']} {boxes} kutu, {seg['model']} {masks} maske üretti. "
                    'Bu DeepLabv3 modelinde o sınıf için bir çıktı kanalı yok.')
    elif sem is not None and seg is not None:
        common = [c for c in set(seg['classes']) if c in COCO_TO_VOC and COCO_TO_VOC[c] in labels]
        if common:
            c = max(common, key=lambda i: np.count_nonzero(seg['classes'] == i))
            count = np.count_nonzero(seg['classes'] == c)
            st.markdown(f"**{COCO_TR[c].capitalize()}** sınıfı için {seg['model']} {count} maske üretti. "
                        'DeepLabv3 aynı sınıftaki tüm pikselleri tek renkle gösterir. Her nesneye ayrı kimlik vermez.')
        else:
            st.write(f"DeepLabv3 her piksele bir sınıf atar. {seg['model']} yalnızca eşiği geçen nesnelere maske verir.")
    st.caption('Güven ve NMS iki YOLO modelini etkiler. Opaklık yalnızca maskelerin görünümünü değiştirir. '
               + ('Otsu parlaklığa bakar, nesnelerin adını bilmez.' if include_otsu else ''))
    scope(st, 'compare')
    yolo_guide(st, masks=True)
    with st.expander('Girdi, tahminler ve işlem süreleri'):
        st.image(rgb, caption='Ortak girdi', width=240)
        st.dataframe(pd.DataFrame(rows, columns=['Yöntem', 'Çıktı', 'Süre (ms)']).round(1),
                     use_container_width=True, hide_index=True)
        st.caption('Süreler her yöntemin bu ayarlardaki son çalışmasına aittir. '
                   'Model yükleme süresi hariçtir. İlk çıkarım daha uzun sürebilir. '
                   'Farklı görevleri hızla veya çıktı sayısıyla başarı sırasına koyamayız.')
    show_code(st, f"""# Ortak girdi, RGB biçiminde bir NumPy dizisidir.
conf, iou = {conf}, {iou}
boxes = yolo_predict(rgb, device, conf, iou, model={detector!r})
{('gray, threshold, binary = otsu_segment(rgb)' if include_otsu else '')}
semantic = semantic_predict(rgb, device)
instances = yolo_predict(rgb, device, conf, iou, segment=True, model={segmenter!r})""")



def render_panoptic_comparison(st, rgb, device, detection=True):
    import panoptic as P
    st.caption('**Amaç:** Görevlerin çıktılarını karşılaştır. **Dene:** Aynı görüntüyü değiştir. **Öğren:** Kutu, sınıf maskesi, nesne maskesi ve panoptic harita farklı çıktılardır.')
    sig = image_key(rgb), device
    alpha = st.slider('Maske opaklığı', 0., 1., .55, .05, key=control_key('pan_compare_alpha'))
    st.image(rgb, caption='Ortak girdi', width=220)
    panels = []
    if detection:
        det = yolo_result(st,rgb,device,.25,.7,'YOLO11n')
        if det is not None: panels.append(('Object Detection · YOLO11n',box_plot_rgb(rgb,det['boxes'],det['names'],det['scores'])))
    sem = predict(st,'semantic',sig,lambda:semantic_predict(rgb,device))
    if sem is not None: panels.append(('Semantic · DeepLabv3',semantic_overlay(rgb,sem['labels'],alpha)))
    seg = yolo_result(st,rgb,device,.25,.7,'YOLO11n',segment=True)
    if seg is not None:
        ids,_,colors,_ = instance_maps(seg)
        panels.append(('Instance · YOLO11n-seg',overlay(rgb,colors,ids>0,alpha)))
    pan = predict(st,'panoptic',(*sig,.5),lambda:P.predict(rgb,device,.5))
    if pan is not None: panels.append(('Panoptic · Mask2Former',P.picture(rgb,pan,alpha)))
    if panels: show_images(st,panels,'pan_compare')
    st.caption('Modeller farklı sınıf sözlükleri ve eğitim verileri kullanabilir. Bu bir görev karşılaştırmasıdır, başarı sıralaması değildir.')
