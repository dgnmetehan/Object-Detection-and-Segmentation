"""Real Mask2Former inference; no synthetic predictions in the UI."""
from functools import lru_cache
from pathlib import Path
import numpy as np

MODEL = 'facebook/mask2former-swin-tiny-coco-panoptic'
CACHE = Path(__file__).resolve().parent / 'weights' / 'huggingface'
# COCO panoptic checkpoint uses contiguous thing IDs 0..79, stuff 80..132.
THING_IDS = set(range(80))

@lru_cache(maxsize=2)
def load_model(device):
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    processor = AutoImageProcessor.from_pretrained(MODEL, cache_dir=str(CACHE))
    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL, cache_dir=str(CACHE))
    return processor, model.to(device).eval()

def prepare():
    load_model('cpu')

def predict(rgb, device='cpu', threshold=.5):
    import torch
    from PIL import Image
    processor, model = load_model(device)
    inputs = processor(images=Image.fromarray(rgb), return_tensors='pt').to(device)
    labels = model.config.id2label
    if len(labels) != 133:
        raise ValueError('Unexpected COCO panoptic label mapping')
    # Fuse repeated stuff predictions of the same category, never thing instances.
    with torch.inference_mode():
        outputs = model(**inputs)
        result = processor.post_process_panoptic_segmentation(outputs, threshold=threshold,
            label_ids_to_fuse=set(labels)-THING_IDS, target_sizes=[rgb.shape[:2]])[0]
    ids = result['segmentation']
    ids = np.full(rgb.shape[:2], -1, dtype=np.int32) if ids is None else ids.cpu().numpy().astype(np.int32)
    return ids, summarize(ids, result['segments_info'], labels)

def summarize(ids, info, labels):
    rows = []
    for item in info:
        sid, lid = int(item['id']), int(item['label_id'])
        area = int(np.count_nonzero(ids == sid))
        if area:
            rows.append({'ID':sid, 'Sınıf':labels[lid], 'Tür':'Things' if lid in THING_IDS else 'Stuff',
                         'Piksel':area, 'Yüzde':100*area/ids.size, 'Güven':float(item['score'])})
    return rows

def selected_ids(rows, things=True, stuff=True, segment=None):
    return [r['ID'] for r in rows if ((things and r['Tür']=='Things') or (stuff and r['Tür']=='Stuff')) and (segment is None or r['ID']==segment)]

def picture(rgb, result, alpha=.55, things=True, stuff=True, segment=None):
    ids, rows = result
    valid = np.isin(ids, selected_ids(rows, things, stuff, segment))
    colors = np.zeros_like(rgb)
    for r in rows:
        rng = np.random.default_rng(r['ID'] + 12345)
        colors[ids == r['ID']] = rng.integers(55, 256, size=3, dtype=np.uint8)
    out = rgb.copy()
    out[valid] = np.round(rgb[valid]*(1-alpha)+colors[valid]*alpha).astype(np.uint8)
    return out

def render(st, rgb, device):
    import ortak as C
    import pandas as pd
    st.caption('**Amaç:** Nesneleri ve çevre bölgelerini birlikte tanı. **Dene:** Things ve Stuff filtrelerini değiştir. **Öğren:** Her piksel en fazla bir segment kimliği alır.')
    st.caption('İlk çalıştırmada model internetten indirilir; sonraki çalıştırmalarda yerel önbellek kullanılır.')
    threshold = st.slider('Segment güven eşiği', .0, 1., .5, .05, key=C.control_key('pan_threshold'))
    result = C.predict(st, 'panoptic', (C.image_key(rgb),device,threshold), lambda: predict(rgb,device,threshold))
    if result is None: return
    ids, rows = result
    a,b = st.columns(2)
    things = a.checkbox('Things göster', True, key=C.control_key('pan_things'))
    stuff = b.checkbox('Stuff göster', True, key=C.control_key('pan_stuff'))
    alpha = st.slider('Maske opaklığı',0.,1.,.55,.05,key=C.control_key('pan_alpha'))
    options = selected_ids(rows,things,stuff)
    names = {r['ID']:r['Sınıf'] for r in rows}
    sid = st.selectbox('Segment seçimi',[None,*options],format_func=lambda x:'Tümü' if x is None else f'{x} · {names[x]}',key=C.control_key('pan_segment'))
    C.show_images(st,[('Orijinal',rgb),('Panoptic · Mask2Former',picture(rgb,result,alpha,things,stuff,sid))],'panoptic')
    visible = selected_ids(rows,things,stuff,sid)
    table = pd.DataFrame([r for r in rows if r['ID'] in visible],columns=['ID','Sınıf','Tür','Piksel','Yüzde','Güven'])
    st.dataframe(table.round(3),hide_index=True,use_container_width=True)
    st.caption(f'Etiketlenmemiş piksel: {ids.size-sum(r["Piksel"] for r in rows):,}. Yüzdeler tüm görüntüye göredir. Filtreler yalnızca görünümü değiştirir.')
    st.download_button('Segment tablosu CSV',table.to_csv(index=False).encode('utf-8-sig'),'panoptic.csv','text/csv')
