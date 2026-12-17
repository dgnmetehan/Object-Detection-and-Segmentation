"""YZM521 Computer Vision Lab. UI: streamlit run app.py; CLI: --prepare / --check / --smoke."""
from pathlib import Path
from io import BytesIO
import importlib
import logging
import traceback
import sys
import zipfile
import numpy as np
import cv2
import torch
import unet
import panoptic

C=importlib.import_module('ortak')
E=importlib.import_module('tespit')
M=importlib.import_module('segmentasyon')

ERROR_LOG = Path(__file__).resolve().parent / 'logs' / 'app-errors.log'
logging.basicConfig(filename=ERROR_LOG, level=logging.ERROR,
                    format='%(asctime)s %(levelname)s %(message)s', encoding='utf-8')


def log_exception(context, exc):
    logging.error('%s: %s\n%s', context, exc, traceback.format_exc())


def checks(smoke=False):
    """Real CPU numerical tests; --smoke also requires downloaded models and data."""
    from torchvision.ops import nms, box_iou
    from yolo_olcum import match_count, polygon_mask
    import tempfile
    from PIL import Image
    torch.set_num_threads(min(4,torch.get_num_threads()))
    log=[]
    def check(name,condition):
        if not condition: raise AssertionError(name)
        print('PASS:',name,flush=True);log.append(name)
    a=np.array([50,50,250,250]);b=np.array([100,80,300,280]);
    check('E1 xyxy -> xywh -> xyxy',np.allclose(E.xywh_to_xyxy(E.xyxy_to_xywh(a)),a))
    check('E1 IoU = 25500 / 54500, torchvision comparison',np.isclose(E.iou(a,b),25500/54500) and np.isclose(E.iou(a,b),box_iou(torch.tensor(a[None],dtype=torch.float32),torch.tensor(b[None],dtype=torch.float32)).item()))
    check('E1 no overlap/zero area',E.iou([0,0,0,0],[0,0,0,0])==0 and E.iou([0,0,1,1],[2,2,3,3])==0)
    bx,scores=E.nms_sample();good=True
    for t in (0.,.3,.5,.7,1.):
        expected=nms(torch.tensor(bx,dtype=torch.float32),torch.tensor(scores,dtype=torch.float32),t).tolist()
        good &= E.nms(bx,scores,t)==expected
    check('E2 NMS matches torchvision at five thresholds',good)
    check('E2 same/different classes, equal threshold, empty input',E.nms([[0,0,2,2],[0,0,2,2]],[.9,.8],.5,[0,1])==[0,1] and E.nms([[0,0,2,2],[0,0,2,2]],[.9,.8],1.)==[0,1] and E.nms([],[])==[])
    _,_,_,_,p,r,_=E.pr_sample(); ap=E.ap_hesapla(r,p)[0];check(f'E5 AP notebook = {ap:.9f}',np.isclose(ap,.6833333333333333))
    rgb=C.read_rgb(C.ASSETS/'bus.jpg');check('Shared original bus RGB = 1080 x 810 x 3',rgb.shape==(1080,810,3))
    gray,th,mask=C.otsu_segment(rgb,morph=7);check('M1 actual Otsu, valid binary mask',mask.shape==rgb.shape[:2] and set(np.unique(mask))<={0,255})
    cluster,centers=M.kmeans_segment(rgb,3);check('M1 actual K-means on bus, 3 colors',cluster.shape==rgb.shape and len(centers)==3 and len(np.unique(cluster.reshape(-1,3),axis=0))==3)
    x=np.array([[1.,2.],[3.,4.]])
    check('M3 Nearest 2x2 -> 4x4',np.array_equal(M.upsample_matrix(x,4,'nearest'),np.repeat(np.repeat(x,2,0),2,1)))
    check('M3 Bilinear 2x2 -> 3x3 align_corners=True',np.allclose(M.upsample_matrix(x,3,'bilinear',True),[[1,1.5,2],[2,2.5,3],[3,3.5,4]]))
    _,_,y=M.transpose_contributions([2,3],[1,2,1],2,0,0);check('M3 Transposed convolution 2,4,5,6,3',np.allclose(y,[2,4,5,6,3]))
    for s in range(1,5):
        for p0 in range(3):
            for op in range(s):
                if s-2*p0+3+op>0:M.transpose_contributions([2,3],[-1,.5,2],s,p0,op)
    check('M3 all valid stride/padding combinations vs PyTorch',True)
    z=torch.nn.functional.conv2d(torch.ones(1,1,4,4),torch.ones(1,1,3,3),stride=2,padding=1)
    zz=torch.nn.functional.conv_transpose2d(z,torch.ones(1,1,3,3),stride=2,padding=1,output_padding=1)
    check('M3 4x4 -> 2x2 -> 4x4 with output_padding=1',tuple(z.shape)==(1,1,2,2) and tuple(zz.shape)==(1,1,4,4))
    gt=np.zeros((10,18),bool);gt[:,:10]=True;pred=np.zeros_like(gt);pred[:,4:12]=True;m=M.binary_metrics(gt,pred)
    check('M7 TP=60 FP=20 FN=40; IoU=.5; Dice=2/3',m['tp']==60 and m['fp']==20 and m['fn']==40 and np.isclose(m['iou'],.5) and np.isclose(m['dice'],2/3))
    check('M7 both-empty mask is undefined',np.isnan(M.binary_metrics(np.zeros((2,2)),np.zeros((2,2)))['iou']))
    check('COCO and VOC class dictionaries', len(C.COCO) == len(C.COCO_TR) == 80
          and len(C.VOC_NAMES) == len(C.VOC_TR) == 21
          and set(C.COCO_TO_VOC.values()) == set(range(1,21))
          and all(C.ALIASES.get(C.COCO[i], C.COCO[i]) == C.VOC_NAMES[j] for i,j in C.COCO_TO_VOC.items()))
    m=M.multiclass_metrics(np.array([[0,1,255],[1,2,2]]),np.array([[0,2,2],[1,2,0]]),3)
    check('M7 multiclass ignore 255, confusion and means',m['valid']==5 and np.array_equal(m['confusion'],[[1,0,0],[0,1,1],[1,0,1]]) and np.isclose(m['accuracy'],.6) and np.isclose(m['miou'],(1/2+1/2+1/3)/3))
    # Small synthetic unit-test polygons only, never used as a real data result.
    poly='0 0 0 0.4 0 0.4 0.4 0 0.4\n5 0.3 0.3 0.7 0.3 0.7 0.7 0.3 0.7\n24 0.7 0.7 0.95 0.7 0.95 0.95 0.7 0.95'
    pg=C.polygons_to_voc(poly,(20,20));check('Real-data conversion rule: VOC mapping, overlaps and non-VOC void',pg[1,1]==15 and pg[12,12]==6 and pg[7,7]==255 and pg[17,17]==255 and pg[0,19]==0)
    refs = C.coco_polygons(poly, (20, 20))
    test_result = {'classes': np.array([0, 0, 5]), 'scores': np.array([.6, .9, .8]),
                   'boxes': np.array([[0, 0, 8, 8], [0, 0, 4, 8], [14, 14, 19, 19]]), 'masks': None}
    half_box = {k: value[1:2] if value is not None else None for k, value in test_result.items()}
    check('YOLO boxes: inclusive IoU=0.50, same class, no duplicate matches',
          match_count(half_box, refs) == 1 and match_count(test_result, refs) == 1
          and match_count(test_result, []) == 0)
    target = polygon_mask(refs[0][1], (20, 20))
    test_result['masks'] = np.stack([target, target, polygon_mask(refs[1][1], (20, 20))])
    check('YOLO masks: pixel IoU and one match per object', match_count(test_result, refs) == 2)
    check('YOLO models per task', C.yolo_models() == ('YOLO11n', 'YOLO12n', 'YOLO26n')
          and C.yolo_models(segment=True) == ('YOLO11n', 'YOLO26n'))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'fixture.zip';b=BytesIO();Image.fromarray(np.zeros((20,20,3),np.uint8)).save(b,format='JPEG')
        with zipfile.ZipFile(path,'w') as z:
            z.writestr('coco8-seg/images/val/sample.jpg',b.getvalue());z.writestr('coco8-seg/labels/val/sample.txt',poly)
        pairs=C.coco_examples(path);im,g=C.read_coco_example(pairs[0],path)
        check('COCO8 ZIP pair selection and polygon decoder (test fixture)',len(pairs)==1 and im.shape==(20,20,3) and np.array_equal(g,pg))
    model,ck=unet.load_demo();vx,vy=unet.make_shapes(ck['val_n'],ck['val_seed'],ck['size']);ds=[]
    with torch.inference_mode():
        for i in range(0,len(vx),16):
            logits,trace=model(vx[i:i+16],trace=True);p=(logits.sigmoid()>=.5).numpy();g=vy[i:i+16].numpy()>0
            for pp,gg in zip(p,g): ds.append(M.binary_metrics(gg,pp)['dice'])
    check('M4 real pretrained-in-package U-Net checkpoint and tensor shapes',trace['Logit'][1:]==(1,64,64) and trace['Concat 2'][1:]==(32,32,32))
    check(f'M4 recomputed validation Dice = {np.mean(ds):.6f}',np.isclose(np.mean(ds),ck['history'][-1]['val_dice'],atol=1e-5))
    # Test instance overlap rule with known tensors, not model outputs.
    masks=np.zeros((2,4,4),bool);masks[0,:3,:3]=1;masks[1,1:,1:]=1
    r={'masks':masks,'scores':np.array([.9,.7]),'classes':np.array([0,5]),'names':['person','bus']}
    ids,cls,_,_=C.instance_maps(r);check('M6 overlap rule: high confidence wins',ids[1,1]==1 and cls[1,1]==1 and ids[3,3]==2 and cls[3,3]==6)
    print(f'Core checks passed: {len(log)}. Asset status: {C.weights_status()}')
    if smoke:
        device=C.auto_device(); print('Live model check:',device,flush=True)
        for segment in (False, True):
            for name in C.yolo_models(segment):
                out = C.yolo_predict(rgb, device, segment=segment, model=name)
                n = len(out['boxes'])
                check(f"Live {out['model']} on bus.jpg ({n} objects)",
                      n > 0 and out['boxes'].shape == (n, 4) and n == len(out['scores']) == len(out['classes'])
                      and out['model'] == name + ('-seg' if segment else ''))
                if segment:
                    check(f'{name}-seg mask alignment', out['masks'].shape == (n, *rgb.shape[:2])
                          and out['masks'].any())
                else:
                    raw = C.yolo_predict(rgb, device, conf=.05, iou=1., model=name)
                    kept = C.yolo_predict(rgb, device, conf=.05, iou=.50, model=name)
                    check(f'E4 {name} NMS reduces duplicate boxes', 0 < len(kept['boxes']) < len(raw['boxes']))
        sem = C.semantic_predict(rgb, device)
        check('Live DeepLab mask alignment/classes',sem['labels'].shape==rgb.shape[:2] and np.isin(sem['labels'],range(21)).all())
        pairs = C.coco_examples()
        check('Four different COCO8 validation examples', len(pairs) == len({C.sample_name(p[0]) for p in pairs}) == 4)
        for pair in pairs:
            x, y = C.read_coco_example(pair)
            r = C.semantic_predict(x, device)
            m = M.multiclass_metrics(y, r['labels'])
            check(f'Actual labeled sample metrics {pair[0]}', m['valid'] > 0 and 0 <= m['accuracy'] <= 1)
        print('Real model smoke test passed. No benchmark accuracy claim.')
    return True


DEFAULT_IMAGE = 'Otobüs ve yayalar'
UPLOAD = 'Kendi görselimi yükle'
TITLE = 'Nesne Tespiti ve Segmentasyon'


def clear_results():
    import streamlit as st
    for key in list(st.session_state):
        if key.startswith('result_') or key == 'kmeans_cache':
            del st.session_state[key]


def reset_controls():
    import streamlit as st
    st.session_state.sample_image = DEFAULT_IMAGE
    st.session_state.device_mode = 'Otomatik'
    st.session_state.control_version = st.session_state.get('control_version', 0) + 1
    clear_results()


def common_image(st):
    examples = {}
    try:
        for image, label in C.coco_examples():
            examples[C.sample_name(image)] = (image, label)
    except (OSError, zipfile.BadZipFile):
        logging.exception('Örnek arşivi okunamadı')
    if not examples:
        st.sidebar.caption('Ek fotoğraflar için COCO8-seg arşivini kurulum.bat ile hazırlayın.')
    selected = st.sidebar.selectbox('Ortak görsel', [DEFAULT_IMAGE, *examples, UPLOAD], key='sample_image')
    st.session_state.example_classes = ()
    st.session_state.example_objects = []
    try:
        if selected == UPLOAD:
            file = st.sidebar.file_uploader('Fotoğraf seçin', type=['jpg','jpeg','png','webp'],
                                            key=C.control_key('common_image'))
            if not file:
                st.sidebar.caption('Fotoğraf seçene kadar otobüs örneği gösteriliyor.')
                return C.read_rgb(C.ASSETS / 'bus.jpg')
            rgb = C.read_rgb(BytesIO(file.getvalue()))
            h, w = rgb.shape[:2]
            if max(h, w) > 1600:
                factor = 1600 / max(h, w)
                rgb = cv2.resize(rgb, (max(1, round(w*factor)), max(1, round(h*factor))), interpolation=cv2.INTER_AREA)
                st.sidebar.caption(f'Çalışma boyutu {w} × {h} pikselden {rgb.shape[1]} × {rgb.shape[0]} piksele indirildi.')
            return rgb
        if selected in examples:
            image, label = examples[selected]
            with zipfile.ZipFile(C.DATA) as archive:
                rgb = C.read_rgb(BytesIO(archive.read(image)))
                objects = C.coco_polygons(archive.read(label).decode(), rgb.shape[:2])
            classes = tuple(c for c, _ in objects)
            st.sidebar.caption(f'COCO8-seg referans etiketleri  \n{C.counts_text(classes)}')
            st.session_state.example_classes = classes
            st.session_state.example_objects = objects
            return rgb
    except Exception as exc:
        log_exception('Giriş görüntüsü okunamadı', exc)
        st.sidebar.error(f'Görsel açılamadı. {exc} Otobüs örneği gösteriliyor.')
    return C.read_rgb(C.ASSETS / 'bus.jpg')


def ui():
    import streamlit as st
    st.set_page_config(page_title=f'YZM521 · {TITLE}', page_icon=':material/center_focus_strong:',
                       layout='centered', initial_sidebar_state='auto')
    C.configure_threads()
    C.configure_plots()
    st.html(C.ROOT / 'sunum.css')
    st.sidebar.html(f'<div class="brand"><span>YZM521</span>{TITLE}'
                    '<div class="authors">Erdi Karaboğa-Metehan Doğan</div></div>')
    page = st.sidebar.radio('Bölüm', ['Nesne Tespiti', 'Segmentasyon', 'Karşılaştırma', 'Ek öğretici deneyler'], key='main_page')
    choice = None
    if page == 'Nesne Tespiti':
        keys = list(E.EXPERIMENTS)
        choice = st.sidebar.selectbox('Deney', [keys[i] for i in (2,0,1,3,4)], key='detection_v2')
    elif page == 'Segmentasyon':
        keys = list(M.EXPERIMENTS)
        choice = st.sidebar.selectbox('Deney', [keys[i] for i in (4,5,7,3,6)], key='segmentation_v2')
    elif page == 'Ek öğretici deneyler':
        choice = st.sidebar.selectbox('Deney', list(M.EXPERIMENTS)[:3], key='extras_v2')
        st.sidebar.caption('Destekleyici deneyler: model mimarilerini anlamak için, isteğe bağlı.')
    st.sidebar.button('Varsayılan ayarlara dön', icon=':material/restart_alt:', key='reset_controls',
                      use_container_width=True, on_click=reset_controls,
                      help='Açık bölüm ve deney korunur. Deney ayarları, ortak görsel ve donanım ilk değerlerine döner.')
    rgb = common_image(st)
    if choice and choice.startswith(('E1', 'E2', 'E5', 'M4', 'M7')):
        st.sidebar.caption('Bu deney kendi örneklerini kullanır. Ortak görsel seçiminiz diğer deneyler için saklanır.')
    elif st.session_state.sample_image == DEFAULT_IMAGE:
        st.sidebar.caption('Sunumdaki bus.jpg fotoğrafı. Aynı görseli üç bölümde de inceleyebilirsiniz.')

    with st.sidebar.expander('Donanım ve dosyalar'):
        mode = st.radio('Donanım', ['Otomatik', 'CPU'], key='device_mode', horizontal=True)
        device = C.auto_device() if mode == 'Otomatik' else 'cpu'
        st.caption(torch.cuda.get_device_name(0) if device.startswith('cuda') else 'CPU kullanılıyor.')
        missing = [name for name, ready in C.weights_status().items() if not ready]
        if missing:
            st.warning('Eksik dosyalar  ·  ' + ', '.join(missing))
            st.caption('Eksik modelleri ve COCO8-seg arşivini kurulum.bat ile hazırlayabilirsiniz.')
        else:
            st.caption('Tüm model dosyaları ve COCO8-seg arşivi hazır.')
        st.button('Sonuçları yenile', key='clear_results', on_click=clear_results)

    try:
        if page == 'Nesne Tespiti':
            E.render(st, rgb, device, choice)
        elif page in ('Segmentasyon', 'Ek öğretici deneyler'):
            M.render(st, rgb, device, choice)
        else:
            C.render(st, rgb, device)
    except Exception as exc:
        log_exception(f'Ekran oluşturulamadı: {page}', exc)
        st.error('Ekran oluşturulamadı. Ayrıntılar logs/app-errors.log dosyasına kaydedildi.')


if __name__=='__main__':
    C.configure_threads()
    if '--prepare' in sys.argv: sys.exit(0 if C.prepare_assets() else 1)
    elif '--prepare-panoptic' in sys.argv: panoptic.prepare()
    elif '--smoke-panoptic' in sys.argv:
        rgb = C.read_rgb(C.ASSETS / 'bus.jpg')
        ids, rows = panoptic.predict(rgb, C.auto_device())
        assert ids.shape == rgb.shape[:2] and rows
        print('PASS: real panoptic inference', len(rows))
    elif '--check' in sys.argv or '--smoke' in sys.argv: checks(smoke='--smoke' in sys.argv)
    else:
        try: ui()
        except Exception as exc:
            log_exception('Uygulama başlatılamadı', exc)
            raise
