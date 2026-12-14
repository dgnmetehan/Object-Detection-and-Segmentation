"""Nesne tespiti deneyleri: ortak notebook §1–4 ve §6'dan sadeleştirilmiş deneyler."""
import importlib
import inspect
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch
C = importlib.import_module('ortak')


def xywh_to_xyxy(b):
    cx,cy,w,h = np.asarray(b,dtype=float)
    return np.array([cx-w/2,cy-h/2,cx+w/2,cy+h/2])


def xyxy_to_xywh(b):
    x1,y1,x2,y2 = np.asarray(b,dtype=float)
    return np.array([(x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1])


def box_counts(a,b):
    a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite([a,b]).all() or np.any(a[2:]<a[:2]) or np.any(b[2:]<b[:2]):
        raise ValueError('Geçersiz xyxy kutusu')
    inter=float(np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2]))))
    union=float(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter)
    return inter,union


def iou(a,b):
    inter,union=box_counts(a,b)
    return inter/union if union>0 else 0.


def nms(kutular, skorlar, esik=.5, classes=None, trace=False):
    """Suppress only IoU > threshold, matching torchvision.ops.nms."""
    boxes=np.asarray(kutular,dtype=float).reshape(-1,4)
    scores=np.asarray(skorlar,dtype=float)
    if len(boxes)!=len(scores) or not np.isfinite(scores).all() or not 0<=esik<=1:
        raise ValueError('Geçersiz NMS girdisi')
    if np.any(boxes[:,2:]<boxes[:,:2]) or not np.isfinite(boxes).all(): raise ValueError('Geçersiz kutu')
    classes=np.zeros(len(boxes),int) if classes is None else np.asarray(classes)
    if len(classes)!=len(boxes): raise ValueError('Sınıf sayısı uyuşmuyor')
    sira=np.argsort(-scores,kind='stable'); secilen=[]; log=[]
    while len(sira):
        i=int(sira[0]); secilen.append(i); sil=[]; kal=[]
        for j in sira[1:]:
            j=int(j)
            if classes[i]==classes[j] and iou(boxes[i],boxes[j])>esik: sil.append(j)
            else: kal.append(j)
        log.append((i,sil,kal)); sira=np.array(kal,dtype=int)
    return (secilen,log) if trace else secilen


def nms_sample():
    rng=np.random.default_rng(0); boxes=[]; scores=[]
    for m in [np.array([120,150,260,330]),np.array([300,120,420,300])]:
        for _ in range(6):
            boxes.append(m+rng.normal(0,12,4)); scores.append(rng.uniform(.55,.95))
    return np.array(boxes),np.array(scores)


def ap_hesapla(recall,precision):
    r=np.r_[0,np.asarray(recall,dtype=float),1]
    p=np.r_[1,np.asarray(precision,dtype=float),0]
    p=np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum(np.diff(r)*p[1:])),r,p


def pr_sample(c_tp=False):
    # Ortak notebook §6: sabit IoU=0.5 eşleştirmesinden gelen öğretici TP/FP etiketleri.
    scores=np.array([.95,.91,.84,.77,.70,.62,.51,.40]); tp=np.array([1,1,int(c_tp),1,0,1,0,0]); gt=5
    cum_tp=np.cumsum(tp); cum_fp=np.cumsum(1-tp)
    p=cum_tp/np.arange(1,len(tp)+1); r=cum_tp/gt
    return scores,tp,cum_tp,cum_fp,p,r,gt


def _axes(ax, limit=500):
    ax.set(xlim=(0,limit),ylim=(limit,0),aspect='equal',xlabel='x (px)',ylabel='y (px)')
    ax.grid(alpha=.15)


def _rect(ax,b,color,label=None,fill=False,ls='-',lw=2.2):
    x,y,x2,y2=b
    ax.add_patch(Rectangle((x,y),x2-x,y2-y,facecolor=color if fill else 'none',edgecolor=color,
                           linewidth=lw,linestyle=ls,alpha=.26 if fill else 1,label=label))


def experiment_iou(st):
    st.markdown('**Kutular ne zaman eşleşir?** Genişlik ve yüksekliği 200 bırakın. '
                'x₁ ve y₁ değerlerini 50 yapın, sonra yalnızca x₁ değerini artırın.')
    a = np.array([50, 50, 250, 250])
    c1, c2, c3, c4 = st.columns(4)
    x = c1.slider('Tahmin x₁', 0, 280, 100, 5, key=C.control_key('e1_x'))
    y = c2.slider('Tahmin y₁', 0, 280, 80, 5, key=C.control_key('e1_y'))
    w = c3.slider('Genişlik', 20, 220, 200, 5, key=C.control_key('e1_w'))
    h = c4.slider('Yükseklik', 20, 220, 200, 5, key=C.control_key('e1_h'))
    b = np.array([x, y, x + w, y + h])
    inter, union = box_counts(a, b)
    v = iou(a, b)

    plot, summary = st.columns([1.2, 1])
    with plot:
        fig, ax = plt.subplots(figsize=(4.4, 4.1))
        _axes(ax)
        if inter:
            both = np.r_[np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])]
            _rect(ax, both, C.PURPLE, fill=True)
        _rect(ax, a, C.TEAL, lw=3)
        _rect(ax, b, C.ORANGE, ls='--', lw=3)
        fig.tight_layout(pad=.4)
        C.show_figure(st, fig, 'E1_kutu_iou')
    with summary:
        st.caption('Turkuaz kutu referansı, turuncu kesikli kutu tahmini gösterir. Mor alan kesişimdir.')
        st.metric('IoU · Kesişim / birleşim', f'{v:.3f}'.replace('.', ','))
        st.write(f'{inter:,.0f} px² / {union:,.0f} px²'.replace(',', '.'))
        st.markdown('**Eşleşti (TP)** · IoU ≥ 0,50' if v >= .5 else '**Eşleşmedi (FP)** · IoU < 0,50')
        st.caption('Tahminin sınıfını doğru kabul ediyoruz. Bu referans kutuyla daha önce hiçbir tahmin eşleşmedi.')

    C.show_explanation(st, """- **Konum** için sol üst köşeyi değiştirin. x₁ artınca kutu sağa, y₁ artınca aşağı kayar.
- **Boyut** için genişlik ve yüksekliği değiştirin. Tahmin referansı tamamen kapsasa bile fazladan alan birleşimi büyütür ve IoU düşer.
- **Eşleşme** için bu deneyde IoU en az 0,50 olmalı. Eşleşme olmazsa tahmin yanlış pozitiftir (FP) ve tek gerçek nesne kaçırılmış olur (FN).""")

    st.markdown('**Aynı kutunun üç gösterimi**')
    st.caption('YOLO etiketi için merkez ve boyutu görüntünün genişliğine ve yüksekliğine böleriz. Burada ikisi de 500 piksel.')
    rows = []
    for name, box in [('Referans', a), ('Tahmin', b)]:
        center = xyxy_to_xywh(box)
        rows.append({'Kutu': name, 'x₁ y₁ x₂ y₂': ' '.join(map(str, box)),
                     'cx cy w h (px)': ' '.join(f'{n:g}' for n in center),
                     'YOLO (0–1)': ' '.join(f'{n:.3f}' for n in center / 500)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    try:
        from torchvision.ops import box_iou
        tv = box_iou(torch.tensor(a[None, :], dtype=torch.float32),
                     torch.tensor(b[None, :], dtype=torch.float32)).item()
        st.caption(f'NumPy = {v:.6f} · torchvision.ops.box_iou = {tv:.6f}')
    except Exception as exc:
        logging.exception('E1 torchvision karşılaştırması başarısız')
        st.warning(f'Torchvision karşılaştırması yapılamadı. {exc}')
    C.show_code(st, inspect.getsource(xyxy_to_xywh) + '\n' + inspect.getsource(xywh_to_xyxy)
                + '\n' + inspect.getsource(box_counts) + '\n' + inspect.getsource(iou)
                + f'\ngercek = np.array({a.tolist()})\ntahmin = np.array({b.tolist()})'
                + '\nprint(iou(gercek, tahmin))\nprint(xyxy_to_xywh(tahmin) / 500)')


def experiment_nms(st):
    st.markdown('**Aynı nesne neden birkaç kez sayılıyor?** Güven sınırını 0,55’te tutun. '
                'NMS IoU eşiğini önce 1,00 sonra 0,50 yapıp kalan kutuları karşılaştırın.')
    boxes, scores = nms_sample()
    a, b = st.columns(2)
    threshold = a.slider('NMS IoU eşiği', 0., 1., .5, .05, key=C.control_key('e2_iou'))
    min_score = b.slider('Güven alt sınırı', 0., 1., .55, .05, key=C.control_key('e2_min_score'))
    a, b = st.columns(2)
    aware = a.checkbox('Sınıf bazlı NMS', True, key=C.control_key('e2_aware'))
    add = b.checkbox('Farklı sınıftan bir kutu ekle', False, key=C.control_key('e2_add'))
    cls = np.zeros(len(boxes), int)
    if add:
        boxes = np.vstack([boxes, [122, 152, 262, 332]])
        scores = np.r_[scores, .92]
        cls = np.r_[cls, 1]

    valid = np.flatnonzero(scores >= min_score)
    bx, sc, cl = boxes[valid], scores[valid], cls[valid]
    keep, log = nms(bx, sc, threshold, cl if aware else None, True)
    if not log:
        st.info('Güven filtresi bütün kutuları eledi. NMS adımlarını görmek için güven alt sınırını düşürün.')
    else:
        st.markdown(f'Güven filtresinden **{len(valid)} kutu** geçti. '
                    f'NMS tüm adımların sonunda **{len(valid) - len(keep)} kutuyu eliyor**, '
                    f'**{len(keep)} kutu** kalıyor.')
        step = st.slider('Gösterilecek seçim adımı', 0, len(log), len(log), key=C.control_key('e2_step'))
        removed = {j for _, sil, _ in log[:step] for j in sil}
        kept = {i for i, _, _ in log[:step]}
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.3))
        for ax, title in zip(axes, ['Güven filtresinden sonra', f'NMS · {step} / {len(log)} adım']):
            _axes(ax, 480)
            ax.set(xlim=(50, 475), ylim=(395, 50), xlabel='', ylabel='', title=title)
            ax.tick_params(labelsize=9)
        # Keep labels outside the boxes so that close candidates remain legible.
        for j, box in enumerate(bx):
            _rect(axes[0], box, C.PURPLE if cl[j] else C.TEAL, lw=1.6)
            if j not in kept:
                if j in removed:
                    _rect(axes[1], box, C.ORANGE, ls='--', lw=1.2)
                else:
                    _rect(axes[1], box, '#94A3B8', lw=1.2)
        for j in kept:
            _rect(axes[1], bx[j], C.PURPLE if cl[j] else C.TEAL, lw=2.6)
        fig.tight_layout(pad=.6)
        C.show_figure(st, fig, 'E2_nms')
        st.caption('Sağda turuncu kesikler elenen, gri çizgiler sırada bekleyen kutulardır. '
                   'Turkuaz ve mor çizgiler seçilen kutuların sınıfını gösterir.')
        if step:
            i, sil, kal = log[step - 1]
            score = f'{sc[i]:.3f}'.replace('.', ',')
            st.write(f'Bu adımda kalan en yüksek skor {score}. '
                     f'NMS bu kutuyu seçti, {len(sil)} kutuyu eledi. Sırada {len(kal)} kutu var.')
        else:
            st.write('Henüz seçim yapılmadı. İlk adımda NMS en yüksek güven skorlu kutuyu seçer.')
        with st.expander('Adım adım kutu numaraları ve güven skorları'):
            rows = [{'Adım': n, 'Seçilen kutu': int(valid[i] + 1), 'Güven': round(sc[i], 3),
                     'Elenen kutular': ', '.join(str(valid[j] + 1) for j in sil) or '—'}
                    for n, (i, sil, _) in enumerate(log, 1)]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    C.show_explanation(st, """- **Güven alt sınırı** ilk filtredir. Sınırı yükselttiğinizde düşük skorlu kutular NMS aşamasına ulaşamaz.
- **NMS IoU eşiği** iki tahminin örtüşmesini sınırlar. Seçilen kutuyla IoU değeri eşiği aşan daha düşük skorlu adaylar elenir. Çok düşük eşik yan yana duran gerçek nesnelerden birini de eleyebilir.
- **Sınıf bazlı NMS** yalnızca aynı sınıftaki kutuları karşılaştırır. Farklı sınıftan mor kutuyu ekleyin ve bu seçeneği kapatın. İki sınıf artık birbirinin kutularını da eleyebilir.""")
    try:
        from torchvision.ops import batched_nms
        expected = batched_nms(torch.tensor(bx, dtype=torch.float32),
                               torch.tensor(sc, dtype=torch.float32),
                               torch.tensor(cl if aware else np.zeros(len(cl), int)), threshold).tolist()
        st.caption('NumPy ve torchvision aynı kutuları seçti.' if sorted(keep) == sorted(expected)
                   else 'NumPy ve torchvision seçimleri farklı. Sınır değerlerini kontrol edin.')
    except Exception as exc:
        logging.exception('E2 torchvision NMS karşılaştırması başarısız')
        st.warning(f'Torchvision karşılaştırması yapılamadı. {exc}')
    C.show_code(st, inspect.getsource(nms) + '\n' + inspect.getsource(nms_sample)
                + '\nkutular, skorlar = nms_sample()\nsiniflar = np.zeros(len(kutular), int)'
                + ('\nkutular = np.vstack([kutular, [122, 152, 262, 332]])'
                   '\nskorlar = np.r_[skorlar, .92]\nsiniflar = np.r_[siniflar, 1]' if add else '')
                + f'\ngecerli = skorlar >= {min_score}'
                + f'\nsecilen = nms(kutular[gecerli], skorlar[gecerli], {threshold}, '
                + ('siniflar[gecerli]' if aware else 'None') + ')\nprint(np.flatnonzero(gecerli)[secilen] + 1)')


def experiment_yolo(st, rgb, device, compare=False):
    key = 'e4' if compare else 'e3'
    model = C.yolo_selector(st, key)
    if compare:
        a, b = st.columns(2)
        control = a.radio('Değişen eşik', ['Güven', 'NMS IoU'], horizontal=True, key=C.control_key('e4_control'))
        if control == 'Güven':
            reference = (.25, .70)
            conf = b.slider('Güven eşiği', .05, .95, .90, .05, key=C.control_key('e4_conf'))
            iou_threshold = .70
            st.markdown('**NMS IoU iki tarafta da 0,70.** Güveni artırınca hangi gerçek nesneler kayboluyor?')
            selected = conf
        else:
            reference = (.05, 1.)
            conf = .05
            iou_threshold = b.slider('NMS IoU eşiği', .05, 1., .50, .05, key=C.control_key('e4_iou'))
            st.markdown('**Güven iki tarafta da 0,05.** Solda NMS hiçbir adayı bastırmıyor. '
                        'Sağdaki eşiği düşürüp tekrarları izleyin.')
            selected = iou_threshold
        initial = reference[0] if control == 'Güven' else reference[1]
        base_label = f'{control} {initial:.2f}'.replace('.', ',')
        new_label = f'{control} {selected:.2f}'.replace('.', ',')
    else:
        st.markdown(f'{model} **80 COCO sınıfı** arasından tahmin yapar. '
                    'Güven eşiğini 0,90’a çıkarın. Hangi kutular kayboluyor?')
        conf, iou_threshold = C.yolo_controls(st, key)

    def picture(r):
        return C.box_plot_rgb(rgb, r['boxes'], r['names'], r['scores'])

    ref = None
    if compare:
        ref = C.yolo_result(st, rgb, device, *reference, model=model, reference=True)
    last = C.yolo_result(st, rgb, device, conf, iou_threshold, model)
    if last is not None:
        n = len(last['boxes'])
        left = ('Girdi · ' + str(rgb.shape[1]) + ' × ' + str(rgb.shape[0]) + ' px', rgb)
        if ref is not None:
            left = (f"{base_label} · {len(ref['boxes'])} kutu", picture(ref))
        caption = new_label if compare else model
        C.show_images(st, [left, (f'{caption} · {n} kutu', picture(last))], f'{key}_{model}')
        if ref is not None:
            delta = n - len(ref['boxes'])
            change = (f'{abs(delta)} kutu elendi' if delta < 0 else
                      f'{delta} kutu daha görünüyor' if delta else 'Kutu sayısı aynı kaldı')
            st.markdown(f'**{change}.** {C.prediction_summary(last)}')
            if control == 'NMS IoU':
                st.caption('NMS aynı sınıftaki kutuları karşılaştırır. Fazla kutu aynı nesnenin tekrar sayılmasına, '
                           'çok düşük eşik de komşu nesnelerin elenmesine yol açabilir. '
                           'Slayt 28’deki sayılar önceki çalışmaya aittir. Buradaki sayılar anlık tahminlerdir.')
            else:
                st.caption('Güven eşiği düşük skorlu tahminleri eler. Kaç doğru tahminin kaldığını '
                           'bilmek için referans kutular gerekir.')
        else:
            st.markdown('**Modelin buldukları**  ·  ' + C.prediction_summary(last))
            st.caption('Her kutu sınıfı, konumu ve güven skorunu gösterir. NMS aynı sınıftaki tekrarlı kutuları eler. '
                       'NMS eşiğini yükseltmek daha fazla örtüşmeye izin verir.')
    else:
        st.image(rgb, caption='Girdi', width=240)
    C.yolo_guide(st)
    C.scope(st, 'detect')
    if last is not None:
        with st.expander('Kutu koordinatları, güven skorları ve süre'):
            table = C.result_table(last)
            if len(table):
                options = sorted(set(last['names']))
                classes = st.multiselect('Yalnızca tabloda gösterilecek sınıflar', options, default=options,
                                         key=C.control_key(key+'_filter'))
                table = table[table['Sınıf'].isin(classes)]
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.caption('x₁ ve y₁ sol üst köşeyi, x₂ ve y₂ sağ alt köşeyi piksel cinsinden gösterir.')
            st.download_button('Tespit tablosu CSV', table.to_csv(index=False).encode('utf-8-sig'),
                               f'{key}_{model}_tespit.csv', 'text/csv')
            timing = f"Seçilen eşikler {last['elapsed']:.1f} ms"
            if ref is not None:
                timing = f"Sabit eşikler {ref['elapsed']:.1f} ms · " + timing
            st.caption(timing + ' · Son çalışmanın süresi, model yükleme hariç.')
    C.show_recorded(st, rgb)
    C.show_code(st, C.yolo_code(model, device, conf, iou_threshold))


def experiment_pr(st):
    st.markdown('**Güven eşiğini 0,50’den 0,90’a çıkarın.** Kaç gerçek nesneyi kaçırdık? '
                'Mor nokta hareket ederken AP neden sabit kalıyor?')
    st.caption('Slayttaki tek sınıflı örnekte 5 gerçek nesne ve 8 tahmin var. '
               'Doğru eşleşme için IoU eşiği 0,50 olarak sabit.')
    threshold = st.slider('Güven eşiği', 0., 1., .5, .01, key=C.control_key('e5_conf'))
    alt = st.checkbox('C tahminini doğru eşleşme (TP) olarak say', False, key=C.control_key('e5_alt'))
    scores, tp, ct, cf, p, r, gt = pr_sample(alt)
    ap, rr, pp = ap_hesapla(r, p)
    valid = scores >= threshold
    t = int(tp[valid].sum())
    f = int(valid.sum() - t)
    fn = gt - t
    a, b, c, d = st.columns(4)
    a.metric('Kesinlik', f'{t/(t+f):.3f}'.replace('.', ',') if t + f else '—')
    b.metric('Duyarlılık', f'{t/gt:.3f}'.replace('.', ','))
    c.metric('Kaçan (FN)', fn)
    d.metric('AP@0,5', f'{ap:.3f}'.replace('.', ','))
    if valid.any():
        st.write(f'Eşiği geçen {t + f} tahminin {t} tanesi doğru (TP), {f} tanesi yanlış (FP). '
                 f'{gt} gerçek nesneden {t} tanesini bulduk.')
    else:
        st.write('Eşiği geçen tahmin yok. Kesinlik tanımsız, duyarlılık sıfır.')
    st.caption('AP tüm güven sıralamasını kullanır. C tahmininin sonucunu değiştirirseniz eğri ve altındaki alan değişir.')

    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(r, p, 'o-', color=C.TEAL, label='Tahminler')
    ax.step(rr, pp, where='pre', color=C.ORANGE, label='Kesinlik zarfı')
    ax.fill_between(rr, pp, step='pre', color=C.ORANGE, alpha=.14)
    if valid.any():
        ax.scatter(r[valid][-1], p[valid][-1], s=115, c=C.PURPLE, zorder=6, label='Seçilen eşik')
    ax.set(xlim=(0, 1.03), ylim=(0, 1.08), xlabel='Duyarlılık (Recall)', ylabel='Kesinlik (Precision)')
    ax.grid(alpha=.2)
    ax.legend(loc='lower left', fontsize=10)
    fig.tight_layout(pad=.6)
    C.show_figure(st, fig, 'E5_pr_ap')

    C.show_explanation(st, """- **Kesinlik** bulduğumuz nesnelerin ne kadarının doğru olduğunu gösterir. Hesabı TP / (TP + FP).
- **Duyarlılık** gerçek nesnelerin ne kadarını bulduğumuzu gösterir. Hesabı TP / (TP + FN). Güven eşiği yükseldiğinde doğru bir tahmin de elenebilir.
- **AP@0,5** tüm güven eşiklerindeki kesinlik zarfının altında kalan alandır. Buradaki 0,5 kutu eşleştirmede kullanılan IoU eşiğidir. Bu öğretici hesap tek bir sınıfa aittir. COCO değerlendirmesi birden çok sınıfı ve IoU eşiğini kapsar.""")
    table = pd.DataFrame({'Tahmin': list('ABCDEFGH'), 'Güven': scores, 'Sonuç': np.where(tp, 'TP', 'FP'),
                          'Küm. TP': ct, 'Küm. FP': cf, 'Kesinlik': p.round(3), 'Duyarlılık': r.round(3),
                          'Seçildi': valid})
    st.dataframe(table, hide_index=True, use_container_width=True)
    st.caption('Her satır o satıra kadar biriken tahminleri özetler. Bu örnekteki eşleşmeleri önceden belirledik.')
    C.show_code(st, inspect.getsource(pr_sample) + '\n' + inspect.getsource(ap_hesapla)
                + f'\nscore, tp, ct, cf, p, r, gt = pr_sample(c_tp={alt})'
                + '\nap, _, _ = ap_hesapla(r, p)\nprint(ap)')


EXPERIMENTS = {
    'E1 · Kutu ve IoU': (experiment_iou, 'Kutuların örtüşmesi', '7, 9'),
    'E2 · NMS adımları': (experiment_nms, 'Yinelenen kutuları eleme', '28'),
    'E3 · YOLO': (experiment_yolo, 'YOLO ile nesne tespiti', '6, 20–21'),
    'E4 · Eşik karşılaştırması': (experiment_yolo, 'Eşikler hangi kutuları eliyor?', '28–29'),
    'E5 · Kesinlik ve AP': (experiment_pr, 'Kesinlik, duyarlılık ve AP', '29–30'),
}


def render(st, rgb, device, choice):
    experiment, title, slides = EXPERIMENTS[choice]
    C.lesson_header(st, 'NESNE TESPİTİ', title, slides)
    goal, action, takeaway = {'E1': ('Kutu örtüşmesini ölç', 'Konumu değiştir', 'IoU konum ve boyuta bağlıdır.'), 'E2': ('Tekrarlanan kutuları ele', 'NMS eşiğini değiştir', 'Düşük eşik daha agresif eleme yapar.'), 'E3': ('Gerçek model çıktısını oku', 'Güven eşiğini değiştir', 'Kutu, sınıf ve güven farklı bilgilerdir.'), 'E4': ('Eşik etkisini karşılaştır', 'Güveni değiştir', 'Daha az kutu daha yüksek doğruluk demek değildir.'), 'E5': ('Tahmin başarısını ölç', 'Güven eşiğini değiştir', 'Precision ve recall arasındaki ilişkiyi izle.')}[choice[:2]]
    st.caption(f'**Amaç:** {goal} · **Dene:** {action} · **Öğren:** {takeaway}')
    if experiment is experiment_yolo:
        experiment(st, rgb, device, compare=choice.startswith('E4'))
    else:
        experiment(st)



