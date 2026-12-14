"""Segmentasyon deneyleri: klasik yöntemler, FCN işlemleri, U-Net, DeepLab, YOLO ve metrikler."""
import importlib
import inspect
import logging
from io import BytesIO
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
import unet
C=importlib.import_module('ortak')
E=importlib.import_module('tespit')


def kmeans_segment(rgb,k):
    # For fast interactive use, train on a resized RGB image and assign all pixels.
    h,w=rgb.shape[:2]; scale=min(1,300/max(h,w)); small=cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    pixels=small.reshape(-1,3).astype(np.float32)
    if len(pixels)<k: raise ValueError('Küme sayısı örnek piksel sayısından büyük.')
    cv2.setRNGSeed(521)
    _,_,centers=cv2.kmeans(pixels,k,None,(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,.1),3,cv2.KMEANS_PP_CENTERS)
    data=rgb.reshape(-1,3).astype(np.float32); labels=np.empty(len(data),dtype=np.int32)
    for i in range(0,len(data),50000):
        batch=data[i:i+50000]
        labels[i:i+len(batch)]=((batch[:,None,:]-centers[None,:,:])**2).sum(axis=2).argmin(1)
    return np.rint(centers[labels]).clip(0,255).astype(np.uint8).reshape(rgb.shape),centers


def binary_counts(gt,pred):
    gt,pred=np.asarray(gt,dtype=bool),np.asarray(pred,dtype=bool)
    if gt.shape!=pred.shape or not gt.size: raise ValueError('Aynı boyutta boş olmayan maskeler gerekir.')
    return int((gt&pred).sum()),int((~gt&pred).sum()),int((gt&~pred).sum()),int((~gt&~pred).sum())


def binary_metrics(gt,pred):
    tp,fp,fn,tn=binary_counts(gt,pred); den=tp+fp+fn; den2=2*tp+fp+fn
    # Both empty = undefined; exclude from means, never divide by zero.
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'iou':tp/den if den else np.nan,
            'dice':2*tp/den2 if den2 else np.nan,'accuracy':(tp+tn)/(tp+fp+fn+tn)}


def multiclass_metrics(gt,pred,n_classes=21,ignore=255,include_background=True):
    gt,pred=np.asarray(gt),np.asarray(pred)
    if gt.shape!=pred.shape or gt.ndim!=2: raise ValueError('GT ve tahmin H×W aynı boyutta olmalı.')
    if not np.issubdtype(gt.dtype,np.integer) or not np.issubdtype(pred.dtype,np.integer): raise ValueError('Sınıf indeksleri tamsayı olmalı.')
    if not np.all((gt==ignore)|((gt>=0)&(gt<n_classes))) or not np.all((pred>=0)&(pred<n_classes)):
        raise ValueError('Sınıf indeksleri geçersiz.')
    valid=gt!=ignore
    if not valid.any(): raise ValueError('Değerlendirilebilir piksel yok (tümü void).')
    # Row is actual, column is predicted. Keep counts for classes absent in GT but present in prediction.
    confusion=np.bincount(n_classes*gt[valid].astype(np.int64)+pred[valid].astype(np.int64),minlength=n_classes**2).reshape(n_classes,n_classes)
    tp=np.diag(confusion);fn=confusion.sum(1)-tp;fp=confusion.sum(0)-tp;union=tp+fp+fn
    iou=np.divide(tp,union,out=np.full(n_classes,np.nan),where=union>0)
    dice=np.divide(2*tp,2*tp+fp+fn,out=np.full(n_classes,np.nan),where=2*tp+fp+fn>0)
    keep=union>0
    if not include_background: keep[0]=False
    return {'confusion':confusion,'tp':tp,'fp':fp,'fn':fn,'iou':iou,'dice':dice,
            'accuracy':float(tp.sum()/confusion.sum()),'miou':float(iou[keep].mean()) if keep.any() else np.nan,
            'mdice':float(dice[keep].mean()) if keep.any() else np.nan,'keep':keep,'valid':int(valid.sum())}


def upsample_matrix(matrix,size,mode,align_corners=False):
    x=torch.tensor(matrix,dtype=torch.float32)[None,None]
    kw={'align_corners':align_corners} if mode=='bilinear' else {}
    return F.interpolate(x,size=(size,size),mode=mode,**kw)[0,0].numpy()


def transpose_contributions(values,kernel,stride=2,padding=0,output_padding=0):
    """1D, dilation=1, bias yok: giriş başına çıktıdaki katkı satırları."""
    if not (stride>=1 and padding>=0 and 0<=output_padding<stride): raise ValueError('Geçersiz stride/padding/output_padding')
    values=np.asarray(values,dtype=np.float32); kernel=np.asarray(kernel,dtype=np.float32)
    length=(len(values)-1)*stride-2*padding+len(kernel)+output_padding
    if length<=0: raise ValueError('Çıkış boyutu pozitif olmalı.')
    rows=np.zeros((len(values),length),dtype=np.float32); active=np.zeros_like(rows,dtype=bool)
    for i,v in enumerate(values):
        for j,k in enumerate(kernel):
            idx=i*stride-padding+j
            if 0<=idx<length: rows[i,idx]=v*k;active[i,idx]=True
    y=F.conv_transpose1d(torch.from_numpy(values)[None,None],torch.from_numpy(kernel)[None,None],stride=stride,padding=padding,output_padding=output_padding)[0,0].numpy()
    if not np.allclose(rows.sum(0),y,atol=1e-5): raise RuntimeError('Katkı toplamı PyTorch ile uyuşmadı.')
    return rows,active,y


def fmt(v): return '—' if not np.isfinite(v) else f'{v:.3f}'


def matrix(ax,arr,title):
    arr=np.asarray(arr);ax.imshow(arr,cmap='Blues',vmin=0,vmax=max(4,float(np.max(arr))))
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]): ax.text(j,i,f'{arr[i,j]:.2f}'.rstrip('0').rstrip('.'),ha='center',va='center',color='white' if arr[i,j]>2.8 else C.NAVY,fontsize=max(8,17-arr.shape[0]))
    ax.set_title(title,fontsize=12);ax.set_xticks([]);ax.set_yticks([])
    ax.set_xticks(np.arange(-.5,arr.shape[1],1),minor=True);ax.set_yticks(np.arange(-.5,arr.shape[0],1),minor=True);ax.grid(which='minor',color='white',lw=1.2);ax.tick_params(which='minor',bottom=False,left=False)


def experiment_classic(st,rgb):
    st.markdown("**Parlaklık bir nesneyi ayırmaya yeter mi?** Otsu’yu kapatıp eşiği 80’den 180’e çıkarın. "
                "Beyaz kalan bölgeleri K-means’in renk gruplarıyla karşılaştırın.")
    a,b=st.columns(2)
    auto=a.checkbox('Otsu otomatik eşik',True, key=C.control_key('m1_auto'))
    manual=b.slider('Manuel eşik',0,255,128,disabled=auto, key=C.control_key('m1_manual'))
    a,b=st.columns(2)
    morph=a.select_slider('Açma ve kapama çekirdeği (px)',options=[0,3,5,7,9,11],value=7, key=C.control_key('m1_morph'))
    k=b.slider('K-means küme sayısı',2,8,3, key=C.control_key('m1_k'))
    gray,threshold,mask=C.otsu_segment(rgb,None if auto else manual,morph)
    raw=100*np.mean(gray>threshold)
    final=f'{100*np.mean(mask>0):.1f}'.replace('.',',')
    effect=(f'{morph}×{morph} çekirdekle temizleme sonrası beyaz alan **%{final}**.'
            if morph else 'Çekirdek 0 olduğu için maske doğrudan eşikle oluştu.')
    raw_text=f'{raw:.1f}'.replace('.',',')
    st.write(f'**Eşik {threshold:.0f}** · Bu eşiği aşan piksel oranı %{raw_text}. {effect}')
    try:
        sig=(C.image_key(rgb),k)
        saved=st.session_state.get('kmeans_cache')
        if saved is None or saved[0]!=sig:
            saved=(sig,kmeans_segment(rgb,k))
            st.session_state['kmeans_cache']=saved
        clustered,centers=saved[1]
        C.show_images(st,[('Girdi',rgb),('İkili maske',mask),(f'{k} renk kümesi',clustered)],'M1')
        st.caption('Aynı renkteki farklı nesneler tek kümede toplanabilir. Küme sayısını artırmak, '
                   'aynı nesneyi gölgeli ve aydınlık bölgelerine ayırabilir.')
        with st.expander('K-means hangi renkleri seçti?'):
            st.write('K-means küçük bir örneklemden renk merkezlerini öğrenir. '
                     'Her pikseli RGB uzayında en yakın merkezin rengiyle gösteriyoruz.')
            st.dataframe(pd.DataFrame(np.rint(centers).astype(int),columns=['R','G','B']),
                         hide_index=True,use_container_width=True)
    except Exception as exc:
        logging.exception('M1 K-means başarısız')
        C.show_images(st,[('Girdi',rgb),('İkili maske',mask)],'M1_otsu')
        st.warning(f'K-means çalıştırılamadı. {exc}')
    C.show_explanation(st, '''- **Otsu** gri ton histogramından koyu ve açık pikselleri iki gruba ayıran eşiği seçer. Elle seçilen eşiği yükseltince daha az piksel beyaz kalır.
- **Açma** küçük beyaz parçaları temizler. **Kapama** küçük delikleri doldurur. Çekirdeği büyütürseniz ince ayrıntılar kaybolabilir. İşlemi kapatmak için 0’ı seçin.
- **K-means** benzer renkleri gruplar. K değeri kaç renk merkezi aranacağını belirler. Bu yöntemler “otobüs” veya “kişi” gibi sınıf adları üretmez.''')
    fig,ax=plt.subplots(figsize=(8,2.5))
    ax.hist(gray.ravel(),bins=256,range=(0,256),color=C.TEAL)
    ax.axvline(threshold,color=C.ORANGE,linewidth=2.5,label=f'Eşik = {threshold:.0f}')
    ax.set(xlabel='Parlaklık',ylabel='Piksel sayısı')
    ax.legend()
    fig.tight_layout()
    C.show_figure(st,fig,'M1_histogram')
    C.show_code(st,inspect.getsource(C.otsu_segment)+'\n'+inspect.getsource(kmeans_segment))


def experiment_sliding(st,rgb):
    st.markdown('**Bir pikselin çevresini ne kadar geniş görüyoruz?** Pencereyi büyütün. '
                'Ardından adımı 16’dan 8’e indirip kaç konuma bakmak gerektiğini izleyin.')
    h,w=rgb.shape[:2]
    scale=min(1,480/max(h,w))
    small=cv2.resize(rgb,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    h,w=small.shape[:2]
    a,b=st.columns(2)
    k=a.select_slider('Pencere kenarı (px)',[9,15,31,47,63,95],value=47, key=C.control_key('m2_window'))
    stride=b.select_slider('Adım (stride, px)',[1,2,4,8,16,32],value=16, key=C.control_key('m2_stride'))
    nr=(h-1)//stride+1
    nc=(w-1)//stride+1
    a,b=st.columns(2)
    cy=a.slider('Merkez satırı',0,max(1,nr-1),(nr-1)//2,key=C.control_key('win_y'),disabled=nr==1)
    cx=b.slider('Merkez sütunu',0,max(1,nc-1),(nc-1)//2,key=C.control_key('win_x'),disabled=nc==1)
    y=min(cy,nr-1)*stride
    x=min(cx,nc-1)*stride
    r=k//2
    padded=np.pad(small,((r,r),(r,r),(0,0)),mode='constant')
    patch=padded[y:y+k,x:x+k]
    overlap=round(100*max(0,k-stride)/k)
    note=(f'Komşu pencereler alanlarının **%{overlap}** kadarını paylaşır.'
          if nc>1 else 'Bu adımda yatay komşu yok.')
    st.write(f'**{nr} × {nc} = {nr*nc} konum** · {note}')
    fig,axes=plt.subplots(1,2,figsize=(8,3.4))
    ax=axes[0]
    ax.imshow(small)
    ax.add_patch(Rectangle((x-r-.5,y-r-.5),k,k,fill=False,edgecolor=C.ORANGE,lw=2.5))
    if nc>1:
        nx=x+stride if x+stride<w else x-stride
        ax.add_patch(Rectangle((nx-r-.5,y-r-.5),k,k,fill=False,edgecolor=C.TEAL,lw=2,ls='--'))
    ax.scatter(x,y,s=30,c='yellow',edgecolors='black')
    ax.set_title(f'Girdi · {h} × {w} px')
    ax.axis('off')
    axes[1].imshow(patch,interpolation='nearest')
    axes[1].scatter(r,r,s=60,c='yellow',edgecolors='black')
    axes[1].set_title(f'Seçilen pencere · {k} × {k} px')
    axes[1].axis('off')
    fig.tight_layout()
    C.show_figure(st,fig,'M2_window')
    st.caption('Sarı nokta hedef pikseli, turuncu çizgi çevresini gösterir. Adım küçüldükçe '
               'pencereler daha sık örtüşür. Her pencereyi ayrı işleyen bir ağ aynı bölgeyi tekrar hesaplar.')
    C.show_explanation(st, '''- **Pencere kenarı** hedef pikselin çevresinden ne kadar bilgi alacağımızı belirler. Görüntü dışını sıfırla dolduruyoruz.
- **Adım** iki eksende de geçerli. İki kat küçük adım, yeterince büyük bir görüntüde yaklaşık dört kat fazla konum verir. Kesikli çizgi yatay komşuyu gösterir.
- **Satır ve sütun** örnek konumu değiştirir. Toplam konum sayısı sabit kalır. Burada pencere sayısını hesaplıyoruz. Tam evrişimli ağlar komşu pikseller için ortak öznitelikler kullanır.''')

    st.markdown('#### Maksimum havuzlama')
    st.write('Her bölgeden en parlak pikseli alıyoruz. 2×2 havuzlamada 224×224 giriş, '
             '112×112 olur. Konum sayısı dörtte bire iner.')
    gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
    pool=st.select_slider('Havuzlama kenarı ve adımı (px)',[2,4,8,16],value=2, key=C.control_key('m2_pool'))
    if min(gray.shape)>=pool:
        x0=torch.from_numpy(gray.astype(np.float32))[None,None]
        low=F.max_pool2d(x0,kernel_size=pool,stride=pool)
        restored=F.interpolate(low,size=gray.shape,mode='nearest')[0,0].numpy().astype(np.uint8)
        h2,w2=low.shape[-2:]
        st.write(f'**{h*w} → {h2*w2} konum.** Son görüntüde boyutu geri kazanıyoruz. '
                 'Havuzlamada elenen ayrıntılar kayboluyor.')
        C.show_images(st,[(f'Gri girdi · {h}×{w}',gray),
                          (f'Havuzlama · {h2}×{w2}',low[0,0].numpy().astype(np.uint8)),
                          ('En yakın komşu',restored)],'M2_pool')
    else:
        st.warning('Bu görüntü için daha küçük bir havuzlama kenarı seçin.')
    C.show_code(st,f'''# RGB görüntüden pencereleri say ve seçilen konumu göster
h, w = small.shape[:2]
k, stride = {k}, {stride}
ny, nx = (h - 1) // stride + 1, (w - 1) // stride + 1
r = k // 2
padded = np.pad(small, ((r,r), (r,r), (0,0)))
x, y = {x}, {y}
patch = padded[y:y+k, x:x+k]

gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
x0 = torch.from_numpy(gray.astype(np.float32))[None, None]
low = F.max_pool2d(x0, kernel_size={pool}, stride={pool})
restored = F.interpolate(low, size=gray.shape, mode="nearest")''')


def experiment_upsampling(st,rgb):
    st.markdown('**Yeni pikseller nereden geliyor?** Çıktıyı 3×3 yapıp ortadaki sayıları karşılaştırın. '
                '4×4’e geçince köşe hizalamasını açıp kapatın.')
    a,b=st.columns(2)
    n=a.slider('Çıktının kenar uzunluğu',3,8,4, key=C.control_key('m3_size'))
    align=b.checkbox('Bilineer yöntemde köşeleri hizala',True, key=C.control_key('m3_align'))
    original=np.array([[1.,2.],[3.,4.]])
    nearest=upsample_matrix(original,n,'nearest')
    bilinear=upsample_matrix(original,n,'bilinear',align)
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    matrix(axes[0],original,'Girdi 2×2')
    matrix(axes[1],nearest,f'En yakın komşu {n}×{n}')
    matrix(axes[2],bilinear,f'Bilineer {n}×{n}')
    fig.tight_layout()
    C.show_figure(st,fig,'M3_interpolate')
    value=f'{bilinear[1,1]:.2f}'.rstrip('0').rstrip('.').replace('.',',')
    st.write(f'İkinci satırın ikinci hücresinde en yakın komşu **{nearest[1,1]:g}** değerini kopyaladı. '
             f'Bilineer yöntem çevredeki değerleri uzaklığa göre ağırlıklandırarak **{value}** buldu.')
    st.caption('Sınıf kimlikleri için en yakın komşu kullanılır. İki etiketin ortalaması geçersiz bir '
               'kimlik üretebilir. Renklerde ve sınıf skorlarında ara değerler anlamlıdır.')
    with st.expander('İki yöntemi fotoğrafta karşılaştır'):
        st.write('Fotoğrafı küçültüp yeniden büyütüyoruz. Köşe hizalaması bilineer yöntemin '
                 'örnekleme konumlarını değiştirir. Üstteki kenar ayarı yalnızca sayısal örneğe uygulanır.')
        h,w=rgb.shape[:2]
        s=min(1,640/max(h,w))
        h,w=max(1,round(h*s)),max(1,round(w*s))
        im=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_AREA)
        tensor=torch.from_numpy(im.transpose(2,0,1).copy()).float()[None]
        low=F.interpolate(tensor,size=(max(1,h//12),max(1,w//12)),mode='area')
        a=F.interpolate(low,size=(h,w),mode='nearest')[0].permute(1,2,0).numpy().clip(0,255).astype(np.uint8)
        b=F.interpolate(low,size=(h,w),mode='bilinear',align_corners=align)[0].permute(1,2,0).numpy().clip(0,255).astype(np.uint8)
        C.show_images(st,[('Girdi',im),('En yakın komşu',a),('Bilineer',b)],'M3_photo')

    st.markdown('#### Transpoze evrişim')
    st.write('**2 ve 3 aynı hücreye katkı verirse ne olur?** Adımı 2’den 3’e çıkarın. '
             'Ardından K katsayılarından birini değiştirin ve toplamı izleyin.')
    a,b,c=st.columns(3)
    stride=a.select_slider('Adım (stride)',[1,2,3,4],value=2, key=C.control_key('m3_stride'))
    padding=b.select_slider('Dolgu (padding)',[0,1] if stride==1 else [0,1,2],value=0, key=C.control_key('m3_padding'))
    opad=c.selectbox('Output padding',list(range(stride)),key=C.control_key(f'transpose_opad_{stride}'))
    d,e,f=st.columns(3)
    k1=d.number_input('K[0]',-4.,4.,1.,.5, key=C.control_key('m3_k1'))
    k2=e.number_input('K[1]',-4.,4.,2.,.5, key=C.control_key('m3_k2'))
    k3=f.number_input('K[2]',-4.,4.,1.,.5, key=C.control_key('m3_k3'))
    rows,active,y=transpose_contributions([2,3],[k1,k2,k3],stride,padding,opad)
    fig,ax=plt.subplots(figsize=(9,2.6))
    ax.axis('off')
    ax.set(xlim=(-1.85,len(y)+.15),ylim=(-.25,3.25))
    shared=active.sum(axis=0)>1
    for r,lab in enumerate(['2 × K','3 × K','Toplam']):
        ay=2-r
        ax.text(-.2,ay+.5,lab,ha='right',va='center',fontweight='bold')
        for j in range(len(y)):
            show=r==2 or active[r,j]
            color='#FDBA74' if shared[j] else '#BAE6E3' if show else '#A8B9CD'
            ax.add_patch(Rectangle((j,ay),.96,.96,facecolor=color,edgecolor=C.NAVY))
            v=y[j] if r==2 else rows[r,j]
            ax.text(j+.48,ay+.48,f'{v:g}'.replace('.',',') if show else '–',
                    ha='center',va='center',fontsize=14,color=C.NAVY)
    fig.tight_layout()
    C.show_figure(st,fig,'M3_transpose')
    if shared.any():
        idx=np.flatnonzero(shared)[0]
        expr=f'{rows[0,idx]:g} + ({rows[1,idx]:g}) = {y[idx]:g}'.replace('.',',')
        st.write(f'**{len(y)} çıktı hücresi.** Turuncu sütunlarda iki katkı toplanır. '
                 f'{idx+1}. sütundaki toplam **{expr}**.')
    else:
        st.write(f'**{len(y)} çıktı hücresi.** Bu ayarlarda iki girişin katkıları ayrı konumlara düşüyor.')
    with st.expander('Adım ve dolgu çıktı boyutunu nasıl belirler?'):
        st.markdown('**Adım** iki katkının başlangıçlarını ayırır. **Dolgu** arttıkça kenarlardan '
                    'kırpılan hücre sayısı artar. **Output padding** olası çıktı uzunlukları arasında '
                    'seçim yapar. K ağırlıkları hücre değerlerini değiştirir, uzunluk sabit kalır.')
        st.latex(r'L_{out}=(L_{in}-1)s-2p+k+output\_padding')
        st.write(f'(2 − 1) × {stride} − 2 × {padding} + 3 + {opad} = {len(y)}')
    with st.expander('4×4 → 2×2 → 4×4 dönüşümünde neler kaybolur?'):
        x=torch.arange(1.,17.).reshape(1,1,4,4)
        weight=torch.ones(1,1,3,3)
        z=F.conv2d(x,weight,stride=2,padding=1)
        zz=F.conv_transpose2d(z,weight,stride=2,padding=1,output_padding=1)
        st.write('Sabit örnekte 3×3 filtre, 2 adım ve 1 dolgu kullanıyoruz. '
                 'Transpoze evrişimde output padding 1 olunca boyut 4×4’e döner. '
                 'İlk ve son matrislerin değerlerini karşılaştırın.')
        for title,tensor in [('Girdi',x),('Evrişim',z),('Transpoze evrişim',zz)]:
            st.markdown(f'**{title}**')
            st.dataframe(pd.DataFrame(tensor[0,0].numpy()),use_container_width=True,hide_index=True)
    C.show_code(st,inspect.getsource(upsample_matrix)+'\n'+inspect.getsource(transpose_contributions))


def _binary_visual(mask): return (np.asarray(mask,dtype=np.uint8)*255)


def experiment_unet(st, device):
    st.markdown('**Eşik yükselince şeklin kenarları nasıl değişiyor?** Bu küçük U-Net, '
                'sentetik görüntülerde daire ve dikdörtgenleri tek bir ön plan sınıfı olarak öğrendi.')
    paths = [p for p in (unet.DEFAULT, unet.LOCAL) if p.is_file()]
    if not paths:
        st.warning('U-Net ağırlığı bulunamadı. Paket içindeki weights/unet_demo.pt dosyasını kontrol edin.')
        return
    path = paths[0]
    if len(paths) > 1:
        path = st.radio('Kayıtlı ağırlık', paths, horizontal=True,
                        format_func=lambda p: 'Hazır model' if p == unet.DEFAULT else 'Yerel model', key=C.control_key('unet_weights'))
    sig = (str(path), path.stat().st_mtime_ns, device)
    saved = C.predict(st, 'unet', sig, lambda: unet.load_demo(path, device))
    if saved is None:
        return
    model, ck = saved
    a, b = st.columns(2)
    idx = a.slider('Doğrulama örneği', 1, ck['val_n'], 1, key=C.control_key('unet_index'))
    threshold = b.slider('Ön plan eşiği', .05, .95, .5, .05, key=C.control_key('unet_thr'))

    def forward():
        xx, yy = unet.make_shapes(ck['val_n'], ck['val_seed'], ck['size'])
        x = xx[idx-1:idx].to(device)
        with torch.inference_mode():
            logits, shapes = model(x, trace=True)
            probability = logits[0, 0].sigmoid().cpu().numpy()
        rgb = (xx[idx-1].permute(1, 2, 0).numpy()*255).round().astype(np.uint8)
        return rgb, yy[idx-1, 0].numpy().astype(bool), probability, shapes

    result = C.predict(st, 'shapes', (*sig, idx), forward)
    if result is None:
        return
    rgb, gt, probability, shapes = result
    pred = probability >= threshold
    over = C.overlay(rgb, np.full_like(rgb, [26, 223, 191]), pred, .55)
    C.show_images(st, [('Girdi', rgb), ('Referans', _binary_visual(gt)),
                       ('Tahmin', _binary_visual(pred)), ('Ön plan', over)], 'M4_prediction')
    metrics = binary_metrics(gt, pred)
    a, b, c = st.columns(3)
    a.metric('IoU', fmt(metrics['iou']))
    b.metric('Dice', fmt(metrics['dice']))
    c.metric('Piksel doğruluğu', fmt(metrics['accuracy']))
    st.write(f"**{int(pred.sum())} piksel** eşiğe ulaştı. Model {metrics['fp']} arka plan pikselini "
             f"şekle kattı ve {metrics['fn']} ön plan pikselini kaçırdı.")
    st.caption('Eşiği artırınca ön plan küçülebilir. Yanlış eklenen pikseller azalırken '
               'şeklin gerçek kenarları da kaybolabilir. Bu sonuç yalnızca seçtiğiniz sentetik örneğe aittir.')
    with st.expander('U-Net nasıl öğrendi?  ·  Kayıtlı eğitim eğrileri'):
        hist = pd.DataFrame(ck['history'])
        st.write(f"Model {ck['size']} × {ck['size']} boyutunda {ck['train_n']} şekil görüntüsüyle "
                 f"{len(hist)} tur eğitildi. Doğrulamada {ck['val_n']} ayrı görüntü kullanıldı. "
                 f"Kayıp {ck['loss']}, öğrenme oranı {ck['lr']}.")
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
        axes[0].plot(hist.epoch, hist.train_loss, 'o-', label='Eğitim', color=C.TEAL)
        axes[0].plot(hist.epoch, hist.val_loss, 'o-', label='Doğrulama', color=C.ORANGE)
        axes[0].legend()
        axes[0].set(xlabel='Eğitim turu', ylabel='Kayıp')
        axes[1].plot(hist.epoch, hist.val_dice, 'o-', color=C.PURPLE)
        axes[1].set(xlabel='Eğitim turu', ylabel='Doğrulama Dice', ylim=(0, 1.03))
        fig.tight_layout()
        C.show_figure(st, fig, 'M4_training')
        st.caption('BCE piksel hatasını, Dice örtüşmeyi ölçer. Sağdaki eğri 0,50 eşiğinde kaydedildi. '
                   'Üstteki eşiği değiştirmek bu geçmişi etkilemez.')
    with st.expander('Kodlayıcı, kod çözücü ve atlamalı bağlantılar'):
        st.write('Havuzlama çözünürlüğü düşürür. Kod çözücü büyütürken aynı çözünürlükteki '
                 'erken katmanlardan gelen ayrıntıları kanallara ekler. Tabloda Concat satırlarını izleyin.')
        st.dataframe(pd.DataFrame({'Katman': list(shapes), 'Boyut [B, C, H, W]': [str(v) for v in shapes.values()]}),
                     hide_index=True, use_container_width=True)
    C.show_code(st, inspect.getsource(unet.UNet) + '\n' + inspect.getsource(unet.soft_dice_loss))


def experiment_semantic(st, rgb, device):
    st.markdown('DeepLabv3 her piksele **20 VOC sınıfından birini veya arka planı** atar. '
                'Tek bir sınıf seçin. Aynı sınıftaki nesneler nasıl görünüyor?')
    out = C.predict(st, 'semantic', (C.image_key(rgb), device), lambda: C.semantic_predict(rgb, device))
    if out is None:
        st.image(rgb, caption='Girdi', width=240)
    else:
        labels = out['labels']
        ids, counts = np.unique(labels, return_counts=True)
        a, b = st.columns(2)
        options = {'Tüm nesneler': None, **{C.VOC_TR[i]: i for i in ids if i}}
        selected = options[a.selectbox('Gösterilen sınıf', list(options), key=C.control_key('sem_class'))]
        alpha = C.opacity_control(b, 'sem')
        shown = labels if selected is None else np.where(labels == selected, labels, 0)
        C.show_images(st, [('Girdi', rgb), ('Piksel sınıfları', C.semantic_overlay(rgb, shown, alpha))], 'M5_semantic')
        chips = []
        for i, count in zip(ids, counts):
            if not i or (selected is not None and i != selected):
                continue
            color = C.color_for(C.VOC_NAMES[i])
            ratio = f'{100 * count / labels.size:.1f}'.replace('.', ',')
            chips.append(f'<span><b style="color:rgb{color}">●</b> {C.VOC_TR[i]} %{ratio}</span>')
        if chips:
            st.html('<div class="legend">' + ''.join(chips) + '</div>')
        else:
            st.info('Model bütün piksellere arka plan etiketi verdi.')
        st.caption('Oranlar tüm fotoğraftaki piksel payını gösterir. Sınıf seçimi ve opaklık '
                   'yalnızca görüntüyü değiştirir. Aynı renk aynı sınıfı gösterir, nesne sayısını vermez.')
    C.scope(st, 'semantic')
    if out is not None:
        with st.expander('Sınıf haritası, piksel sayıları ve işlem adımları'):
            st.write('Model her konum için 21 skor üretir. Skor haritalarını fotoğrafın boyutuna '
                     'getirip her pikselde en yüksek skorlu sınıfı seçeriz (argmax).')
            C.show_images(st, [('Tüm sınıflar', C.voc_colorize(labels)), ('Fotoğraf üzerinde', C.semantic_overlay(rgb, labels, alpha))], 'M5_all')
            st.dataframe(pd.DataFrame({'ID': ids, 'Sınıf': [C.VOC_TR[i] for i in ids], 'Piksel': counts,
                                       'Renk (RGB)': [str(C.color_for(C.VOC_NAMES[i])) for i in ids]}),
                         hide_index=True, use_container_width=True)
            st.download_button('Sınıf indeksli PNG (0–20)', C.png_bytes(labels), 'deeplab_sinif_indeksleri.png', 'image/png')
            st.caption(f"Girdi {out['input_shape']} → skorlar {out['logits_shape']} → "
                       f"hizalanmış skorlar {out['resized_shape']} → maske {labels.shape} · {out['elapsed']:.1f} ms.")
            st.caption('Referansla örtüşmeyi ölçmek için M7’de etiketli bir örnek seçin.')
    C.show_code(st, inspect.getsource(C.semantic_predict))


def experiment_instance(st, rgb, device):
    model = C.yolo_selector(st, 'seg', segment=True)
    st.markdown(f'{model}-seg, **80 COCO sınıfı** arasından tanıdığı her nesneye ayrı bir maske üretir. '
                'Solda renkler sınıfı, sağda nesne kimliğini gösterir.')
    conf, iou, alpha = C.yolo_controls(st, 'seg', opacity=True)
    out = C.yolo_result(st, rgb, device, conf, iou, model, segment=True)
    if out is None:
        st.image(rgb, caption='Girdi', width=240)
    else:
        prefix = f"M6_{out['model']}"
        ids, _, inst_rgb, cls_rgb = C.instance_maps(out)
        num = len(out['boxes'])
        C.show_images(st, [(f"Sınıfa göre · {len(set(out['classes']))} sınıf", C.overlay(rgb, cls_rgb, ids>0, alpha)),
                           (f'Nesneye göre · {num} maske', C.overlay(rgb, inst_rgb, ids>0, alpha))], f'{prefix}_overlay')
        st.markdown('**Modelin buldukları**  ·  ' + C.prediction_summary(out))
        st.caption('Güven eşiğini artırın. Hangi maskeler kayboldu? Opaklığı değiştirdiğinizde '
                   'maske sayısı sabit kalır. Örtüşen piksellerde yüksek skorlu nesnenin rengini gösteriyoruz.')
    C.yolo_guide(st, masks=True)
    C.scope(st, 'instance')
    if out is not None and num:
        with st.expander('Bir nesnenin kutusu ve maskesi'):
            options = list(range(num))
            def describe(i):
                return f"{i+1} · {C.COCO_TR[out['classes'][i]]} · {out['scores'][i]:.2f}"
            idx = st.selectbox('İncelenecek nesne', options, format_func=describe, key=C.control_key('m6_selected'))
            chosen = out['masks'][idx]
            colored = np.zeros_like(rgb)
            colored[chosen] = C.instance_color(idx)
            over = C.overlay(rgb, colored, chosen, alpha)
            picture = C.box_plot_rgb(over, out['boxes'][[idx]], [out['names'][idx]], out['scores'][[idx]], indices=[idx])
            C.show_images(st, [('İkili maske', _binary_visual(chosen)), ('Kutu ve maske', picture)], f'{prefix}_selected')
            area = np.prod(out['boxes'][idx, 2:] - out['boxes'][idx, :2])
            st.write(f'Maske **{chosen.sum()} piksel** içeriyor. Dikdörtgenin alanı **{area:.0f} px²**. '
                     'Kutunun içinde arka plan veya başka nesneler de kalabilir.')
        if num >= 2:
            with st.expander('İki nesne arasındaki kutu ve maske IoU değerleri'):
                a, b = st.columns(2)
                i = a.selectbox('Nesne A', options, index=0, format_func=describe, key=C.control_key('m6_first'))
                j = b.selectbox('Nesne B', [x for x in options if x != i], format_func=describe, key=C.control_key('m6_second'))
                bi = E.iou(out['boxes'][i], out['boxes'][j])
                mi = binary_metrics(out['masks'][i], out['masks'][j])['iou']
                a, b = st.columns(2)
                a.metric('Kutu IoU', fmt(bi))
                b.metric('Maske IoU', fmt(mi))
                colors = [(26, 223, 191), (255, 146, 58)]
                both = C.box_plot_rgb(rgb, out['boxes'][[i,j]], [out['names'][i], out['names'][j]],
                                      out['scores'][[i,j]], colors=colors, indices=[i,j])
                m1, m2 = out['masks'][i], out['masks'][j]
                m = np.full_like(rgb, 25)
                m[m1], m[m2], m[m1&m2] = colors[0], colors[1], (189, 154, 255)
                C.show_images(st, [('İki kutu', both), ('İki maske', m)], f'{prefix}_pair')
                st.caption('Kutular kesişse bile nesnelerin pikselleri ayrılabilir. Mor renk ortak pikselleri gösterir. '
                           'İki tahminin örtüşmesini ölçüyoruz. Başarıyı ölçmek için referans maske gerekir.')
        with st.expander('Maske haritaları ve nesne tablosu'):
            C.show_images(st, [('Sınıf renkleri', cls_rgb), ('Nesne kimlikleri', inst_rgb)], f'{prefix}_maps')
            st.caption(f"Maske boyutları {out['masks'].shape} · {out['elapsed']:.1f} ms. "
                       'Koyu alan hiçbir maskeye girmedi. Bu sınıf haritasını YOLO maskelerinden ürettik. '
                       'Panoptik segmentasyonda zemin gibi bölgelerin de sınıfı bulunur.')
            table = C.result_table(out, True)
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.download_button('Nesne tablosu CSV', table.to_csv(index=False).encode('utf-8-sig'),
                               f'{prefix}_nesneler.csv', 'text/csv')
    C.show_recorded(st, rgb, segmentation=True)
    C.show_code(st, C.yolo_code(model, device, conf, iou, segment=True)
                + '\n\n' + inspect.getsource(C.instance_maps))


def experiment_metrics(st,device):
    mode=st.radio('Çalışma biçimi',['Piksel ızgarası (öğretici)','Gerçek etiketli örnek'],horizontal=True,key=C.control_key('m7_mode'))
    if mode.startswith('Piksel'):
        st.markdown('**Maske kayarsa puan nasıl değişir?** 100 piksellik hedef sabit. '
                    '80 piksellik tahmini 4’ten 8’e kaydırın ve ortak alanı izleyin.')
        shift=st.slider('Yatay kayma (px)',0,10,4, key=C.control_key('m7_shift'))
        gt=np.zeros((10,18),bool)
        gt[:,:10]=True
        pred=np.zeros_like(gt)
        pred[:,shift:shift+8]=True
        m=binary_metrics(gt,pred)
        multi=multiclass_metrics(gt.astype(int),pred.astype(int),2)
        a,b,c,d=st.columns(4)
        a.metric('Ön plan IoU',fmt(m['iou']))
        b.metric('Ön plan Dice',fmt(m['dice']))
        c.metric('Doğruluk',fmt(m['accuracy']))
        d.metric('mIoU (2 sınıf)',fmt(multi['miou']))
        codes=np.zeros_like(gt,dtype=int)
        codes[gt&~pred]=1
        codes[~gt&pred]=2
        codes[gt&pred]=3
        colors=['#52667E',C.TEAL,C.ORANGE,C.PURPLE]
        fig,ax=plt.subplots(figsize=(8,3.5))
        ax.imshow(codes,cmap=ListedColormap(colors),vmin=0,vmax=3,interpolation='nearest')
        ax.set_xticks(np.arange(-.5,18,1),minor=True)
        ax.set_yticks(np.arange(-.5,10,1),minor=True)
        ax.grid(which='minor',color='#142139',lw=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.tick_params(which='minor',bottom=False,left=False)
        handles=[Rectangle((0,0),1,1,facecolor=color,label=f'{name.upper()} = {m[name]}')
                 for color,name in zip(colors,['tn','fn','fp','tp'])]
        ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.04),ncol=4,
                  handlelength=1.1,columnspacing=1.4,frameon=False)
        fig.tight_layout()
        C.show_figure(st,fig,'M7_grid')
        tp=m['tp']
        union=tp+m['fp']+m['fn']
        st.write(f'**{tp} ortak piksel** var. IoU, ortak alanı birleşim alanına böler ({tp}/{union}). '
                 f'Dice, ortak alanın iki katını maske alanları toplamına böler ({2*tp}/180).')
        st.caption(f"Turkuaz bölgede {m['fn']} hedef pikseli kaçırdık (FN). Turuncu bölgede "
                   f"{m['fp']} arka plan pikselini hedef sandık (FP). "
                   'mIoU, ön plan ve arka plan IoU değerlerinin ortalamasıdır.')
        with st.expander('Piksel doğruluğu %99 iken IoU neden 0 olabilir?'):
            st.write('100 pikselden yalnızca biri hedef olsun. Her piksele arka plan diyen model '
                     '99 pikseli doğru bilir ama tek hedefi kaçırır. Hedefle kesişim 0, birleşim 1 pikseldir.')
            st.latex(r'IoU=\frac{TP}{TP+FP+FN},\qquad Dice=\frac{2TP}{2TP+FP+FN}')
            st.markdown('**TP** doğru bulunan hedefleri, **TN** doğru bulunan arka planı sayar. '
                        'Doğruluk ikisini de hesaba katar. Ön plan IoU ve Dice hesaplarında TN yer almaz.')
        C.show_code(st,inspect.getsource(binary_counts)+'\n'+inspect.getsource(binary_metrics)+'\n'+inspect.getsource(multiclass_metrics))
        return

    st.markdown('**DeepLabv3 hangi piksellerde yanılıyor?** Bu deney kendi fotoğrafını ve referans '
                'maskesini kullanır. Arka planı ortalamadan çıkarıp mIoU değişimini inceleyin.')
    source=st.radio('Etiket kaynağı',['COCO8-seg doğrulama kümesi','Fotoğraf ve VOC maskesi yükle'],
                    horizontal=True,key=C.control_key('m7_source'))
    include=st.checkbox('Arka planı mIoU ve ortalama Dice hesabına kat',True, key=C.control_key('m7_background'))
    try:
        if source.startswith('COCO'):
            pairs=C.coco_examples()
            if not pairs:
                st.warning('COCO8-seg bulunamadı. Kurulum için python app.py --prepare çalıştırın '
                           'veya bir fotoğraf ve VOC maskesi yükleyin.')
                return
            choices = {C.sample_name(pair[0]): pair for pair in pairs}
            current = st.session_state.get('sample_image')
            initial = list(choices).index(current) if current in choices else 0
            name = st.selectbox('Doğrulama görüntüsü', list(choices), index=initial, key=C.control_key('m7_image'))
            rgb,gt=C.read_coco_example(choices[name])
            st.caption('COCO8-seg, işleyişi kontrol etmek için 8 görüntü içerir. '
                       'Burada doğrulama bölümünden tek görüntü kullanıyoruz. '
                       'Örnekler modelin ön eğitim verisinde yer almış olabilir.')
            with st.expander('COCO poligonlarını VOC sınıflarıyla nasıl eşleştiriyoruz?'):
                st.write('DeepLabv3 bu ağırlıklarla 20 VOC nesne sınıfı ve arka planı tahmin eder. '
                         'COCO poligonlarını ortak sınıflara göre boyuyoruz. Poligonların dışında kalan '
                         'pikseller arka plan olur. VOC dışı sınıfları ve farklı sınıfların çakıştığı '
                         'alanları griyle gösterip ölçümden çıkarıyoruz (255).')
        else:
            a,b=st.columns(2)
            im=a.file_uploader('RGB fotoğraf',type=['jpg','jpeg','png'],key=C.control_key('gt_rgb'))
            ma=b.file_uploader('VOC sınıf indeksli PNG',type=['png'],key=C.control_key('gt_mask'))
            if im is None or ma is None:
                st.info('Aynı boyutta fotoğraf ve sınıf kimliklerini içeren PNG maske yükleyin. '
                        'P veya L modunda 0 arka planı, 1–20 sınıfları ve 255 ölçüm dışı alanları belirtir.')
                return
            rgb=C.read_rgb(BytesIO(im.getvalue()))
            gt=C.read_index_mask(BytesIO(ma.getvalue()))
            if rgb.shape[:2]!=gt.shape:
                raise ValueError('Fotoğraf ve referans maskesinin boyutları aynı olmalı.')
    except Exception as exc:
        logging.exception('M7 input processing failed')
        st.error(str(exc))
        return
    out=C.run_button(st,'metrics_real',(C.image_key(rgb),C.image_key(gt),device),
                     lambda:C.semantic_predict(rgb,device),'DeepLabv3 tahminini referansla karşılaştır')
    if out is None:
        C.show_images(st,[('Girdi',rgb),('Referans (GT)',C.voc_colorize(gt))],'M7_gt')
    else:
        pred=out['labels']
        C.show_images(st,[('Referans (GT)',C.voc_colorize(gt)),('Tahmin',C.voc_colorize(pred))],'M7_real')
        try:
            m=multiclass_metrics(gt,pred,21,include_background=include)
        except ValueError as exc:
            logging.exception('M7 metrics could not be calculated')
            st.error(str(exc))
            return
        a,b,c=st.columns(3)
        a.metric('Piksel doğruluğu',fmt(m['accuracy']))
        b.metric('mIoU',fmt(m['miou']))
        c.metric('Ortalama Dice',fmt(m['mdice']))
        if m['keep'].any():
            st.write(f"**{m['valid']} piksel** değerlendirdik. Ortalamalara **{m['keep'].sum()} sınıf** "
                     "katıldı. Arka plan seçimi yalnızca sınıf ortalamalarını etkiler.")
        else:
            st.info('Ortalama için seçili sınıf kalmadı. Arka planı dahil edin veya başka bir örnek seçin.')
        st.caption('Referansta ve tahminde hiç görülmeyen sınıfları ortalamadan çıkarıyoruz. '
                   'Tek bir görüntüden modelin genel başarısı hakkında sonuç çıkaramayız.')
        with st.expander('Girdiyi ve tahmini üst üste incele'):
            C.show_images(st,[('Girdi',rgb),('Maske ve girdi',C.semantic_overlay(rgb,pred))],'M7_overlay')
        table=pd.DataFrame({'Sınıf':C.VOC_TR,'TP':m['tp'],'FP':m['fp'],'FN':m['fn'],
                            'IoU':m['iou'],'Dice':m['dice'],'Ortalamada':m['keep']})
        table=table[(table.TP+table.FP+table.FN)>0]
        st.dataframe(table.round(4),hide_index=True,use_container_width=True)
        st.download_button('Metrikleri CSV olarak indir',table.to_csv(index=False).encode('utf-8-sig'),
                           'M7_metrikler.csv','text/csv')
        with st.expander('Sınıflara göre piksel karışıklık matrisi'):
            st.caption('Satırlar referans sınıfını, sütunlar tahmini gösterir. Köşegendeki sayılar doğru tahminlerdir.')
            st.dataframe(pd.DataFrame(m['confusion'],index=C.VOC_TR,columns=C.VOC_TR),use_container_width=True)
    C.show_code(st,inspect.getsource(C.polygons_to_voc)+'\n'+inspect.getsource(multiclass_metrics))


import panoptic

EXPERIMENTS = {
    'M1 · Otsu ve K-means': (experiment_classic, 'Parlaklık ve renkle segmentasyon', '42'),
    'M2 · Kayan pencere': (experiment_sliding, 'Kayan pencere ve havuzlama', '43–46'),
    'M3 · Büyütme': (experiment_upsampling, 'Çözünürlüğü artırma', '48–51'),
    'M4 · U-Net': (experiment_unet, 'U-Net ile şekilleri ayırma', '52–54, 58–60'),
    'M5 · DeepLabv3': (experiment_semantic, 'Anlamsal segmentasyon', '36–37, 41, 55–57'),
    'M6 · YOLO-seg': (experiment_instance, 'Örnek segmentasyonu', '38, 65–66'),
    'M7 · IoU, Dice ve mIoU': (experiment_metrics, 'Maskelerin örtüşmesi', '61–62'),
    'M8 · Mask2Former': (panoptic.render, 'Panoptic Segmentation', '39–40'),
}


def render(st, rgb, device, choice):
    experiment, title, slides = EXPERIMENTS[choice]
    C.lesson_header(st, 'SEGMENTASYON', title, slides)
    if experiment is panoptic.render:
        return experiment(st, rgb, device)
    goal, action, takeaway = {'M1': ('Klasik maskeleri incele', 'Eşiği ve k değerini değiştir', 'Renk kümeleri nesne sınıfı değildir.'), 'M2': ('Bağlam ve çözünürlüğü anla', 'Pencere, adım ve pooling değerini değiştir', 'Örtüşen hesaplar ve ayrıntı kaybı oluşur.'), 'M3': ('Çözünürlüğü artır', 'Çıktı boyutunu ve evrişim adımını değiştir', 'Boyutun geri gelmesi bilginin geri gelmesi değildir.'), 'M4': ('Encoder-decoder çıktısını incele', 'Maske eşiğini değiştir', 'Sentetik şekillerde öğrenilen maske değişir.'), 'M5': ('Piksel sınıflarını incele', 'Ortak görseli değiştir', 'Aynı sınıftaki nesneler aynı etiketi alır.'), 'M6': ('Nesne maskelerini incele', 'Güven eşiğini değiştir', 'Aynı sınıftaki nesneler ayrı maskeler alır.'), 'M7': ('Maske başarısını ölç', 'Tahmin maskesini kaydır', 'Örtüşme azaldıkça IoU ve Dice düşer.')}[choice[:2]]
    st.caption(f'**Amaç:** {goal} · **Dene:** {action} · **Öğren:** {takeaway}')
    if experiment in (experiment_classic, experiment_sliding, experiment_upsampling):
        experiment(st, rgb)
    elif experiment in (experiment_unet, experiment_metrics):
        experiment(st, device)
    else:
        experiment(st, rgb, device)




