import io
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage

st.set_page_config(page_title="GLO-MATH ULTIMATE", page_icon="🧠", layout="wide")
st.title("🧠 GLO-MATH ULTIMATE")
st.caption("Çok sekanslı MR araştırması • U-Net segmentasyon altyapısı • biyofiziksel simülasyon • nicel değerlendirme")

st.error(
    "ARAŞTIRMA PROTOTİPİDİR — ERKEN TEŞHİS / TANI / TEDAVİ ARACI DEĞİLDİR. "
    "Çıktılar klinik karar için kullanılamaz. Model tahmini ancak uygun veriyle eğitilmiş ağırlık dosyası "
    "yüklenirse çalışır; modelin çıktısı da doğrulanmış tanı değildir."
)

try:
    import nibabel as nib
    NIB_OK = True
except Exception:
    NIB_OK = False

try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except Exception:
    TORCH_OK = False

def norm_volume(a):
    a = np.asarray(a, dtype=np.float32)
    nz = a != 0
    if not np.any(nz):
        return np.zeros_like(a, dtype=np.float32)
    mu, sd = float(a[nz].mean()), float(a[nz].std())
    out = np.zeros_like(a, dtype=np.float32)
    out[nz] = (a[nz] - mu) / (sd + 1e-6)
    out = np.clip(out, -5, 5) / 5.0
    return out

def dice_score(pred, truth, cls):
    p, t = pred == cls, truth == cls
    den = p.sum() + t.sum()
    return float(2 * (p & t).sum() / den) if den else float("nan")

def iou_score(pred, truth, cls):
    p, t = pred == cls, truth == cls
    den = (p | t).sum()
    return float((p & t).sum() / den) if den else float("nan")

class DoubleConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b), nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.seq(x)

class UNet2D(nn.Module):
    def __init__(self, in_ch=4, out_ch=4, base=16):
        super().__init__()
        self.e1 = DoubleConv(in_ch, base)
        self.e2 = DoubleConv(base, base*2)
        self.e3 = DoubleConv(base*2, base*4)
        self.pool = nn.MaxPool2d(2)
        self.mid = DoubleConv(base*4, base*8)
        self.up3 = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.d3 = DoubleConv(base*8, base*4)
        self.up2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.d2 = DoubleConv(base*4, base*2)
        self.up1 = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.d1 = DoubleConv(base*2, base)
        self.out = nn.Conv2d(base, out_ch, 1)
    def forward(self, x):
        a = self.e1(x); b = self.e2(self.pool(a)); c = self.e3(self.pool(b))
        m = self.mid(self.pool(c))
        z = self.d3(torch.cat([self.up3(m), c], 1))
        z = self.d2(torch.cat([self.up2(z), b], 1))
        z = self.d1(torch.cat([self.up1(z), a], 1))
        return self.out(z)

def read_nii(upload):
    data = upload.getvalue()
    return nib.load(io.BytesIO(data))

def to_rgb_overlay(flair, mask):
    base = np.clip((flair - flair.min()) / (flair.max() - flair.min() + 1e-6), 0, 1)
    rgb = np.repeat(base[:, :, None], 3, axis=2)
    colors = {1: np.array([1.0, 0.2, 0.15]), 2: np.array([0.1, 0.85, 0.3]), 3: np.array([0.2, 0.55, 1.0])}
    for k, col in colors.items():
        m = mask == k
        rgb[m] = 0.45 * rgb[m] + 0.55 * col
    return rgb

page = st.sidebar.radio("Araştırma modülü", [
    "Çok sekanslı MR ve U-Net",
    "Segmentasyon değerlendirmesi",
    "Biyofiziksel simülasyon",
    "Parametre duyarlılığı",
    "Veri ve bilimsel yöntem"
])

if page == "Çok sekanslı MR ve U-Net":
    st.header("1. Çok sekanslı 3B MR inceleme")
    st.write("BraTS benzeri araştırma düzeni: T1, T1ce, T2 ve FLAIR hacimleri. Dört dosyanın aynı hastaya ait, aynı uzaya hizalanmış ve aynı boyutta olması gerekir.")
    if not NIB_OK:
        st.warning("NIfTI desteği için nibabel kurulmalı. requirements.txt dosyasındaki paketleri kullan.")
    else:
        c = st.columns(4)
        names = ["T1", "T1ce", "T2", "FLAIR"]
        uploads = [c[i].file_uploader(names[i] + " (.nii/.nii.gz)", type=["nii", "gz"], key="mod"+str(i)) for i in range(4)]
        if all(uploads):
            try:
                imgs = [read_nii(u) for u in uploads]
                shapes = [img.shape for img in imgs]
                if len(set(shapes)) != 1 or len(shapes[0]) != 3:
                    st.error("Hacim boyutları eşleşmiyor veya dosyalar 3B değil. Ön işleme ile aynı uzaya hizalanmış hacimler yükle.")
                else:
                    vols = [norm_volume(img.get_fdata()) for img in imgs]
                    depth = vols[0].shape[2]
                    sl = st.slider("Aksiyel kesit", 0, depth-1, depth//2)
                    cols = st.columns(4)
                    for i, nm in enumerate(names):
                        cols[i].image(vols[i][:,:,sl], caption=nm, clamp=True, use_container_width=True)
                    st.caption(f"Hacim boyutu: {vols[0].shape} • Aksiyel kesit: {sl}")
                    model_file = st.file_uploader("Eğitilmiş U-Net ağırlık dosyası (.pth) — isteğe bağlı", type=["pth"])
                    if model_file:
                        if not TORCH_OK:
                            st.error("PyTorch bu çalışma ortamında kurulu değil. Streamlit Cloud bellek/kurulum sınırları nedeniyle modeli Colab'da eğitip uygun ortamda çalıştırmak gerekebilir.")
                        else:
                            try:
                                device = "cuda" if torch.cuda.is_available() else "cpu"
                                model = UNet2D().to(device)
                                state = torch.load(io.BytesIO(model_file.getvalue()), map_location=device)
                                if isinstance(state, dict) and "model_state_dict" in state:
                                    state = state["model_state_dict"]
                                model.load_state_dict(state)
                                model.eval()
                                stack = np.stack([v[:,:,sl] for v in vols], axis=0)
                                h, w = stack.shape[1:]
                                # Model expects dimensions divisible by 8.
                                ph, pw = (-h) % 8, (-w) % 8
                                inp = np.pad(stack, ((0,0),(0,ph),(0,pw)), mode="constant")
                                with torch.no_grad():
                                    x = torch.from_numpy(inp[None]).float().to(device)
                                    pred = model(x).argmax(1).squeeze(0).cpu().numpy()[:h,:w]
                                st.subheader("Araştırma modeli segmentasyon çıktısı")
                                st.image(to_rgb_overlay(vols[3][:,:,sl], pred), caption="Renkler: 1 kırmızı, 2 yeşil, 3 mavi — yalnızca model sınıfları", clamp=True, use_container_width=True)
                                counts = {f"Sınıf {k} piksel": int((pred==k).sum()) for k in [1,2,3]}
                                st.dataframe(pd.DataFrame({"Ölçüm": list(counts), "Değer": list(counts.values())}), hide_index=True)
                                st.info("Bu tahmin, yüklenen ağırlıkların eğitim kaynağı ve doğrulaması bilinmeden güvenilir kabul edilemez. Tek kesit çıktısı erken teşhis değildir.")
                            except Exception as e:
                                st.error(f"Model yüklenemedi: {e}. Ağırlıklar bu uygulamadaki UNet2D mimarisiyle aynı olmalı.")
                    else:
                        st.info("U-Net tahmini için eğitim betiğiyle oluşturulan best_model.pth dosyasını yükle. Ağırlık dosyası olmadan uygulama yapay zekâ tahmini üretmez.")
            except Exception as e:
                st.error(f"MR dosyası okunamadı: {e}")
        else:
            st.info("Dört MR sekansını yüklediğinde kesit görüntüleyici açılır. Eğitim amaçlı, izinli araştırma verisi kullan.")

elif page == "Segmentasyon değerlendirmesi":
    st.header("2. Segmentasyon başarısını nicel değerlendirme")
    st.write("Model tahmini ve uzman/araştırma referans maskesi aynı boyutta 3B NIfTI olmalıdır. Bu değerlendirme tanı doğruluğu değil, maske benzerliğidir.")
    if not NIB_OK:
        st.warning("Bu modül için nibabel gereklidir.")
    else:
        pfile = st.file_uploader("Tahmin maskesi (.nii/.nii.gz)", type=["nii","gz"], key="pred")
        tfile = st.file_uploader("Referans maske (.nii/.nii.gz)", type=["nii","gz"], key="truth")
        if pfile and tfile:
            p = np.asarray(read_nii(pfile).get_fdata()).astype(int)
            t = np.asarray(read_nii(tfile).get_fdata()).astype(int)
            if p.shape != t.shape:
                st.error("Maskelerin boyutları eşleşmiyor.")
            else:
                rows=[]
                for k, label in [(1,"NCR/NET"),(2,"Ödem"),(3,"Kontrastlanan bölge")]:
                    rows.append({"Bölge":label,"Dice":dice_score(p,t,k),"IoU":iou_score(p,t,k),
                                 "Tahmin pikseli":int((p==k).sum()),"Referans pikseli":int((t==k).sum())})
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                st.caption("Sınıf eşlemesi: 1=NCR/NET, 2=ödem, 3=kontrastlanan bölge. Veri kümesinin etiket şeması farklıysa dönüştürülmelidir.")

elif page == "Biyofiziksel simülasyon":
    st.header("3. Biyofiziksel reaksiyon-difüzyon senaryosu")
    st.write("Boyutsuz, öğretici model: proliferatif hücre yoğunluğu, göç eden hücre yoğunluğu ve oksijen alanı. Klinik büyüme tahmini değildir.")
    a,b,c,d = st.columns(4)
    rp=a.slider("Proliferasyon katsayısı",.01,.25,.10,.01)
    di=b.slider("Göç/yayılım katsayısı",.01,.25,.08,.01)
    oxy=c.slider("Oksijen kaynağı",.1,1.0,.65,.05)
    hyp=d.slider("Hipoksi etkisi",.0,.3,.08,.01)
    steps=st.slider("Simülasyon adımı",20,250,100,10)
    n=80
    y,x=np.mgrid[-1:1:complex(n),-1:1:complex(n)]
    Tp=np.exp(-((x+.15)**2+(y-.1)**2)/.04)
    Ti=.12*np.exp(-((x+.15)**2+(y-.1)**2)/.12)
    O=np.clip(oxy*(.8+.2*np.cos(np.pi*x)*np.cos(np.pi*y)),0,1)
    dt=.10
    for _ in range(steps):
        total=np.clip(Tp+Ti,0,1)
        H=1-O
        lap_p=ndimage.laplace(Tp); lap_i=ndimage.laplace(Ti)
        grow=rp*Tp*(1-total)*(.25+.75*O)
        switch=.035*H*Tp
        reverse=.02*O*Ti
        Tp=np.clip(Tp+dt*(.04*lap_p+grow-switch+reverse),0,1)
        Ti=np.clip(Ti+dt*(di*lap_i+switch-reverse-hyp*H*Ti),0,1)
        O=np.clip(O+dt*(.04*ndimage.laplace(O)+.025*oxy*(1-O)-.04*total*O),0,1)
    c1,c2,c3=st.columns(3)
    for col,arr,title,cmap in [(c1,Tp,"Proliferatif hücre yoğunluğu","magma"),(c2,Ti,"Göç eden hücre yoğunluğu","inferno"),(c3,O,"Oksijen alanı","viridis")]:
        fig,ax=plt.subplots(); im=ax.imshow(arr,cmap=cmap,vmin=0,vmax=1); ax.set_title(title); ax.axis("off"); fig.colorbar(im,ax=ax); col.pyplot(fig); plt.close(fig)
    st.caption("Tüm katsayılar boyutsuz ve varsayımsaldır. Literatür kalibrasyonu ve sayısal kararlılık analizi yapılmadan biyolojik parametre olarak yorumlanamaz.")

elif page == "Parametre duyarlılığı":
    st.header("4. Parametre duyarlılığı ve belirsizlik")
    n=st.slider("Monte Carlo örnek sayısı",200,5000,1000,200)
    seed=st.number_input("Rastgelelik tohumu",0,100000,42)
    rng=np.random.default_rng(int(seed))
    rp=rng.uniform(.04,.18,n); di=rng.uniform(.02,.16,n); oxy=rng.uniform(.3,.95,n); hyp=rng.uniform(.01,.2,n)
    out=(rp*(.4+oxy))/(.03+di)/(1+hyp)
    df=pd.DataFrame({"Proliferasyon":rp,"Göç katsayısı":di,"Oksijen kaynağı":oxy,"Hipoksi etkisi":hyp,"Sentetik yanıt":out})
    cor=df.corr(numeric_only=True)["Sentetik yanıt"].drop("Sentetik yanıt").sort_values()
    st.dataframe(cor.rename("Pearson korelasyonu").to_frame(),use_container_width=True)
    fig,ax=plt.subplots(); cor.plot(kind="barh",ax=ax); ax.set_title("Parametre-çıktı korelasyonu"); ax.set_xlabel("Pearson r"); st.pyplot(fig); plt.close(fig)
    st.caption("Bu sentetik bir matematiksel deneydir; klinik sonuç veya eğitilmiş AI değildir. Korelasyon nedensellik kanıtlamaz.")

else:
    st.header("5. Veri, model eğitimi ve bilimsel raporlama")
    st.markdown("""
### U-Net eğitim hattı
- `train_unet.py`: dört sekanslı 2B U-Net eğitim betiği.
- `prepare_brats.py`: BraTS tarzı NIfTI dosyalarını dilim veri kümesine dönüştürür.
- Eğitim, doğrulama ve test ayrımı hasta bazında yapılmalıdır.
- Modelin performansı Dice/IoU ile raporlanmalı; sınıf bazlı sonuçlar ve başarısız örnekler gösterilmelidir.

### Kritik sınırlar
- Uygulama tek başına erken teşhis yapmaz.
- MR'dan EGFR, MGMT veya IDH gibi moleküler belirteçler doğrudan çıkarılmaz.
- Segmentasyon performansı, veri kalitesine, etiketlemeye, sekanslara ve dış doğrulamaya bağlıdır.
- Hasta özelinde tedavi veya prognoz önerisi verilmez.
- Araştırma veri kümesinin lisans, etik ve kullanım şartları izlenmelidir.
""")
    st.info("Bu proje için güçlü bilimsel soru: 'Çok sekanslı MR'dan elde edilen segmentasyon ve doku özellikleri, biyofiziksel modelin başlangıç koşullarını ne ölçüde tanımlayabilir?'")

st.divider()
st.caption("GLO-MATH ULTIMATE • Eğitim ve araştırma prototipi • Klinik kullanım için değildir")
