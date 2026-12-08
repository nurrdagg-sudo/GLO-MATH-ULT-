"""
GLO-MATH ULTIMATE - 2D U-Net eğitim betiği
Beklenen veri düzeni:
data/
  Case001/
    Case001_t1.nii.gz
    Case001_t1ce.nii.gz
    Case001_t2.nii.gz
    Case001_flair.nii.gz
    Case001_seg.nii.gz

Ham BraTS etiketleri: 0 arka plan, 1 NCR/NET, 2 ödem, 4 enhancing.
Model etiketleri: 0 arka plan, 1 NCR/NET, 2 ödem, 3 enhancing.
Eğitim amaçlıdır; klinik kullanıma uygun değildir.
"""
import argparse, random
from pathlib import Path
import numpy as np
import nibabel as nib
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from train_unet_model import UNet2D

MODS = ["t1", "t1ce", "t2", "flair"]

def norm(a):
    a = a.astype(np.float32)
    m = a != 0
    if m.any():
        mu, sd = a[m].mean(), a[m].std()
        a[m] = (a[m] - mu) / (sd + 1e-6)
        a = np.clip(a, -5, 5) / 5
    return a

def find_file(folder, suffix):
    matches = list(folder.glob("*_" + suffix + ".nii*"))
    if not matches:
        raise FileNotFoundError(f"{folder}: *_{suffix}.nii* bulunamadı")
    return matches[0]

class SliceDataset(Dataset):
    def __init__(self, cases):
        self.items=[]
        for folder in cases:
            ims=[norm(nib.load(str(find_file(folder,m))).get_fdata()) for m in MODS]
            seg=nib.load(str(find_file(folder,"seg"))).get_fdata().astype(np.uint8)
            if len({x.shape for x in ims+[seg]}) != 1:
                raise ValueError(f"Hacim boyutları eşleşmiyor: {folder}")
            seg=np.where(seg==4,3,seg)
            for z in range(seg.shape[2]):
                if np.any(seg[:,:,z]):
                    self.items.append((np.stack([x[:,:,z] for x in ims]), seg[:,:,z].copy()))
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        x,y=self.items[i]
        x=torch.from_numpy(x.copy()).float()
        y=torch.from_numpy(y.copy()).long()
        # Ensure H,W divisible by 8 using padding
        h,w=y.shape; ph,pw=(-h)%8,(-w)%8
        x=torch.nn.functional.pad(x,(0,pw,0,ph))
        y=torch.nn.functional.pad(y,(0,pw,0,ph))
        return x,y

def dice_loss(logits, target, classes=4):
    probs=torch.softmax(logits,dim=1)
    one=torch.nn.functional.one_hot(target,classes).permute(0,3,1,2).float()
    dims=(0,2,3)
    inter=(probs*one).sum(dims)
    den=probs.sum(dims)+one.sum(dims)
    dice=(2*inter+1e-6)/(den+1e-6)
    return 1-dice[1:].mean()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True)
    ap.add_argument("--epochs",type=int,default=20)
    ap.add_argument("--batch",type=int,default=4)
    ap.add_argument("--lr",type=float,default=1e-3)
    ap.add_argument("--out",default="best_model.pth")
    args=ap.parse_args()
    folders=sorted([p for p in Path(args.data).iterdir() if p.is_dir()])
    if len(folders)<3: raise SystemExit("Hasta bazlı eğitim/doğrulama/test için en az 3 vaka klasörü gerekir.")
    random.Random(42).shuffle(folders)
    nval=max(1,int(.15*len(folders)))
    train_cases, val_cases=folders[nval:],folders[:nval]
    tr=DataLoader(SliceDataset(train_cases),batch_size=args.batch,shuffle=True,num_workers=0)
    va=DataLoader(SliceDataset(val_cases),batch_size=args.batch,shuffle=False,num_workers=0)
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=UNet2D().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    ce=nn.CrossEntropyLoss()
    best=float("inf")
    for epoch in range(args.epochs):
        model.train(); tl=[]
        for x,y in tr:
            x,y=x.to(device),y.to(device)
            opt.zero_grad(); logits=model(x)
            loss=ce(logits,y)+dice_loss(logits,y)
            loss.backward(); opt.step(); tl.append(loss.item())
        model.eval(); vl=[]
        with torch.no_grad():
            for x,y in va:
                x,y=x.to(device),y.to(device)
                vl.append((ce(model(x),y)+dice_loss(model(x),y)).item())
        score=float(np.mean(vl)) if vl else float("inf")
        print(f"Epoch {epoch+1}/{args.epochs} train={np.mean(tl):.4f} val={score:.4f}")
        if score<best:
            best=score
            torch.save(model.state_dict(),args.out)
    print("En iyi ağırlık kaydedildi:",args.out)
    print("Uyarı: Bu eğitim çıktısı klinik tanı aracı değildir. Bağımsız test ve uzman değerlendirmesi gerekir.")

if __name__=="__main__": main()
