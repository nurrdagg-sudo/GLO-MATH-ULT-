"""
BraTS benzeri NIfTI vaka klasörlerini doğrulamak için yardımcı betik.
Veri seti indirmez; veri lisansı ve erişimi kullanıcı sorumluluğundadır.
"""
from pathlib import Path
import nibabel as nib
mods=["t1","t1ce","t2","flair","seg"]
root=Path("data")
cases=sorted([p for p in root.iterdir() if p.is_dir()])
print("Vaka sayısı:",len(cases))
for case in cases:
    shapes=[]
    for m in mods:
        fs=list(case.glob("*_"+m+".nii*"))
        if not fs:
            print("Eksik:",case.name,m); continue
        img=nib.load(str(fs[0]))
        shapes.append(img.shape)
    if shapes and len(set(shapes))!=1:
        print("Boyut uyumsuzluğu:",case.name,shapes)
print("Kontrol tamamlandı. Tüm sekanslar aynı geometriye hizalanmalıdır.")
