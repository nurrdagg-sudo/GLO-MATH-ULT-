# GLO-MATH ULTIMATE

Glioblastoma araştırmaları için eğitim amaçlı, klinik olmayan prototip.

## Dosyalar
- `app.py`: Streamlit arayüzü; çok sekanslı NIfTI görüntüleme, isteğe bağlı U-Net çıkarımı, Dice/IoU değerlendirmesi, biyofiziksel simülasyon ve sentetik duyarlılık analizi.
- `train_unet.py`: 4 sekanslı 2B U-Net eğitim betiği.
- `train_unet_model.py`: Eğitim ve uygulamada kullanılan U-Net mimarisi.
- `prepare_brats.py`: NIfTI veri düzeni kontrolü.
- `requirements.txt`: Python bağımlılıkları.

## Veri klasörü düzeni
`data/Case001/Case001_t1.nii.gz`, `Case001_t1ce.nii.gz`, `Case001_t2.nii.gz`, `Case001_flair.nii.gz`, `Case001_seg.nii.gz`.
Tüm sekanslar ve segmentasyon maskesi aynı boyutta ve aynı uzaya hizalanmış olmalıdır. Ham etiketler 0,1,2,4 kabul edilir; kod 4'ü 3'e eşler.

## Model eğitimi
Eğitim için GPU destekli Google Colab veya uygun bir bilgisayar kullanılması önerilir:
`python train_unet.py --data data --epochs 20 --batch 4 --out best_model.pth`
Sonra `best_model.pth` dosyasını uygulamadaki model ağırlığı alanına yükleyin.

## Streamlit
GitHub deposunun kök dizinine dosyaları koyun. Streamlit Cloud'da repository, branch `main`, main file path `app.py` seçin. Büyük PyTorch bağımlılığı nedeniyle Streamlit Cloud kurulumu veya bellek kullanımı sorun çıkarabilir; eğitim Colab'da yapılmalı, uygulama dağıtımı ayrıca test edilmelidir.

## Bilimsel sınırlar
Bu uygulama erken teşhis veya tanı yapmaz; klinik karar veya tedavi önerisi vermez. Segmentasyon yalnızca yüklenen ve doğrulanması gereken araştırma ağırlıklarıyla çalışır. Eğitim betiği araştırma veri kümesi üzerinde temel bir başlangıç hattıdır; klinik olarak doğrulanmış model değildir. Hasta bazlı veri ayrımı, bağımsız test, veri lisansı, uzman etiket kalitesi ve dış doğrulama gerekir. MR görüntülerinden EGFR, MGMT veya IDH doğrudan çıkarılmaz.
