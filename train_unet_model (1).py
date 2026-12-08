import torch
from torch import nn

class DoubleConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.seq=nn.Sequential(
            nn.Conv2d(a,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b,b,3,padding=1,bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
    def forward(self,x): return self.seq(x)

class UNet2D(nn.Module):
    def __init__(self,in_ch=4,out_ch=4,base=16):
        super().__init__()
        self.pool=nn.MaxPool2d(2)
        self.e1=DoubleConv(in_ch,base); self.e2=DoubleConv(base,base*2); self.e3=DoubleConv(base*2,base*4)
        self.mid=DoubleConv(base*4,base*8)
        self.u3=nn.ConvTranspose2d(base*8,base*4,2,2); self.d3=DoubleConv(base*8,base*4)
        self.u2=nn.ConvTranspose2d(base*4,base*2,2,2); self.d2=DoubleConv(base*4,base*2)
        self.u1=nn.ConvTranspose2d(base*2,base,2,2); self.d1=DoubleConv(base*2,base)
        self.out=nn.Conv2d(base,out_ch,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(self.pool(a)); c=self.e3(self.pool(b)); m=self.mid(self.pool(c))
        z=self.d3(torch.cat([self.u3(m),c],1)); z=self.d2(torch.cat([self.u2(z),b],1))
        z=self.d1(torch.cat([self.u1(z),a],1))
        return self.out(z)
