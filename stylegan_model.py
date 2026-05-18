import torch
from torch import nn
import torch.nn.functional as F
import math

class PixelNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.epsilon = 1e-8

    def forward(self, x):
        return x / torch.sqrt(torch.mean(x ** 2, dim=1, keepdim=True) + self.epsilon)

class EqualizedLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.scale = math.sqrt(2.0 / in_features)

    def forward(self, x):
        w = self.weight * self.scale
        return F.linear(x, w, self.bias)

class EqualizedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.scale = math.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        w = self.weight * self.scale
        return F.conv2d(x, w, self.bias, stride=self.stride, padding=self.padding)

class MappingNetwork(nn.Module):
    def __init__(self, z_dim, w_dim, num_layers=8):
        super().__init__()
        layers = [PixelNorm()]
        for i in range(num_layers):
            in_dim = z_dim if i == 0 else w_dim
            layers.append(EqualizedLinear(in_dim, w_dim))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class AdaIN(nn.Module):
    def __init__(self, channels, w_dim):
        super().__init__()
        self.instance_norm = nn.InstanceNorm2d(channels, affine=False)
        self.style_scale = EqualizedLinear(w_dim, channels)
        self.style_bias = EqualizedLinear(w_dim, channels)
        
        # Initialize scale bias to 1 so the scale starts near 1.0 instead of 0.0
        nn.init.ones_(self.style_scale.bias)

    def forward(self, x, w):
        x = self.instance_norm(x)
        style_scale = self.style_scale(w).unsqueeze(2).unsqueeze(3)
        style_bias = self.style_bias(w).unsqueeze(2).unsqueeze(3)
        return x * style_scale + style_bias

class NoiseInjection(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x, noise=None):
        if noise is None:
            batch, _, height, width = x.shape
            noise = torch.randn(batch, 1, height, width, device=x.device, dtype=x.dtype)
        return x + self.weight * noise

class ConstantInput(nn.Module):
    def __init__(self, channels, size=4):
        super().__init__()
        self.input = nn.Parameter(torch.ones(1, channels, size, size))

    def forward(self, batch_size):
        return self.input.expand(batch_size, -1, -1, -1)

class StyleConvBlock(nn.Module):
    # A single style convolutional layer with Noise and AdaIN
    def __init__(self, in_channels, out_channels, w_dim):
        super().__init__()
        self.conv = EqualizedConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.noise = NoiseInjection(out_channels)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.adain = AdaIN(out_channels, w_dim)

    def forward(self, x, w):
        x = self.conv(x)
        x = self.noise(x)
        x = self.lrelu(x)
        x = self.adain(x, w)
        return x

class SynthesisNetwork(nn.Module):
    def __init__(self, w_dim, channels):
        super().__init__()
        self.const = ConstantInput(channels[4])
        self.blocks = nn.ModuleList()
        
        # 4x4
        self.blocks.append(nn.ModuleList([
            StyleConvBlock(channels[4], channels[4], w_dim),
            StyleConvBlock(channels[4], channels[4], w_dim)
        ]))
        
        # 8x8, 16x16, 32x32, 64x64
        self.resolutions = [8, 16, 32, 64]
        for res in self.resolutions:
            in_ch = channels[res // 2]
            out_ch = channels[res]
            self.blocks.append(nn.ModuleList([
                StyleConvBlock(in_ch, out_ch, w_dim),
                StyleConvBlock(out_ch, out_ch, w_dim)
            ]))
            
        self.to_rgb = nn.Sequential(
            EqualizedConv2d(channels[64], 3, kernel_size=1),
            nn.Tanh()
        )
        self.num_style_layers = len(self.blocks) * 2

    def forward(self, ws):
        # ws shape: (B, num_style_layers, w_dim)
        batch_size = ws.shape[0]
        x = self.const(batch_size)
        
        layer_idx = 0
        for i, block in enumerate(self.blocks):
            if i > 0:
                x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            x = block[0](x, ws[:, layer_idx])
            layer_idx += 1
            x = block[1](x, ws[:, layer_idx])
            layer_idx += 1
            
        x = self.to_rgb(x)
        return x

class Generator(nn.Module):
    def __init__(self, z_dim=512, w_dim=512, mapping_layers=8, channels=None):
        super().__init__()
        if channels is None:
            channels = {4: 512, 8: 512, 16: 256, 32: 128, 64: 64}
        self.z_dim = z_dim
        self.w_dim = w_dim
        
        self.mapping_network = MappingNetwork(z_dim, w_dim, mapping_layers)
        self.synthesis = SynthesisNetwork(w_dim, channels)
        self.num_style_layers = self.synthesis.num_style_layers

    def mapping(self, z):
        return self.mapping_network(z)
        
    def get_ws(self, z):
        w = self.mapping(z)
        ws = w.unsqueeze(1).expand(-1, self.num_style_layers, -1)
        return ws
        
    def forward(self, z=None, ws=None, return_ws=False):
        if ws is None:
            if z is None:
                raise ValueError("Either z or ws must be provided.")
            ws = self.get_ws(z)
            
        img = self.synthesis(ws)
        
        if return_ws:
            return img, ws
        return img


class MinibatchStdDev(nn.Module):
    def __init__(self, group_size=4):
        super().__init__()
        self.group_size = group_size

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        group_size = min(batch_size, self.group_size)
        if batch_size % group_size != 0:
            group_size = batch_size
            
        N = batch_size // group_size
        y = x.view(N, group_size, channels, height, width)
        y = y - y.mean(dim=1, keepdim=True)
        y = torch.mean(y ** 2, dim=1)
        y = torch.sqrt(y + 1e-8)
        y = y.mean(dim=[1, 2, 3], keepdim=True) # shape (N, 1, 1, 1)
        y = y.view(N, 1, 1, 1, 1).expand(N, group_size, 1, height, width).reshape(batch_size, 1, height, width)
        
        return torch.cat([x, y], dim=1)

class DiscriminatorBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = EqualizedConv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.lrelu1 = nn.LeakyReLU(0.2, inplace=True)
        self.conv2 = EqualizedConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.lrelu2 = nn.LeakyReLU(0.2, inplace=True)
        self.pool = nn.AvgPool2d(2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.lrelu1(x)
        x = self.conv2(x)
        x = self.lrelu2(x)
        x = self.pool(x)
        return x

class Discriminator(nn.Module):
    def __init__(self, channels=None):
        super().__init__()
        if channels is None:
            channels = {4: 512, 8: 512, 16: 256, 32: 128, 64: 64}
            
        self.from_rgb = nn.Sequential(
            EqualizedConv2d(3, channels[64], kernel_size=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.blocks = nn.Sequential(
            DiscriminatorBlock(channels[64], channels[32]),   # 64 -> 32 (AvgPool to 32x32)
            DiscriminatorBlock(channels[32], channels[16]),   # 32 -> 16 (AvgPool to 16x16)
            DiscriminatorBlock(channels[16], channels[8]),    # 16 -> 8  (AvgPool to 8x8)
            DiscriminatorBlock(channels[8], channels[4])      # 8 -> 4   (AvgPool to 4x4)
        )
        
        self.mbstd = MinibatchStdDev()
        
        self.final_conv = EqualizedConv2d(channels[4] + 1, channels[4], kernel_size=3, padding=1)
        self.final_lrelu = nn.LeakyReLU(0.2, inplace=True)
        
        self.final_linear = EqualizedLinear(channels[4] * 4 * 4, 1)

    def forward(self, x):
        x = self.from_rgb(x)
        x = self.blocks(x)
        x = self.mbstd(x)
        x = self.final_conv(x)
        x = self.final_lrelu(x)
        x = x.view(x.shape[0], -1)
        x = self.final_linear(x)
        return x

if __name__ == "__main__":
    print("Running architecture self-check...")
    
    try:
        from config import Z_DIM, W_DIM, MAPPING_LAYERS, CHANNELS
    except ImportError:
        Z_DIM = 512
        W_DIM = 512
        MAPPING_LAYERS = 8
        CHANNELS = {
            4: 512,
            8: 512,
            16: 256,
            32: 128,
            64: 64,
        }
        
    G = Generator(Z_DIM, W_DIM, MAPPING_LAYERS, CHANNELS)
    D = Discriminator(CHANNELS)
    
    z = torch.randn(4, Z_DIM)
    
    # 1. Normal Generation
    fake = G(z)
    assert fake.shape == (4, 3, 64, 64), f"G output shape mismatch: {fake.shape}"
    assert fake.min() >= -1.05 and fake.max() <= 1.05, f"G output range mismatch: min={fake.min()}, max={fake.max()}"
    
    # 2. Discriminator score
    score = D(fake)
    assert score.shape in [(4, 1), (4,)], f"D output shape mismatch: {score.shape}"
    
    # 3. W-space Generation (per-layer)
    ws = G.get_ws(z)
    assert ws.shape[0] == 4, f"WS batch size mismatch: {ws.shape[0]}"
    assert ws.shape[1] == G.num_style_layers, f"WS num layers mismatch: {ws.shape[1]} vs {G.num_style_layers}"
    
    fake2 = G(ws=ws)
    assert fake2.shape == (4, 3, 64, 64), f"G(ws) output shape mismatch: {fake2.shape}"
    
    print("Architecture self-check passed!")
