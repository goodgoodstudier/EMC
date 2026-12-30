import os
import math
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    resnet50, ResNet50_Weights,
    vgg16, VGG16_Weights,
    vit_b_16, ViT_B_16_Weights,
    vit_l_16, ViT_L_16_Weights,
    swin_v2_s, Swin_V2_S_Weights,
)

logger = logging.getLogger(__name__)


def _find_local_weight(weights_dir, base_name):
    """在 weights 目录下查找匹配前缀 base_name 的 .pth 文件，支持带哈希后缀的官方命名。"""
    if not os.path.isdir(weights_dir):
        return None
    direct = os.path.join(weights_dir, f"{base_name}.pth")
    if os.path.exists(direct):
        return direct
    prefix = f"{base_name}-"
    for fname in os.listdir(weights_dir):
        if fname.startswith(prefix) and fname.endswith('.pth'):
            return os.path.join(weights_dir, fname)
    return None


def _safe_load_weights(model, local_path, fallback_weights, name):
    """
    安全加载预训练权重。
    使用 shape-filtering 策略加载匹配的参数，跳过不匹配的参数形状。
    """
    model_state = model.state_dict()
    
    if os.path.exists(local_path):
        loaded = torch.load(local_path, map_location='cpu')
        filtered_sd = {k: v for k, v in loaded.items()
                       if k in model_state and v.shape == model_state[k].shape}
        skipped = [k for k, v in loaded.items()
                    if k not in model_state or v.shape != model_state[k].shape]
        model.load_state_dict(filtered_sd, strict=False)
        logger.info(f"从本地加载{name}权重: {local_path} (加载{len(filtered_sd)}层, 跳过{len(skipped)}层)")
        return model
    
    weights_dir = os.path.dirname(local_path)
    base_name = os.path.splitext(os.path.basename(local_path))[0]
    matched = _find_local_weight(weights_dir, base_name)
    if matched:
        loaded = torch.load(matched, map_location='cpu')
        filtered_sd = {k: v for k, v in loaded.items()
                       if k in model_state and v.shape == model_state[k].shape}
        skipped = [k for k, v in loaded.items()
                    if k not in model_state or v.shape != model_state[k].shape]
        model.load_state_dict(filtered_sd, strict=False)
        logger.info(f"从本地加载{name}权重(模糊匹配): {matched} (加载{len(filtered_sd)}层, 跳过{len(skipped)}层)")
        return model
    
    try:
        if hasattr(fallback_weights, 'url'):
            pretrained_state_dict = torch.hub.load_state_dict_from_url(
                fallback_weights.url, map_location='cpu'
            )
        elif isinstance(fallback_weights, str):
            pretrained_state_dict = torch.hub.load_state_dict_from_url(
                fallback_weights, map_location='cpu'
            )
        else:
            pretrained_state_dict = fallback_weights
        
        filtered_sd = {k: v for k, v in pretrained_state_dict.items()
                       if k in model_state and v.shape == model_state[k].shape}
        skipped = [k for k, v in pretrained_state_dict.items()
                    if k not in model_state or v.shape != model_state[k].shape]
        model.load_state_dict(filtered_sd, strict=False)
        logger.info(f"从PyTorch服务器下载{name}权重 (加载{len(filtered_sd)}层, 跳过{len(skipped)}层)")
    except Exception as e:
        logger.warning(f"未找到{name}预训练权重: {e}, 使用随机初始化")
    return model


def _freeze_by_ratio(module, freeze_ratio):
    params = list(module.parameters())
    num_freeze = int(len(params) * freeze_ratio)
    for p in params[:num_freeze]:
        p.requires_grad = False
    for p in params[num_freeze:]:
        p.requires_grad = True


class ResNet50Backbone(nn.Module):
    def __init__(self, pretrained=True, freeze_ratio=0.8):
        super().__init__()
        if pretrained:
            model = _safe_load_weights(
                resnet50(weights=None),
                os.path.join("weights", "resnet50-0676ba61.pth"),
                ResNet50_Weights.IMAGENET1K_V1,
                "ResNet50",
            )
        else:
            model = resnet50(weights=None)
        self.feature_extractor = nn.Sequential(
            model.conv1, model.bn1, model.relu, model.maxpool,
            model.layer1, model.layer2, model.layer3, model.layer4
        )
        self.feature_dim = 2048
        self.downsample = 32
        _freeze_by_ratio(self.feature_extractor, freeze_ratio)

    def forward(self, x):
        features = self.feature_extractor(x)
        return torch.nan_to_num(features, nan=0.0, posinf=1e4, neginf=-1e4)


class VGG16Backbone(nn.Module):
    def __init__(self, pretrained=True, freeze_ratio=0.8):
        super().__init__()
        if pretrained:
            model = _safe_load_weights(
                vgg16(weights=None),
                os.path.join("weights", "vgg16-397923af.pth"),
                VGG16_Weights.IMAGENET1K_V1,
                "VGG16",
            )
        else:
            model = vgg16(weights=None)
        self.feature_extractor = nn.Sequential(*list(model.features.children())[:-1])
        self.feature_dim = 512
        self.downsample = 16
        _freeze_by_ratio(self.feature_extractor, freeze_ratio)

    def forward(self, x):
        features = self.feature_extractor(x)
        return torch.nan_to_num(features, nan=0.0, posinf=1e4, neginf=-1e4)


class ViTBackbone(nn.Module):
    """
    ViT backbone for object detection.
    Supported models: vit_b_16 / vit_l_16 / swin_v2_s
    Output: [B, C, H, W] 2D feature map compatible with RPN / ROIAlign.
    """
    _MODELS = {
        'vit_b_16': {'factory': vit_b_16, 'weights': ViT_B_16_Weights.IMAGENET1K_V1,
                     'local': 'vit_b_16.pth', 'feature_dim': 768, 'patch_size': 16, 'downsample': 16},
        'vit_l_16': {'factory': vit_l_16, 'weights': ViT_L_16_Weights.IMAGENET1K_V1,
                     'local': 'vit_l_16.pth', 'feature_dim': 1024, 'patch_size': 16, 'downsample': 16},
        'swin_v2_s': {'factory': swin_v2_s, 'weights': Swin_V2_S_Weights.IMAGENET1K_V1,
                       'local': 'swin_v2_s.pth', 'feature_dim': 768, 'patch_size': None, 'downsample': 32},
    }

    def __init__(self, model_name='vit_b_16', pretrained=True, freeze_ratio=0.8):
        super().__init__()
        if model_name not in self._MODELS:
            raise ValueError(f"未知的ViT模型: {model_name}, 可选: {list(self._MODELS.keys())}")
        cfg = self._MODELS[model_name]
        self.model_name = model_name
        self.feature_dim = cfg['feature_dim']
        self.downsample = cfg['downsample']
        self.patch_size = cfg['patch_size']

        if pretrained:
            model = _safe_load_weights(
                cfg['factory'](weights=None),
                os.path.join("weights", cfg['local']),
                cfg['weights'],
                model_name.upper(),
            )
        else:
            model = cfg['factory'](weights=None)

        if model_name.startswith('vit'):
            self.vit = model
            self.feature_extractor = nn.Sequential(model.conv_proj, *model.encoder.layers)
        else:
            self.swin = model
            self.feature_extractor = model
        _freeze_by_ratio(self.feature_extractor, freeze_ratio)

    def forward(self, x):
        B, _, H, W = x.shape
        if self.model_name.startswith('vit'):
            target_size = self.vit.image_size
            if (H, W) != (target_size, target_size):
                x = F.interpolate(x, size=(target_size, target_size), mode='bilinear', align_corners=False)
            tokens = self.vit._process_input(x)
            cls_token = self.vit.class_token.expand(B, -1, -1)
            tokens = torch.cat([cls_token, tokens], dim=1)
            tokens = tokens + self.vit.encoder.pos_embedding.to(tokens.dtype)
            for layer in self.vit.encoder.layers:
                tokens = layer(tokens)
            if self.vit.encoder.ln is not None:
                tokens = self.vit.encoder.ln(tokens)
            tokens = tokens[:, 1:]
            H_feat = target_size // self.patch_size
            W_feat = target_size // self.patch_size
            features = tokens.transpose(1, 2).reshape(B, self.feature_dim, H_feat, W_feat)
            orig_H_feat = H // self.patch_size
            orig_W_feat = W // self.patch_size
            if (H_feat, W_feat) != (orig_H_feat, orig_W_feat):
                features = F.interpolate(features, size=(orig_H_feat, orig_W_feat), mode='bilinear', align_corners=False)
        else:
            features = self.swin(x)
        return torch.nan_to_num(features, nan=0.0, posinf=1e4, neginf=-1e4)


class DINOv2ViTBackbone(nn.Module):
    """
    DINOv2 ViT-L/14 backbone for object detection.

    - 加载自 DINOv2 官方预训练权重 (dinov2_vitl14_pretrain.pth)
    - patch_size = 14, feature_dim = 1024, downsample = 14
    - 输出 [B, C, H, W] 2D 特征图，兼容 RPN / ROIAlign
    - 自动 pad 输入到 14 的倍数，并对 pos_embed 做二维双三次插值
    """
    _MODELS = {
        'dinov2_vits14': {'feature_dim': 384, 'depth': 12, 'num_heads': 6, 'mlp_ratio': 4},
        'dinov2_vitb14': {'feature_dim': 768, 'depth': 12, 'num_heads': 12, 'mlp_ratio': 4},
        'dinov2_vitl14': {'feature_dim': 1024, 'depth': 24, 'num_heads': 16, 'mlp_ratio': 4},
        'dinov2_vitg14': {'feature_dim': 1536, 'depth': 40, 'num_heads': 24, 'mlp_ratio': 4},
    }

    def __init__(self, model_name='dinov2_vitl14', pretrained=True, freeze_ratio=0.8):
        super().__init__()
        name = model_name.lower().strip()
        if name not in self._MODELS:
            raise ValueError(f"未知的DINOv2模型: {model_name}, 可选: {list(self._MODELS.keys())}")
        cfg = self._MODELS[name]
        self.model_name = name
        self.feature_dim = cfg['feature_dim']
        self.depth = cfg['depth']
        self.num_heads = cfg['num_heads']
        self.mlp_ratio = cfg['mlp_ratio']
        self.patch_size = 14
        self.downsample = 14
        embed_dim = self.feature_dim

        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=self.patch_size,
                                      stride=self.patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        self.blocks = nn.ModuleList([
            self._make_block(embed_dim, self.num_heads, self.mlp_ratio)
            for _ in range(self.depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        if pretrained:
            self._load_dinov2_weights(name)

        _freeze_by_ratio(self, freeze_ratio)

    @staticmethod
    def _make_block(dim, num_heads, mlp_ratio):
        """构建一个 DINOv2 Block（含 LayerScale）。key 命名与官方一致。"""
        block = nn.Module()
        block.norm1 = nn.LayerNorm(dim)
        block.attn = nn.Module()
        block.attn.qkv = nn.Linear(dim, dim * 3)
        block.attn.proj = nn.Linear(dim, dim)
        block.ls1 = nn.Parameter(torch.ones(dim))
        block.norm2 = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio
        block.mlp = nn.Module()
        block.mlp.fc1 = nn.Linear(dim, hidden)
        block.mlp.fc2 = nn.Linear(hidden, dim)
        block.ls2 = nn.Parameter(torch.ones(dim))
        block.num_heads = num_heads
        block.head_dim = dim // num_heads
        block.dim = dim
        return block

    @staticmethod
    def _attention(x, qkv_weight, qkv_bias, proj_weight, proj_bias, num_heads, head_dim):
        """标准多头自注意力（不依赖 nn.Module 注册，便于 checkpoint）。"""
        B, N, C = x.shape
        qkv = F.linear(x, qkv_weight, qkv_bias)
        qkv = qkv.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, N, C)
        out = F.linear(attn, proj_weight, proj_bias)
        return out

    def _block_forward(self, block, x):
        """单个 Block 前向：Pre-norm + Attention + LayerScale + MLP

        注意：attention 分支必须先过 norm1。DINOv2 官方实现是
            x = x + ls1 * attn(norm1(x))
            x = x + ls2 * mlp(norm2(x))
        norm1 必须位于注意力分支之前，以保持深层特征的数值尺度。
        """
        attn_out = self._attention(
            block.norm1(x),
            block.attn.qkv.weight, block.attn.qkv.bias,
            block.attn.proj.weight, block.attn.proj.bias,
            block.num_heads, block.head_dim,
        )
        x = x + block.ls1 * attn_out
        mlp_out = block.mlp.fc2(F.gelu(block.mlp.fc1(block.norm2(x))))
        x = x + block.ls2 * mlp_out
        return x

    @staticmethod
    def _remap_dinov2_keys(sd):
        """把官方 DINOv2 的 key 映射到本实现的命名。

        官方: patch_embed.proj.weight / blocks.N.ls1.gamma / blocks.N.ls2.gamma
        本实现: patch_embed.weight / blocks.N.ls1 / blocks.N.ls2
        将官方 DINOv2 的键名映射到本实现的命名，确保预训练参数被正确加载。
        """
        out = {}
        for k, v in sd.items():
            nk = k
            if nk.startswith("patch_embed.proj."):
                nk = "patch_embed." + nk[len("patch_embed.proj."):]
            elif nk.endswith(".ls1.gamma"):
                nk = nk[:-len(".ls1.gamma")] + ".ls1"
            elif nk.endswith(".ls2.gamma"):
                nk = nk[:-len(".ls2.gamma")] + ".ls2"
            out[nk] = v
        return out

    def _load_dinov2_weights(self, name):
        """加载 DINOv2 官方预训练权重，支持 shape 自适应 pos_embed 插值。"""
        local_path = os.path.join("weights", f"{name}_pretrain.pth")
        if not os.path.exists(local_path):
            weights_dir = os.path.dirname(local_path)
            base_name = f"{name}_pretrain"
            local_path = _find_local_weight(weights_dir, base_name) or local_path

        if not os.path.exists(local_path):
            raise RuntimeError(
                f"未找到{name}预训练权重: {local_path}。"
                f"请把官方权重放到 weights/ 下（或改工作目录），"
                f"不要用随机初始化的 DINOv2 训练。")

        loaded = torch.load(local_path, map_location='cpu')
        if isinstance(loaded, dict) and 'model' in loaded:
            loaded = loaded['model']
        loaded = {k: v for k, v in loaded.items() if torch.is_tensor(v)}
        loaded = self._remap_dinov2_keys(loaded)
        model_state = self.state_dict()

        filtered_sd = {}
        skipped = []
        for k, v in loaded.items():
            if k in model_state and v.shape == model_state[k].shape:
                filtered_sd[k] = v
            else:
                skipped.append(k)
        missing, unexpected = self.load_state_dict(filtered_sd, strict=False)

        for crit in ("patch_embed.weight", "patch_embed.bias"):
            if crit not in filtered_sd:
                raise RuntimeError(
                    f"{name} 预训练权重装载失败：{crit} 未匹配。"
                    f"当前加载 {len(filtered_sd)} 层，跳过 {len(skipped)} 层。")
        if len(skipped) > 3:
            logger.warning(f"{name} 权重仍有 {len(skipped)} 个键未加载: {skipped[:5]}")
        logger.info(
            f"从本地加载{name}权重: {local_path} "
            f"(加载{len(filtered_sd)}层, 跳过{len(skipped)}层, missing={len(missing)})"
        )

        with torch.no_grad():
            if hasattr(self, 'pos_embed') and self.pos_embed.shape == loaded.get('pos_embed', self.pos_embed).shape:
                self.pos_embed.copy_(loaded['pos_embed'])

    def _interpolate_pos_embed(self, pos_embed, h_new, w_new):
        """将预训练 pos_embed 双三次插值到新的 patch grid 尺寸。"""
        cls_pos = pos_embed[:, :1, :]
        patch_pos = pos_embed[:, 1:, :]
        N_old = patch_pos.size(1)
        h_old = int(round(math.sqrt(N_old)))
        w_old = h_old
        D = pos_embed.size(-1)
        patch_pos = patch_pos.reshape(1, h_old, w_old, D).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(h_new, w_new), mode='bicubic', align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, h_new * w_new, D)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, x, pooling='gap', n_frozen_blocks=None):
        """pooling='gap' -> [B,D,Hp,Wp] patch 特征图; 'cls' -> [B,D] 全局 CLS token。

        n_frozen_blocks: 部分解冻支持。若指定且 0<n<len(blocks)，则前 n 个 block 在
            torch.no_grad() 中运行并 detach 断开梯度，后 len(blocks)-n 个 block 正常计算
            梯度。用于"前20层冻结+后4层微调"的增量学习方案，既保留通用特征又学习
            任务判别性表示，同时控制内存和计算量。None 表示全部 block 正常计算。
        """
        B, _, H, W = x.shape
        p = self.patch_size
        pad_h = (p - H % p) % p
        pad_w = (p - W % p) % p
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), value=0)
        Hp, Wp = x.size(2) // p, x.size(3) // p

        feats = self.patch_embed(x)
        tokens = feats.flatten(2).transpose(1, 2)

        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)

        pos = self.pos_embed
        if pos.size(1) != tokens.size(1):
            pos = self._interpolate_pos_embed(pos, Hp, Wp)
        tokens = tokens + pos.to(tokens.dtype)

        if n_frozen_blocks is not None and 0 < int(n_frozen_blocks) < len(self.blocks):
            n_frozen = int(n_frozen_blocks)
            with torch.no_grad():
                for i in range(n_frozen):
                    tokens = self._block_forward(self.blocks[i], tokens)
            tokens = tokens.detach()
            for i in range(n_frozen, len(self.blocks)):
                tokens = self._block_forward(self.blocks[i], tokens)
        else:
            for block in self.blocks:
                tokens = self._block_forward(block, tokens)

        tokens = self.norm(tokens)
        self._last_cls = tokens[:, 0, :].detach()
        if pooling == 'cls':
            return torch.nan_to_num(tokens[:, 0, :], nan=0.0, posinf=1e4, neginf=-1e4)
        patch_tokens = tokens[:, 1:, :]
        features = patch_tokens.transpose(1, 2).reshape(B, self.feature_dim, Hp, Wp)
        return torch.nan_to_num(features, nan=0.0, posinf=1e4, neginf=-1e4)


def get_backbone(name, pretrained=True, freeze_ratio=0.8):
    """统一的骨干网络工厂。name 可选: vgg16 / resnet50 / vit_b_16 / vit_l_16 / swin_v2_s / dinov2_vitl14 等"""
    name = name.lower().strip()
    if name == 'vgg16':
        return VGG16Backbone(pretrained=pretrained, freeze_ratio=freeze_ratio)
    if name == 'resnet50':
        return ResNet50Backbone(pretrained=pretrained, freeze_ratio=freeze_ratio)
    if name in ViTBackbone._MODELS:
        return ViTBackbone(model_name=name, pretrained=pretrained, freeze_ratio=freeze_ratio)
    if name in DINOv2ViTBackbone._MODELS:
        return DINOv2ViTBackbone(model_name=name, pretrained=pretrained, freeze_ratio=freeze_ratio)
    raise ValueError(f"未知的骨干网络: {name}, 可选: vgg16 / resnet50 / vit_b_16 / vit_l_16 / swin_v2_s / dinov2_vits14 / dinov2_vitb14 / dinov2_vitl14 / dinov2_vitg14")
