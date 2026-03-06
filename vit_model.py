"""Dual-stem ViT with gated fusion for Mars segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class GatedFusion(nn.Module):
    def __init__(self, embed_dim=768):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Sigmoid(),
        )

    def forward(self, ctx_tokens, aux_tokens):
        combined = torch.cat([ctx_tokens, aux_tokens], dim=-1)
        g = self.gate(combined)
        return g * ctx_tokens + (1 - g) * aux_tokens


class ViTGatedFusion(nn.Module):
    """Dual-stem ViT: pretrained CTX encoder + trainable aux encoder with gated fusion.

    Band 4 (CTX) --> Pretrained PatchEmbed --> tokens_ctx
    Bands 1,2,3,5,6,7+valid --> Trainable PatchEmbed --> tokens_aux
                                        |
                                Gated Fusion
                                        |
                                Shared ViT Transformer
                                        |
                                LightMS Decoder --> (B, 2, 128, 128)
    """

    LAYER_INDICES = [2, 5, 8, 11]

    def __init__(self, checkpoint_path, aux_chans=7, output_size=128,
                 drop_path_rate=0.1, channel_dropout=0.2):
        super().__init__()
        self.grid_size = (14, 14)
        embed_dim = 768
        n_layers = len(self.LAYER_INDICES)
        self.channel_dropout = channel_dropout

        self.backbone = timm.create_model(
            "vit_base_patch16_224", in_chans=1, num_classes=0, img_size=224,
            drop_path_rate=drop_path_rate,
        )

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        msg = self.backbone.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"Backbone loaded: missing={msg.missing_keys}, unexpected={msg.unexpected_keys}")

        self.aux_patch_embed = nn.Conv2d(aux_chans, embed_dim, kernel_size=16, stride=16)
        with torch.no_grad():
            pretrained_w = self.backbone.patch_embed.proj.weight.data
            self.aux_patch_embed.weight.copy_(
                pretrained_w.repeat(1, aux_chans, 1, 1) / aux_chans
            )
            if self.backbone.patch_embed.proj.bias is not None:
                self.aux_patch_embed.bias.copy_(self.backbone.patch_embed.proj.bias.data)
            else:
                nn.init.zeros_(self.aux_patch_embed.bias)

        self.fusion = GatedFusion(embed_dim)

        self.fuse = ConvBnRelu(embed_dim * n_layers, embed_dim, kernel_size=1, padding=0)
        self.output_size = output_size
        self.up = nn.Sequential(
            ConvBnRelu(embed_dim, 256),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBnRelu(256, 128),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBnRelu(128, 64),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBnRelu(64, 32),
        )
        self.head = nn.Conv2d(32, 2, kernel_size=1)

    def _get_patch_tokens(self, ctx, aux):
        ctx_tokens = self.backbone.patch_embed(ctx)
        aux_flat = self.aux_patch_embed(aux)
        aux_tokens = aux_flat.flatten(2).transpose(1, 2)

        if self.channel_dropout >= 1.0:
            aux_tokens = torch.zeros_like(aux_tokens)
        elif self.training and self.channel_dropout > 0:
            if torch.rand(1).item() < self.channel_dropout:
                aux_tokens = torch.zeros_like(aux_tokens)

        return self.fusion(ctx_tokens, aux_tokens)

    def forward(self, ctx, aux):
        fused_tokens = self._get_patch_tokens(ctx, aux)

        x = fused_tokens + self.backbone.pos_embed[:, 1:, :]
        cls_token = self.backbone.cls_token + self.backbone.pos_embed[:, :1, :]
        cls_token = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = self.backbone.pos_drop(x)

        features = []
        for i, blk in enumerate(self.backbone.blocks):
            x = blk(x)
            if i in self.LAYER_INDICES:
                patch_tokens = x[:, 1:, :]
                B, N, D = patch_tokens.shape
                h = w = int(N ** 0.5)
                feat = patch_tokens.transpose(1, 2).reshape(B, D, h, w)
                features.append(feat)

        fused = self.fuse(torch.cat(features, dim=1))
        x = self.up(fused)
        x = self.head(x)
        return F.interpolate(x, size=(self.output_size, self.output_size),
                             mode="bilinear", align_corners=False)
