"""Conv-net segmentation models using segmentation_models_pytorch."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


DECODER_CLASSES = {
    "unet": smp.Unet,
    "unetpp": smp.UnetPlusPlus,
    "manet": smp.MAnet,
    "deeplabv3p": smp.DeepLabV3Plus,
}


class ConvNetSeg(nn.Module):
    def __init__(self, encoder_name="tu-convnext_tiny", encoder_weights="imagenet",
                 in_channels=8, output_size=128, decoder="unet"):
        super().__init__()
        self.output_size = output_size
        decoder_cls = DECODER_CLASSES.get(decoder, smp.Unet)
        self.unet = decoder_cls(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=2,
        )

    def forward(self, image):
        logits = self.unet(image)
        if logits.shape[-1] != self.output_size:
            logits = F.interpolate(logits, size=(self.output_size, self.output_size),
                                   mode="bilinear", align_corners=False)
        return logits


def build_model(encoder_name="tu-convnext_tiny", in_channels=8, output_size=128,
                decoder="unet"):
    return ConvNetSeg(
        encoder_name=encoder_name,
        encoder_weights="imagenet",
        in_channels=in_channels,
        output_size=output_size,
        decoder=decoder,
    )
