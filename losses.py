"""Lovasz-softmax loss for IoU optimization + combined losses."""

import torch
import torch.nn.functional as F


def _lovasz_grad(gt_sorted):
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def _lovasz_softmax_flat(probas, labels, classes="present"):
    C = probas.size(1)
    losses = []
    for c in range(C):
        fg = (labels == c).float()
        if fg.sum() == 0 and classes == "present":
            continue
        if C == 1:
            fg_class = 1.0 - probas[:, 0]
        else:
            fg_class = probas[:, c]
        errors = (fg - fg_class).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        perm = perm.data
        fg_sorted = fg[perm]
        losses.append(torch.dot(errors_sorted, _lovasz_grad(fg_sorted)))
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=probas.device)


def lovasz_softmax(probas, labels, classes="present"):
    probas = probas.permute(0, 2, 3, 1).contiguous().view(-1, 2)
    labels = labels.view(-1).long()
    return _lovasz_softmax_flat(probas, labels, classes=classes)


def dice_loss_2class(logits, targets, smooth=1.0):
    probs = torch.softmax(logits, dim=1)
    targets_long = targets.squeeze(1).long()
    targets_oh = torch.zeros_like(probs)
    targets_oh.scatter_(1, targets_long.unsqueeze(1), 1)
    losses = []
    for c in range(2):
        p = probs[:, c]
        t = targets_oh[:, c]
        inter = (p * t).sum(dim=(1, 2))
        union = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
        dice = (2.0 * inter + smooth) / (union + smooth)
        losses.append(1.0 - dice.mean())
    return sum(losses) / len(losses)


def combined_loss_2class(logits, targets, lovasz_weight=0.5):
    """CE + Dice + Lovasz for 2-class segmentation."""
    targets_long = targets.squeeze(1).long()
    ce = F.cross_entropy(logits, targets_long)
    dice = dice_loss_2class(logits, targets)
    probs = torch.softmax(logits, dim=1)
    lov = lovasz_softmax(probs, targets_long, classes="present")
    return ce + dice + lovasz_weight * lov


def combined_loss_with_conf(logits, targets, conf_mask):
    """Combined loss with confidence masking for pseudo-labels."""
    targets_long = targets.squeeze(1).long()
    conf = conf_mask.squeeze(1).float()
    ce_per_pixel = F.cross_entropy(logits, targets_long, reduction="none")
    ce = (ce_per_pixel * conf).sum() / (conf.sum() + 1e-6)
    probs = torch.softmax(logits, dim=1)
    targets_oh = torch.zeros_like(probs)
    targets_oh.scatter_(1, targets_long.unsqueeze(1), 1)
    smooth = 1.0
    dice_losses = []
    for c in range(2):
        p = probs[:, c] * conf
        t = targets_oh[:, c] * conf
        inter = (p * t).sum(dim=(1, 2))
        union = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
        dice = (2.0 * inter + smooth) / (union + smooth)
        dice_losses.append(1.0 - dice.mean())
    dice = sum(dice_losses) / 2
    return ce + dice
