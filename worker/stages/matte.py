"""Stage 3: background removal with BiRefNet (dichotomous image segmentation).

BiRefNet predicts a soft foreground mask (0..1 per pixel) at 1024x1024; we
resize it to the image and store it as the alpha channel.
"""

import torch
from PIL import Image
from torchvision import transforms

BIREFNET_REVISION = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"


class Matter:
    def __init__(self, device: str = "cuda"):
        from transformers import AutoModelForImageSegmentation

        # trust_remote_code runs Python from the model repo, so pin the exact revision
        # we downloaded: a later (possibly malicious) push can't change what we execute.
        self.net = AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet", trust_remote_code=True, revision=BIREFNET_REVISION
        ).to(device).eval().half()
        self.device = device
        self.tf = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # ImageNet stats
        ])

    def to(self, device: str) -> "Matter":
        """Park on CPU / bring back to GPU (BiRefNet is ~1.6 GB while running)."""
        self.net.to(device)
        self.device = device
        if device == "cpu":
            torch.cuda.empty_cache()
        return self

    @torch.no_grad()
    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = img.convert("RGB")
        x = self.tf(rgb).unsqueeze(0).to(self.device, torch.float16)
        pred = self.net(x)[-1].sigmoid()[0, 0].float().cpu()
        mask = transforms.functional.to_pil_image(pred).resize(rgb.size, Image.BILINEAR)
        out = rgb.copy()
        out.putalpha(mask)
        return out
