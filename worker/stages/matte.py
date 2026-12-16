"""Stage 3: background removal with BiRefNet (dichotomous image segmentation).

BiRefNet predicts a soft foreground mask (0..1 per pixel) at 1024x1024; we
resize it to the image and store it as the alpha channel.
"""

import torch
from PIL import Image
from torchvision import transforms


class Matter:
    def __init__(self, device: str = "cuda"):
        from transformers import AutoModelForImageSegmentation

        self.net = AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet", trust_remote_code=True
        ).to(device).eval().half()
        self.device = device
        self.tf = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),  # ImageNet stats
        ])

    @torch.no_grad()
    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = img.convert("RGB")
        x = self.tf(rgb).unsqueeze(0).to(self.device, torch.float16)
        pred = self.net(x)[-1].sigmoid()[0, 0].float().cpu()
        mask = transforms.functional.to_pil_image(pred).resize(rgb.size, Image.BILINEAR)
        out = rgb.copy()
        out.putalpha(mask)
        return out
