# RegNetY-16GF SWAG feature encoder

This frozen encoder turns one RGB food photo into a vector of 3,024 features. A separate fitted classifier is needed to predict dietary labels. The notebook's default evaluation uses its own cached features and fitted classifier.

## Download

Choose one [v1.0.0 release asset](https://github.com/bhc6/food-swag-encoder/releases/tag/v1.0.0).

| File | Size | Use |
| --- | ---: | --- |
| [swag_encoder_fp32.pt](https://github.com/bhc6/food-swag-encoder/releases/download/v1.0.0/swag_encoder_fp32.pt) | 308 MiB | Original precision for reproducing the feature cache |
| [swag_encoder.pt](https://github.com/bhc6/food-swag-encoder/releases/download/v1.0.0/swag_encoder.pt) | 154 MiB | Compact storage. Rounding the weights can change the features |

Both files are PyTorch state dictionaries. The compact file retains integer batch counters. The example loads either file into a float32 model on the CPU.

## Extract features

Tested with Python 3.13, PyTorch 2.15.0, Torchvision 0.29.2 and Pillow 13.0.0. Save the chosen checkpoint in the working directory and set the image path below.

```python
from pathlib import Path
import hashlib

import torch
from PIL import Image, ImageOps
from torchvision import models, transforms

digests = {
    "swag_encoder_fp32.pt": "7ba9592463a95354830715ba15d97c25a930a7dba577a42bd6d5e63ef75b2c90",
    "swag_encoder.pt": "3d6039d4c82b34357c4032e41d8aa4d032e85712c0d693bcbe14fba72b1367d0",
}

def load_encoder(path):
    path = Path(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digests[path.name]:
            raise ValueError("Checkpoint SHA-256 mismatch")
    model = models.regnet_y_16gf(weights=None)
    model.fc = torch.nn.Identity()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)

preprocess = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def pixels(path):
    with Image.open(path) as image:
        image.draft("RGB", (512, 512))
        return preprocess(ImageOps.exif_transpose(image).convert("RGB"))

encoder = load_encoder("swag_encoder_fp32.pt")
with torch.inference_mode():
    features = encoder(pixels("photo.jpg").unsqueeze(0))
    print(features.shape)
```

The original cache used batches of 32 and rounded the **output vectors** to float16. For a comparison with the cache, use the FP32 file and convert the output with `features.half()`. Computation can vary slightly by hardware, library version and batch size.

## Source and terms

The original [Meta AI SWAG](https://github.com/facebookresearch/SWAG) weights are distributed through [Torchvision](https://download.pytorch.org/models/regnet_y_16gf_lc_swag-f3ec0043.pth) as `RegNet_Y_16GF_Weights.IMAGENET1K_SWAG_LINEAR_V1`. Both exports remove the ImageNet classification layer. The compact export also converts floating-point tensors to half precision. No additional training was performed.

The weights are shared for **non-commercial use** under [CC BY-NC 4.0](https://github.com/facebookresearch/SWAG/blob/main/LICENSE), including its warranty disclaimer. Please retain attribution and identify any changes when sharing.

Singh et al. (2022). [Revisiting Weakly Supervised Pre-Training of Visual Perception Models](https://arxiv.org/abs/2201.08371). CVPR.
