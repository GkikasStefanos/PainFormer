# PainFormer

**A Vision Foundation Model for Facial and Biosignal Analysis**

[Paper (IEEE, open access)](https://ieeexplore.ieee.org/document/11150483) · [DOI](https://doi.org/10.1109/TAFFC.2025.3605475) · [arXiv](https://arxiv.org/abs/2505.01571) · [Hugging Face](https://huggingface.co/gkikasstefanos/PainFormer)

PainFormer is a vision foundation model for facial and biosignal analysis, pre-trained on 14 tasks/datasets with 10.9 M samples in total via multi-task learning. The pre-training encompasses facial recognition, emotion recognition, and biosignal (EEG, EMG, and ECG) datasets. The input is a facial image or a visual representation of a biosignal, and the output is a 160-D embedding.

<p align="center">
  <img src="docs/input_output.png" alt="Input and output of PainFormer" width="100%"/>
</p>

## Quick start

```bash
pip install -U torch torchvision transformers pillow
```

```python
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained("gkikasstefanos/PainFormer", trust_remote_code=True)
model = model.to(device).eval()

# image size and VGG-Face2 statistics used in the pre-training
to_tensor = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.6068, 0.4517, 0.3800], std=[0.2492, 0.2173, 0.2082])
])

img = Image.open("image.png").convert("RGB")  # facial image or visual representation of a biosignal
x = to_tensor(img).unsqueeze(0).to(device)    # [1, 3, 224, 224]

with torch.no_grad():
    emb = model(x)  # [1, 160]

print(emb.shape)
```

## Pre-training datasets

| Dataset               |  Samples | Classes | Modality      |
| --------------------- | -------: | ------: | ------------- |
| VGGFace2              |   3.31 M |   9,131 | Facial images |
| SpeakingFaces RGB     |   0.76 M |     142 | Facial images |
| SpeakingFaces Thermal |   0.76 M |     142 | Facial images |
| DigiFace-1M           |   0.72 M |  10,000 | Facial images |
| DigiFace-1M           |   0.50 M | 100,000 | Facial images |
| AffectNet             |   0.40 M |       8 | Facial images |
| SFace                 |   1.84 M |  10,341 | Facial images |
| CASIA-WebFace         |   0.50 M |  10,575 | Facial images |
| RAF-DB basic          |   15,000 |       7 | Facial images |
| RAF-DB compound       |    4,000 |      11 | Facial images |
| Compound FEE-DB       |    6,000 |      26 | Facial images |
| EEG-BST-SZ            |   1.50 M |       2 | EEG           |
| Silent-EMG            |   0.19 M |       8 | EMG           |
| ECG HBC Dataset       |   0.45 M |       5 | ECG           |

## Results

In the [paper](https://ieeexplore.ieee.org/document/11150483), PainFormer was evaluated on automatic pain assessment as the downstream task. The embeddings are fed into the Embedding-Mixer, which performs the final assessment.

| Dataset | Modality        | Representation                          | Accuracy (%) |
| ------- | --------------- | --------------------------------------- | -----------: |
| BioVid  | Video           | RGB, thermal and depth frames           |        76.55 |
| BioVid  | ECG             | Spectrogram-PSD                         |        75.49 |
| BioVid  | EMG             | Waveform and spectrogram-PSD            |        72.84 |
| BioVid  | GSR             | Waveform                                |        88.99 |
| BioVid  | Video and GSR   | RGB, thermal and depth frames, waveform |        89.08 |
| AI4Pain | Video and fNIRS | RGB frames and waveform                 |        55.69 |

BioVid: Part A, No Pain vs. Very Severe Pain, leave-one-subject-out cross-validation. AI4Pain: three pain levels, testing set.

<p align="center">
  <img src="docs/painformer_overview.png" alt="PainFormer overview" width="100%"/>
</p>

<p align="center"><b>Figure&nbsp;1.</b> PainFormer overview.</p>

## Model

|                  | PainFormer                                  |
| ---------------- | ------------------------------------------- |
| **Input**        | Facial image or visual representation of a biosignal, 224 × 224 |
| **Output**       | 160-D embedding                             |
| **Parameters**   | 19.60 M                                     |
| **Compute**      | 5.82 GFLOPs                                 |
| **Pre-training** | 14 tasks/datasets, 10.9 M samples           |
| **Weights**      | [`model.safetensors`](https://huggingface.co/gkikasstefanos/PainFormer/blob/main/model.safetensors), 78 MB, on Hugging Face |
| **Code**         | [`painformer.py`](painformer.py), PyTorch ≥ 2.0 |

<p align="center">
  <img src="docs/painformer_architecture.png" alt="PainFormer architecture" width="100%"/>
</p>

<p align="center"><b>Figure&nbsp;2.</b> PainFormer architecture.</p>

See also [Tiny-BioMoE](https://github.com/GkikasStefanos/Tiny-BioMoE), a lightweight embedding model for biosignal analysis.

## Citation

```bibtex
@article{gkikas_painformer_2025,
  author  = {Gkikas, Stefanos and Rojas, Raul Fernandez and Tsiknakis, Manolis},
  title   = {PainFormer: A Vision Foundation Model for Automatic Pain Assessment},
  journal = {IEEE Transactions on Affective Computing},
  year    = {2025},
  volume  = {16},
  number  = {4},
  pages   = {3369--3386},
  doi     = {10.1109/TAFFC.2025.3605475}
}
```

## Licence

* Code & weights: **MIT Licence**, see [LICENSE](LICENSE).

## Contact

Email **Stefanos Gkikas:** gikasstefanos［at］gmail［dot］com
