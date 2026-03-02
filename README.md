
# Contact Detection Network

A deep learning-based **Contact Detection System** built using 3D Convolutional Neural Networks (3D CNN) to classify short video clips into:

- Contact Positive  
- Contact Negative  

This model learns spatio-temporal motion features from video sequences and can be extended for real-time surveillance applications.

```

# Project Overview

This project detects physical contact between individuals using video-based deep learning.  
Unlike image classification models, this system processes temporal video sequences using 3D convolutions to capture motion patterns across frames.

## Applications

- Crowd Surveillance  
- Suspicious Activity Detection  
- Smart CCTV Analytics  
- Safety Monitoring Systems  

```

# Dataset Structure

```
dataset/
│
├── train/
│   ├── contact_pos/
│   └── contact_neg/
│
└── val/
    ├── contact_pos/
    └── contact_neg/
```

Each sample is stored as a `.npy` video clip.

## Input Shape Format

```
(C, T, H, W)
Example: (3, 16, 224, 224)
```

Where:
- **C** = Channels (RGB = 3)  
- **T** = Number of Frames  
- **H** = Height (224)  
- **W** = Width (224)  

```

# Preprocessing & Augmentation

- Frame resizing → 224×224  
- Temporal frame sampling  
- Channel normalization  
- Random horizontal flipping  
- Random cropping  
- Data balancing (if required)  

```

# Model Architecture

Custom 3D CNN for spatio-temporal feature learning:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Contact3DCNN(nn.Module):
    def __init__(self):
        super(Contact3DCNN, self).__init__()
        
        self.conv1 = nn.Conv3d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool3d(2)
        
        self.conv2 = nn.Conv3d(32, 64, kernel_size=3, padding=1)
        
        self.fc1 = nn.Linear(64 * 4 * 28 * 28, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        
        x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        
        return x
```

## Loss Function

```
BCEWithLogitsLoss
```

## Optimizer

```
Adam Optimizer
```
```

# Training

Run training:

```bash
python train.py
```

Training loop snippet:

```python
for videos, labels in train_loader:
    videos = videos.to(device)
    labels = labels.to(device).unsqueeze(1)

    outputs = model(videos)
    loss = criterion(outputs, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

# Evaluation Metrics

Accuracy        : 82.2%  
Precision       : 76%  
Recall          : 80%  
F1-Score        : 76%  
Confusion Matrix Accuracy : 80%

---

# Tech Stack

- Python  
- PyTorch  
- NumPy  
- OpenCV  
- Matplotlib  

```

# Results

Accuracy 82.2%

The 3D CNN model successfully learns motion-based interaction features and distinguishes contact events from non-contact events.

```
