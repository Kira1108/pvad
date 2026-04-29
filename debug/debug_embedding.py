import torch
import numpy as np
from pyannote.audio import Model, Inference
from scipy.spatial.distance import cdist

model = Model.from_pretrained("pyannote/embedding", use_auth_token=True)
infer = Inference(model, window="whole")

audio1 = torch.randn(1, 16000//2) # 0.5s

# Inference wrapper
emb_inf1 = infer({"waveform": audio1, "sample_rate": 16000})

print("Inference emb1 type and shape:", type(emb_inf1))
if isinstance(emb_inf1, np.ndarray):
    print("Shape:", emb_inf1.shape)
elif hasattr(emb_inf1, 'data'):
    print("Data Shape:", emb_inf1.data.shape)
