import torch
import numpy as np
from pyannote.audio import Model, Inference
from scipy.spatial.distance import cdist

model = Model.from_pretrained("pyannote/embedding", use_auth_token=True)
infer_whole = Inference(model, window="whole")

# Let's create two random audio files
audio1 = torch.randn(1, 16000*3)
audio2 = torch.randn(1, 16000*3)

emb1 = infer_whole({"waveform": audio1, "sample_rate": 16000})
emb2 = infer_whole({"waveform": audio2, "sample_rate": 16000})

sim = 1.0 - cdist(np.expand_dims(emb1, 0), np.expand_dims(emb2, 0), metric="cosine")[0,0]
print("Random vs Random sim:", sim)
