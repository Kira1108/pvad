import torch
import numpy as np
from pvad import TargetSpeakerVAD

vad = TargetSpeakerVAD()
print("Initialized")
# Fake audio tensor (batch=1, channel=1, samples=16000)
audio = torch.randn(1, 1, 16000)
vad.enroll_main_speaker(audio)
print("Enrolled")
res = vad.process_chunk(audio)
print("Result:", res)
