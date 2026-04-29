# Agent Notes: PVAD V1 TargetSpeakerVAD Architecture

**Goal**: Build a persistent speaker-verification VAD loop using `pyannote/embedding`.

## Critical Learnings

### The Pyannote Embedding "Gotcha":
1. **Raw `model()` output on short (0.5s/100ms) chunks is incredibly unstable**. If we simply do `torch.mean(...)` on its raw features over brief slices, the similarity metric collapses to terrible values (~`0.1-0.2`) due to the loss of temporal receptive fields. Short chunks do not have enough phones.
2. **Inference Wrapper**: Must use Pyannote's `Inference` wrapper (`Inference(self.model, window="whole")`) over raw model execution. It elegantly handles down-sampling and proper normalization paths for the embeddings.
3. **The Sliding Context Buffer (The fix)**:
   - Output must trigger rapidly (every 0.5s).
   - But extraction *needs* a long context (e.g., 3.0s).
   - **Solution**: Keep a 3s rolling buffer in memory. On every 0.5s tick, we: 
     - Energy-test the *new 0.5s chunk* to reject generic noise.
     - If it passes the energy check, append it to the 3s pool.
     - Push the *entire pool* into the `Inference` API.
     - Clean out the pool if it fails the energy check to prevent subsequent speech inputs from mixing heavily with recorded silence/noise.

## Code Architecture:
```python
# At 0.5s slices -> VAD check -> append -> 3s slice -> Embedding extraction.
Class: TargetSpeakerVAD(
   sim_threshold=0.50, # Perfect for general environment testing instead of 0.65
   energy_ratio=0.4,   # Rejects volumes beneath 40% of baseline averages
   use_auth_token=True # Required.
)
```

## Useful Run Scripts:
- `live_demo.py`: Standard PyAudio-based continuous stream. Uses a 3-second explicit enrollment phase followed by a while-looped `stream.read()`.
- `debug/*.py`: Contains debug tests verifying shape output (2D requirements for `cdist([[]])`) and the raw model divergence bugs.