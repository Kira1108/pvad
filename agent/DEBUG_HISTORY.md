# PVAD Debugging History & Post-Mortem

This file records the step-by-step debugging journey of building the Target Speaker VAD using `pyannote/embedding`. It serves as a reference for future AI agents to avoid re-treading the same pitfalls.

## Phase 1: The 401 Unauthorized Issue
- **Symptom**: `huggingface_hub.errors.GatedRepoError: 401 Client Error` when loading `pyannote/embedding`.
- **Root Cause**: The Pyannote model is hosted on a gated repo. Hugging Face requires an explicit authentication token to access it.
- **Fix**: Added `use_auth_token=True` to `Model.from_pretrained()`. (Ensure `huggingface-cli login` has been run in the environment).

## Phase 2: Dimensionality Crash with `cdist`
- **Symptom**: `ValueError: XA must be a 2-dimensional array` during `cdist(anchor, chunk_embedding)`.
- **Root Cause**:
  - The raw Pyannote model outputs a 3D tensor: `(batch_size, num_frames, embedding_dim)`.
  - When using the `Inference` wrapper, it outputs a 1D numpy array: `(embedding_dim,)`.
  - `scipy.spatial.distance.cdist` strictly expects 2D arrays: `(samples, dimensions)`.
- **Fix**: Used `np.expand_dims(emb, axis=0)` to convert the 1D Inference output into a `(1, dimension)` 2D array.

## Phase 3: The "Always Silence/Other" Problem (Low Similarity)
- **Symptom**: Even when the main speaker was talking, similarity scores hovered around `0.200 - 0.450` (way below the `0.65` threshold). The energy gate passed, but the acoustic match failed.
- **Root Cause (Crucial Limit of Pyannote)**: The pipeline was feeding raw `0.5s` chunks into the embedding model. Pyannote embeddings are trained on multi-second windows. Extracting features from such a narrow `0.5s` window starves the model of acoustic context, causing the embeddings to be severely unstable and effectively random.
- **Fix (Sliding Buffer)**: Implemented a continuously updating `self.audio_buffer` that concatenates recent chunks up to a `max_buffer_samples` (3 seconds). The embedding is extracted from this rich 3-second context while still updating every 0.5s. Similarity instantly recovered to `> 0.65`.

## Phase 4: Buffer Pollution (The Silent Killer)
- **Symptom**: Similarity would build up to `~0.59` and get stuck there, never crossing the `0.65` line if there were background noises during pauses.
- **Root Cause**: The 3-second buffer was accumulating "silent" or "noisy" chunks. If a random noise spiked the energy slightly, it was appended to the buffer. Eventually, the 3-second array contained mostly room noise with small fragments of speech, heavily polluting the extracted embedding.
- **Fix (Strict Gating + Purge)**: 
  - Restructured the logic: *Only* chunks that pass the high-energy threshold (`energy_ratio * main_speaker_energy`) are allowed to be appended to the buffer.
  - If a chunk fails the energy gate, the buffer is **purged** (`self.audio_buffer = None`). This ensures the buffer *only* ever contains densely packed, pure speech from continuous utterances.

## Phase 5: Threshold Reality Check
- **Symptom**: `0.65` was too harsh for standard desktop mics capturing room reverb.
- **Fix**: Lowered the similarity threshold to `0.50`. Lab conditions can achieve `0.70+`, but `0.50` is a robust separation boundary in real-world messy audio streams.