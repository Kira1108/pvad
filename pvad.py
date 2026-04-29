import numpy as np
import torch
from pyannote.audio import Model, Inference
from scipy.spatial.distance import cdist
import os
os.environ['HF_TOKEN'] = ""

class TargetSpeakerVAD:
    def __init__(self, embedding_model_path="pyannote/embedding", sim_threshold=0.65, energy_ratio=0.4, use_auth_token=True):
        # Load lightweight speaker embedding model.
        self.model = Model.from_pretrained(embedding_model_path, use_auth_token=use_auth_token)
        
        # 使用官方推荐的 Inference wrapper，"whole" 表示直接将传入的完整切片提取为一个单独的综合向量
        self.inference = Inference(self.model, window="whole")
        
        self.sim_threshold = sim_threshold
        self.energy_ratio = energy_ratio
        
        self.anchor_embedding = None
        self.main_speaker_energy = 0.0
        
        # 增加一个历史音频缓冲区，解决 0.5秒短切片无法稳定提取声纹的问题
        self.audio_buffer = None
        self.max_buffer_samples = 16000 * 3  # 最多缓存 3 秒音频
        
    def _extract_embedding(self, audio_tensor):
        """Helper to extract a pooled 2D embedding array from the audio tensor."""
        with torch.no_grad():
            # Pyannote 的 Inference wrapper 需要字典输入，waveform 形状应该是 (channels, samples)
            if audio_tensor.ndim == 1:
                audio_tensor = audio_tensor.unsqueeze(0)
            elif audio_tensor.ndim == 3:
                # 转为 (channels, samples)
                audio_tensor = audio_tensor.view(-1, audio_tensor.shape[-1])
                
            # 使用 inference 提取特征 (它内部做了滑窗、归一化、加权平均等声纹模型标准的预处理)
            emb = self.inference({"waveform": audio_tensor, "sample_rate": 16000})
            
            # 返回的值是一个 1D numpy array: (dimension, )
            # 升维成 2D numpy array: (1, dimension) 以便进入 cdist
            return np.expand_dims(emb, axis=0)

    def enroll_main_speaker(self, initial_audio_tensor):
        """Enroll the main speaker using the first clear utterance."""
        self.anchor_embedding = self._extract_embedding(initial_audio_tensor)
        self.main_speaker_energy = torch.mean(initial_audio_tensor ** 2).item()
            
    def process_chunk(self, chunk_tensor):
        """Process real-time 100ms-500ms audio chunks."""
        if self.anchor_embedding is None:
            return True # Default to True if not enrolled yet
            
        if chunk_tensor.ndim == 1:
            chunk_tensor = chunk_tensor.unsqueeze(0)
            
        # 1. 第一关：检测当前 0.5s 有没有声音
        chunk_energy = torch.mean(chunk_tensor ** 2).item()
        energy_passed = chunk_energy >= (self.main_speaker_energy * self.energy_ratio)
            
        # --- 核心改进：只把有声音的块放入特征提取池 ---
        # 如果当前块是纯静音，把它放进缓冲区会严重污染声纹特征
        if energy_passed:
            if self.audio_buffer is None:
                self.audio_buffer = chunk_tensor
            else:
                self.audio_buffer = torch.cat((self.audio_buffer, chunk_tensor), dim=1)
                
            # 维持最多 3 秒的纯净[人声]历史记录
            if self.audio_buffer.shape[-1] > self.max_buffer_samples:
                self.audio_buffer = self.audio_buffer[:, -self.max_buffer_samples:]
        else:
            # 如果没声音，我们就不拼接了，并且直接返回 False
            # 同时也顺便清理一下历史，以免不同句子的首尾被强行拼在一起
            self.audio_buffer = None
            print(f"  [Debug] 当前能量: {chunk_energy:.6f} | 静音拦截")
            return False
            
        # 2. Embedding Extraction
        # 我们对最新的一批【纯语音拼接块】提取特征
        chunk_embedding = self._extract_embedding(self.audio_buffer)
            
        # 3. Cosine Similarity Calculation
        cos_distance = cdist(self.anchor_embedding, chunk_embedding, metric="cosine")[0,0]
        cos_sim = 1.0 - cos_distance 
        
        print(f"  [Debug] 当前能量: {chunk_energy:.6f} | 缓冲长度: {self.audio_buffer.shape[-1]/16000:.1f}s | 相似度: {cos_sim:.3f}")
        
        # 4. Decision
        # 0.65 有时候对带一点环境音的野生麦克风收音过苛刻，改为 0.50 左右更符合实际
        if cos_sim >= 0.50:
            # 更新基准能量
            self.main_speaker_energy = 0.9 * self.main_speaker_energy + 0.1 * chunk_energy
            return True
        else:
            return False
        