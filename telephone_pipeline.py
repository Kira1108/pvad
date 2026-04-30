import torch
import numpy as np
from pyannote.audio import Model, Inference
from scipy.spatial.distance import cdist
import os

# 确保环境变量或登录已就绪
os.environ['HF_TOKEN'] = ""  # 请替换为有效 token

class TelephonePVAD:
    """
    针对电话流式场景改造的 PVAD：
    接收的不再是 0.5s 碎片，而是 Silero VAD 吐出的完整 Utterance（整句话，1~5秒）。
    前 N 秒用于无感盲注册（Blind Enrollment），之后才开启拦截。
    """
    def __init__(self, embedding_model_path="pyannote/embedding", sim_threshold=0.50, enroll_seconds=10.0, use_auth_token=True):
        print("⏳ [TelephonePVAD] 正在加载 Pyannote 提取模型...")
        self.model = Model.from_pretrained(embedding_model_path, use_auth_token=use_auth_token)
        self.inference = Inference(self.model, window="whole")
        self.sim_threshold = sim_threshold
        
        self.enroll_seconds = enroll_seconds
        self.enrolled = False
        
        self.accumulated_enroll_audio = []
        self.accumulated_duration = 0.0
        
        self.anchor_embedding = None
        
    def _extract_embedding(self, audio_tensor):
        with torch.no_grad():
            if audio_tensor.ndim == 1:
                audio_tensor = audio_tensor.unsqueeze(0)
            elif audio_tensor.ndim == 3:
                audio_tensor = audio_tensor.view(-1, audio_tensor.shape[-1])
            emb = self.inference({"waveform": audio_tensor, "sample_rate": 16000})
            return np.expand_dims(emb, axis=0)

    def process_utterance(self, utterance_tensor):
        """
        处理 Silero 吐出的一句完整话语。
        返回: (is_target_speaker, 调试信息)
        """
        duration = utterance_tensor.shape[-1] / 16000.0
        
        # 排除太短的无效咳嗽/杂音（小于0.5秒其实很难提取声纹）
        if duration < 0.5:
            return False, f"Utterance 太短 ({duration:.1f}s)，直接忽略"
            
        if not self.enrolled:
            # --- 阶段一：无感注册 (累积前 10 秒语音) ---
            self.accumulated_enroll_audio.append(utterance_tensor)
            self.accumulated_duration += duration
            
            if self.accumulated_duration >= self.enroll_seconds:
                # 攒够了！拼起来生成终极 Anchor
                combined = torch.cat(self.accumulated_enroll_audio, dim=-1)
                self.anchor_embedding = self._extract_embedding(combined)
                self.enrolled = True
                return True, f"🎉 盲注册完成！累积使用了 {self.accumulated_duration:.1f}s 高纯度音频生成底库。"
            else:
                # 还没攒够，放行，并视为主说话人
                return True, f"🔄 注册中... 进度: {self.accumulated_duration:.1f}s / {self.enroll_seconds}s"
                
        else:
            # --- 阶段二：PVAD 强力拦截期 ---
            emb = self._extract_embedding(utterance_tensor)
            cos_distance = cdist(self.anchor_embedding, emb, metric="cosine")[0,0]
            cos_sim = 1.0 - cos_distance
            
            if cos_sim >= self.sim_threshold:
                # 是主说话人，放行
                return True, f"🟢 验证通过 (相似度: {cos_sim:.3f} | 时长: {duration:.1f}s)"
            else:
                # 是旁人或嘈杂背景音，拦截
                return False, f"🔴 异常说话人拦截 (相似度: {cos_sim:.3f} | 时长: {duration:.1f}s)"


class SileroVADWrapper:
    """
    轻量封装 Silero VAD 用于提取纯净语音段（Utterances）
    """
    def __init__(self, threshold=0.5):
        print("⏳ [SileroVAD] 正在从 Torch Hub 加载 Silero VAD 模型...")
        self.model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad')
        self.get_speech_timestamps = utils[0]
        self.threshold = threshold
        
    def extract_utterances(self, full_audio_tensor):
        """
        假设我们拿到了一长段混合了静音的流式长音频（或者从文件读取的）。
        这里用批处理模拟流式切分出的 Utterances。
        返回 List[Tensor]
        """
        # Silero VAD 期待 1D tensor
        if full_audio_tensor.ndim > 1:
            full_audio_tensor = full_audio_tensor.squeeze()
            
        speech_timestamps = self.get_speech_timestamps(
            full_audio_tensor, 
            self.model, 
            sampling_rate=16000,
            threshold=self.threshold
        )
        
        utterances = []
        for ts in speech_timestamps:
            utterance = full_audio_tensor[ts['start']:ts['end']]
            utterances.append(utterance)
            
        return utterances


def test_telephone_pipeline():
    """
    模拟电话场景：
    生成模拟的音频流，由 Silero VAD 提取出有声音的段落（Utterance）。
    然后交由 TelephonePVAD 进行盲注册或声纹校验。
    """
    pipeline_vad = TelephonePVAD(enroll_seconds=5.0) # 为了测试快一点，设定只累积5秒就注册
    silero_vad = SileroVADWrapper()
    
    print("\n============ 流式电话模拟测试 ============")
    
    # 模拟产生了 5 段话语（这里我们用随机张量模拟，真正业务中这些是从 Silero 吐出来的）
    # 为了让代码跑通而不必真的去录制长音频，我们伪造一些符合格式的张量
    
    fake_utterance_lengths = [2.0, 3.5, 1.2, 2.8, 1.0] # 每次说话的秒数
    
    for i, length in enumerate(fake_utterance_lengths):
        print(f"\n[Silero 切分完成] 用户说了一段 {length} 秒的话...")
        # 伪造 Silero 吐出的张量
        fake_utterance = torch.randn(1, int(16000 * length)) 
        
        # 喂给电话级 PVAD
        passed, msg = pipeline_vad.process_utterance(fake_utterance)
        
        if passed:
            print(f"👉 业务层：将音频送入 ASR 识别 -> [动作: 放行] | {msg}")
        else:
            print(f"👉 业务层：丢弃这段录音 -> [动作: 拦截] | {msg}")

if __name__ == "__main__":
    test_telephone_pipeline()