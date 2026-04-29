import pyaudio
import numpy as np
import torch
import time
from pvad import TargetSpeakerVAD

# 音频参数配置：Pyannote 模型一般需求 16kHz、单声道的浮点数音频
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK_DURATION = 0.5 # 实时处理块时长设定为 0.5秒 (500ms，太短会导致声纹提取极不稳定)
CHUNK_FRAMES = int(RATE * CHUNK_DURATION) 

def record_audio_to_tensor(stream, duration_sec):
    """从麦克风录制指定时长的声音并转换为 Torch Tensor"""
    frames = []
    num_reads = int(duration_sec / CHUNK_DURATION)
    for _ in range(num_reads):
        data = stream.read(CHUNK_FRAMES, exception_on_overflow=False)
        # 转为 numpy, 归一化为 -1 到 1 的 float32
        audio_np = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        frames.append(audio_np)
        
    full_audio = np.concatenate(frames)
    return torch.from_numpy(full_audio)

def main():
    print("⏳ 正在加载声纹模型，请稍候...")
    vad = TargetSpeakerVAD()
    
    # 初始化 PyAudio
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK_FRAMES)
    
    print("\n" + "="*40)
    print("🎙️  第一阶段：主说话人声纹注册")
    print("="*40)
    time.sleep(1)
    print("▶️ 请准备好，开始说话 (录制3秒钟)...")
    
    # 录制基准声音
    enroll_tensor = record_audio_to_tensor(stream, duration_sec=3.0)
    vad.enroll_main_speaker(enroll_tensor)
    
    print("✅ 注册完成！")
    print("\n" + "="*40)
    print("📡 第二阶段：实时识别循环 (按 Ctrl+C 退出)")
    print("="*40)
    
    try:
        while True:
            # 持续读取 0.5秒 的滑块
            data = stream.read(CHUNK_FRAMES, exception_on_overflow=False)
            chunk_np = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            chunk_tensor = torch.from_numpy(chunk_np)
            
            is_main_speaker = vad.process_chunk(chunk_tensor)
            
            if is_main_speaker:
                print("🟢 [识别结果] 主说话人 正在讲话...")
            else:
                print("🔴 [识别结果] 安静 或 旁人声音")
                
    except KeyboardInterrupt:
        print("\n⏹️ 停止录音...")
        
    finally:
        # 清理资源
        stream.stop_stream()
        stream.close()
        p.terminate()

if __name__ == "__main__":
    main()
