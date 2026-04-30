import pyaudio
import numpy as np
import torch
import warnings
from telephone_pipeline import TelephonePVAD

warnings.filterwarnings("ignore")

# 1. 声音参数配置
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 512  # Silero VAD 推荐的流式读取块大小 (32毫秒，低延迟)

def int2float(sound):
    """将 int16 的音频数据转换为 Silero 期待的 float32 (-1.0 to 1.0)"""
    return (sound / 32768.0).astype(np.float32)

def main():
    print("⏳ 正在初始化端端(Silero + PVAD)联合管线...")
    
    # 初始化 PVAD（设置 10 秒钟无感盲注册）
    pvad = TelephonePVAD(enroll_seconds=10.0)
    
    # 2. 加载 Silero VAD 模型及其流式迭代器
    print("⏳ 正在加载 Silero VAD (用于端点检测 VADIterator)...")
    model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad')
    (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils
    
    # VADIterator 极度适合流式，能够吐出精确的 start 和 end
    vad_iterator = VADIterator(model, threshold=0.5, sampling_rate=RATE)
    
    # 3. 初始化 PyAudio
    p = pyaudio.PyAudio()
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=RATE,
                    input=True,
                    frames_per_buffer=CHUNK)
    
    print("\n" + "="*55)
    print("🎙️  真实场景流式电话级验证系统已启动！")
    print("💡 玩法说明：")
    print("   1. 你可以随意说话，Silero 会在每次自然停顿时切分出一句话 (Utterance)。")
    print("   2. 系统会自动累积『有声音』的片段，凑满 10 秒作为你的专属底库。")
    print("   3. 注册满 10 秒后，你可以找旁边的人说话测试，系统将直接拦截他！")
    print("="*55 + "\n")
    print("等待讲话...")

    audio_buffer = []
    is_speaking = False

    try:
        while True:
            # 读取麦克风数据并转成 float 张量
            data = stream.read(CHUNK, exception_on_overflow=False)
            audio_int16 = np.frombuffer(data, dtype=np.int16)
            audio_float32 = int2float(audio_int16)
            tensor_chunk = torch.from_numpy(audio_float32)

            # 送入 Silero VAD 的流式检测器
            speech_dict = vad_iterator(tensor_chunk, return_seconds=True)

            if speech_dict:
                # Silero 检测到说话开始
                if 'start' in speech_dict:
                    is_speaking = True
                    audio_buffer = [tensor_chunk] # 把开头这一块当做第一块放进拼图容器
                    print("\r🗣️  [Silero] 开始发音...         ", end='', flush=True)
                    
                # Silero 检测到说话结束
                elif 'end' in speech_dict:
                    if is_speaking:
                        audio_buffer.append(tensor_chunk)
                        
                        # 核心步骤：拼成一整句的长音频张量
                        utterance = torch.cat(audio_buffer)
                        is_speaking = False
                        audio_buffer = []
                        
                        duration = utterance.shape[-1] / RATE
                        print(f"\r⏹️  [Silero] 一段话结束 (时长: {duration:.1f}s)")
                        
                        # --- 核心业务分离：交给我们的 PVAD 进行注册或比对判定 ---
                        passed, msg = pvad.process_utterance(utterance)
                        
                        if passed:
                            print(f"👉 动作: [放行] | {msg}\n")
                        else:
                            print(f"👉 动作: [拦截] | {msg}\n")
                            
                        print("等待讲话...", end="", flush=True)

            # 如果 Silero 认为既不属于起点也不属于终点，而依然在发音期间，积累缓冲
            elif is_speaking:
                audio_buffer.append(tensor_chunk)
                
    except KeyboardInterrupt:
        print("\n⏹️ 停止录音...")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()

if __name__ == "__main__":
    main()