# =============================================================================
# 居家陪护巡检机器人 - AI 离线语音交互模块
#
# 功能：
#   1. 按键说话模式：老人按住按钮录音，松开后 ASR → LLM → TTS 回复
#   2. 自由对话模式：持续监听，VAD 自动检测语音结束
#   3. 语音指令识别：去客厅/呼叫孩子/打开灯光/查询状态等
#   4. 用药提醒：定时 TTS 语音播报
#
# 技术栈：
#   - faster-whisper (small/int8)：离线中文语音识别，CPU 友好
#   - pyttsx3 (Windows SAPI5)：离线中文语音合成
#   - 豆包 API (OpenAI 兼容)：云端大模型对话
#   - pyaudio：麦克风音频采集
# =============================================================================

import time
import threading
import datetime
import struct
import wave
import io
import os

import numpy as np

from PyQt5.QtCore import QThread, pyqtSignal, QTimer


# =============================================================================
# 模型管理器：单例加载 faster-whisper 模型
# =============================================================================

class ModelManager:
    """
    ASR 模型管理器

    负责一次性加载 faster-whisper 模型，避免重复加载。
    模型在首次创建时加载到内存，后续 VoiceThread 直接复用。

    faster-whisper 模型规格：
    - tiny:   ~75 MB, 中文约 85% 准确率，最快
    - base:   ~140 MB, 中文约 88% 准确率
    - small:  ~460 MB, 中文约 92% 准确率（推荐）
    - medium: ~1.5 GB, 中文约 95% 准确率
    """

    _instance = None        # 单例实例
    _model = None           # faster-whisper 模型
    _model_size = None      # 已加载的模型大小

    def __new__(cls, model_size="small"):
        """单例模式：确保模型只加载一次"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, model_size="small"):
        """
        初始化模型管理器

        :param model_size: Whisper 模型大小 "tiny" / "base" / "small" / "medium"
        """
        self.model_size = model_size
        self._load_model()

    def _load_model(self):
        """加载 faster-whisper 模型（仅首次）"""
        if ModelManager._model is not None and ModelManager._model_size == self.model_size:
            return  # 已加载同型号模型

        print(f"[模型加载] 正在加载 faster-whisper ({self.model_size}) 模型...")
        print("[模型加载] 首次加载需下载模型文件，请耐心等待（约30秒~2分钟）")

        try:
            from faster_whisper import WhisperModel

            # 使用 CPU + int8 量化，平衡速度与内存
            # 如果电脑有 NVIDIA GPU，可改为 device="cuda", compute_type="float16"
            ModelManager._model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
                num_workers=2,
                cpu_threads=4,
            )
            ModelManager._model_size = self.model_size
            print(f"[模型加载] faster-whisper ({self.model_size}) 加载完成")

        except ImportError:
            raise ImportError(
                "请安装 faster-whisper: pip install faster-whisper"
            )
        except Exception as e:
            print(f"[模型加载] 加载失败: {e}")
            print("[模型加载] 将使用 fallback 模式（仅支持指令关键词匹配）")
            ModelManager._model = None
            ModelManager._model_size = None

    @classmethod
    def get_model(cls):
        """获取已加载的 ASR 模型"""
        return cls._model

    @classmethod
    def is_available(cls):
        """检查 ASR 模型是否可用"""
        return cls._model is not None


# =============================================================================
# 中文语音指令解析器
# =============================================================================

class CommandParser:
    """
    中文自然语言 → 结构化意图解析器

    基于关键词匹配，将老人的语音指令映射为可执行的动作。
    支持的命令类型见 COMMAND_PATTERNS。
    """

    # ---- 指令模式定义 ----
    # 格式: (关键词列表, 指令名, 参数提取函数)
    COMMAND_PATTERNS = [

        # ---- 导航类 ----
        (["去", "到", "前往", "过来", "来", "回"], "go_to_room", "_extract_room"),

        # ---- 通信类 ----
        (["呼叫", "打电话", "联系", "叫", "通知"], "call_family", "_extract_person"),

        # ---- 设备控制类 ----
        (["打开", "开", "关闭", "关"], "toggle_device", "_extract_device"),

        # ---- 状态查询类 ----
        (["状态", "情况", "怎么样", "还好吗", "安全吗", "有没有", "正常吗"],
         "status_query", None),

        # ---- 机器人控制类 ----
        (["开始检测", "启动", "开始巡检", "开始工作", "开始看护"], "start_monitor", None),
        (["停止检测", "停下", "暂停", "停止", "休息", "别看了"], "stop_monitor", None),

        # ---- 提醒类 ----
        (["提醒我", "记住", "别忘了", "设闹钟"], "set_reminder", None),

        # ---- 问候 / 确认 ----
        (["你好", "嗨", "在吗", "小护", "机器人"], "greeting", None),
    ]

    def parse(self, text):
        """
        解析用户语音文本，判断是命令还是闲聊

        :param text: ASR 识别出的中文文本
        :return: dict {"type": "command" | "chat", "command": str, "params": dict}
        """
        if not text or not text.strip():
            return {"type": "chat", "command": None, "params": {}}

        text_clean = text.strip()

        # 按优先级匹配指令模式
        for keywords, command, extractor_name in self.COMMAND_PATTERNS:
            for kw in keywords:
                if kw in text_clean:
                    # 匹配成功，提取参数
                    params = {}
                    if extractor_name:
                        extractor = getattr(self, extractor_name, None)
                        if extractor:
                            params = extractor(text_clean)
                    return {
                        "type": "command",
                        "command": command,
                        "params": params,
                    }

        # 未匹配任何命令 → 闲聊
        return {"type": "chat", "command": None, "params": {}}

    # =========================================================================
    # 参数提取器
    # =========================================================================

    @staticmethod
    def _extract_room(text):
        """从导航指令中提取房间名"""
        rooms = {
            "客厅": "living_room",
            "卧室": "bedroom",
            "厨房": "kitchen",
            "卫生间": "bathroom",
            "厕所": "bathroom",
            "阳台": "balcony",
            "书房": "study",
            "门口": "door",
        }
        for name, code in rooms.items():
            if name in text:
                return {"room": name, "room_code": code}
        return {"room": "客厅", "room_code": "living_room"}

    @staticmethod
    def _extract_person(text):
        """从通信指令中提取联系人"""
        persons = {
            "孩子": "child",
            "儿子": "son",
            "女儿": "daughter",
            "老伴": "spouse",
            "家人": "family",
            "医生": "doctor",
            "急救": "ambulance",
            "120": "ambulance",
        }
        for name, code in persons.items():
            if name in text:
                return {"person": name, "person_code": code}
        return {"person": "家人", "person_code": "family"}

    @staticmethod
    def _extract_device(text):
        """从设备控制指令中提取设备和开关状态"""
        devices = {
            "灯光": "light",
            "灯": "light",
            "电视": "tv",
            "空调": "ac",
            "窗帘": "curtain",
            "风扇": "fan",
            "暖气": "heater",
        }
        device_name = "设备"
        device_code = "unknown"

        for name, code in devices.items():
            if name in text:
                device_name = name
                device_code = code
                break

        # 判断开关状态
        if "关闭" in text or "关" in text:
            on = False
        else:
            on = True  # 默认是"打开"

        return {"device": device_name, "device_code": device_code, "on": on}


# =============================================================================
# 语音助手工作线程
# =============================================================================

class VoiceThread(QThread):
    """
    语音助手后台线程

    镜像 CameraThread 的设计模式：
    - 继承 QThread
    - run() 为主循环
    - _running 标志控制启停
    - pyqtSignal 与主线程通信
    - stop() + wait() 优雅停止

    交互模式：
    - push_to_talk (默认)：按按钮录音，松开处理
    - open_mic：持续监听，VAD 自动切分语音段
    """

    # ---- 信号（发给主线程） ----
    voice_status = pyqtSignal(str)
    """语音状态变化: idle / listening / thinking / speaking / error / loading"""

    transcription_ready = pyqtSignal(str)
    """ASR 识别完成，发送识别文本"""

    response_ready = pyqtSignal(str, str)
    """机器人回复 (类型, 文本) — 类型: command/chat/reminder/error"""

    command_recognized = pyqtSignal(str, dict)
    """识别到语音指令 (指令名, 参数字典)"""

    reminder_triggered = pyqtSignal(str, str)
    """用药提醒触发 (标签, 消息)"""

    tts_request = pyqtSignal(str)
    """请求主线程执行 TTS 播放"""

    # ---- 配置常量 ----
    SAMPLE_RATE = 16000          # 16kHz 采样率
    CHUNK_SIZE = 1024            # 每次读取的音频帧数
    FORMAT = 8                   # pyaudio.paInt16
    CHANNELS = 1                 # 单声道
    SILENCE_TIMEOUT = 0.8        # 静音超时（秒），超过此时间认为说话结束
    MAX_RECORD_SECONDS = 15      # 最大录音时长（秒）
    MIN_RECORD_SECONDS = 0.5     # 最小录音时长（秒），短于此忽略
    ASR_BEAM_SIZE = 5            # Whisper 束搜索宽度

    def __init__(self, model_manager, llm_config=None, reminder_times=None, parent=None):
        """
        初始化语音助手线程

        :param model_manager:  ModelManager 实例（共享 ASR 模型）
        :param llm_config:     LLM 配置字典 {api_key, base_url, model, system_prompt}
        :param reminder_times: 用药提醒列表 [(hh, mm, label, message), ...]
        :param parent:         Qt parent
        """
        super().__init__(parent)

        self._model_mgr = model_manager
        self._llm_config = llm_config or {}
        self._reminder_times = reminder_times or []

        # ---- 运行状态 ----
        self._running = False
        self._mode = "push_to_talk"  # push_to_talk / open_mic
        self._recording = False      # 是否正在录音
        self._audio_frames = []      # 录音帧缓存
        self._record_start_time = 0  # 录音开始时间

        # ---- 音频设备 ----
        self._pyaudio = None
        self._audio_stream = None

        # ---- LLM 客户端（延迟初始化） ----
        self._llm_client = None

        # ---- 防重复 ----
        self._last_transcription = ""
        self._last_transcription_time = 0.0

        # ---- 提醒追踪 ----
        self._last_reminder_dates = {}  # {date_str: set(label)}

        # ---- TTS 同步 ----
        self._tts_done = threading.Event()
        self._tts_done.set()  # 初始为完成状态

    # =========================================================================
    # 公共接口
    # =========================================================================

    def set_mode(self, mode):
        """
        切换交互模式

        :param mode: "push_to_talk"（按键说话）或 "open_mic"（自由对话）
        """
        self._mode = mode

    def start_listening(self):
        """按键说话：开始录音"""
        if self._mode != "push_to_talk":
            return
        self._recording = True
        self._audio_frames = []
        self._record_start_time = time.time()
        self.voice_status.emit("listening")

    def stop_listening(self):
        """按键说话：停止录音并处理"""
        if self._mode != "push_to_talk" or not self._recording:
            return
        self._recording = False

        # 检查录音时长
        duration = time.time() - self._record_start_time
        if duration < self.MIN_RECORD_SECONDS:
            # 太短，忽略
            self.voice_status.emit("idle")
            self._audio_frames = []
            return

        # 异步处理
        self._process_audio()

    def announce_alert(self, alert_type, message):
        """
        外部调用：语音播报告警

        :param alert_type: "fall" / "fire"
        :param message:    播报内容
        """
        prefix_map = {
            "fall": "紧急提醒：",
            "fire": "火灾警告：",
        }
        prefix = prefix_map.get(alert_type, "提醒：")
        full_msg = f"{prefix}{message}"
        self._speak(full_msg)

    def stop(self):
        """安全停止语音线程"""
        self._running = False
        self.wait(5000)  # 最多等待 5 秒

    # =========================================================================
    # 线程主循环
    # =========================================================================

    def run(self):
        """
        线程主循环

        根据模式不同：
        - push_to_talk：等待主线程调用 start_listening / stop_listening
        - open_mic：持续监听麦克风，VAD 检测语音段
        """
        self._running = True
        self.voice_status.emit("loading")

        # Step 1: 初始化音频设备
        self._init_audio()

        # Step 2: 初始化 LLM 客户端
        self._init_llm()

        # Step 3: 启动提醒定时器
        self._start_reminder_timer()

        self.voice_status.emit("idle")

        # Step 4: 主循环
        try:
            while self._running:
                if self._mode == "open_mic":
                    self._open_mic_step()
                else:
                    # push_to_talk 模式：等待 start_listening() 被调用
                    # 只需要保持心跳，不主动采集
                    pass

                self.msleep(50)  # 省 CPU
        except Exception as e:
            print(f"[语音线程] 运行异常: {e}")
            self.voice_status.emit("error")
        finally:
            self._cleanup_audio()

    # =========================================================================
    # 音频设备管理
    # =========================================================================

    def _init_audio(self):
        """初始化麦克风采集设备"""
        try:
            import pyaudio
            self._pyaudio = pyaudio.PyAudio()

            # 列出可用输入设备（调试用）
            print("[语音助手] 可用音频输入设备:")
            for i in range(self._pyaudio.get_device_count()):
                info = self._pyaudio.get_device_info_by_index(i)
                if info.get('maxInputChannels', 0) > 0:
                    print(f"  [{i}] {info.get('name')}")

            # 使用默认输入设备
            self._audio_stream = self._pyaudio.open(
                format=self.FORMAT,
                channels=self.CHANNELS,
                rate=self.SAMPLE_RATE,
                input=True,
                frames_per_buffer=self.CHUNK_SIZE,
                stream_callback=None,
            )
            print("[语音助手] 音频设备初始化成功")

        except ImportError:
            raise ImportError("请安装 pyaudio: pip install pyaudio")
        except Exception as e:
            raise RuntimeError(f"音频设备初始化失败: {e}")

    def _cleanup_audio(self):
        """清理音频资源"""
        try:
            if self._audio_stream:
                self._audio_stream.stop_stream()
                self._audio_stream.close()
                self._audio_stream = None
        except Exception:
            pass

        try:
            if self._pyaudio:
                self._pyaudio.terminate()
                self._pyaudio = None
        except Exception:
            pass

    # =========================================================================
    # LLM 客户端
    # =========================================================================

    def _init_llm(self):
        """初始化豆包 LLM 客户端（OpenAI 兼容 SDK）"""
        api_key = self._llm_config.get("api_key", "")
        if not api_key or api_key == "YOUR_DOUBAO_API_KEY_HERE":
            print("[语音助手] 豆包 API 未配置，将使用本地回退回复")
            self._llm_client = None
            return

        try:
            from openai import OpenAI
            self._llm_client = OpenAI(
                base_url=self._llm_config.get("base_url",
                    "https://ark.cn-beijing.volces.com/api/v3"),
                api_key=api_key,
                timeout=10.0,
                max_retries=1,
            )
            print("[语音助手] 豆包 LLM 客户端初始化成功")
        except ImportError:
            print("[语音助手] openai 库未安装，将使用本地回退回复")
            self._llm_client = None
        except Exception as e:
            print(f"[语音助手] LLM 客户端初始化失败: {e}")
            self._llm_client = None

    # =========================================================================
    # 自由对话模式：VAD 检测
    # =========================================================================

    def _open_mic_step(self):
        """
        自由对话模式：单次检测循环

        逻辑：
        1. 读取音频块
        2. 计算音量（RMS）
        3. 如果音量 > 阈值 → 开始/继续录音
        4. 如果音量 < 阈值 且 持续超时 → 结束录音 → ASR
        """
        if not self._audio_stream:
            return

        try:
            # 非阻塞读取
            data = self._audio_stream.read(
                self.CHUNK_SIZE, exception_on_overflow=False)
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)

            # 计算 RMS 音量
            rms = np.sqrt(np.mean(samples ** 2))
            volume = rms / 32768.0  # 归一化到 [0, 1]

            # 音量阈值
            threshold = 0.02  # 安静环境 ~0.01，正常说话 ~0.05-0.2

            if volume > threshold:
                # 检测到声音
                if not self._recording:
                    # 开始录音
                    self._recording = True
                    self._audio_frames = [data]
                    self._record_start_time = time.time()
                    self.voice_status.emit("listening")
                else:
                    # 继续录音
                    self._audio_frames.append(data)
                self._silence_frames = 0
            else:
                # 静音
                if self._recording:
                    self._audio_frames.append(data)

                    # 检查静音超时
                    silence_sec = self._silence_frames * self.CHUNK_SIZE / self.SAMPLE_RATE
                    if silence_sec >= self.SILENCE_TIMEOUT:
                        # 结束录音
                        self._recording = False
                        duration = time.time() - self._record_start_time
                        if duration >= self.MIN_RECORD_SECONDS:
                            self._process_audio()
                        else:
                            self.voice_status.emit("idle")
                    else:
                        self._silence_frames += 1

                    # 检查最大录音时长
                    duration = time.time() - self._record_start_time
                    if duration >= self.MAX_RECORD_SECONDS:
                        self._recording = False
                        self._process_audio()
        except Exception as e:
            print(f"[语音助手] 录音错误: {e}")

    # =========================================================================
    # 音频处理流水线：音频 → ASR → 分类 → 分发
    # =========================================================================

    def _process_audio(self):
        """
        处理已录制的音频：
        1. 合并 PCM 帧
        2. faster-whisper 语音识别
        3. CommandParser 指令/闲聊分类
        4. 分发处理
        """
        if not self._audio_frames:
            self.voice_status.emit("idle")
            return

        self.voice_status.emit("thinking")
        frames = self._audio_frames.copy()
        self._audio_frames = []

        # 合并音频数据
        audio_data = b"".join(frames)

        # 转换为 numpy（faster-whisper 接受 float32 数组）
        audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

        # ASR 识别
        text = self._transcribe(audio_np)

        if not text:
            self.voice_status.emit("idle")
            return

        # 防重复：相同文本 2 秒内不重复处理
        now = time.time()
        if text == self._last_transcription and (now - self._last_transcription_time) < 2.0:
            self.voice_status.emit("idle")
            return
        self._last_transcription = text
        self._last_transcription_time = now

        # 发送识别结果
        self.transcription_ready.emit(text)

        # 解析意图：命令 or 闲聊
        parser = CommandParser()
        intent = parser.parse(text)

        if intent["type"] == "command":
            self._handle_command(intent)
        else:
            self._handle_chat(text)

    def _transcribe(self, audio_np):
        """
        调用 faster-whisper 进行语音识别

        :param audio_np: float32 numpy 数组，16kHz 单声道
        :return: 识别文本，失败返回空字符串
        """
        model = ModelManager.get_model()
        if model is None:
            # fallback：无法识别，返回空（闲聊走 LLM，但不推荐）
            print("[语音助手] ASR 模型未加载，无法识别")
            return ""

        try:
            segments, info = model.transcribe(
                audio_np,
                language="zh",
                beam_size=self.ASR_BEAM_SIZE,
                vad_filter=True,
                vad_parameters={
                    "threshold": 0.5,
                    "min_speech_duration_ms": 250,
                    "min_silence_duration_ms": 400,
                    "speech_pad_ms": 200,
                },
                condition_on_previous_text=False,
            )

            text = "".join([seg.text for seg in segments]).strip()
            print(f"[语音助手] ASR 结果: {text} (语言: {info.language}, 概率: {info.language_probability:.3f})")
            return text

        except Exception as e:
            print(f"[语音助手] ASR 失败: {e}")
            return ""

    # =========================================================================
    # 命令处理
    # =========================================================================

    def _handle_command(self, intent):
        """
        执行语音指令

        :param intent: CommandParser.parse() 返回的意图字典
        """
        cmd = intent["command"]
        params = intent.get("params", {})

        # 发信号给主线程（主线程知道检测器状态、微信告警器等）
        self.command_recognized.emit(cmd, params)

        # 本地直接能回复的指令
        confirm_map = {
            "go_to_room": f"好的，正在前往{params.get('room', '指定位置')}",
            "call_family": f"正在呼叫{params.get('person', '家人')}，请稍等",
            "start_monitor": "好的，开始巡检",
            "stop_monitor": "好的，已停止巡检",
            "greeting": "您好！我是您的居家陪护机器人小护，我一直在这里陪着您",
            "set_reminder": "好的，我会记住",
        }

        if cmd == "toggle_device":
            state = "打开" if params.get("on", True) else "关闭"
            device = params.get("device", "设备")
            confirm = f"已{state}{device}"
        elif cmd == "status_query":
            # 状态查询需要主线程的数据，信号带到主线程处理
            # 这里不直接回复，由主线程的 _on_voice_command 处理
            self.response_ready.emit("command", "正在查询当前状态...")
            self.voice_status.emit("idle")
            return
        else:
            confirm = confirm_map.get(cmd, "收到指令")

        self.response_ready.emit("command", confirm)
        self._speak(confirm)
        self.voice_status.emit("idle")

    # =========================================================================
    # 聊天处理
    # =========================================================================

    def _handle_chat(self, user_text):
        """
        处理闲聊对话：调用豆包 LLM 或本地回退

        :param user_text: 用户输入的文本
        """
        def _chat_task():
            reply = self._call_llm(user_text)
            self.response_ready.emit("chat", reply)
            self._speak(reply)

        # 异步执行（daemon 线程），不阻塞语音主循环
        t = threading.Thread(target=_chat_task, daemon=True, name="voice-chat")
        t.start()

    def _call_llm(self, user_text):
        """
        调用豆包 LLM API

        :param user_text: 用户说的话
        :return: LLM 回复文本
        """
        # 如果 LLM 未配置，返回本地回退回复
        if self._llm_client is None:
            return self._fallback_reply(user_text)

        try:
            response = self._llm_client.chat.completions.create(
                model=self._llm_config.get("model", "doubao-seed-1-6-lite-251015"),
                messages=[
                    {
                        "role": "system",
                        "content": self._llm_config.get("system_prompt",
                            "你是小护，一位温柔的居家陪护机器人，专门陪伴独居老人。"
                            "你的性格亲切温暖，像家人一样自然交流。"
                            "回答问题时请像豆包一样知识丰富、耐心细致，"
                            "能解答生活常识、健康养生、新闻趣事、回忆往事等各种话题。"
                            "用温暖口语化的中文交流，语速适中、通俗易懂。"
                            "如果老人表达身体不适或危险情况，要提醒呼叫家人或就医。"),
                    },
                    {"role": "user", "content": user_text},
                ],
                max_tokens=1024,
                temperature=0.8,
                top_p=0.9,
            )
            reply = response.choices[0].message.content.strip()
            print(f"[语音助手] LLM 回复: {reply}")
            return reply

        except Exception as e:
            print(f"[语音助手] LLM 调用失败: {e}")
            return "抱歉，我现在有点累，请稍后再试"

    def _fallback_reply(self, user_text):
        """
        本地回退回复（LLM 不可用时使用）

        :param user_text: 用户说的话
        :return: 简单的本地回复
        """
        # 简单的关键词匹配回复
        if any(w in user_text for w in ["你好", "嗨", "在吗"]):
            return "我在呢，您有什么需要吗？"
        elif any(w in user_text for w in ["谢谢", "感谢", "多谢"]):
            return "不客气，这是我应该做的"
        elif any(w in user_text for w in ["天气", "外面"]):
            return "您可以看看窗外，今天天气应该不错"
        elif any(w in user_text for w in ["疼", "难受", "不舒服", "头晕", "痛"]):
            return "您感觉不舒服吗？需要我帮您呼叫家人吗？"
        elif any(w in user_text for w in ["药", "吃药"]):
            return "请记得按时吃药，多喝水，保重身体"
        elif any(w in user_text for w in ["睡", "困", "休息"]):
            return "那您好好休息，我一直在这里守着您"
        elif any(w in user_text for w in ["故事", "讲"]):
            return "从前有座山，山里有座庙...不如下次我再给您讲个更有趣的故事吧"
        elif any(w in user_text for w in ["歌", "唱", "音乐"]):
            return "我唱歌不太好听，但可以帮您放点音乐"
        else:
            return "您说得对，我一直在这里陪您"

    # =========================================================================
    # TTS 语音合成
    # =========================================================================

    def _speak(self, text):
        """
        请求主线程执行 TTS 播放

        为什么 TTS 需要主线程执行：
        pyttsx3 底层使用 Windows SAPI5 COM 接口，COM 有线程亲缘性。
        在有 Qt 事件循环的主线程中运行最稳定。

        :param text: 要朗读的文本
        """
        if not text:
            return

        # 等待上次 TTS 完成
        self._tts_done.wait(timeout=10.0)
        self._tts_done.clear()

        self.voice_status.emit("speaking")
        self.tts_request.emit(text)

        # 等待主线程完成 TTS（主线程 _on_tts_request 会 set 这个 event）
        self._tts_done.wait(timeout=30.0)

    def on_tts_complete(self):
        """主线程 TTS 完成后的回调"""
        self._tts_done.set()
        self.voice_status.emit("idle")

    # =========================================================================
    # 用药提醒
    # =========================================================================

    def _start_reminder_timer(self):
        """启动用药提醒定时检查"""
        self._reminder_timer = QTimer()
        self._reminder_timer.timeout.connect(self._check_reminders)
        self._reminder_timer.start(30000)  # 每 30 秒检查一次

    def _check_reminders(self):
        """检查是否有到时间的用药提醒"""
        if not self._running:
            return

        now = datetime.datetime.now()
        current_time = (now.hour, now.minute)
        today = now.strftime("%Y-%m-%d")

        # 每天重置已提醒记录
        if today not in self._last_reminder_dates:
            self._last_reminder_dates = {today: set()}

        for (hh, mm, label, message) in self._reminder_times:
            if (hh, mm) == current_time:
                if label not in self._last_reminder_dates[today]:
                    # 触发提醒
                    print(f"[语音助手] 触发提醒: {label} -> {message}")
                    self.reminder_triggered.emit(label, message)
                    self.response_ready.emit("reminder", message)
                    self._speak(message)
                    self._last_reminder_dates[today].add(label)


# =============================================================================
# 顶层门面类
# =============================================================================

class VoiceAssistant:
    """
    语音助手门面类

    封装 ModelManager + VoiceThread 的创建和管理。
    MainWindow 只需创建此类的实例即可。
    """

    def __init__(self, llm_config=None, reminder_times=None, whisper_model_size="small"):
        """
        初始化语音助手

        :param llm_config:         LLM 配置
        :param reminder_times:     提醒时间列表
        :param whisper_model_size: Whisper 模型大小
        """
        print(f"[语音助手] 初始化中 (Whisper: {whisper_model_size})...")

        # 加载 ASR 模型（阻塞，首次需下载）
        self.model_mgr = ModelManager(model_size=whisper_model_size)

        # 创建工作线程
        self.thread = VoiceThread(
            model_manager=self.model_mgr,
            llm_config=llm_config,
            reminder_times=reminder_times,
        )
        print("[语音助手] 初始化完成")

    def start(self):
        """启动语音助手线程"""
        self.thread.start()

    def stop(self):
        """停止语音助手"""
        if self.thread.isRunning():
            self.thread.stop()


# =============================================================================
# 模块自测
# =============================================================================

def test_command_parser():
    """测试指令解析器"""
    parser = CommandParser()

    test_cases = [
        "去客厅看看",
        "呼叫我的孩子",
        "打开灯光",
        "关灯",
        "现在什么状态",
        "家里安全吗",
        "开始检测",
        "停止巡检",
        "今天天气真好",
        "你好小护",
    ]

    print("=" * 50)
    print("CommandParser 测试")
    print("=" * 50)

    for text in test_cases:
        intent = parser.parse(text)
        print(f"  输入: {text}")
        print(f"  → 类型: {intent['type']}, 命令: {intent['command']}, 参数: {intent['params']}")
        print()


if __name__ == "__main__":
    test_command_parser()
