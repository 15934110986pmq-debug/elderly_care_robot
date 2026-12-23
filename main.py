# =============================================================================
# 居家陪护巡检机器人 - 主程序入口
# =============================================================================
#
# 使用方法：
#   1. 安装依赖: pip install -r requirements.txt
#   2. 配置微信告警（可选）:
#      - 访问 https://sct.ftqq.com/ 注册并获取 SendKey
#      - 修改下方 WECHAT_SEND_KEY 为你的 SendKey
#   3. 配置豆包 LLM（可选）:
#      - 访问 https://console.volcengine.com/ark/ 获取 API Key
#      - 设置环境变量 DOUBAO_API_KEY，或写入本地 config_local.py（不纳入版本库）
#      - 未配置时使用本地回退回复
#   4. 运行: python main.py
#
# 功能模块：
#   - fall_detector.py    四级跌倒检测（MediaPipe 人体关键点 + 躯干倾角）
#   - fire_detector.py    火焰检测（OpenCV HSV 颜色空间 + 轮廓检测）
#   - wechat_alerter.py   微信告警推送（Server酱）
#   - voice_assistant.py  AI 离线语音交互（Whisper ASR + 豆包 LLM + pyttsx3 TTS）
#   - main_window.py      PyQt5 图形界面
#
# =============================================================================

import sys
import os
import io

# ---- 修复 Windows GBK 终端编码问题 ----
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding='utf-8', errors='replace')
if sys.stderr.encoding != 'utf-8':
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding='utf-8', errors='replace')


# =============================================================================
# 配置区域（用户可修改）
# =============================================================================

# --- 微信告警配置 ---
# Server酱 SendKey（用于微信告警推送）
# 获取方式：访问 https://sct.ftqq.com/ 注册 → 获取 SendKey
# 留空或填写 "YOUR_SEND_KEY_HERE" 表示不启用微信推送
WECHAT_SEND_KEY = "YOUR_SEND_KEY_HERE"

# --- 摄像头配置 ---
CAMERA_ID = 0                # 摄像头设备 ID（0=内置摄像头, 1/2=USB外接）
TARGET_FPS = 25              # 目标帧率
ALERT_COOLDOWN_SECONDS = 120 # 告警冷却时间（秒）

# =============================================================================
# 语音助手配置
# =============================================================================

# --- 豆包 (Doubao) LLM API ---
# 获取方式：访问 https://console.volcengine.com/ark/ 创建 API Key
# 留空或填写 "YOUR_DOUBAO_API_KEY_HERE" 表示不使用云端 LLM
# 未配置时，闲聊使用本地简单关键词回复
#
# 密钥来源优先级：环境变量 DOUBAO_API_KEY > 本地 config_local.py（已 gitignore）
# 不要把真实密钥写在这个文件里，它会随仓库公开
try:
    from config_local import DOUBAO_API_KEY  # type: ignore
except ImportError:
    DOUBAO_API_KEY = os.getenv("DOUBAO_API_KEY", "")

# 豆包 API 端点（使用火山引擎 ARK）
DOUBAO_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"

# 豆包模型 ID（推荐 doubao-1.5-pro-32k，物美价廉也可用 doubao-lite-128k）
DOUBAO_MODEL = "doubao-seed-1-6-lite-251015"

# --- Whisper 语音识别 ---
# 模型大小: tiny / base / small / medium
#   tiny:  ~75 MB,  中文 ~85%, 最快
#   small: ~460 MB, 中文 ~92%, 推荐（CPU 可用）
#   medium:~1.5 GB, 中文 ~95%, 最准但需要较多内存
WHISPER_MODEL_SIZE = "small"

# --- 语音交互模式 ---
# "push_to_talk": 按住说话（推荐，老人友好，避免误触发）
# "open_mic":     自由对话（持续监听，VAD 自动检测）
VOICE_MODE = "push_to_talk"

# --- 用药提醒时间表 ---
# 格式: (小时, 分钟, 唯一标识, 提醒文案)
# 可自由增删改
REMINDER_SCHEDULE = [
    (8,  0, "morning_med",  "早上好，该吃降压药了，记得饭后服用"),
    (12, 0, "noon_med",     "中午好，该吃午饭后服药了，注意休息"),
    (18, 0, "evening_med",  "傍晚好，该吃晚饭和晚上的药了"),
    (21, 0, "night_med",    "晚上好，该吃睡前药了，早点休息哦"),
]


# =============================================================================
# 依赖检查
# =============================================================================

def check_dependencies():
    """
    检查依赖库是否安装，缺失则给出安装提示

    :return: True 表示所有必要依赖已安装
    """
    missing = []
    optional_missing = []

    # ---- 必要依赖 ----
    dep_checks = [
        ("opencv-python", "cv2", False),
        ("mediapipe", "mediapipe", False),
        ("numpy", "numpy", False),
        ("PyQt5", "PyQt5.QtCore", False),
    ]
    for pkg_name, import_name, is_optional in dep_checks:
        try:
            mod = __import__(import_name)
            version = getattr(mod, '__version__', '未知')
            print(f"[依赖检查] ✅ {pkg_name} 版本: {version}")
        except ImportError:
            if is_optional:
                optional_missing.append(pkg_name)
                print(f"[依赖检查] ⚠ {pkg_name} 未安装（可选功能受影响）")
            else:
                missing.append(pkg_name)
                print(f"[依赖检查] ❌ {pkg_name} 未安装")

    # ---- 语音依赖（可选：缺失不影响核心检测功能） ----
    voice_deps = [
        ("faster-whisper", "faster_whisper", True),
        ("torch", "torch", True),
        ("pyaudio", "pyaudio", True),
        ("pyttsx3", "pyttsx3", True),
        ("openai", "openai", True),
        ("soundfile", "soundfile", True),
    ]
    for pkg_name, import_name, is_optional in voice_deps:
        try:
            __import__(import_name)
            print(f"[依赖检查] ✅ {pkg_name} 已安装（语音功能可用）")
        except ImportError:
            optional_missing.append(pkg_name)
            print(f"[依赖检查] ⚠ {pkg_name} 未安装（语音功能需要此库）")

    if missing:
        print("\n" + "=" * 60)
        print("以下必要依赖库未安装，请运行：")
        print("  pip install -r requirements.txt")
        print("=" * 60)
        return False

    if optional_missing:
        print(f"\n[提示] 以下可选库未安装，语音功能可能不可用:")
        for lib in optional_missing:
            print(f"  - {lib}")
        print("如需完整语音功能，请运行: pip install -r requirements.txt")

    print("[依赖检查] ✅ 所有必要依赖已就绪\n")
    return True


# =============================================================================
# 主程序
# =============================================================================

def main():
    """
    主函数：检查依赖 → 启动主界面
    """
    print("=" * 60)
    print("  居家陪护巡检机器人 v2.0")
    print("  功能：跌倒检测 | 火焰检测 | 微信告警 | AI 语音交互")
    print("=" * 60)

    # 1. 检查依赖
    if not check_dependencies():
        print("\n按回车键退出...")
        input()
        sys.exit(1)

    # 2. 检查微信告警配置
    if WECHAT_SEND_KEY == "YOUR_SEND_KEY_HERE":
        print("[提示] 微信告警未配置")
        print("  当前运行模式：仅本地检测 + 界面告警\n")
    else:
        print(f"[配置] 微信告警已启用（冷却时间: {ALERT_COOLDOWN_SECONDS} 秒）\n")

    # 3. 检查豆包 LLM 配置
    if not DOUBAO_API_KEY or DOUBAO_API_KEY == "YOUR_DOUBAO_API_KEY_HERE":
        print("[提示] 豆包 LLM 未配置")
        print("  闲聊功能将使用本地简单回复")
        print("  如需 AI 智能对话，请设置环境变量 DOUBAO_API_KEY 或配置 config_local.py\n")
    else:
        print(f"[配置] 豆包 LLM 已启用 (模型: {DOUBAO_MODEL})\n")

    # 4. 检查摄像头
    import cv2
    cap = cv2.VideoCapture(CAMERA_ID)
    if cap.isOpened():
        print(f"[硬件] ✅ 摄像头 (ID={CAMERA_ID}) 可用")
        cap.release()
    else:
        print(f"[硬件] ⚠ 摄像头 (ID={CAMERA_ID}) 不可用，将在启动后重试\n")

    # 5. 启动 GUI 主界面
    from main_window import run_app

    print(f"[启动] 正在加载图形界面 (Whisper: {WHISPER_MODEL_SIZE}, 语音模式: {VOICE_MODE})...\n")

    run_app(
        wechat_send_key=WECHAT_SEND_KEY,
        llm_api_key=DOUBAO_API_KEY,
        llm_base_url=DOUBAO_BASE_URL,
        llm_model=DOUBAO_MODEL,
        voice_mode=VOICE_MODE,
        whisper_model_size=WHISPER_MODEL_SIZE,
        reminder_schedule=REMINDER_SCHEDULE,
    )


if __name__ == "__main__":
    main()
