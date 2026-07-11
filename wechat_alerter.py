# =============================================================================
# 居家陪护巡检机器人 - 微信告警推送模块
# 基于 Server酱（ServerChan）接口实现高危告警微信推送
# =============================================================================

import time
import json
import threading
import urllib.request
import urllib.error


class WeChatAlerter:
    """
    微信告警推送器

    使用 Server酱 (https://sct.ftqq.com/) 的免费推送服务，
    将高危跌倒和火焰告警实时推送到绑定的微信。

    使用前准备：
    1. 访问 https://sct.ftqq.com/ 注册账号
    2. 在"发送消息"页面获取 SendKey
    3. 关注页面提示的微信公众号
    4. 将 SendKey 传入本类的构造函数

    特性：
    - 异步推送（独立线程），不阻塞检测主循环
    - 告警冷却时间，防止短时间内重复推送刷屏
    - 自动重试机制（失败后可重试 N 次）
    - 推送队列防堆积
    """

    # Server酱 推送 API 地址
    SERVER_CHAN_URL = "https://sctapi.ftqq.com/{send_key}.send"

    # 请求超时（秒）
    REQUEST_TIMEOUT = 10

    # 最大重试次数
    MAX_RETRIES = 2

    def __init__(self, send_key, cooldown_seconds=120):
        """
        初始化微信告警推送器

        :param send_key:         Server酱 SendKey（从 https://sct.ftqq.com/ 获取）
        :param cooldown_seconds: 告警冷却时间（秒），同类型告警在此时间内不会重复推送
        """
        if not send_key or send_key == "YOUR_SEND_KEY_HERE":
            raise ValueError(
                "请设置有效的 Server酱 SendKey！\n"
                "获取步骤：\n"
                "1. 访问 https://sct.ftqq.com/ 注册账号\n"
                "2. 在'发送消息'页面获取 SendKey\n"
                "3. 关注页面提示的微信公众号\n"
                "4. 将 SendKey 传入 WeChatAlerter(send_key='你的key')"
            )

        self.send_key = send_key
        self.cooldown_seconds = cooldown_seconds

        # ---- 冷却追踪 ----
        # 记录每种告警类型最后一次推送的时间戳
        self._last_alert_time = {
            "fall": 0.0,     # 跌倒告警
            "fire": 0.0,     # 火焰告警
        }

        # ---- 推送队列 ----
        self._lock = threading.Lock()                     # 线程锁
        self._last_push_success = True                    # 上次推送是否成功

    # =========================================================================
    # 公开接口
    # =========================================================================

    def send_fall_alert(self, angle, level, level_label):
        """
        发送跌倒告警推送

        :param angle:       当前躯干倾角（度）
        :param level:       预警等级 (2=前兆, 3=高危)
        :param level_label: 等级中文标签
        :return: True 表示推送成功或已冷却，False 表示推送失败
        """
        # 检查冷却时间
        if not self._check_cooldown("fall"):
            print(f"[微信告警] 跌倒告警冷却中，跳过推送 (倾角={angle:.1f}°)")
            return False

        # 构建推送内容
        if level >= 3:
            title = "🚨 高危跌倒告警！"
            severity = "⚠ 紧急"
        else:
            title = "⚠ 跌倒前兆预警"
            severity = "⚠ 注意"

        content = self._build_fall_content(angle, level, severity)

        # 异步推送
        return self._push_async("fall", title, content)

    def send_fire_alert(self, area_ratio=0.0):
        """
        发送火焰告警推送

        :param area_ratio: 火焰面积占图像比例
        :return: True 表示推送成功或已冷却，False 表示推送失败
        """
        # 检查冷却时间
        if not self._check_cooldown("fire"):
            print(f"[微信告警] 火焰告警冷却中，跳过推送 (面积比={area_ratio:.4f})")
            return False

        # 构建推送内容
        title = "🔥 火焰告警！"
        content = self._build_fire_content(area_ratio)

        # 异步推送
        return self._push_async("fire", title, content)

    def send_test_message(self):
        """
        发送测试消息，验证推送通道是否正常工作

        :return: True 表示推送成功，False 表示推送失败
        """
        title = "📡 巡检机器人 - 系统测试"
        content = (
            "## 居家陪护巡检机器人\n\n"
            f"- 测试时间：{self._format_time(time.time())}\n"
            f"- 状态：系统启动正常\n"
            f"- 冷却时间：{self.cooldown_seconds} 秒\n"
        )
        return self._push_sync(title, content)

    # =========================================================================
    # 内容构建
    # =========================================================================

    def _build_fall_content(self, angle, level, severity):
        """
        构建跌倒告警的 Markdown 推送内容

        :param angle:    躯干倾角
        :param level:    预警等级
        :param severity: 严重程度标签
        :return: Markdown 格式的推送内容字符串
        """
        now_str = self._format_time(time.time())

        # 使用 Server酱 支持的 Markdown 格式
        lines = [
            "## 跌倒检测告警",
            "",
            f"| 项目 | 详情 |",
            f"|------|------|",
            f"| **告警时间** | {now_str} |",
            f"| **严重程度** | {severity} |",
            f"| **预警等级** | {level} / 4 |",
            f"| **躯干倾角** | {angle:.1f}° |",
            "",
            "---",
            "",
        ]

        if level >= 3:
            lines.append("> ⚠ **请立即前往查看老人状况！**")
        else:
            lines.append("> ⚠ 老人可能有跌倒风险，请关注。")

        return "\n".join(lines)

    def _build_fire_content(self, area_ratio):
        """
        构建火焰告警的 Markdown 推送内容

        :param area_ratio: 火焰面积比例
        :return: Markdown 格式的推送内容字符串
        """
        now_str = self._format_time(time.time())
        area_pct = area_ratio * 100

        lines = [
            "## 火焰检测告警",
            "",
            f"| 项目 | 详情 |",
            f"|------|------|",
            f"| **告警时间** | {now_str} |",
            f"| **火焰面积占比** | {area_pct:.2f}% |",
            f"| **检测状态** | 已确认 |",
            "",
            "---",
            "",
            "> 🔥 **家中可能发生火灾，请立即确认！**",
        ]

        return "\n".join(lines)

    # =========================================================================
    # 推送逻辑
    # =========================================================================

    def _push_async(self, alert_type, title, content):
        """
        异步推送（在独立线程中执行）

        :param alert_type: 告警类型标识 "fall" / "fire"
        :param title:      推送标题
        :param content:    推送内容（Markdown 格式）
        :return: True 表示已提交推送任务
        """
        def _task():
            try:
                success = self._push_sync(title, content)
                with self._lock:
                    self._last_push_success = success
                if success:
                    print(f"[微信告警] 推送成功: {title}")
                else:
                    print(f"[微信告警] 推送失败: {title}")
            except Exception as e:
                print(f"[微信告警] 推送异常: {e}")

        t = threading.Thread(target=_task, daemon=True, name=f"wx-alert-{alert_type}")
        t.start()
        return True

    def _push_sync(self, title, content):
        """
        同步推送：直接调用 Server酱 API

        :param title:   推送标题
        :param content: 推送内容
        :return: True/False 表示成功/失败
        """
        url = self.SERVER_CHAN_URL.format(send_key=self.send_key)

        # 构建请求数据
        # Server酱 API 参数：title（标题）、desp（内容，支持 Markdown）
        data = {
            "title": title,
            "desp": content,
        }
        post_data = urllib.parse.urlencode(data).encode("utf-8")

        last_error = None
        for attempt in range(1, self.MAX_RETRIES + 1):
            try:
                req = urllib.request.Request(
                    url,
                    data=post_data,
                    headers={
                        "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
                        "User-Agent": "ElderlyCareRobot/1.0",
                    },
                )

                with urllib.request.urlopen(req, timeout=self.REQUEST_TIMEOUT) as resp:
                    resp_body = resp.read().decode("utf-8")
                    resp_json = json.loads(resp_body)

                    # Server酱 返回格式：{"code": 0, "message": "", "data": {...}}
                    # code=0 表示成功
                    if resp_json.get("code") == 0:
                        return True
                    else:
                        err_msg = resp_json.get("message", "未知错误")
                        print(f"[微信告警] 第{attempt}次推送失败: {err_msg}")
                        last_error = err_msg

            except urllib.error.HTTPError as e:
                print(f"[微信告警] HTTP错误 {e.code}: {e.reason}")
                last_error = str(e)
            except urllib.error.URLError as e:
                print(f"[微信告警] 网络错误: {e.reason}")
                last_error = str(e)
            except json.JSONDecodeError:
                print(f"[微信告警] 响应解析失败")
                last_error = "JSON解析失败"
            except Exception as e:
                print(f"[微信告警] 未知异常: {e}")
                last_error = str(e)

            # 重试前等待一小段时间
            if attempt < self.MAX_RETRIES:
                time.sleep(1.0)

        print(f"[微信告警] 已达最大重试次数({self.MAX_RETRIES})，推送放弃: {last_error}")
        return False

    # =========================================================================
    # 冷却管理
    # =========================================================================

    def _check_cooldown(self, alert_type):
        """
        检查指定类型的告警是否在冷却时间内

        冷却机制：
        - 首次告警：立即推送
        - 冷却期内：跳过推送，返回 False
        - 冷却期后：允许再次推送

        :param alert_type: 告警类型 "fall" / "fire"
        :return: True 表示可以推送，False 表示冷却中
        """
        now = time.time()
        last = self._last_alert_time.get(alert_type, 0.0)

        if now - last < self.cooldown_seconds:
            return False

        # 更新最后告警时间
        self._last_alert_time[alert_type] = now
        return True

    def reset_cooldown(self, alert_type=None):
        """
        重置冷却计时器

        :param alert_type: 要重置的告警类型，None 表示重置所有
        """
        if alert_type is None:
            self._last_alert_time = {"fall": 0.0, "fire": 0.0}
        elif alert_type in self._last_alert_time:
            self._last_alert_time[alert_type] = 0.0

    # =========================================================================
    # 工具方法
    # =========================================================================

    @staticmethod
    def _format_time(timestamp):
        """
        将时间戳格式化为可读字符串

        :param timestamp: Unix 时间戳
        :return: "YYYY-MM-DD HH:MM:SS" 格式字符串
        """
        import datetime
        return datetime.datetime.fromtimestamp(timestamp).strftime(
            "%Y-%m-%d %H:%M:%S")

    @property
    def is_configured(self):
        """检查告警推送是否已正确配置"""
        return bool(self.send_key) and self.send_key != "YOUR_SEND_KEY_HERE"


# =============================================================================
# 模块自测
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("微信告警模块 - 自测")
    print("=" * 60)

    # 注意：你需要将下面替换为真实的 SendKey 才能测试
    TEST_KEY = "YOUR_SEND_KEY_HERE"

    try:
        alerter = WeChatAlerter(send_key=TEST_KEY, cooldown_seconds=5)
        print("✅ 初始化成功")
        print(f"   冷却时间: {alerter.cooldown_seconds} 秒")
        print(f"   已配置: {alerter.is_configured}")
    except ValueError as e:
        print(f"⚠ 初始化警告: {e}")
