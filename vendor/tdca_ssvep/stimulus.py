"""SSVEP 视觉刺激界面（pygame），三个方块按各自频率同时闪烁。

与原始脚本的一致之处：亮度调制仍是 v = 0.5 * (1 + sin(2πft))（正弦、无频闪休息段），
方块位置沿用 LEFT/UP/RIGHT 三个方位。

本版新增（数据采集需要）：
  - 每个方块下方常驻频率标签「左侧 7 Hz」，屏幕底部有整屏图例；
  - 三个阶段分开画：cue（提示，只有目标方块亮）/ flash（三方块同时按各自频率闪烁）/ rest（休息）；
  - 顶部状态行 + 底部副标题，告诉受试者“现在该看哪、还剩几秒”；
  - 布局按窗口尺寸自适应，状态行不会压到上方方块；
  - 闪烁相位由调用方传入的 t 决定，acquisition 传「距闪烁开始的秒数」，
    因此每次试次的刺激起点都严格是相位 0（sin=0，灰度 127 起闪），便于与数据对齐；
  - demo() 可直接跑一段纯刺激（不接板卡），并打印实测频率，用于验收“稳定闪烁”。

命令行自检（不需要板卡）：
    python -m tdca_ssvep.stimulus --demo 20          # 全屏 20 秒，ESC 提前结束
    python -m tdca_ssvep.stimulus --demo 10 --windowed
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from .config import SSVEPConfig
from .display_environment import enter_dpi_context, read_environment, restore_dpi_context

# 中文方位名，与 config.commands 的英文目标名对应（"DOWN" 本项目不用，留作兼容）
POSITION_CN = {"LEFT": "左侧", "UP": "上方", "RIGHT": "右侧", "DOWN": "下方"}

# 渲染帧率上限。受显示器刷新率限制：60 Hz 屏就只能到 60 fps
# （(待补充：实验机显示器刷新率)；若屏幕支持 120/144 Hz，把这里调大能让 9 Hz 的波形更细）。
RENDER_FPS = 60

# 中文字体候选：pygame 自带字体没有汉字，会显示成方框，所以优先用系统里的中文字体
_FONT_FILES = (
    "C:/Windows/Fonts/msyh.ttc",      # 微软雅黑
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",    # 黑体
    "C:/Windows/Fonts/simsun.ttc",    # 宋体
    "C:/Windows/Fonts/Deng.ttf",      # 等线
)
_FONT_NAMES = ("microsoftyahei", "msyh", "simhei", "simsun", "dengxian", "arial")


def _load_font(size: int, font_path: str | None = None):
    """找一个能显示中文的字体；全都找不到时退回 pygame 默认位图字体（只保证数字/英文）。"""
    import pygame

    pygame.font.init()
    for cand in ([font_path] if font_path else []) + list(_FONT_FILES):
        if cand and Path(cand).exists():
            try:
                return pygame.font.Font(cand, size)
            except Exception:      # 字体文件坏了就试下一个
                continue
    for name in _FONT_NAMES:
        try:
            match = pygame.font.match_font(name)
        except Exception:
            match = None
        if match:
            try:
                return pygame.font.Font(match, size)
            except Exception:
                continue
    return pygame.font.Font(None, size)


class SSVEPWindow:
    """三目标闪烁界面：LEFT/UP/RIGHT 三个方位，频率来自 config.freqs。"""

    ANGLES = {"LEFT": math.pi, "UP": math.pi / 2, "RIGHT": 0.0, "DOWN": -math.pi / 2}

    DIM = 34           # 提示/休息阶段，非目标方块的灰度（暗，不构成有效刺激）
    DIM_TARGET = 96    # 提示阶段目标方块的灰度（亮一些，但不闪）
    BORDER = 70        # 常驻描边灰度（恒定，不随频率变化，避免引入额外闪烁）
    TARGET_RING = (0, 200, 90)   # 目标方块外侧的绿色圈（提示阶段与闪烁阶段都用它标目标）

    def __init__(self, cfg: SSVEPConfig | None = None, box_size: int = 250,
                 fullscreen: bool = True, show_labels: bool = True,
                 font_path: str | None = None):
        self.cfg = cfg or SSVEPConfig()
        self.box_size = int(box_size)
        self._requested_box_size = int(box_size)
        self.fullscreen = bool(fullscreen)
        self.show_labels = bool(show_labels)
        self.font_path = font_path
        self.screen = None
        self.clock = None
        self.boxes: list[dict] = []
        self.font_label = None
        self.font_status = None
        self.font_sub = None
        self.legend = ""
        self.status_y = 34
        self.sub_y = 0
        self.legend_y = 0
        self._dpi_context = None
        self._display_initialized = False
        self._mouse_visible = True
        self._native_window = None
        self._next_environment_check = 0.0
        self.display_environment = None
        self.display_generation = 0

    # ------------------------------------------------------------------ 初始化
    def open(self) -> None:
        import pygame  # 延迟导入：训练/评估/回放都不需要显示环境

        self._dpi_context = enter_dpi_context()
        self._display_initialized = True
        try:
            pygame.display.init()
            self._mouse_visible = pygame.mouse.get_visible()
            desktop = pygame.display.get_desktop_sizes()[0]
            self._create_surface(self._surface_size(desktop))
            pygame.display.set_caption("SSVEP 刺激 — 三个方块按各自频率闪烁")
            pygame.mouse.set_visible(False)
            self.display_environment = read_environment()
            self._log_environment()
            self._next_environment_check = time.perf_counter() + .5
            self.clock = pygame.time.Clock()
        except BaseException:
            self.close()
            raise

    def _surface_size(self, desktop) -> tuple[int, int]:
        if self.fullscreen:
            return tuple(desktop)
        # Leave room for title bar/taskbar rather than clipping on a small desktop.
        return min(1280, int(.9 * desktop[0])), min(800, int(.9 * desktop[1]))

    def _create_surface(self, size) -> None:
        import pygame

        # A desktop-sized borderless window never requests an exclusive video
        # mode. Even forced process termination cannot leave that mode behind.
        flags = pygame.NOFRAME if self.fullscreen else 0
        self.screen = pygame.display.set_mode(tuple(size), flags)
        if self.fullscreen:
            from pygame._sdl2.video import Window

            # pygame 2.6 stores a raw pointer to this wrapper in SDL event data;
            # it must stay alive for as long as the window can emit events.
            self._native_window = Window.from_display_module()
            self._native_window.position = (0, 0)
        self._layout()
        self.display_generation += 1

    def _layout(self) -> None:
        """Rebuild every rectangle/font after a display/DPI/power transition."""

        w, h = self.screen.get_size()
        self.font_status = _load_font(max(22, int(min(w, h) * 0.030)), self.font_path)
        self.font_sub = _load_font(max(16, int(min(w, h) * 0.022)), self.font_path)

        # 顶部状态行 / 底部副标题+图例占掉的高度，剩下的才是刺激区
        header_h = self.font_status.get_height() + 24
        footer_h = 2 * self.font_sub.get_height() + 34
        usable_h = max(200, h - header_h - footer_h)

        # 方块尺寸自适应：不超过用户给的值，也不超出可用区域
        box = max(60, min(self._requested_box_size, int(0.52 * usable_h), int(0.30 * w)))
        self.box_size = box
        self.font_label = _load_font(max(16, int(box * 0.125)), self.font_path)

        cx, cy = w / 2.0, header_h + usable_h / 2.0
        ry = max(0.0, usable_h / 2.0 - box / 2.0 - 8)          # 上方方块的中心距 cy
        rx = max(0.0, min(0.30 * w, w / 2.0 - box / 2.0 - 14))  # 左右方块的中心距 cx

        self.status_y = header_h / 2.0
        self.sub_y = h - footer_h + self.font_sub.get_height() * 0.9
        self.legend_y = h - 22

        self.boxes = []
        for freq in self.cfg.freqs:
            name = self.cfg.command_of(freq)
            ang = self.ANGLES.get(name, 0.0)
            bx = cx + rx * math.cos(ang) - box / 2.0
            by = cy - ry * math.sin(ang) - box / 2.0
            self.boxes.append({
                "freq": float(freq),
                "name": name,
                "cn": POSITION_CN.get(name, name),
                "rect": (bx, by, box, box),
                "center": (bx + box / 2.0, by + box / 2.0),
                # 标签放在方块正下方，离边缘 12 px
                "label_pos": (bx + box / 2.0, by + box + 12),
            })

        # 底部图例：一眼看到“哪个方位是多少赫兹”，与方块下方的标签同源
        parts = [f"{b['cn']} {b['freq']:g} Hz" for b in self.boxes]
        self.legend = "刺激：" + " ｜ ".join(parts) + "（三个方块同时闪烁，注视目标方块即可）"

    def _log_environment(self) -> None:
        state = self.display_environment
        power = '交流电' if state.ac_online is True else '电池' if state.ac_online is False else '供电未知'
        print(f"[display] 桌面 {state.pixel_size or '未知'} / {state.refresh_hz or '?'} Hz / {power}；"
              f"画布 {self.screen.get_size()}；{'无边框桌面全屏' if self.fullscreen else '窗口模式'}，不切换桌面分辨率")

    def _refresh_environment(self, force: bool = False) -> None:
        import pygame

        now = time.perf_counter()
        if not force and now < self._next_environment_check:
            return
        self._next_environment_check = now + .5
        current = read_environment()
        desktop = tuple(pygame.display.get_desktop_sizes()[0])
        wanted = self._surface_size(desktop)
        changed = current != self.display_environment
        resized = self.screen.get_size() != wanted
        if changed or resized:
            # Refresh-only and AC changes can invalidate an SDL surface even
            # when its nominal width/height did not change. Keep stimulus t.
            self._create_surface(wanted)
        if changed or resized:
            self.display_environment = current
            self._log_environment()

    # ------------------------------------------------------------------ 绘制
    def draw(self, t: float, phase: str = "flash", target: str | None = None,
             status: str = "", sub: str = "") -> None:
        """画一帧。

        t       : 距本次闪烁开始的秒数（phase="flash" 时决定相位；其它阶段忽略）
        phase   : "flash" 三方块按各自频率闪烁 / "cue" 只亮目标 / "rest" 全暗
        target  : 当前试次目标的目标名（"LEFT"/"UP"/"RIGHT"），用于高亮与描边
        status  : 顶部状态行（中文提示，如“第 3/90 试次 — 请注视左侧方块（7 Hz）”）
        sub     : 底部副标题（剩余时间、按键提示等）
        """
        import pygame

        self.screen.fill((0, 0, 0))
        for b in self.boxes:
            if phase == "flash":
                v = 0.5 * (1.0 + math.sin(2.0 * math.pi * b["freq"] * t))  # 与原始脚本一致
                level = int(255 * v)
            elif phase == "cue":
                level = self.DIM_TARGET if b["name"] == target else self.DIM
            else:                       # rest
                level = self.DIM

            x, y, w, h = b["rect"]
            pygame.draw.rect(self.screen, (level, level, level), (x, y, w, h))
            # 常驻描边：恒定灰度，不参与频率调制
            pygame.draw.rect(self.screen, (self.BORDER, self.BORDER, self.BORDER),
                             (x, y, w, h), 2)
            if target and b["name"] == target and phase in ("cue", "flash"):
                # 目标方块外套一圈绿框：闪烁阶段三块都在闪，靠这圈绿框告诉受试者看哪一块。
                # 画在方块外侧，不占用闪烁面积。
                ring = max(4, int(round(w * 0.028)))
                pygame.draw.rect(self.screen, self.TARGET_RING,
                                 (x - ring, y - ring, w + 2 * ring, h + 2 * ring), ring)

            if self.show_labels and self.font_label is not None:
                color = (255, 255, 255) if (target and b["name"] == target) else (215, 215, 215)
                img = self.font_label.render(f"{b['cn']} {b['freq']:g} Hz", True, color)
                rect = img.get_rect(center=(int(b["label_pos"][0]),
                                            int(b["label_pos"][1] + img.get_height() / 2)))
                self.screen.blit(img, rect)

        if status and self.font_status is not None:
            img = self.font_status.render(status, True, (245, 245, 245))
            self.screen.blit(img, img.get_rect(center=(self.screen.get_width() // 2,
                                                       int(self.status_y))))
        if sub and self.font_sub is not None:
            img = self.font_sub.render(sub, True, (170, 170, 170))
            self.screen.blit(img, img.get_rect(center=(self.screen.get_width() // 2,
                                                       int(self.sub_y))))
        if self.show_labels and self.font_sub is not None and self.legend:
            img = self.font_sub.render(self.legend, True, (140, 140, 140))
            self.screen.blit(img, img.get_rect(center=(self.screen.get_width() // 2,
                                                       int(self.legend_y))))

        pygame.display.flip()

    def poll(self) -> list[str]:
        """返回按键事件列表：'ESC' 退出（关窗口也等同 ESC）。

        早期版本还会返回 'SPACE'/'1'..'3'（按键开始、按键选目标），采集流程改成
        全自动后已无人消费，这里一并去掉，避免调用方以为还有按键交互。
        """
        import pygame

        keys = []
        display_event = False
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                keys.append("ESC")
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                keys.append("ESC")
            elif e.type in (pygame.WINDOWDISPLAYCHANGED, pygame.WINDOWSIZECHANGED,
                            pygame.WINDOWRESIZED):
                display_event = True
        if self.screen is not None and 'ESC' not in keys:
            self._refresh_environment(force=display_event)
        return keys

    def close(self) -> None:
        import pygame

        try:
            if self._display_initialized:
                try:
                    pygame.mouse.set_visible(self._mouse_visible)
                finally:
                    pygame.quit()
        finally:
            self.screen = None
            self._native_window = None
            self._display_initialized = False
            previous, self._dpi_context = self._dpi_context, None
            restore_dpi_context(previous)


def demo(seconds: float = 20.0, cfg: SSVEPConfig | None = None, box_size: int = 250,
         fullscreen: bool = True, font_path: str | None = None,
         target: str | None = None) -> dict:
    """纯刺激演示（不需要板卡）：三块同时闪烁，结束时打印每个方块的实测频率。

    实测方式：逐帧记录“这一帧画出来的相位”，相位回绕（0→1）时用两帧线性插值
    求出真正跨零的时刻，再按 (回绕次数-1)/(首末回绕时间差) 算频率。
    也就是说测的是**屏幕上真正显示出来的波形**，不是我们希望的设定值。
    返回 {方位: 实测 Hz} 便于脚本断言。
    """
    import time

    ui = SSVEPWindow(cfg, box_size=box_size, fullscreen=fullscreen, font_path=font_path)
    ui.open()
    n = len(ui.boxes)
    last = [0.0] * n
    t_prev = 0.0
    wraps: list[list[float]] = [[] for _ in range(n)]
    frames = 0
    t0 = time.perf_counter()
    elapsed = 0.0
    legend = " ｜ ".join(f"{b['cn']} {b['freq']:g} Hz" for b in ui.boxes)
    try:
        while elapsed < seconds:
            elapsed = time.perf_counter() - t0
            dt = elapsed - t_prev
            for i, b in enumerate(ui.boxes):
                ph = (b["freq"] * elapsed) % 1.0
                if ph < last[i] and dt > 0:
                    # 本帧跨过相位 0：在两个帧时刻之间插值求跨零时刻
                    inc = (1.0 - last[i]) + ph
                    wraps[i].append(t_prev + dt * (1.0 - last[i]) / inc)
                last[i] = ph
            t_prev = elapsed
            ui.draw(elapsed, phase="flash", target=target,
                    status="刺激演示 — 三个方块按各自频率闪烁（ESC 结束）",
                    sub=f"已运行 {elapsed:.1f} / {seconds:.0f} s ｜ {legend}")
            ui.clock.tick(RENDER_FPS)
            frames += 1
            if "ESC" in ui.poll():
                break
    finally:
        ui.close()

    elapsed = max(1e-6, time.perf_counter() - t0)
    print(f"[demo] 运行 {elapsed:.2f} s，平均 {frames / elapsed:.1f} fps")
    out = {}
    for i, b in enumerate(ui.boxes):
        w = wraps[i]
        hz = (len(w) - 1) / (w[-1] - w[0]) if len(w) >= 2 else 0.0
        out[b["name"]] = hz
        print(f"[demo] {b['cn']:<2} 设定 {b['freq']:.3g} Hz → 实测 {hz:.3f} Hz"
              f"（{len(w)} 次相位回绕）")
    return out


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="SSVEP 三方块刺激（演示/自检）")
    ap.add_argument("--demo", type=float, default=20.0, metavar="SECONDS",
                    help="演示时长（秒），默认 20；ESC 可提前结束")
    ap.add_argument("--box-size", type=int, default=250, help="方块边长（像素），默认 250")
    ap.add_argument("--windowed", action="store_true", help="窗口模式（默认全屏）")
    ap.add_argument("--font", default=None, help="中文字体文件路径（默认自动找微软雅黑）")
    ap.add_argument("--target", default=None, choices=["LEFT", "UP", "RIGHT"],
                    help="给某个方块套绿圈（看采集时目标方块的提示效果）")
    args = ap.parse_args(argv)
    demo(args.demo, box_size=args.box_size, fullscreen=not args.windowed, font_path=args.font,
         target=args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
