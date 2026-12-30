"""Cached city artwork and read-only state rendering, with geometric fallbacks."""

import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import pygame
from .assets import AssetStore

BG = (235, 241, 239)
INK = (31, 50, 60)
MUTED = (102, 120, 127)
BLUE = (42, 121, 239)
GREEN = (24, 171, 133)
RED = (222, 86, 89)


class TrafficRenderer:
    SIZE = (1280, 800)

    def __init__(self, assets_dir=None, *, human=False):
        pygame.font.init()
        self.human = human
        if human:
            pygame.display.init()
            self.screen = pygame.display.set_mode(self.SIZE)
            pygame.display.set_caption("AGRP · 城市交通仿真环境")
        else:
            self.screen = pygame.Surface(self.SIZE)
        self.assets = AssetStore(assets_dir)
        font_path = pygame.font.match_font("microsoftyahei,simhei,noto sans cjk sc,arial")
        self.fonts = {size: pygame.font.Font(font_path, size) for size in (13, 15, 17, 19, 22, 28)}
        self._city = None
        self._city_key = None
        self.local_view = False
        self.show_path = True
        self.buttons = {
            1: pygame.Rect(964, 613, 82, 42),
            3: pygame.Rect(1054, 613, 82, 42),
            2: pygame.Rect(1144, 613, 82, 42),
            0: pygame.Rect(964, 665, 262, 40),
        }

    def text(self, target, label, pos, size=17, color=INK):
        target.blit(self.fonts[size].render(str(label), True, color), pos)

    def point(self, x, y):
        return round(self.origin[0] + x * self.spacing), round(self.origin[1] + y * self.spacing)

    def sprite(self, surface, name, center, size, heading=0):
        texture = self.assets.get(name, size, heading)
        if texture is not None:
            surface.blit(texture, texture.get_rect(center=center))
            return True
        return False

    def _static_city(self, state):
        key = (state["width"], state["height"], repr(state["edges"]))
        if self._city_key == key:
            return
        self._city_key = key
        width, height = state["width"], state["height"]
        self.spacing = min(124, 820 / (width - 1), 550 / (height - 1))
        self.origin = (475 - (width - 1) * self.spacing / 2,
                       405 - (height - 1) * self.spacing / 2)
        self.road_width = max(8, round(min(44, self.spacing * 0.40)))
        surface = pygame.Surface(self.SIZE)
        surface.fill(BG)
        pygame.draw.rect(surface, (223, 234, 224), (20, 88, 910, 638), border_radius=18)
        block_names = ("residential", "office", "park")
        block_colors = ((188, 207, 199), (196, 210, 216), (150, 195, 160))
        tile = max(4, round(self.spacing - self.road_width - 7))
        for y in range(height - 1):
            for x in range(width - 1):
                center = self.point(x + .5, y + .5)
                kind = (x * 7 + y * 5) % 3
                if not self.sprite(surface, f"blocks/block_{block_names[kind]}.png", center, (tile, tile)):
                    pygame.draw.rect(surface, block_colors[kind],
                                     pygame.Rect(center[0] - tile // 2, center[1] - tile // 2, tile, tile), border_radius=6)
                tree_size = max(6, min(19, tile // 4))
                self.sprite(surface, f"decorations/tree_0{1 + (x + y) % 2}.png",
                            (center[0] + tile // 3, center[1] + tile // 3), (tree_size, tree_size))
        for a, b in state["edges"]:
            pa, pb = self.point(*a), self.point(*b)
            pygame.draw.line(surface, (91, 107, 114), pa, pb, self.road_width + 5)
            pygame.draw.line(surface, (62, 78, 88), pa, pb, self.road_width)
            # Dashed center lines, with gaps around intersections.
            for f in (.28, .43, .58, .73):
                p = (round(pa[0] + (pb[0] - pa[0]) * f), round(pa[1] + (pb[1] - pa[1]) * f))
                q = (round(pa[0] + (pb[0] - pa[0]) * (f + .07)), round(pa[1] + (pb[1] - pa[1]) * (f + .07)))
                pygame.draw.line(surface, (208, 211, 185), p, q, 2)
        for y in range(height):
            for x in range(width):
                cx, cy = self.point(x, y)
                pygame.draw.rect(surface, (62, 78, 88),
                                 (cx - self.road_width // 2, cy - self.road_width // 2, self.road_width, self.road_width))
        for x in range(width):
            self.text(surface, x, (self.point(x, 0)[0] - 4, self.origin[1] - 39), 13, MUTED)
        for y in range(height):
            self.text(surface, y, (self.origin[0] - 37, self.point(0, y)[1] - 9), 13, MUTED)
        self._city = surface

    def _car(self, surface, position, heading, agent=False):
        scale = min(1.0, self.spacing / 105)
        width, length = max(5, round(18 * scale)), max(9, round(36 * scale))
        name = "car_agent" if agent else "car_white"
        if self.sprite(surface, f"vehicles/{name}.png", position, (width, length), heading):
            return
        car = pygame.Surface((width, length), pygame.SRCALPHA)
        pygame.draw.rect(car, BLUE if agent else (236, 239, 240), (0, 0, width, length), border_radius=4)
        pygame.draw.polygon(car, (38, 62, 83), [(width // 2, 2), (2, length // 3), (width - 2, length // 3)])
        car = pygame.transform.rotate(car, -90 * heading)
        surface.blit(car, car.get_rect(center=position))

    def render(self, state, *, previous=None, progress=1.0, mode="手动驾驶", notice="", replay=False, policy_notice="", return_array=True):
        self._static_city(state)
        surface = self.screen
        surface.blit(self._city, (0, 0))
        if self.show_path and len(state["path"]) > 1:
            pygame.draw.lines(surface, (135, 150, 242), False, [self.point(*p) for p in state["path"]], 4)
        for y in range(state["height"]):
            for x in range(state["width"]):
                cx, cy = self.point(x, y)
                if state["lights_enabled"]:
                    inset = self.road_width // 2 - 4
                    pygame.draw.circle(surface, GREEN if state["ns_green"][y][x] else RED, (cx - inset, cy - inset), 4)
                    pygame.draw.circle(surface, RED if state["ns_green"][y][x] else GREEN, (cx + inset, cy - inset), 4)
                for heading, occupied in enumerate(state["occupied"][y][x]):
                    if not occupied:
                        continue
                    dx, dy = ((0, -1), (1, 0), (0, 1), (-1, 0))[heading]
                    # Keep opposite directed occupancy cars on separate lanes.
                    lane = self.road_width * .22
                    pos = (round(cx + dx * self.spacing * .32 - dy * lane),
                           round(cy + dy * self.spacing * .32 + dx * lane))
                    self._car(surface, pos, heading)
        if self.local_view:
            overlay = pygame.Surface(self.SIZE, pygame.SRCALPHA)
            pygame.draw.rect(overlay, (18, 34, 45, 155), (20, 88, 910, 638), border_radius=18)
            pygame.draw.circle(overlay, (0, 0, 0, 0), self.point(*state["position"]), round(self.spacing * .65))
            surface.blit(overlay, (0, 0))
        for kind in ("start", "target"):
            center = self.point(*state[kind])
            color = GREEN if kind == "target" else (165, 184, 201)
            pygame.draw.circle(surface, color, center, 22, 3)
            self.sprite(surface, f"icons/{kind}.png", (center[0], center[1] - 30), (27, 27))
        pos = state["position"]
        if previous is not None and progress < 1:
            old = previous["position"]
            pos = [old[i] + (pos[i] - old[i]) * max(0, progress) for i in range(2)]
        car_center = self.point(*pos)
        pygame.draw.circle(surface, (119, 201, 248), car_center, 24, 2)
        self._car(surface, car_center, state["heading"], agent=True)
        self.text(surface, "AGRP", (30, 18), 28)
        self.text(surface, "城市交通仿真环境", (122, 27), 19, MUTED)
        self.text(surface, "ENVIRONMENT  /  阶段 01", (712, 29), 13, MUTED)
        pygame.draw.rect(surface, (255, 255, 255), (948, 18, 312, 708), border_radius=18)
        self.text(surface, mode, (970, 39), 22)
        success, timeout = state["terminated"], state["truncated"]
        status = "已到达目标" if success else "达到步数上限" if timeout else "等待操作"
        self.text(surface, status, (970, 78), 17, GREEN if success else RED if timeout else MUTED)
        pygame.draw.line(surface, BG, (968, 116), (1240, 116), 2)
        heading_label = ("北 ↑", "东 →", "南 ↓", "西 ←")[state["heading"]]
        rows = [("当前位置", str(tuple(state["position"]))), ("目标路口", str(tuple(state["target"]))),
                ("车辆朝向", heading_label), ("决策步数", f'{state["time"]} / {state["max_steps"]}')]
        for i, (label, value) in enumerate(rows):
            self.text(surface, label, (970, 134 + i * 34), 17, MUTED)
            self.text(surface, value, (1113, 134 + i * 34), 17)
        self.text(surface, "当前路口观测", (970, 284), 19)
        # The supplied decorative signal icon may have a baked-in red bulb.
        # Desaturate it so only the dynamic indicator below communicates status.
        signal_icon = self.assets.get("icons/traffic_light.png", (29, 29))
        if signal_icon is not None:
            neutral_icon = pygame.transform.grayscale(signal_icon)
            surface.blit(neutral_icon, neutral_icon.get_rect(center=(1222, 296)))
        green = bool(state["observation"][8])
        pygame.draw.circle(surface, GREEN if green else RED, (982, 330), 6)
        self.text(surface, "允许通行" if green else "红灯等待", (999, 316), 17)
        for i, label in enumerate(("左侧", "右侧", "前方")):
            occupied = state["observation"][9 + i]
            self.text(surface, f'{label}  {"有车" if occupied else "畅通"}', (970 + i * 88, 353), 15, RED if occupied else MUTED)
        pygame.draw.line(surface, BG, (968, 391), (1240, 391), 2)
        events = {"reset": "新任务", "wait": "主动等待", "invalid": "没有这条道路", "red_light": "红灯阻止通行", "blocked": "道路被车辆占用", "move": "驶入相邻路口"}
        self.text(surface, events[state["event"]], (970, 410), 19)
        action = state["last_action"]
        self.text(surface, "上次动作：" + ("—" if action is None else ("等待", "左转", "右转", "直行")[action]), (970, 447), 15, MUTED)
        self.text(surface, f'本步奖励  {state["last_reward"]:+.2f}', (970, 479), 17)
        self.text(surface, f'累计奖励  {state["total_reward"]:+.2f}', (970, 510), 17)
        self.text(surface, f'行驶 {state["stats"]["distance_travelled"]}   等待 {state["stats"]["waiting_steps"]}', (970, 545), 15, MUTED)
        if policy_notice:
            self.text(surface, policy_notice, (970, 579), 13, BLUE)
        if replay:
            self.text(surface, "Space     播放 / 暂停", (970, 613), 17, BLUE)
            self.text(surface, "← / →     上一步 / 下一步", (970, 650), 17, BLUE)
            self.text(surface, "R             回到开头", (970, 685), 15, MUTED)
            self.text(surface, "Space：播放/暂停    ← →：逐步浏览    R：回到开头    V：观察范围    P：轨迹    Esc：退出", (30, 744), 15)
            self.text(surface, "回放已保存的环境状态；动作与状态已通过确定性复核。", (30, 773), 13, MUTED)
        else:
            for action, rect in self.buttons.items():
                pygame.draw.rect(surface, (232, 241, 252), rect, border_radius=9)
                labels = {1: "← 左转", 3: "↑ 直行", 2: "右转 →", 0: "↓ 等待 / Stop"}
                label = self.fonts[15].render(labels[action], True, BLUE)
                surface.blit(label, label.get_rect(center=rect.center))
            self.text(surface, "方向键 / WASD：相对车头驾驶    Tab：自动驾驶    Space：暂停    N：单步", (30, 744), 15)
            self.text(surface, "R：新任务    Shift+R：重试    V：观察范围    P：轨迹    F12：截图    Esc：保存并退出", (30, 773), 13, MUTED)
        self.text(surface, "局部视图" if self.local_view else "全局审核视图", (39, 103), 15, MUTED)
        if notice:
            self.text(surface, notice, (42, 687), 15, BLUE)
        if (success or timeout) and not replay:
            label = "任务完成 · 按 R 开始新任务" if success else "本次任务结束 · 按 R 重试新任务"
            rect = pygame.Rect(244, 92, 470, 48)
            pygame.draw.rect(surface, (255, 255, 255), rect, border_radius=12)
            self.text(surface, label, (rect.x + 22, rect.y + 10), 19, GREEN if success else RED)
        if self.human:
            pygame.event.pump()
            pygame.display.flip()
        if return_array:
            return np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2)).copy()
        return None

    def save(self, path):
        pygame.image.save(self.screen, str(path))

    def close(self):
        if self.human:
            pygame.display.quit()
