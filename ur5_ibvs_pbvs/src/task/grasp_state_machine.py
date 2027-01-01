import numpy as np

# (当前阶段, 事件) -> 下一阶段。先查当前阶段，再查 "*"，未定义的事件不改变阶段。
TRANSITIONS = {
    ("track", "TRACK_SETTLED"): "approach",     # 跟踪误差连续达标，开始接近
    ("approach", "GRASP_READY"): "attach",      # 接近误差连续达标，闭合夹爪
    ("attach", "ATTACH_DONE"): "lift",          # 下一次有效视觉更新，开始抬升
    ("approach", "BLIND_ATTACH"): "lift",       # 仿真特例，近距离连续丢标后直接绑定
    ("lift", "LIFT_DONE"): "place",             # 抬升到位，开始搬运
    ("place", "PLACE_DONE"): "release",         # 到达放置点，开始松爪
    ("release", "RELEASE_DONE"): "home",        # 松爪等待结束，解除绑定并归位
    ("home", "HOME_DONE"): "done",              # 关节回到初始位置
    ("*", "RESET"): "track",                    # 任意阶段均可复位
}


class GraspStateMachine:
    """管理抓取阶段和目标位姿。运动控制和夹爪指令由各仿真入口执行。"""

    def __init__(
        self,
        track_standoff=0.15,
        approach_standoff=0.015,
        track_position_tol=0.02,
        track_rotation_tol_rad=np.deg2rad(3.0),
        settle_frames_required=4,
        attach_position_tol=0.014,
        attach_rotation_tol_rad=np.deg2rad(8.0),
        attach_settle_frames_required=2,
        dynamic_track_position_tol=0.035,
        dynamic_track_rotation_tol_rad=np.deg2rad(8.0),
        dynamic_track_settle_frames_required=2,
        dynamic_attach_position_tol=0.022,
        dynamic_attach_rotation_tol_rad=np.deg2rad(12.0),
        dynamic_attach_settle_frames_required=1,
        lift_offset_world=None,
        place_offset_world=None,
        place_position_tol=0.01,
    ):
        self.track_standoff = float(track_standoff)
        self.approach_standoff = float(approach_standoff)
        self.track_position_tol = float(track_position_tol)
        self.track_rotation_tol_rad = float(track_rotation_tol_rad)
        self.settle_frames_required = int(settle_frames_required)
        self.attach_position_tol = float(attach_position_tol)
        self.attach_rotation_tol_rad = float(attach_rotation_tol_rad)
        self.attach_settle_frames_required = int(attach_settle_frames_required)
        self.dynamic_track_position_tol = float(dynamic_track_position_tol)
        self.dynamic_track_rotation_tol_rad = float(dynamic_track_rotation_tol_rad)
        self.dynamic_track_settle_frames_required = int(dynamic_track_settle_frames_required)
        self.dynamic_attach_position_tol = float(dynamic_attach_position_tol)
        self.dynamic_attach_rotation_tol_rad = float(dynamic_attach_rotation_tol_rad)
        self.dynamic_attach_settle_frames_required = int(dynamic_attach_settle_frames_required)
        self.lift_offset_world = np.asarray(
            lift_offset_world if lift_offset_world is not None else [0.0, 0.0, 0.08],
            dtype=np.float64,
        )
        self.place_offset_world = np.asarray(
            place_offset_world if place_offset_world is not None else [0.0, -0.25, 0.0],
            dtype=np.float64,
        )
        self.place_position_tol = float(place_position_tol)

        self.phase = None
        self.reset()

    def _dispatch(self, event):
        """统一处理阶段切换。返回 False 时保留原有阶段和运行数据。"""
        key = (self.phase, event)
        if key not in TRANSITIONS:
            key = ("*", event)
        if key not in TRANSITIONS:
            return False

        self.phase = TRANSITIONS[key]
        self.settled_count = 0
        # release 期间等待夹爪打开，进入 home 时才解除仿真绑定。
        self.attached = self.phase in ("attach", "lift", "place", "release")
        if self.phase == "track":
            self.lift_start_pos_world = None
            self.lift_target_pos_world = None
            self.transport_rotation_world = None
            self.place_start_pos_world = None
            self.place_target_pos_world = None
            self.place_stage = 0
        return True

    def reset(self):
        self._dispatch("RESET")

    def get_desired_standoff(self):
        if self.phase == "approach":
            return self.approach_standoff
        if self.phase in ("attach", "lift", "place"):
            return 0.005
        return self.track_standoff

    def get_desired_tag_camera_transform(self):
        from src.utils.transforms import build_desired_tag_camera_transform

        return build_desired_tag_camera_transform(self.get_desired_standoff())

    def update(self, position_error_norm, rotation_error_norm, target_motion_speed=0.0, motion_threshold=1e-3):
        """根据视觉误差产生事件，每次有效观测最多推进一个阶段。"""
        moving_target = target_motion_speed > motion_threshold

        if self.phase == "track":
            event = "TRACK_SETTLED"
            pos_tol = self.dynamic_track_position_tol if moving_target else self.track_position_tol
            rot_tol = self.dynamic_track_rotation_tol_rad if moving_target else self.track_rotation_tol_rad
            settle_required = (
                self.dynamic_track_settle_frames_required
                if moving_target
                else self.settle_frames_required
            )

        elif self.phase == "approach":
            event = "GRASP_READY"
            pos_tol = self.dynamic_attach_position_tol if moving_target else self.attach_position_tol
            rot_tol = self.dynamic_attach_rotation_tol_rad if moving_target else self.attach_rotation_tol_rad
            settle_required = (
                self.dynamic_attach_settle_frames_required
                if moving_target
                else self.attach_settle_frames_required
            )

        elif self.phase == "attach":
            self._dispatch("ATTACH_DONE")
            return self.phase
        else:
            return self.phase

        close_enough = position_error_norm < pos_tol and rotation_error_norm < rot_tol
        self.settled_count = self.settled_count + 1 if close_enough else 0
        if self.settled_count >= settle_required:
            self._dispatch(event)
        return self.phase

    def should_attach(self):
        return self.phase in ("attach", "lift") and self.attached

    def force_attach(self):
        """仅在转移表允许的阶段执行仿真盲抓。"""
        return self._dispatch("BLIND_ATTACH")

    def on_tag_lost(self, lost_frames, blind_attach_frames, hold_frames):
        """短暂丢标保留稳定计数，超时清零。返回本帧是否触发盲抓。"""
        if lost_frames > hold_frames:
            self.settled_count = 0
        return lost_frames >= blind_attach_frames and self.force_attach()

    def start_lift(self, current_pos_world, current_rotation_world=None):
        current_pos_world = np.asarray(current_pos_world, dtype=np.float64)
        self.lift_start_pos_world = current_pos_world.copy()
        self.lift_target_pos_world = current_pos_world + self.lift_offset_world
        if current_rotation_world is not None:
            self.transport_rotation_world = np.asarray(
                current_rotation_world,
                dtype=np.float64,
            ).copy()

    def get_lift_error_world(self, current_pos_world):
        """
        返回 lift 阶段的世界系位移误差，以及是否完成抬升。
        """
        current_pos_world = np.asarray(current_pos_world, dtype=np.float64)

        if self.lift_target_pos_world is None:
            self.start_lift(current_pos_world)

        position_error = self.lift_target_pos_world - current_pos_world
        done = np.linalg.norm(position_error) < 0.005
        return position_error, done

    def start_place(self, current_pos_world, place_target_pos_world=None):
        if not self._dispatch("LIFT_DONE"):
            return
        current_pos_world = np.asarray(current_pos_world, dtype=np.float64)
        self.place_stage = 0
        self.place_start_pos_world = current_pos_world.copy()
        if place_target_pos_world is None:
            self.place_target_pos_world = current_pos_world + self.place_offset_world
        else:
            self.place_target_pos_world = np.asarray(place_target_pos_world, dtype=np.float64).copy()

    def get_place_error_world(self, current_pos_world):
        current_pos_world = np.asarray(current_pos_world, dtype=np.float64)

        # 仅查询误差不能触发 LIFT_DONE。未设置目标时沿用默认相对偏移。
        if self.place_target_pos_world is None:
            position_error = self.place_offset_world.copy()
        else:
            position_error = self.place_target_pos_world - current_pos_world
        done = np.linalg.norm(position_error) < self.place_position_tol
        return position_error, done

    def start_home(self):
        self._dispatch("RELEASE_DONE")

    def start_release(self):
        self._dispatch("PLACE_DONE")

    def mark_done(self):
        self._dispatch("HOME_DONE")

    def draw_overlay(self, image):
        import cv2

        overlay = image.copy()
        attach_text = "ATTACHED" if self.attached else "DETACHED"
        text = f"PHASE: {self.phase.upper()}  {attach_text}"
        cv2.putText(overlay, text, (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
        return overlay
