"""离线验证抓取状态机，仅需 NumPy，无需启动 MuJoCo。"""

import unittest

import numpy as np

from src.task.grasp_state_machine import GraspStateMachine


class GraspStateMachineTests(unittest.TestCase):
    def test_static_pick_and_place(self):
        fsm = GraspStateMachine(settle_frames_required=2, attach_settle_frames_required=2)
        self.assertEqual(fsm.get_desired_standoff(), 0.15)
        self.assertEqual(fsm.update(0, 0), "track")
        self.assertEqual(fsm.update(0, 0), "approach")
        self.assertEqual(fsm.get_desired_standoff(), 0.015)
        self.assertEqual(fsm.update(0, 0), "approach")
        self.assertEqual(fsm.update(0, 0), "attach")
        self.assertTrue(fsm.should_attach())
        self.assertEqual(fsm.update(0, 0), "lift")

        origin = np.array([0.1, 0.2, 0.3])
        fsm.start_lift(origin, np.eye(3))
        np.testing.assert_allclose(fsm.lift_target_pos_world, origin + fsm.lift_offset_world)
        self.assertTrue(fsm.get_lift_error_world(fsm.lift_target_pos_world)[1])
        target = np.array([-0.6, 0.0, 0.3])
        fsm.start_place(fsm.lift_target_pos_world, target)
        self.assertEqual(fsm.phase, "place")
        self.assertTrue(fsm.get_place_error_world(target)[1])
        self.assertEqual(fsm.update(0, 0), "place")
        fsm.start_release()
        self.assertEqual(fsm.phase, "release")
        self.assertTrue(fsm.attached)
        fsm.start_home()
        self.assertEqual(fsm.phase, "home")
        self.assertFalse(fsm.attached)
        fsm.mark_done()
        self.assertEqual(fsm.update(0, 0), "done")

    def test_thresholds_require_consecutive_strict_matches(self):
        fsm = GraspStateMachine(settle_frames_required=2)
        for errors in [(fsm.track_position_tol, 0), (0, fsm.track_rotation_tol_rad)]:
            fsm.update(0, 0)
            # 速度恰好等于阈值时，仍使用静态容差。
            self.assertEqual(fsm.update(*errors, target_motion_speed=1e-3), "track")
            self.assertEqual(fsm.settled_count, 0)

    def test_moving_target_uses_dynamic_thresholds(self):
        fsm = GraspStateMachine(dynamic_track_settle_frames_required=2)
        self.assertEqual(fsm.update(0.03, np.deg2rad(7), 0.18), "track")
        self.assertEqual(fsm.update(0.03, np.deg2rad(7), 0.18), "approach")
        self.assertEqual(fsm.update(0.02, np.deg2rad(10), 0.18), "attach")
        self.assertEqual(fsm.update(0, 0, 0.18), "lift")

    def test_blind_attach_only_once_during_approach(self):
        fsm = GraspStateMachine(settle_frames_required=1)
        self.assertFalse(fsm.on_tag_lost(3, 3, 8))
        fsm.update(0, 0)
        self.assertFalse(fsm.on_tag_lost(2, 3, 8))
        self.assertEqual(fsm.phase, "approach")
        self.assertTrue(fsm.on_tag_lost(3, 3, 8))
        self.assertEqual(fsm.phase, "lift")
        self.assertTrue(fsm.attached)
        self.assertFalse(fsm.on_tag_lost(4, 3, 8))

    def test_lost_tag_hold_timeout(self):
        fsm = GraspStateMachine()
        fsm.update(0, 0)
        fsm.on_tag_lost(8, 3, 8)
        self.assertEqual(fsm.settled_count, 1)
        fsm.on_tag_lost(9, 3, 8)
        self.assertEqual(fsm.settled_count, 0)

    def test_out_of_order_events_leave_data_intact(self):
        fsm = GraspStateMachine()
        fsm.update(0, 0)
        self.assertFalse(fsm._dispatch("UNKNOWN"))
        fsm.start_place(np.zeros(3))
        fsm.get_place_error_world(np.zeros(3))
        fsm.start_release()
        fsm.start_home()
        fsm.mark_done()
        self.assertEqual(fsm.phase, "track")
        self.assertEqual(fsm.settled_count, 1)
        self.assertIsNone(fsm.place_target_pos_world)
        self.assertFalse(fsm.attached)

    def test_reset_clears_transport_and_binding(self):
        fsm = GraspStateMachine(settle_frames_required=1)
        fsm.update(0, 0)
        fsm.force_attach()
        fsm.start_lift(np.zeros(3), np.eye(3))
        fsm.start_place(fsm.lift_target_pos_world)
        fsm.place_stage = 1
        fsm.reset()
        self.assertEqual(fsm.phase, "track")
        self.assertFalse(fsm.attached)
        self.assertEqual(fsm.place_stage, 0)
        self.assertIsNone(fsm.transport_rotation_world)
        self.assertIsNone(fsm.lift_target_pos_world)
        self.assertIsNone(fsm.place_target_pos_world)


if __name__ == "__main__":
    unittest.main()
