"""Station kinematics for measured fingertip paths and a bounded right-hand roll."""

import os
from pathlib import Path
import sys
from xml.etree import ElementTree
import numpy as np
from scipy.spatial.transform import Rotation
import yaml


class Grip:
    def __init__(self, limits):
        if source := os.environ.get("TOMATO_KINEMATICS_SOURCE"):
            sys.path.insert(0, source)
        from fr3_wuji_eef_replay.core import Kinematics, joint_names

        self.arm = Kinematics(yaml.safe_load(Path(os.environ["TOMATO_CALIBRATION"]).read_text()))
        joints = ElementTree.parse(os.environ["TOMATO_ROBOT_URDF"]).findall("joint")
        by_child = {j.find("child").get("link"): j for j in joints}
        names = joint_names()
        self.chains = {}
        for side, prefix, hand in (("left", "l", names[7:27]), ("right", "r", names[34:])):
            for finger in ("thumb", "index_finger"):
                link = tip = f"{prefix}_{finger}_tip"
                chain = []
                while link != f"{side}_fr3v2_link8":
                    joint = by_child[link]
                    origin = joint.find("origin")
                    transform = np.eye(4)
                    transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                    transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
                    index = axis = None
                    if joint.get("type") == "revolute":
                        index = hand.index(joint.get("name"))
                        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                    elif joint.get("type") != "fixed":
                        raise ValueError("Unsupported hand joint")
                    chain.append((transform, index, axis))
                    link = joint.find("parent").get("link")
                self.chains[tip] = chain[::-1]
        self.limits = limits

    def tip(self, name, hand):
        t = np.eye(4)
        for transform, index, axis in self.chains[name]:
            t = t @ transform
            if index is not None:
                t[:3, :3] = t[:3, :3] @ Rotation.from_rotvec(axis * hand[index]).as_matrix()
        return t[:3, 3]

    def left_tips(self, measured):
        """Thumb and index XYZ in the left arm base, derived from measured joints."""
        arm = self.arm.fk(measured[:7])
        hand = measured[7:27]
        tips = np.stack([self.tip(name, hand) for name in ("l_thumb_tip", "l_index_finger_tip")])
        return tips @ arm[:3, :3].T + arm[:3, 3]

    def roll(self, measured, sign):
        if sign not in (-1, 1):
            raise ValueError("Invalid roll direction")
        seed = np.asarray(measured[27:34])
        thumb, index = (
            self.tip(name, measured[34:])
            for name in ("r_thumb_tip", "r_index_finger_tip")
        )
        if np.linalg.norm(thumb - index) > 0.09:
            raise ValueError(
                "Right fingertips too far apart for a pinch-pivot estimate"
            )
        pivot = (thumb + index) / 2
        old = self.arm.fk(seed)
        fixed = old[:3, 3] + old[:3, :3] @ pivot
        target = old.copy()
        target[:3, :3] = (
            old[:3, :3] @ Rotation.from_euler("z", sign * 3, degrees=True).as_matrix()
        )
        target[:3, 3] = fixed - target[:3, :3] @ pivot
        dest, _ = self.arm.ik(
            target, seed, self.limits["lower"][27:34], self.limits["upper"][27:34]
        )
        if np.max(np.abs(dest - seed)) > 0.12:
            raise ValueError("Right-arm roll requires too large a joint change")
        for a in np.linspace(0, 1, 9):
            t = self.arm.fk(seed + (dest - seed) * a)
            if np.linalg.norm(t[:3, 3] + t[:3, :3] @ pivot - fixed) > 0.001:
                raise ValueError("Nominal grip pivot drift exceeds 1 mm")
        return dest.tolist()
