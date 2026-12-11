"""FR3/Wuji 54D absolute joint and camera contracts."""

from uni_robot_agent.services.actor.contracts import ActorField, ActorProfile

STATE_ORDER = ("left_arm", "left_hand", "right_arm", "right_hand")
IMAGE_KEYS = {
    "cam0": "observation/image",
    "cam1": "observation/left_wrist_image",
    "cam2": "observation/right_wrist_image",
}
IMAGE_SHAPES = {"cam0": (400, 640, 3), "cam1": (480, 640, 3), "cam2": (480, 640, 3)}


def joint_names(source):
    side, part = source.split("_")
    if part == "arm":
        return tuple(f"{side}_fr3_joint{i}" for i in range(1, 8))
    prefix = "l" if side == "left" else "r"
    suffixes = ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip"]
    for finger in ("index", "middle", "ring", "pinky"):
        stem = finger if finger == "pinky" else finger + "_finger"
        suffixes.extend(
            f"{stem}_{joint}" for joint in ("mcp_flex", "mcp_abd", "pip", "dip")
        )
    return tuple(f"{prefix}_{name}" for name in suffixes)


CAMERAS = tuple(IMAGE_KEYS)
CONTROL_DT = 1 / 30
DEVICE_SPECS = tuple(
    (s, s.split("_")[1], joint_names(s), a, b)
    for s, a, b in zip(STATE_ORDER, (0, 7, 27, 34), (7, 27, 34, 54), strict=True)
)
LAYOUT = tuple(
    {"group": side, "arm": side + "_arm", "hand": side + "_hand"}
    for side in ("left", "right")
)
TASK = "Pick tomatoes from the truss into the left basket, then return and release the empty truss."


def actor_profile():
    fields = [
        ActorField(name=j, unit="rad", semantics="joint_position", control_point=s)
        for s in STATE_ORDER
        for j in joint_names(s)
    ]
    return ActorProfile(
        name="fr3_wuji_joint54",
        cameras=list(CAMERAS),
        observation_fields=fields,
        action_fields=fields,
        action_horizon=50,
        control_frequency_hz=30,
        image_convention="RGB HWC uint8",
    )
