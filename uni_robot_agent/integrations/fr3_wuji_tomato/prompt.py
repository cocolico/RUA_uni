"""Planner guidance for the physical tomato station."""

from uni_robot_agent.context.prompt import Prompt, register_prompt_builder


@register_prompt_builder("fr3_wuji_tomato")
def build(context):
    return Prompt(
        user=context.task or context.episode.instruction,
        system=(
            "Inspect RGB cameras cam0 (head), cam1 (left wrist), cam2 (right wrist) and measured state. "
            "Read the harvest skill. Decide the next bounded phase yourself. Use both left and right groups "
            "for normal picking. For a confirmed missed fruit specify the left group alone and constraints "
            "fruit_id, head_box (head xyxy in 0..1000), attempt_number and observation_ref (the frame_id you visually reviewed) from measured evidence. "
            "The policy executes coordinated joint targets. Review fresh images after each phase. "
            "In a read-only episode describe observations only. Never infer a delivery from a tool receipt."
        ),
    )
