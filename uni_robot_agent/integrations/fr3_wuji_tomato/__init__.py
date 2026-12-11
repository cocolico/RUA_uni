"""FR3/Wuji tomato station profiles over prepared device episodes."""


def validate_cli(args):
    from uni_robot_agent.integrations.hybrid import validate_hybrid_cli

    validate_hybrid_cli(args)
    if args.action_model_binding not in (None, "fr3_wuji_joint54"):
        raise ValueError("Select fr3_wuji_joint54 for the Wuji station")
    if args.sam3_url:
        raise ValueError("This integration advertises RGB only")


def get_integration_spec():
    from uni_robot_agent.integrations.base import IntegrationSpec
    from uni_robot_agent.integrations.composition import ToolModule
    from uni_robot_agent.integrations.episode_tools import (
        EPISODE_MODULE,
        SCENE_MODULE,
        SKILLS_MODULE,
    )
    from uni_robot_agent.integrations.hybrid import (
        HYBRID_MODULE,
        HybridOptions,
        add_hybrid_cli_args,
    )
    from uni_robot_agent.integrations.prepared_episode import PreparedEpisodeSession
    from uni_robot_agent.tools.harvest import HarvestTools, tool_policies

    from . import prompt  # noqa: F401 - registers the planner prompt
    from .action_binding import create_binding

    def harvest(writable):
        return ToolModule(
            "harvest",
            lambda session: HarvestTools(
                session.episode, session.harvest_binding if writable else None
            ),
            tool_policies(writable),
        )

    class StationOptions(HybridOptions):
        run_id: str | None = None
        wuji_action_limit: int = 50

    def add_args(parser):
        parser.add_argument(
            "--run-id", help="Expected prepared station episode identity"
        )
        parser.add_argument(
            "--wuji-action-limit",
            type=int,
            choices=range(1, 51),
            default=50,
            metavar="1..50",
            help="Upper bound on executed samples per Pi05 prediction",
        )
        add_hybrid_cli_args(parser)

    def validate(session):
        description = session.episode.description
        if (
            description.integration != "fr3_wuji_tomato"
            or description.protocol_version != "devices-2"
        ):
            raise ValueError("Expected a prepared FR3/Wuji device episode")
        if (
            session.args.tool_profile == "hybrid"
            and "coordinated_control" not in description.capabilities
        ):
            raise ValueError("This station is read-only")

    def create_session(context):
        def bind(*args):
            session.harvest_binding = create_binding(*args)
            return session.harvest_binding

        session = PreparedEpisodeSession(
            context, binding_factory=bind, validate_episode=validate
        )
        return session

    return IntegrationSpec(
        name="fr3_wuji_tomato",
        create_session=create_session,
        tool_profiles={
            "readonly": (SKILLS_MODULE, SCENE_MODULE, harvest(False), EPISODE_MODULE),
            "hybrid": (
                SKILLS_MODULE,
                SCENE_MODULE,
                HYBRID_MODULE,
                harvest(True),
                EPISODE_MODULE,
            ),
        },
        default_tool_profile="readonly",
        add_cli_args=add_args,
        validate_cli=validate_cli,
        config_model=StationOptions,
        allow_automatic_retry=False,
    )
