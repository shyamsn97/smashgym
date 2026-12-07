import base64
import io

import gymnasium as gym
import numpy as np
import pytest

from smashgym.policy.validation import _smoke_state
from smashgym.wrappers import (
    DISCRETE_CONTROLS,
    VECTOR_DIM,
    ControllerActions,
    MultiDiscreteActions,
    RecordEpisode,
    as_decision_env,
    describe_env,
    make_env,
    read_jsonl,
    tile_frames,
)


def _jpeg() -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "purple").save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode()


SCREEN = _jpeg()


class FakeSmash(gym.Env):
    """Advances `hold_frames` per step; the fighter walks right one unit a frame."""

    observation_space = gym.spaces.Dict({})
    action_space = gym.spaces.Dict({})

    def __init__(self, episode_frames: int = 30):
        self.episode_frames = episode_frames
        self.actions = []

    def _obs(self):
        return {
            "frame": self.frame,
            "me": _smoke_state(x=float(self.frame)),
            "opponent": _smoke_state(x=40.0, hitstun=3),
            "winner": None,
            "screen": SCREEN,
        }

    def reset(self, *, seed=None, options=None):
        self.frame = 0
        return self._obs(), {"options": options}

    def step(self, action):
        self.actions.append(action)
        self.frame += action.hold_frames
        done = self.frame >= self.episode_frames
        return self._obs(), 1.0, done, False, {"reason": "match_end" if done else None}


def test_controller_actions_hold_and_repress_buttons():
    base = FakeSmash()
    env = ControllerActions(base, hold=6)
    env.reset()
    env.step({"stick": "right", "c_stick": "neutral", "button": "A"})
    env.step({"stick": "right", "c_stick": "neutral", "button": "A"})
    first, release, second = base.actions
    assert (first.main_x, first.buttons, first.hold_frames) == (1.0, ["A"], 6)
    assert (release.buttons, release.hold_frames) == ([], 1)
    assert (second.buttons, second.hold_frames) == (["A"], 5)


def test_multidiscrete_actions_roundtrip_and_step():
    base = FakeSmash()
    env = MultiDiscreteActions(base, hold=6)
    env.reset()
    controls = {"stick": "up_right", "c_stick": "down", "button": "B"}
    encoded = MultiDiscreteActions.encode(controls)
    assert env.action_space.contains(encoded)
    assert MultiDiscreteActions.decode(encoded) == controls
    env.step(encoded)
    assert (base.actions[0].main_x, base.actions[0].main_y, base.actions[0].buttons) == (
        1.0,
        1.0,
        ["B"],
    )


def test_make_env_frames_text_and_recording(tmp_path):
    env = make_env(
        FakeSmash(),
        observe=("simple", "text"),
        actions="controller",
        frames=4,
        record_dir=tmp_path,
    )
    obs, _ = env.reset(options={"opponent": "cpu9"})
    for _ in range(4):
        obs, *_ = env.step({"stick": "right", "c_stick": "down", "button": "none"})
    assert len(obs["history"]) == 4
    assert len(obs["images"]) == 4 and obs["images"][0].startswith(b"\xff\xd8")
    assert obs["text"].count("  you  ") == 4 and obs["text"].count("  opp  ") == 4
    assert [past["frame"] for past in obs["history"]] == [6, 12, 18, 24]

    obs, _, terminated, _, _ = env.step({"stick": "left", "c_stick": "neutral", "button": "X"})
    assert terminated
    rows = read_jsonl(tmp_path / "episode_0000.jsonl")
    assert rows[0]["info"]["options"] == {"opponent": "cpu9"}
    assert rows[-1]["action"] == {"stick": "left", "c_stick": "neutral", "button": "X"}
    assert rows[-1]["me"]["x"] == 30.0 and "text" in rows[-1]
    assert all("think_ms" in row and "env_ms" in row for row in rows[1:])


def test_neural_net_vector_and_rgb_modes():
    env = make_env(
        FakeSmash(),
        observe=("simple_rgb", "vector"),
        actions="multidiscrete",
        frames=4,
        flatten_vector=False,
    )
    obs, _ = env.reset()
    assert obs["vector"].shape == (4, VECTOR_DIM)
    assert obs["vector"].dtype == np.float32
    assert np.all(np.isfinite(obs["vector"]))
    assert obs["pixels"].shape == (4, 224, 384, 3)
    assert obs["pixels"].dtype == np.uint8

    obs, *_ = env.step(env.action_space.sample())
    assert obs["vector"].shape == (4, VECTOR_DIM)
    assert not np.allclose(obs["vector"][0], obs["vector"][-1])

    flat_env = make_env(
        FakeSmash(),
        observe=("full_rgb", "vector"),
        actions="multidiscrete",
        frames=3,
        flatten_vector=True,
    )
    obs, _ = flat_env.reset()
    assert obs["vector"].shape == (3 * VECTOR_DIM,)
    assert obs["pixels"].shape == (3, 8, 8, 3)


def test_full_frames_and_validation(tmp_path):
    env = RecordEpisode(make_env(FakeSmash(), observe=("full",), frames=3), tmp_path)
    obs, _ = env.reset()
    for _ in range(3):
        obs, *_ = env.step({"stick": "neutral", "c_stick": "neutral", "button": "none"})
    assert obs["images"] == [base64.b64decode(SCREEN)] * 3
    rows = read_jsonl(tmp_path / "episode_0000.jsonl")
    assert len(rows) == 4
    assert (tmp_path / rows[-1]["image"]).read_bytes() == base64.b64decode(SCREEN)

    with pytest.raises(ValueError):
        make_env(FakeSmash(), observe=("simple", "full"))
    with pytest.raises(ValueError):
        make_env(FakeSmash(), observe=("unknown",))


def test_describe_env_matches_active_wrappers():
    full_spec = describe_env(make_env(FakeSmash(), observe=("full",), hold=6, frames=4))
    assert "real gameplay frames" in full_spec["observation"]
    assert "blue fighter" not in full_spec["observation"]
    assert full_spec["hold"] == 6
    assert set(full_spec["choices"]) == {"stick", "c_stick", "button"}
    assert "up+B" in full_spec["choices"]["button"]["B"]

    simple_spec = describe_env(make_env(FakeSmash(), observe=("simple", "text"), hold=8, frames=3))
    assert "blue fighter" in simple_spec["observation"]
    assert "Text table" in simple_spec["observation"]
    assert "last 3 steps" in simple_spec["observation"]
    assert "8 frames" in simple_spec["actions"]


def test_tile_frames_and_as_decision_env():
    frames = np.zeros((4, 8, 10, 3), dtype=np.uint8)
    frames[0, :, :, 0] = 10
    frames[3, :, :, 2] = 200
    tiled = tile_frames(frames)
    assert tiled.shape == (16, 20, 3)
    assert tiled[0, 0, 0] == 10 and tiled[8, 10, 2] == 200

    decision_wrapper = pytest.importorskip("decisiongym.wrapper")
    env = as_decision_env(
        FakeSmash(),
        observe=("full", "text"),
        hold=6,
        frames=4,
        image_size=(64, 48),
    )
    assert env.action_space == gym.spaces.Discrete(len(DISCRETE_CONTROLS))
    obs, info = env.reset()
    assert obs.shape == (48, 64, 3) and obs.dtype == np.uint8
    decision = info["decision"]
    assert isinstance(decision, decision_wrapper.DecisionInput)
    assert decision.frame.shape == (48, 64, 3)
    assert "real gameplay frames" in decision.instruction
    assert "you" in decision.text and len(decision.actions) == len(DISCRETE_CONTROLS)

    obs, reward, terminated, truncated, info = env.step(0)
    assert obs.shape == (48, 64, 3) and reward == 1.0 and not terminated and not truncated


def test_external_opponent_and_p2_action():
    from smashgym.env.models import MeleeAction
    from smashgym.env.opponent import Opponent
    from smashgym.env.reward import coerce_action

    opp = Opponent.parse("external", "FALCO")
    assert opp.agent is None and not opp.cpu and opp.character == "FALCO"

    action = coerce_action(
        {
            "main_x": 1.0,
            "buttons": ["A"],
            "hold_frames": 6,
            "p2_action": {"main_x": 0.0, "buttons": ["B"], "hold_frames": 6},
        }
    )
    assert isinstance(action, MeleeAction)
    assert action.p2_action is not None
    assert action.p2_action.main_x == 0.0
    assert action.p2_action.buttons == ["B"]
    dumped = action.model_dump()
    assert dumped["p2_action"]["buttons"] == ["B"]
    rebuilt = MeleeAction(**dumped)
    assert rebuilt.p2_action == action.p2_action
