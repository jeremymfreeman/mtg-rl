"""Smoke tests for the engine bindings. Need a built `mtgrl_engine` and generated card data."""

import json

import pytest

engine = pytest.importorskip("mtgrl.engine")
from mtgrl.agents import EngineAgent, RandomAgent, play_game  # noqa: E402

if not (engine.CARDS_ROOT / "card-data.json").exists():
    pytest.skip("card-data.json not generated (run scripts/build_engine.sh)", allow_module_level=True)


def test_matchups_listed():
    ids = [m[0] for m in engine.matchups()]
    assert "red-vs-green" in ids


def test_new_game_has_legal_actions():
    game = engine.new_game(seed=1)
    assert not game.is_terminal()
    assert game.acting_player() in (0, 1)
    actions = game.legal_actions()
    assert actions and all(isinstance(json.loads(a), (dict, str)) for a in actions)


def test_copy_is_independent():
    game = engine.new_game(seed=2)
    copy = game.copy()
    copy.apply(0)
    assert game.state_json() != copy.state_json()


def test_observation_hides_opponent_hand():
    game = engine.new_game(seed=3)
    full = json.loads(game.state_json())
    view = json.loads(game.observation_json(0))
    assert full != view


def test_random_vs_random_finishes():
    game = engine.new_game(seed=4)
    winner = play_game(game, {0: RandomAgent(0), 1: RandomAgent(1)})
    assert game.is_terminal()
    assert winner in (0, 1, None)


def test_random_vs_engine_ai_finishes():
    game = engine.new_game(seed=5)
    play_game(game, {0: RandomAgent(0), 1: EngineAgent("VeryEasy")})
    assert game.is_terminal()


def test_bad_index_raises():
    game = engine.new_game(seed=6)
    with pytest.raises(ValueError):
        game.apply(10_000)


def test_env_episode_runs():
    from mtgrl.env import N_FEATURES, MtgEnv, random_masked_action

    env = MtgEnv(opponent="random")
    obs, info = env.reset(seed=7)
    assert obs["features"].shape == (N_FEATURES,)
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(random_masked_action(obs))
        done = terminated or truncated
    assert reward in (-1.0, 0.0, 1.0)


def test_meta_decks_play_out():
    """Regression: Izzet vs Azorius seed 3 hits a listed-but-rejected ActivateAbility."""
    decks = engine.meta_decks()
    game = engine.new_game(decks["Izzet Spellementals"], decks["Azorius Control"], seed=3)
    play_game(game, {0: RandomAgent(6), 1: RandomAgent(7)})
    assert game.is_terminal()


def test_replay_reproduces_the_game():
    """A recorded game (our moves through `apply`, the AI's through `run_ai`, including its verified passes with
    spells on the stack) rebuilds to the same state in phase-rs's replay player, which the browser viewer uses."""
    decks = engine.meta_decks()
    game = engine.new_game(decks["Izzet Spellementals"], decks["Izzet Spellementals"], seed=4)
    game.record_replay()
    play_game(game, {0: RandomAgent(1), 1: EngineAgent("Easy")})
    assert game.is_terminal() and game.replay_len() > 0
    assert json.loads(game.replay_json())["header"]["seed"] == 4
    rebuilt, final = json.loads(game.replayed_state_json(engine.load_db())), json.loads(game.state_json())
    for key in ("turn_number", "waiting_for", "battlefield", "players"):
        assert rebuilt[key] == final[key], key
    assert game.copy().replay_len() == 0  # copies (search, probes) don't record
