"""Tests for the learning stack: encoder (no hidden info), determinization, model, PPO, metrics, subset DB."""

import copy
import json
import random

import numpy as np
import pytest

engine = pytest.importorskip("mtgrl.engine")
torch = pytest.importorskip("torch")

if not (engine.CARDS_ROOT / "card-data.json").exists():
    pytest.skip("card-data.json not generated (run scripts/build_engine.sh)", allow_module_level=True)

from mtgrl.features import ENGINE_OBJECT_FEATURES, OBJECT_FEATURES, encode_decision  # noqa: E402
from mtgrl.metrics import calibration, wilson  # noqa: E402
from mtgrl.cards import card_table  # noqa: E402
from mtgrl.model import ModelConfig, Scry, budget_batches, collate, load, save  # noqa: E402
from mtgrl.play import GameResult, Step, mirror_game, net_policy, play_vs_engine  # noqa: E402
from mtgrl.ppo import advantages, value_targets  # noqa: E402


@pytest.fixture(scope="module")
def midgame():
    game = mirror_game(11)
    game.run_ai([0, 1], "VeryEasy", max_actions=120)
    return game


def test_encode_excludes_hidden_cards(midgame):
    state = json.loads(midgame.state_json())
    hidden = set(state["players"][1]["hand"]) | set(state["players"][0]["library"]) | set(state["players"][1]["library"])
    glob, phase, ids, names, feats = midgame.encode(0)
    assert hidden.isdisjoint(ids)
    assert set(state["players"][0]["hand"]) <= set(ids)
    assert len(feats[0]) == ENGINE_OBJECT_FEATURES and len(glob) == 17


def test_determinize_resamples_only_opponent(midgame):
    real = json.loads(midgame.state_json())
    hand_names = lambda st, p: sorted(st["objects"][str(i)]["name"] for i in st["players"][p]["hand"])  # noqa: E731
    seen_different = False
    for seed in range(5):
        world = json.loads(midgame.determinize(0, seed).state_json())
        assert hand_names(world, 0) == hand_names(real, 0)
        assert len(world["players"][1]["hand"]) == len(real["players"][1]["hand"])
        seen_different |= hand_names(world, 1) != hand_names(real, 1)
    assert seen_different


def test_search_world_hides_own_library_order(midgame):
    real = json.loads(midgame.state_json())
    orders = set()
    for seed in range(5):
        world = json.loads(midgame.search_world(0, seed).state_json())
        assert world["players"][0]["hand"] == real["players"][0]["hand"]
        assert sorted(world["players"][0]["library"]) == sorted(real["players"][0]["library"])
        orders.add(tuple(world["players"][0]["library"]))
    assert len(orders) > 1  # a different draw order in each sampled world


def test_search_policy_picks_a_legal_move(midgame):
    from mtgrl.search import SearchConfig, search_policy

    game = midgame.copy()
    while game.num_legal_actions() < 3 and not game.is_terminal():  # 2+ moves left once one is banned
        game.run_ai([game.acting_player()], "VeryEasy", max_actions=1)
    seat = game.acting_player()
    policy = search_policy(Scry(ModelConfig(card_features="hash")).eval(), SearchConfig(min_sims=16, max_sims=16),
                           random.Random(0))
    idx, step = policy(game, seat, {0})
    assert idx != 0 and 0 < idx < game.num_legal_actions()
    assert 0 < step.search["sims"] <= 16 and 0.0 <= step.value <= 1.0
    # The step can be learned from: the decision as the network saw it, and the visits of each of its options.
    visits = step.search["visits"]
    assert len(visits) == step.decision.num_actions and visits[0] == 0 and sum(visits) == step.search["sims"]
    assert step.decision.meta["banned"] == [0]


def test_search_gate_and_opponent_model(midgame):
    from mtgrl.search import SearchConfig, search_policy

    game = midgame.copy()
    while game.num_legal_actions() < 2 and not game.is_terminal():
        game.run_ai([game.acting_player()], "VeryEasy", max_actions=1)
    seat, before = game.acting_player(), game.state_json()
    model = Scry(ModelConfig(card_features="hash")).eval()
    # gate=0: the network's first choice always passes it, so nothing is searched.
    idx, step = search_policy(model, SearchConfig(gate=0.0), random.Random(0))(game, seat, set())
    assert step.search is None and step.decision is not None and 0 <= idx < game.num_legal_actions()
    # The built-in AI plays the opponent inside the simulations; the real game is left untouched.
    policy = search_policy(model, SearchConfig(min_sims=12, max_sims=12, opponent="VeryEasy"), random.Random(0))
    idx, step = policy(game, seat, set())
    assert 0 < step.search["sims"] <= 12 and 0 <= idx < game.num_legal_actions()
    assert game.state_json() == before
    # With a temperature the move is sampled among the visited ones.
    policy = search_policy(model, SearchConfig(min_sims=12, max_sims=12, temperature=1.0), random.Random(0))
    idx, step = policy(game, seat, set())
    assert step.search["visits"][idx] > 0


def test_search_builds_declarations():
    """A "stop or add this creature" step is searched as a choice between whole declarations, and a game played
    with search (building its attacks and blocks) runs to the end."""
    from mtgrl.play import DECLARATIONS, build_declaration, deck_game
    from mtgrl.search import SearchConfig, search_policy

    deck = "Starter: Green Stompy"
    cfg = SearchConfig(sims_per_action=2, min_sims=6, max_sims=6, opponent="VeryEasy")
    policy = search_policy(Scry().eval(), cfg, random.Random(0))
    rng = random.Random(3)
    game = deck_game(0, deck, deck)
    for _ in range(4000):  # random play until an attack with a choice of two or more creatures
        actions = game.legal_actions()
        if game.waiting_for() == "DeclareAttackers":
            singles = [i for i, a in enumerate(actions) if len(json.loads(a)["data"]["attacks"]) == 1]
            if len(singles) > 1:
                break
        try:
            game.apply(rng.randrange(len(actions)))
        except ValueError:
            pass
    declaration, steps = build_declaration(game, policy, game.acting_player(), actions, singles[0])
    first = steps[0]
    assert first.search["adding"] and first.search["kind"] == "DeclareAttackers" and first.search["sims"] > 0
    assert len(first.search["visits"]) == first.decision.num_actions == len(singles)  # stop + the other creatures
    assert first.decision.meta["adding"] == "DeclareAttackers"
    if declaration is not None:  # creatures were added: the engine accepts the combined attack
        world = game.copy()
        world.apply_json(declaration)
        assert len(json.loads(world.state_json())["combat"]["attackers"]) == len(json.loads(declaration)["data"]["attacks"])

    result = play_vs_engine(deck_game(1, deck, deck), policy, 1, "VeryEasy")
    assert result.steps and all(s.decision is not None for s in result.steps)


@pytest.mark.parametrize("card_features", ["hash", "vectors"])
def test_model_forward_backward(midgame, card_features):
    if card_features == "vectors" and card_table() is None:
        pytest.skip("data/card_vectors.npz not built")
    decisions = [encode_decision(midgame, midgame.acting_player())]
    game = mirror_game(12)
    while len(decisions) < 6 and not game.is_terminal():
        seat = game.acting_player()
        if game.num_legal_actions() > 1:
            decisions.append(encode_decision(game, seat))
        game.run_ai([seat], "VeryEasy", max_actions=1)
    model = Scry(ModelConfig(card_features=card_features))
    logits, value = model(collate(decisions))
    assert logits.shape[0] == len(decisions) and value.shape == (len(decisions),)
    for d, row in zip(decisions, logits):
        assert torch.isfinite(row[: d.num_actions]).all() and torch.isinf(row[d.num_actions:]).all()
    loss = torch.nn.functional.cross_entropy(logits, torch.zeros(len(decisions), dtype=torch.long)) + value.sum()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_card_vectors_cover_the_mirror_deck(midgame, tmp_path):
    table = card_table()
    if table is None:
        pytest.skip("data/card_vectors.npz not built")
    _, _, _, names, _ = midgame.encode(0)
    assert all(table.row(n) > 0 for n in names), [n for n in names if table.row(n) == 0]
    model = Scry(ModelConfig(card_features="vectors"))
    save(model, tmp_path / "m.pt")
    loaded, _ = load(tmp_path / "m.pt")
    assert torch.equal(loaded.cards.text, model.cards.text)
    assert loaded.cfg.card_features == "vectors"


def test_card_table_can_grow():
    """New cards appended to the table: existing cards encode exactly as before, new ones start with a zero ID
    embedding, and a table whose existing rows changed is refused."""
    table = card_table()
    if table is None:
        pytest.skip("data/card_vectors.npz not built")
    model = Scry(ModelConfig(card_features="vectors")).eval()
    with torch.no_grad():
        model.cards.ids.weight.normal_()
    rows = torch.tensor([[1, 2, len(table) - 1]])
    before = model.cards(rows)
    grown = copy.copy(table)
    grown.text = np.vstack([table.text, np.ones((3, table.text.shape[1]), np.float32)])
    grown.rules = np.vstack([table.rules, np.zeros((3, table.rules.shape[1]), np.float32)])
    grown.extra = np.vstack([table.extra, np.zeros((3, 7), np.float32)])
    assert model.cards.extend(grown) == 3
    assert torch.allclose(model.cards(rows), before)
    assert not model.cards.ids.weight[len(table):].any()
    assert model.cards(torch.tensor([[len(table) + 2]])).shape == (1, 1, model.cfg.d_model)
    grown.text = grown.text.copy()
    grown.text[1] += 1
    with pytest.raises(ValueError):
        Scry(ModelConfig(card_features="vectors")).cards.extend(grown)


def test_untrained_net_plays_a_full_game():
    model = Scry().eval()
    result = play_vs_engine(mirror_game(13), net_policy(model, rng=random.Random(0)), 0, "VeryEasy")
    assert result.winner in (0, 1) and not result.aborted and result.steps


def test_update_learns_search_choices_from_search_games():
    """A game played with search trains the policy towards the search's visit counts at searched decisions, and
    gets no policy-gradient term; a game sampled from the policy is used as before."""
    from mtgrl.ppo import PPOConfig, search_target, update
    from mtgrl.search import SearchConfig, search_policy

    torch.manual_seed(0)  # an untrained network: fix its weights so the games are the same every run
    model = Scry().eval()
    sampled = play_vs_engine(mirror_game(13), net_policy(model, rng=random.Random(0)), 0, "VeryEasy")
    policy = search_policy(model, SearchConfig(sims_per_action=2, min_sims=4, max_sims=8), random.Random(0))
    searched = play_vs_engine(mirror_game(14), policy, 0, "VeryEasy")
    searched.agent = "search"
    targets = [search_target(s) for s in searched.steps]
    looked = [t for t in targets if t is not None]
    assert looked and all(abs(t.sum() - 1) < 1e-5 for t in looked)
    assert all(len(t) == s.decision.num_actions for s, t in zip(searched.steps, targets) if t is not None)

    def distance():  # cross-entropy from the search's visit counts to the policy, over the searched decisions
        with torch.no_grad():
            return np.mean([-(torch.from_numpy(t) * torch.log_softmax(model(collate([s.decision]))[0][0][:len(t)], -1)).sum().item()
                            for s, t in zip(searched.steps, targets) if t is not None])

    before = distance()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    stats = update(model, opt, [sampled, searched], PPOConfig(epochs=6, minibatch=64), "cpu")
    assert stats["search_decisions"] == len(looked) and np.isfinite(stats["search_loss"])
    assert stats["decisions"] == len(sampled.steps) + len(searched.steps)
    assert distance() < before  # the policy moved towards the search's choices
    only_sampled = update(model, opt, [sampled], PPOConfig(epochs=1), "cpu")
    assert "search_loss" not in only_sampled


class CancelLoopGame:
    """Priority offers a pass (ends the game) and a cast that leads to CancelCast, either as the only option
    ("forced": Get Out with no legal target) or next to a real choice ("chosen": cancelling at an X choice)."""

    def __init__(self, kind):
        self.kind, self.mode, self.over, self.casts = kind, "Priority", False, 0

    def is_terminal(self):
        return self.over

    def acting_player(self):
        return 0

    def turn(self):
        return 5

    def winner(self):
        return 0 if self.over else None

    def waiting_for(self):
        return self.mode

    def legal_actions(self):
        if self.mode == "Priority":
            return ['{"type":"PassPriority"}', '{"type":"CastSpell","data":{"object_id":36}}']
        return ['{"type":"CancelCast"}'] + (['{"type":"ChooseX","data":{"value":0}}'] if self.kind == "chosen" else [])

    def num_legal_actions(self):
        return len(self.legal_actions())

    def copy(self):
        return copy.deepcopy(self)

    def determinize(self, player, seed):  # no hidden cards here
        return self.copy()

    def apply(self, index):
        action = self.legal_actions()[index]
        self.casts += "CastSpell" in action
        self.mode = "ModeChoice" if "CastSpell" in action else "Priority"
        self.over = "PassPriority" in action


@pytest.mark.parametrize("kind", ["forced", "chosen"])
def test_cancelled_cast_is_not_retried(kind):
    def greedy(game, seat, banned):  # casts whenever allowed, then cancels, like the looping eval games
        if game.waiting_for() == "Priority":
            return (1 if 1 not in banned else 0), None
        return 0, None

    game = CancelLoopGame(kind)
    result = play_vs_engine(game, greedy, 0, "Easy")
    assert not result.aborted and result.winner == 0
    assert game.casts == (0 if kind == "forced" else 1)  # a cast that can only be cancelled is never offered


def test_banned_actions_masked_in_batches(midgame):
    decision = encode_decision(midgame, midgame.acting_player())
    decision.meta["banned"] = [0]
    mask = collate([decision])["act_mask"][0]
    assert not mask[0] and mask[1 : decision.num_actions].all()


def test_gae_signs():
    steps = [Step(None, 0, 0.0, 0.5, 1) for _ in range(4)]
    won = advantages(GameResult(0, 0, "x", 0, 10, steps=steps), 0.95)
    lost = advantages(GameResult(0, 0, "x", 1, 10, steps=steps), 0.95)
    assert all(a > 0 for a in won) and all(a < 0 for a in lost)


def test_lambda_value_targets():
    steps = [Step(None, 0, 0.0, 0.5, 1) for _ in range(4)]
    game = GameResult(0, 0, "x", 0, 10, steps=steps)
    adv = advantages(game, 0.95)
    assert value_targets(game, adv, "outcome") == [1.0] * 4
    lam = value_targets(game, adv, "lambda")
    # Constant value 0.5: the last decision sees the win, earlier ones a shrinking share of it.
    assert lam[-1] == pytest.approx(1.0) and all(0.5 < x < y for x, y in zip(lam, lam[1:]))


def test_metrics():
    rate, lo, hi = wilson(60, 100)
    assert rate == 0.6 and lo < 0.6 < hi
    perfect = calibration(np.array([0.1, 0.9]), np.array([0, 1]))
    assert perfect["brier"] == pytest.approx(0.01) and perfect["ece"] == pytest.approx(0.1)


def test_subset_card_db_plays_identically(tmp_path):
    """The small worker database must not change games (same final state as the full database)."""
    from mtgrl_engine import CardDb, Game

    from mtgrl.play import MIRROR_DECK

    deck = engine.meta_decks()[MIRROR_DECK]
    small = CardDb(str(engine.write_subset_db(set(deck), tmp_path / "card-data.json")))
    finals = []
    for db in (engine.load_db(), small):
        game = Game.from_decklists(db, deck, deck, 600)
        game.run_ai([0, 1], "VeryEasy", max_actions=20000)
        finals.append(game.state_json())
    assert finals[0] == finals[1]


def test_budget_batches_bound_actions_and_board_size():
    from types import SimpleNamespace

    items = [(SimpleNamespace(num_actions=a, obj_cards=[0] * c), i)
             for i, (a, c) in enumerate([(2, 10)] * 300 + [(40, 20)] * 50 + [(3, 120)] * 100)]
    subs = list(budget_batches(items, budget=4096, attention_budget=1 << 18))
    assert sorted(i for sub in subs for _, i in sub) == list(range(len(items)))  # every item exactly once
    for sub in subs:
        assert max(d.num_actions for d, _ in sub) * len(sub) <= 4096
        assert max(len(d.obj_cards) for d, _ in sub) ** 2 * len(sub) <= 1 << 18


def test_card_table_cache_matches_and_refreshes(midgame):
    """Inference reuses the projected card table; it must equal a recompute and refresh after a weight update."""
    model = Scry(ModelConfig(card_features="vectors")).eval()
    b = collate([encode_decision(midgame, midgame.acting_player())])
    with torch.no_grad():
        first = model(b)[1]
    with torch.enable_grad():
        assert torch.allclose(first, model(b)[1].detach())  # gradients on: recomputed, same value
    with torch.no_grad():
        model.cards.rules_in.weight.normal_()  # in place, like an optimizer step
        after = model(b)[1]
        model.cards._table_cache = None
        assert torch.allclose(after, model(b)[1]) and not torch.allclose(after, first)


def test_declarations_are_built_one_creature_at_a_time():
    """The engine lists only single attackers/blockers (and all attackers); the policy adds creatures one by one
    and the engine accepts the combined declaration."""
    from mtgrl.play import DECLARATIONS, build_declaration, deck_game

    def add_every_creature(game, seat, banned, options=None, marks=None):
        if options is None:
            return 0, None
        assert json.loads(options[0])["data"][DECLARATIONS[game.waiting_for()][0]] == []  # option 0 stops
        assert marks  # the creatures picked so far are shown to the policy
        return 1, None

    rng = random.Random(3)
    built = set()
    game = deck_game(0, "Starter: Green Stompy", "Starter: Green Stompy")
    for _ in range(4000):
        if game.is_terminal() or len(built) == 2:
            break
        actions, kind = game.legal_actions(), game.waiting_for()
        if kind in DECLARATIONS and kind not in built:
            key = DECLARATIONS[kind][0]
            singles = [i for i, a in enumerate(actions) if len(json.loads(a)["data"][key]) == 1]
            creatures = {json.loads(actions[i])["data"][key][0][0] for i in singles}
            if len(creatures) > 1:
                declaration, steps = build_declaration(game, add_every_creature, game.acting_player(), actions,
                                                       singles[0])
                assert len(json.loads(declaration)["data"][key]) == len(creatures)
                assert len(steps) == len(creatures) - 1
                if kind == "DeclareAttackers":  # (every blocker on one attacker isn't always legal)
                    world = game.copy()
                    world.apply_json(declaration)
                    assert len(json.loads(world.state_json())["combat"]["attackers"]) == len(creatures)
                built.add(kind)
        try:
            game.apply(rng.randrange(len(actions)))
        except ValueError:
            pass
    assert built == set(DECLARATIONS)


def test_net_builds_combat_in_a_full_game():
    from mtgrl.features import PICKED_BLOCKERS
    from mtgrl.play import deck_game

    torch.manual_seed(5)  # an untrained network: weights with which it does pick a second blocker in these games
    model = Scry().eval()
    deck = "Starter: Green Stompy"
    picked = 0
    for seed in range(3):
        result = play_vs_engine(deck_game(seed, deck, deck), net_policy(model, rng=random.Random(0)), seed % 2,
                                "VeryEasy")
        assert result.winner in (0, 1) and not result.aborted
        assert all(s.decision.obj_feats.shape[1] == OBJECT_FEATURES for s in result.steps)
        picked += sum(bool(s.decision.obj_feats[:, PICKED_BLOCKERS].any()) for s in result.steps)
    assert picked  # some decisions were made with blockers already picked


def test_checkpoints_and_decisions_from_before_an_object_feature(midgame, tmp_path):
    """Loading pads the object-feature weights with zeros, and narrower saved decisions still batch."""
    model = Scry(ModelConfig(card_features="hash")).eval()
    save(model, tmp_path / "new.pt")
    ckpt = torch.load(tmp_path / "new.pt", weights_only=False)
    ckpt["state_dict"]["obj_in.weight"] = ckpt["state_dict"]["obj_in.weight"][:, :25].clone()
    torch.save(ckpt, tmp_path / "old.pt")
    loaded, _ = load(tmp_path / "old.pt")
    assert loaded.obj_in.weight.shape[1] == OBJECT_FEATURES and not loaded.obj_in.weight[:, 25:].any()
    decision = encode_decision(midgame, midgame.acting_player())
    narrow = copy.copy(decision)
    narrow.obj_feats = decision.obj_feats[:, :25]
    with torch.no_grad():
        a, b = loaded(collate([decision]))[0], loaded(collate([narrow]))[0]
    assert torch.equal(a, b)


def test_combat_lessons_rebuild_the_teachers_declaration():
    """The lessons made from a built-in AI attack or block, followed in order, build that same declaration."""
    from mtgrl.play import DECLARATIONS, _canonical, build_declaration, declaration_lessons, deck_game

    rng = random.Random(1)
    checked = {kind: 0 for kind in DECLARATIONS}
    for seed in range(3):
        game = deck_game(seed, "Starter: Green Stompy", "Starter: Green Stompy")
        for _ in range(3000):
            if game.is_terminal() or game.acting_player() is None:
                break
            actions, kind, seat = game.legal_actions(), game.waiting_for(), game.acting_player()
            if kind in DECLARATIONS and len(actions) > 1:
                key = DECLARATIONS[kind][0]
                declared = game.ai_suggest("Hard")
                lessons = declaration_lessons(game, seat, actions, declared, rng)
                if len(_canonical(declared, key)) > 1 and lessons:
                    picks = iter(target for _, target in lessons[1:])
                    built, steps = build_declaration(game, lambda g, s, b, options=None, marks=None: (next(picks), None),
                                                     seat, actions, lessons[0][1])
                    rebuilt = built if built is not None else actions[lessons[0][1]]
                    assert _canonical(rebuilt, key) == _canonical(declared, key)
                    assert len(steps) == len(lessons) - 1 and next(picks, None) is None
                    assert all(d.num_actions > t for d, t in lessons)
                    checked[kind] += 1
            if not game.run_ai([seat], "Easy", max_actions=1):
                break
    assert all(checked.values()), checked


def test_state_json_restores_the_same_decision(midgame):
    # What the browser client exports is a serialized state; a game restored from one must offer the same
    # decision, or Scry would be choosing for a different game than the one being played.
    game = midgame.copy()
    for _ in range(40):
        if game.is_terminal():
            break
        restored = engine.Game.from_state_json(engine.load_db(), game.state_json())
        assert restored.waiting_for() == game.waiting_for() and restored.acting_player() == game.acting_player()
        assert restored.legal_actions() == game.legal_actions()
        for seat in (0, 1):
            assert restored.encode(seat) == game.encode(seat)
        game.run_ai([game.acting_player()], "VeryEasy", max_actions=3)
    with pytest.raises(ValueError):
        engine.Game.from_state_json(engine.load_db(), "{}")


def test_live_agent_plays_a_game_from_exported_states():
    from mtgrl.live import LiveAgent

    agent = LiveAgent(model=Scry(ModelConfig(card_features="hash")))
    agent.before = Scry(ModelConfig(card_features="hash")).eval()  # another checkpoint asked the same decisions
    game, seat, decisions, built = mirror_game(5), 1, 0, 0
    assert agent.decide(game.state_json(), 1 - game.acting_player())["status"] == "wait"
    while not game.is_terminal() and game.turn() <= 12:
        actor = game.acting_player()
        if actor != seat:
            assert game.run_ai([actor], "VeryEasy", max_actions=2000)
            continue
        reply = agent.decide(game.state_json(), seat)
        if reply["status"] == "fallback":  # nothing Scry may play (every option a dead end): the AI moves
            assert game.run_ai([actor], "VeryEasy", max_actions=1)
            continue
        assert reply["status"] == "ok" and reply["actor"] == seat
        thinking = reply["thinking"]
        assert 0.0 <= thinking["value"] <= 1.0 and thinking["final"]
        if not thinking["forced"]:
            options = thinking["options"]
            assert sum(o["chosen"] for o in options) == 1 and all(o["label"] for o in options)
            assert sum(o["p"] for o in options) <= 1.001
            built += bool(thinking["steps"])
            before = thinking["before"]
            assert before["label"] and 0.0 <= before["p_chosen"] <= before["p"] <= 1.001
            assert before["same"] == (before["label"] == next(o["label"] for o in options if o["chosen"]))
        game.apply_json(json.dumps(reply["action"]))  # the move is legal in the game it was chosen for
        decisions += 1
    assert decisions > 20
    # A move the browser's engine refused isn't offered again.
    while game.num_legal_actions() < 2 and not game.is_terminal():
        game.run_ai([game.acting_player()], "VeryEasy", max_actions=1)
    if not game.is_terminal():
        state, actor = game.state_json(), game.acting_player()
        first = agent.decide(state, actor)
        if first["status"] == "ok":
            again = agent.decide(state, actor, rejected=[json.dumps(first["action"])])
            assert again["status"] != "ok" or again["action"] != first["action"]
