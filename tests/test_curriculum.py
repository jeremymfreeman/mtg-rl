"""Deck curriculum (mtgrl/curriculum.py): game plans, climbing the ladder, finishing and setting decks aside."""

from mtgrl.curriculum import CurriculumConfig, new_curriculum, plan_games, start_level, update

LADDER = ["VeryEasy", "Easy", "Medium", "Hard"]
CFG = CurriculumConfig(focus=2, share=0.75, target=0.7, window=3, promote_at=0.6, promote_window=2, max_iters=5)
DECKS = ["A", "B", "C", "D", "E"]


def test_start_level_follows_recent_win_rate():
    assert LADDER[start_level(None, LADDER)] == "Easy"
    assert LADDER[start_level(0.05, LADDER)] == "Easy"
    assert LADDER[start_level(0.30, LADDER)] == "Medium"
    assert LADDER[start_level(0.60, LADDER)] == "Hard"


def test_plan_splits_focus_and_review():
    cur = new_curriculum(DECKS, {"A": 0.6, "B": 0.0}, LADDER, CFG)
    assert [(f["deck"], LADDER[f["level"]]) for f in cur["focus"]] == [("A", "Hard"), ("B", "Easy")]
    games = plan_games(cur, DECKS, 100, seed=1, ladder=LADDER, cfg=CFG)
    focus = [g for g in games if g[0] in ("A", "B")]
    assert len(focus) == 75 and {g for g in focus} == {("A", "Hard"), ("B", "Easy")}
    assert all(d in ("C", "D", "E") and opp == "Hard" for d, opp in games[75:])


def test_decks_climb_finish_and_get_replaced():
    cur = new_curriculum(DECKS, {"A": 0.6, "B": 0.0}, LADDER, CFG)
    events = []
    for it in range(1, 4):  # A holds 75% vs Hard for 3 iterations; B wins 65% vs Easy, then Medium
        events += update(cur, {"A": (75, 100), "B": (65, 100)}, it, {}, LADDER, CFG)
    assert [d["deck"] for d in cur["done"]] == ["A"]
    assert any("B moves up to Medium" in e for e in events)
    assert [f["deck"] for f in cur["focus"]] == ["B", "C"] and cur["queue"] == ["D", "E"]


def test_deck_is_set_aside_after_max_iters_and_retried_later():
    cur = new_curriculum(["A", "B", "C"], {"A": 0.5, "B": 0.5}, LADDER, CFG)
    for it in range(1, CFG.max_iters + 1):
        update(cur, {"A": (40, 100), "B": (40, 100)}, it, {}, LADDER, CFG)
    assert [f["deck"] for f in cur["focus"]] == ["C", "A"] and cur["queue"] == ["B"]
    a = next(f for f in cur["focus"] if f["deck"] == "A")
    assert a["attempts"] == 2 and a["iterations"] == 0 and LADDER[a["level"]] == "Hard"


def test_no_focus_left_means_all_review():
    cur = {"focus": [], "queue": [], "done": [{"deck": d} for d in DECKS]}
    games = plan_games(cur, DECKS, 20, seed=0, ladder=LADDER, cfg=CFG)
    assert len(games) == 20 and all(opp == "Hard" for _, opp in games)


def test_sync_follows_the_deck_list():
    from mtgrl.curriculum import sync

    cur = new_curriculum(["A", "B", "C"], {}, LADDER, CFG)
    sync(cur, ["B", "C", "D"], {}, LADDER, CFG)  # A dropped, D added
    assert [f["deck"] for f in cur["focus"]] == ["B", "C"] and cur["queue"] == ["D"]


def test_review_games_can_rotate_opponents():
    cfg = CurriculumConfig(review_opponents=("Hard", "Easy"))
    cur = new_curriculum(["a", "b", "c", "d"], {}, LADDER, cfg)
    plan = plan_games(cur, ["a", "b", "c", "d"], 40, seed=1, ladder=LADDER, cfg=cfg)
    review = [opp for deck, opp in plan if deck in ("c", "d")]
    assert len(review) == 10 and review.count("Hard") == 5 and review.count("Easy") == 5
