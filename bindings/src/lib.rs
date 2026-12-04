//! Python bindings for the phase-rs rules engine.
//!
//! The surface is deliberately small: build a two-player game, list the legal actions for whoever has to
//! decide, apply one, let the built-in AI play a seat, copy the game (for search), and read a
//! hidden-information view of the state for one player. Actions and observations cross the boundary as
//! JSON (the engine's own serde shapes); the Python side turns them into features.
//!
//! Every engine call runs on a short-lived worker thread with a 64 MB stack. The engine assumes a deep
//! stack (upstream sets 16 MB) and Python's main thread on Windows only has 1 MB.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use engine::ai_support::legal_actions;
use engine::database::CardDatabase;
use engine::game::deck_loading::{
    load_and_hydrate_decks, resolve_deck_list, DeckList, DeckPayload, PlayerDeckList,
};
use engine::game::engine::{apply_interaction, start_game, verified_ai_stack_pass_player};
use engine::game::replay::ReplayPlayer;
use engine::game::turn_control::authorized_submitter_for_player;
use engine::game::visibility::filter_state_for_viewer;
use engine::types::actions::GameAction;
use engine::types::card_type::CoreType;
use engine::types::format::FormatConfig;
use engine::game::combat::refresh_combat_declaration_waiting_for;
use engine::game::{
    install_card_db, rehydrate_game_from_card_db_with_finalization, CardDbRehydrationFinalization,
};
use engine::types::game_state::{
    GameState, PersistedGameState, PersistedRestoreFinalization, WaitingFor,
};
use engine::types::identifiers::ObjectId;
use engine::types::match_config::MatchConfig;
use engine::types::player::PlayerId;
use engine::types::replay::{ReplayHeader, ReplayLog};
use engine::types::zones::Zone;
use phase_ai::auto_play::{run_ai_actions_bounded, AiActionsStop};
use phase_ai::config::{
    create_config_for_players, AiConfig, AiDifficulty, Platform, ACCEPTED_DIFFICULTY_LABELS,
};
use phase_ai::determinize::determinize_opponents;
use phase_ai::duel_suite::all_matchups;
use phase_ai::duel_suite::run::resolve_matchup;
use phase_ai::session::AiSession;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

const ENGINE_STACK_BYTES: usize = 64 * 1024 * 1024;

/// Run `f` on a worker thread with a big stack and wait for it. Panics become Python RuntimeErrors.
fn big_stack<T: Send>(f: impl FnOnce() -> T + Send) -> PyResult<T> {
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .stack_size(ENGINE_STACK_BYTES)
            .spawn_scoped(scope, f)
            .map_err(|e| PyRuntimeError::new_err(format!("could not spawn engine thread: {e}")))?;
        handle.join().map_err(|panic| {
            let msg = panic
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "unknown panic".to_string());
            PyRuntimeError::new_err(format!("engine panicked: {msg}"))
        })
    })
}

fn parse_difficulty(label: &str) -> PyResult<AiDifficulty> {
    let label = label.trim();
    if ACCEPTED_DIFFICULTY_LABELS
        .iter()
        .any(|accepted| accepted.eq_ignore_ascii_case(label))
    {
        Ok(AiDifficulty::from_label(label))
    } else {
        Err(PyValueError::new_err(format!(
            "difficulty must be one of {}, got '{label}'",
            ACCEPTED_DIFFICULTY_LABELS.join(", ")
        )))
    }
}

fn to_json<T: serde::Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Per-object feature count in `Game.encode` (keep in sync with `mtgrl/features.py`).
const OBJECT_FEATURES: usize = 25;

type Encoded = (Vec<f32>, String, Vec<u64>, Vec<String>, Vec<Vec<f32>>);

/// What `viewer` can see (public zones + own hand), as numbers: (globals, phase, object ids, card names,
/// per-object features). Both libraries and the opponent's hand are left out; their sizes are in `globals`.
fn encode_state(state: &GameState, viewer: PlayerId) -> Encoded {
    let me = viewer;
    let opp = state.players.iter().map(|p| p.id).find(|&id| id != me).unwrap_or(me);
    let player = |id: PlayerId| state.players.iter().find(|p| p.id == id);
    let (mp, op) = (player(me), player(opp));
    let per = |f: &dyn Fn(&engine::types::player::Player) -> f32, scale: f32| {
        [mp.map_or(0.0, f) / scale, op.map_or(0.0, f) / scale]
    };
    let exiled = |owner: PlayerId| {
        state.objects.values().filter(|o| o.zone == Zone::Exile && o.owner == owner).count() as f32 / 10.0
    };
    let mut globals = Vec::with_capacity(17);
    globals.extend(per(&|p| p.life as f32, 20.0));
    globals.extend(per(&|p| p.hand.len() as f32, 7.0));
    globals.extend(per(&|p| p.library.len() as f32, 40.0));
    globals.extend(per(&|p| p.graveyard.len() as f32, 10.0));
    globals.extend([exiled(me), exiled(opp)]);
    globals.extend(per(&|p| p.poison_counters as f32, 10.0));
    globals.extend([
        state.turn_number as f32 / 20.0,
        (state.active_player == me) as u8 as f32,
        (state.priority_player == me) as u8 as f32,
        mp.map_or(0.0, |p| p.lands_played_this_turn as f32),
        state.stack.len() as f32 / 5.0,
    ]);

    let attacking: HashSet<_> =
        state.combat.iter().flat_map(|c| c.attackers.iter().map(|a| a.object_id)).collect();
    let blocking: HashSet<_> =
        state.combat.iter().flat_map(|c| c.blocker_to_attacker.keys().copied()).collect();

    let mut objects: Vec<_> = state
        .objects
        .values()
        .filter(|o| match o.zone {
            Zone::Battlefield | Zone::Graveyard | Zone::Stack | Zone::Exile => true,
            Zone::Hand => o.owner == me,
            Zone::Library | Zone::Command => false,
        })
        .collect();
    objects.sort_by_key(|o| o.id.0);

    let (mut ids, mut names, mut feats) = (Vec::new(), Vec::new(), Vec::new());
    for o in objects {
        let hidden = o.face_down && o.controller != me;
        let flag = |b: bool| b as u8 as f32;
        let has = |t: CoreType| flag(o.card_types.core_types.contains(&t));
        let mut f = vec![0.0f32; OBJECT_FEATURES];
        f[match o.zone {
            Zone::Hand => 0,
            Zone::Battlefield => 1,
            Zone::Graveyard => 2,
            Zone::Stack => 3,
            _ => 4,
        }] = 1.0;
        f[5] = flag(o.controller == me);
        f[6] = flag(o.tapped);
        if !hidden {
            f[7] = o.power.unwrap_or(0) as f32 / 5.0;
            f[8] = o.toughness.unwrap_or(0) as f32 / 5.0;
            f[9] = flag(o.power.is_some());
            f[12] = o.loyalty.unwrap_or(0) as f32 / 5.0;
            f[13] = has(CoreType::Creature);
            f[14] = has(CoreType::Land);
            f[15] = has(CoreType::Artifact);
            f[16] = has(CoreType::Enchantment);
            f[17] = (has(CoreType::Instant) + has(CoreType::Sorcery)).min(1.0);
            f[18] = has(CoreType::Planeswalker);
            f[19] = o.mana_cost.mana_value() as f32 / 5.0;
        }
        f[10] = o.damage_marked as f32 / 5.0;
        f[11] = o.counters.values().sum::<u32>() as f32 / 5.0;
        f[20] = flag(o.summoning_sick);
        f[21] = flag(attacking.contains(&o.id));
        f[22] = flag(blocking.contains(&o.id));
        f[23] = flag(o.attached_to.is_some());
        f[24] = flag(o.owner == me);
        ids.push(o.id.0);
        names.push(if hidden { "Face Down".to_string() } else { o.name.clone() });
        feats.push(f);
    }
    (globals, format!("{:?}", state.phase), ids, names, feats)
}

/// Shuffle the cards in `player`'s library whose identity `player` doesn't know among their own positions
/// (CR 401.2: library order is hidden from its owner too). Known cards (revealed, looked at) stay put.
fn shuffle_unknown_library(state: &mut GameState, player: PlayerId, rng: &mut ChaCha20Rng) {
    use rand::seq::SliceRandom;
    let library = &state.players[player.0 as usize].library;
    let known = |id: &ObjectId| {
        state.revealed_cards.contains(id)
            || state.public_revealed_cards.contains(id)
            || (state.private_look_player == Some(player) && state.private_look_ids.contains(id))
            || state.viewer_knows_card_identity(player, *id)
    };
    let slots: Vec<usize> = (0..library.len()).filter(|&i| !known(&library[i])).collect();
    let mut cards: Vec<ObjectId> = slots.iter().map(|&i| library[i]).collect();
    cards.shuffle(rng);
    let library = &mut state.players[player.0 as usize].library;
    for (i, id) in slots.into_iter().zip(cards) {
        library[i] = id;
    }
}

/// Uniformly random legal actions (all seats) until the game ends or `max_actions` are taken.
fn random_playout(state: &mut GameState, rng: &mut StdRng, max_actions: usize) {
    for _ in 0..max_actions {
        if matches!(state.waiting_for, WaitingFor::GameOver { .. }) {
            return;
        }
        let Some(&owner) = state.waiting_for.acting_players().first() else { return };
        let actor = authorized_submitter_for_player(state, owner);
        let mut actions = legal_actions(state);
        loop {
            if actions.is_empty() {
                return; // nothing the engine accepts: stalled
            }
            let action = actions.swap_remove(rng.random_range(0..actions.len()));
            if apply_interaction(state, actor, owner, action).is_ok() {
                break;
            }
        }
    }
}

/// The card database (`card-data.json`). Loading takes a few seconds; share one across games.
#[pyclass(frozen)]
struct CardDb {
    db: Arc<CardDatabase>,
}

#[pymethods]
impl CardDb {
    /// `path` is either `card-data.json` itself or the directory holding it (engine/phase/client/public).
    #[new]
    fn new(path: PathBuf) -> PyResult<Self> {
        let file = if path.is_dir() { path.join("card-data.json") } else { path };
        let db = big_stack(|| CardDatabase::from_export(&file).map_err(|e| e.to_string()))?
            .map_err(|e| PyValueError::new_err(format!("failed to load card database: {e}")))?;
        Ok(Self { db: Arc::new(db) })
    }

    /// Whether the engine knows a card with this exact name.
    fn has_card(&self, name: &str) -> bool {
        self.db.get_face_by_name(name).is_some()
    }
}

/// Registered deck matchups from phase-rs's duel suite, as (id, p0 label, p1 label).
#[pyfunction]
fn matchups() -> Vec<(String, String, String)> {
    all_matchups()
        .iter()
        .map(|m| (m.id.to_string(), m.p0_label.to_string(), m.p1_label.to_string()))
        .collect()
}

/// One two-player game. Players are seats 0 and 1.
#[pyclass]
struct Game {
    state: GameState,
    session: Arc<AiSession>,
    ai_rng: StdRng,
    seed: u64,
    ai_configs: BTreeMap<AiDifficulty, AiConfig>,
    /// Legal actions for the current decision, filled by `legal_actions` and cleared by any change.
    cached_actions: Option<Vec<GameAction>>,
    /// The decklists (`from_decklists` games only), for replay headers.
    decks: Option<Arc<DeckList>>,
    /// phase-rs replay recording, after `record_replay`. Copies don't record.
    replay: Option<ReplayLog>,
}

/// Record one action taken by `run_ai`, classified the way phase-ai's AI loop applied it (an AI pass with
/// a spell on the stack goes through a separate engine entry point, and replays must use it too).
fn record_ai_action(log: &mut ReplayLog, before: &GameState, ai_players: &HashSet<PlayerId>, action: &GameAction) {
    let decision = before.waiting_for.acting_players().into_iter().find_map(|owner| {
        let actor = authorized_submitter_for_player(before, owner);
        ai_players.contains(&actor).then_some((owner, actor))
    });
    let Some((owner, actor)) = decision else { return };
    if verified_ai_stack_pass_player(before, action).is_some() {
        log.push_verified_ai_priority_pass(actor, owner);
    } else {
        log.push_action(actor, action.clone());
    }
}

impl Game {
    fn start(db: &CardDatabase, payload: &DeckPayload, seed: u64, decks: Option<DeckList>) -> PyResult<Self> {
        let (state, session) = big_stack(|| {
            let mut state = GameState::new_two_player(seed);
            load_and_hydrate_decks(&mut state, payload, Some(db));
            start_game(&mut state);
            let session = AiSession::arc_from_game(&state);
            (state, session)
        })?;
        Ok(Self {
            state,
            session,
            ai_rng: StdRng::seed_from_u64(seed),
            seed,
            ai_configs: BTreeMap::new(),
            cached_actions: None,
            decks: decks.map(Arc::new),
            replay: None,
        })
    }

    /// (decision owner, player who submits for them) for the pending decision, if anyone must act.
    fn decision(&self) -> Option<(PlayerId, PlayerId)> {
        let owner = *self.state.waiting_for.acting_players().first()?;
        Some((owner, authorized_submitter_for_player(&self.state, owner)))
    }

    fn ai_config(&mut self, difficulty: AiDifficulty) -> AiConfig {
        let seed = self.seed;
        self.ai_configs
            .entry(difficulty)
            .or_insert_with(|| {
                // Measurement mode bounds search by node count, not wall clock, so runs are reproducible.
                create_config_for_players(difficulty, Platform::Native, 2).into_measurement(seed)
            })
            .clone()
    }

    fn apply_action(&mut self, action: GameAction) -> PyResult<()> {
        let (owner, actor) = self
            .decision()
            .ok_or_else(|| PyRuntimeError::new_err("no player has a pending decision"))?;
        let recorded = self.replay.is_some().then(|| action.clone());
        let state = &mut self.state;
        big_stack(|| apply_interaction(state, actor, owner, action).map(|_| ()))?
            .map_err(|e| PyValueError::new_err(format!("illegal action: {e}")))?;
        self.cached_actions = None;
        if let (Some(log), Some(action)) = (&mut self.replay, recorded) {
            log.push_action(actor, action);
        }
        Ok(())
    }
}

#[pymethods]
impl Game {
    /// A game between two of phase-rs's registered test decks (see `matchups()`).
    #[staticmethod]
    #[pyo3(signature = (db, matchup = "red-vs-green", seed = 0))]
    fn from_matchup(db: &CardDb, matchup: &str, seed: u64) -> PyResult<Self> {
        let spec = all_matchups()
            .iter()
            .find(|m| m.id == matchup)
            .ok_or_else(|| PyValueError::new_err(format!("unknown matchup '{matchup}'")))?;
        let (payload, _, _) = resolve_matchup(&db.db, spec).map_err(PyValueError::new_err)?;
        Self::start(&db.db, &payload, seed, None)
    }

    /// A game between two main decks given as lists of card names (one entry per copy).
    /// Names the engine doesn't know are dropped; check with `CardDb.has_card` first.
    #[staticmethod]
    #[pyo3(signature = (db, deck0, deck1, seed = 0))]
    fn from_decklists(db: &CardDb, deck0: Vec<String>, deck1: Vec<String>, seed: u64) -> PyResult<Self> {
        let list = DeckList {
            player: PlayerDeckList { main_deck: deck0, ..Default::default() },
            opponent: PlayerDeckList { main_deck: deck1, ..Default::default() },
            ..Default::default()
        };
        let payload = resolve_deck_list(&db.db, &list);
        Self::start(&db.db, &payload, seed, Some(list))
    }

    /// A game restored from a state exported by phase-rs's browser client (`export_game_state_json`, what the
    /// client keeps for undo and resume), so an agent here can decide for a seat in a game the browser is
    /// running. Follows the client's own restore path: decode, reapply the printed cards from the database,
    /// then the engine's restore finalization. The copy has the full hidden state, like any `Game`.
    #[staticmethod]
    #[pyo3(signature = (db, state_json, seed = 0))]
    fn from_state_json(db: &CardDb, state_json: &str, seed: u64) -> PyResult<Self> {
        let card_db = db.db.clone();
        let (state, session) = big_stack(move || -> Result<(GameState, Arc<AiSession>), String> {
            let persisted: PersistedGameState =
                serde_json::from_str(state_json).map_err(|e| format!("bad state JSON: {e}"))?;
            let state = persisted
                .prepare_for_restore(PersistedRestoreFinalization::DeferUntilRehydrated)
                .map_err(|e| format!("state can't be restored: {e}"))?
                .finalize_after_rehydration(|state| {
                    rehydrate_game_from_card_db_with_finalization(
                        state,
                        &card_db,
                        CardDbRehydrationFinalization::Defer,
                    );
                    install_card_db(state, card_db.clone());
                    refresh_combat_declaration_waiting_for(state);
                    state.rehydrate_rng();
                    Ok(())
                })
                .map_err(|e| format!("state can't be restored: {e}"))?;
            let session = AiSession::arc_from_game(&state);
            Ok((state, session))
        })?
        .map_err(PyValueError::new_err)?;
        Ok(Self {
            state,
            session,
            ai_rng: StdRng::seed_from_u64(seed),
            seed,
            ai_configs: BTreeMap::new(),
            cached_actions: None,
            decks: None,
            replay: None,
        })
    }

    /// Seat that must submit the next decision, or None once the game is over.
    fn acting_player(&self) -> Option<u8> {
        self.decision().map(|(_, actor)| actor.0)
    }

    /// Kind of decision pending, e.g. "Priority", "MulliganDecision", "TargetSelection", "GameOver".
    fn waiting_for(&self) -> &'static str {
        self.state.waiting_for.variant_name()
    }

    fn is_terminal(&self) -> bool {
        matches!(self.state.waiting_for, WaitingFor::GameOver { .. })
    }

    /// Winning seat, or None if the game isn't over or was a draw.
    fn winner(&self) -> Option<u8> {
        match &self.state.waiting_for {
            WaitingFor::GameOver { winner } => winner.map(|p| p.0),
            _ => None,
        }
    }

    fn turn(&self) -> u32 {
        self.state.turn_number
    }

    /// Legal actions for the pending decision, as JSON strings in the engine's `GameAction` format.
    /// Mana-tapping actions are not listed; the engine pays costs automatically.
    fn legal_actions(&mut self) -> PyResult<Vec<String>> {
        if self.cached_actions.is_none() {
            let state = &self.state;
            let mut actions = big_stack(|| legal_actions(state))?;
            // Simultaneous decisions (mulligans) list each pending player's identical options; keep one.
            let mut seen = Vec::with_capacity(actions.len());
            actions.retain(|a| if seen.contains(a) { false } else { seen.push(a.clone()); true });
            self.cached_actions = Some(actions);
        }
        self.cached_actions.as_ref().unwrap().iter().map(to_json).collect()
    }

    fn num_legal_actions(&mut self) -> PyResult<usize> {
        if self.cached_actions.is_none() {
            self.legal_actions()?;
        }
        Ok(self.cached_actions.as_ref().map_or(0, Vec::len))
    }

    /// Apply the i-th action from `legal_actions()` for the acting player.
    fn apply(&mut self, index: usize) -> PyResult<()> {
        if self.cached_actions.is_none() {
            self.legal_actions()?;
        }
        let actions = self.cached_actions.as_ref().unwrap();
        let action = actions.get(index).cloned().ok_or_else(|| {
            PyValueError::new_err(format!("action index {index} out of range ({} legal)", actions.len()))
        })?;
        self.apply_action(action)
    }

    /// Apply an action given as JSON (the `GameAction` format).
    fn apply_json(&mut self, action: &str) -> PyResult<()> {
        let action: GameAction =
            serde_json::from_str(action).map_err(|e| PyValueError::new_err(format!("bad action JSON: {e}")))?;
        self.apply_action(action)
    }

    /// Let phase-rs's AI make decisions for `seats` until someone else must act or the game ends.
    /// Returns the actions it took (JSON). `max_actions` guards against stalls.
    #[pyo3(signature = (seats, difficulty = "Medium", max_actions = 1000))]
    fn run_ai(&mut self, seats: Vec<u8>, difficulty: &str, max_actions: usize) -> PyResult<Vec<String>> {
        let difficulty = parse_difficulty(difficulty)?;
        let config = self.ai_config(difficulty);
        let ai_players: HashSet<PlayerId> = seats.iter().map(|&s| PlayerId(s)).collect();
        let ai_configs: HashMap<PlayerId, AiConfig> =
            ai_players.iter().map(|&p| (p, config.clone())).collect();
        let before = self.replay.is_some().then(|| self.state.clone());
        let players = ai_players.clone();
        let record = before.is_some();
        let (state, rng, session) = (&mut self.state, &mut self.ai_rng, &self.session);
        let (taken, stop) = big_stack(move || {
            let mut taken = Vec::new();
            loop {
                let remaining = max_actions - taken.len();
                if remaining == 0 {
                    return (taken, None);
                }
                let run = run_ai_actions_bounded(state, &ai_players, &ai_configs, rng, session, remaining);
                taken.extend(run.results.into_iter().map(|r| (r.action, record.then_some(r.state))));
                match run.stop {
                    AiActionsStop::NoEligibleAiActor => return (taken, None),
                    AiActionsStop::ActionBudgetReached { .. } | AiActionsStop::ActionSafetyCapReached { .. } => {}
                    other => return (taken, Some(format!("{other:?}"))),
                }
            }
        })?;
        self.cached_actions = None;
        if let (Some(log), Some(mut prev)) = (&mut self.replay, before) {
            for (action, after) in &taken {
                record_ai_action(log, &prev, &players, action);
                prev = after.clone().expect("states are kept while recording");
            }
        }
        if let Some(reason) = stop {
            return Err(PyRuntimeError::new_err(format!("AI stopped: {reason}")));
        }
        taken.iter().map(|(action, _)| to_json(action)).collect()
    }

    /// The built-in AI's choice for the pending decision (JSON), without applying it.
    #[pyo3(signature = (difficulty = "Medium"))]
    fn ai_suggest(&mut self, difficulty: &str) -> PyResult<Option<String>> {
        let difficulty = parse_difficulty(difficulty)?;
        let config = self.ai_config(difficulty);
        let Some((owner, _)) = self.decision() else { return Ok(None) };
        let (state, rng, session) = (&self.state, &mut self.ai_rng, &self.session);
        let action = big_stack(move || {
            phase_ai::search::choose_action_with_session(state, owner, &config, rng, session)
        })?;
        action.as_ref().map(to_json).transpose()
    }

    /// Independent copy of the game (for search / rollouts). The copy has the full hidden state.
    fn copy(&self) -> Self {
        Self {
            state: self.state.clone(),
            session: self.session.clone(),
            ai_rng: self.ai_rng.clone(),
            seed: self.seed,
            ai_configs: self.ai_configs.clone(),
            cached_actions: self.cached_actions.clone(),
            decks: self.decks.clone(),
            replay: None,
        }
    }

    /// Compact encoding of what `player` can see: (globals, phase, object ids, card names, object features).
    /// Much cheaper than `observation_json`. Layout documented in `mtgrl/features.py`.
    fn encode(&self, player: u8) -> Encoded {
        encode_state(&self.state, PlayerId(player))
    }

    /// Card names for object ids that the pending decision offers to the acting player (e.g. library cards
    /// in a search), which `encode` leaves out. Ids not referenced by a current legal action return None,
    /// so this can't be used to peek at hidden cards.
    fn offered_names(&mut self, ids: Vec<u64>) -> PyResult<Vec<Option<String>>> {
        if self.cached_actions.is_none() {
            self.legal_actions()?;
        }
        let offered = to_json(self.cached_actions.as_ref().unwrap())?;
        Ok(ids
            .into_iter()
            .map(|id| {
                let referenced = offered.contains(&format!("{id},"))
                    || offered.contains(&format!("{id}]"))
                    || offered.contains(&format!(":{id}}}"));
                let obj = self.state.objects.get(&engine::types::identifiers::ObjectId(id));
                obj.filter(|_| referenced).map(|o| o.name.clone())
            })
            .collect())
    }

    /// A copy in which the opponent's unknown hidden cards (hand + library) are resampled from their decklist,
    /// keeping revealed cards and zone sizes (phase-ai's determinization). Search on these, not on `copy()`.
    fn determinize(&self, player: u8, seed: u64) -> PyResult<Self> {
        let state = &self.state;
        let sampled = big_stack(move || {
            determinize_opponents(state, PlayerId(player), &mut ChaCha20Rng::seed_from_u64(seed))
        })?;
        let mut copy = self.copy();
        copy.state = sampled;
        copy.cached_actions = None;
        Ok(copy)
    }

    /// A world for search from `player`'s point of view: `determinize`, plus the order of `player`'s own
    /// library is reshuffled (cards `player` knows, e.g. scried to the top, keep their places) and the
    /// engine's random stream is reseeded. Without these, search would foresee the real draws, shuffles and
    /// coin flips.
    fn search_world(&self, player: u8, seed: u64) -> PyResult<Self> {
        let state = &self.state;
        let sampled = big_stack(move || {
            let mut rng = ChaCha20Rng::seed_from_u64(seed);
            let mut sim = determinize_opponents(state, PlayerId(player), &mut rng);
            shuffle_unknown_library(&mut sim, PlayerId(player), &mut rng);
            sim.rng_seed = rng.random();
            sim.rng_word_pos = 0;
            sim.rehydrate_rng();
            sim
        })?;
        // Built field by field: `copy()` would clone the whole real state only to replace it.
        Ok(Self {
            state: sampled,
            session: self.session.clone(),
            ai_rng: StdRng::seed_from_u64(seed ^ 0x5eed),
            seed: self.seed,
            ai_configs: self.ai_configs.clone(),
            cached_actions: None,
            decks: self.decks.clone(),
            replay: None,
        })
    }

    /// Play uniformly random legal actions in place, for every seat, until the game ends. Returns the winner.
    #[pyo3(signature = (seed, max_actions = 20000))]
    fn random_playout(&mut self, seed: u64, max_actions: usize) -> PyResult<Option<u8>> {
        let state = &mut self.state;
        big_stack(move || random_playout(state, &mut StdRng::seed_from_u64(seed), max_actions))?;
        self.cached_actions = None;
        Ok(self.winner())
    }

    /// Reseed the AI's random choices (e.g. for different rollouts from the same copy).
    fn reseed_ai(&mut self, seed: u64) {
        self.ai_rng = StdRng::seed_from_u64(seed);
    }

    /// What `player` can see (opponent's hand and both libraries hidden), as JSON.
    fn observation_json(&self, player: u8) -> PyResult<String> {
        let state = &self.state;
        let view = big_stack(|| filter_state_for_viewer(state, PlayerId(player)))?;
        to_json(&view)
    }

    /// Full game state including hidden information, as JSON. For debugging, not for agents.
    fn state_json(&self) -> PyResult<String> {
        to_json(&self.state)
    }

    /// Start recording a phase-rs replay (watch it in the browser UI's /replay page). Call it before the
    /// first action. Only `from_decklists` games can be recorded (the replay header needs the decklists).
    fn record_replay(&mut self) -> PyResult<()> {
        let decks = self
            .decks
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("only from_decklists games can be recorded"))?;
        self.replay = Some(ReplayLog::new(ReplayHeader {
            format_config: FormatConfig::standard(),
            match_config: MatchConfig::default(),
            player_count: 2,
            first_player: None,
            seed: self.seed,
            deck_data: Some((**decks).clone()),
        }));
        Ok(())
    }

    /// Actions recorded so far (0 when not recording).
    fn replay_len(&self) -> usize {
        self.replay.as_ref().map_or(0, |log| log.actions.len())
    }

    /// The recording as phase-rs `ReplayLog` JSON, or None when not recording.
    fn replay_json(&self) -> PyResult<Option<String>> {
        self.replay.as_ref().map(to_json).transpose()
    }

    /// Rebuild the recorded game the way the replay viewer does and return its final state as JSON, to
    /// check that the recording reproduces this game.
    fn replayed_state_json(&self, db: &CardDb) -> PyResult<String> {
        let log = self.replay.clone().ok_or_else(|| PyValueError::new_err("not recording"))?;
        let db = db.db.clone();
        let rebuilt = big_stack(move || {
            let mut player = ReplayPlayer::load(log, Some(&db)).map_err(|e| e.to_string())?;
            let end = player.len();
            player.seek(end).cloned().map_err(|e| e.to_string())
        })?
        .map_err(|e| PyValueError::new_err(format!("replay failed: {e}")))?;
        to_json(&rebuilt)
    }
}

#[pymodule]
fn mtgrl_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CardDb>()?;
    m.add_class::<Game>()?;
    m.add_function(wrap_pyfunction!(matchups, m)?)?;
    Ok(())
}
