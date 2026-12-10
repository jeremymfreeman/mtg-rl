# Scry: final presentation script

The spoken script for the 15 slides in [Scry-final-slides.pdf](Scry-final-slides.pdf), one section per slide.
Times assume about 155 words a minute and a live demo of 3:15, which comes to 12 minutes.
Text in [brackets] is a cue, not spoken.

## 1. Scry (0:00–0:20)

Hi, I’m Jeremy. My final project is Scry: a neural network that learns to play Magic: The Gathering and tells you, at every move, how likely it thinks it is to win. I’ll play against it live, then show how it was built and what the numbers say.

## 2. Why Magic is hard for a machine (0:20–1:00)

Why is this hard? A chess engine sees the whole board. In Magic you never see the opponent’s hand or the order of either deck. There are thousands of different cards, and each one changes the rules a little. The list of legal moves changes at every decision, from two options to more than three hundred. And the only feedback is whether you won, about seventy decisions later.

Who would use it? A player who wants a practice partner that shows its odds, someone testing a new deck, and game designers: Scry reads what a card does, so it can play cards it never saw in training.

## 3. Play real Magic, and say the odds (1:00–1:25)

Scry plays full games with the real rules, on an open-source engine called phase-rs, with 27 real decks. It only gets what a real player sees: its own hand and the board. At every decision it scores each legal move and gives one number, its chance of winning. Its opponent is the engine’s built-in AI, from Easy to Hard, and Hard can see Scry’s hand.

## 4. Playing against Scry (1:25–4:40, LIVE DEMO)

Before the technical part, here it is working. [Switch to the browser at localhost:5173. Have Play vs AI, Standard, Izzet Spellementals for both seats already chosen, so the game starts in one click.]

This is the engine’s own browser interface. I play one seat. The other seat is Scry: at each of its decisions the browser sends the game to my model, and the move comes back in about a tenth of a second.

[Controls: double-click a card in hand to play it. Resolve (or Space) lets Scry’s spell on the stack happen. “Pass Priority” moves one step, “Pass →” passes to the end of the turn.]

Point at these while playing 4 or 5 turns:
1. The big number is Scry’s chance to win. It moves as the game goes.
2. Under it, every option Scry weighed and the probability it gave each. The green one is what it played.
3. The grey line is what the model from BEFORE reinforcement learning would have played here. Amber means training changed the move, and the counter at the top adds those up.
4. Attack so Scry has to block, and let it attack. It builds an attack one creature at a time: one more, or stop? The engine’s move list only offered nobody, one creature or everyone, so I added that, and after two more nights of training its weakest creature deck went from 22.5 to 52 percent.
5. Turn on Think 3 s for one turn: now it searches hands I might be holding, and the panel shows how many simulated games went through each option.

[If time is short, skip 5. If the panel says the built-in AI took a decision, say so: that is the fallback when the engine refuses a move.]

Honest result: I can beat it. It plays like a decent beginner, on a game it has never seen.

## 5. A decent beginner that taught itself (4:40–5:25)

So what did you just see? A decent beginner that taught itself. It started as a copy of the engine’s Easy AI, and that copy won one game in three against its teacher. After 224 thousand practice games it wins two in three, on exactly the same deals. Because it reads each card’s rules text, it can play cards it never trained on: that doubled its win rate on an unseen deck. Where it fails: a person still beats it, and its odds run high. In one test game it wiped an empty board while saying it was 85 percent to win. Nobody told it any strategy; the only reward is winning or losing.

## 6. Every game is generated, none downloaded (5:25–6:10)

The data. There is no dataset of Magic games to download, so I generated every game, through Python bindings I wrote for the Rust engine. 27 training decks, plus two that are held out. 6,480 cards turned into vectors. 315 thousand decisions copied from the built-in AI for the warm start, and then 16 million decisions from 224 thousand games Scry played itself. At each decision it sees 17 numbers about the game, 26 for each visible card, and the legal actions. A card becomes a vector from an embedding of its rules text plus the engine’s parsed rules. Validation holds out whole games, and everything is seeded, so any game replays exactly.

## 7. One small transformer, two heads (6:10–6:50)

The model is one small transformer with two heads. Every visible card is a token, plus one token for the game. Three transformer layers let the cards look at each other. The policy head scores each legal action from the cards that action points at, with a softmax over only the legal actions, so two options or three hundred both work. The value head turns the game token into the probability of winning. It is 1.75 million parameters and takes about a millisecond per decision. I tested networks eight to twelve times bigger on the same data and they were no better, so the limit is data, not size.

## 8. Copy first, then compete (6:50–7:40)

Training has three stages. First, imitation: random play wins only 7 percent, too rarely for reinforcement learning to start from, so Scry first copies the Easy AI. Second, PPO: each iteration plays 224 to 280 games on 14 CPU workers, and the only reward is plus or minus one at the end. The key fix was the value head. Trained on the final result it just memorized each batch; a TD-lambda target took its Brier score from 0.24 to 0.18, and that is when learning took off. Third, a curriculum: two decks at a time are in focus and climb from Easy to Medium to Hard, while the other games review the rest. Every game is a mirror match, the same deck on both sides, so only the play decides who wins.

## 9. From random moves to beating the AI (7:40–8:25)

How do I know it improved? Magic has a lot of luck, so to compare two models I have them play the same deals from the same seats, and I report a 95 percent interval. A 100-game test on its own swings ten points either way.

The baselines, on one deck against the Easy AI: random legal moves win 7 percent. Monte Carlo search with no learning gets about 50. The imitation model wins 59, and after only 15 iterations of PPO it is at 72. Against Hard, those same iterations took it from 49 to 67 percent. Its win probability ranks positions well but is overconfident, and Platt scaling fixes most of that.

## 10. Every deck improved, on the same deals (8:25–9:15)

This is the main result. Grey is the model before any reinforcement learning; orange is the final model after 979 iterations. Both played the same 200 deals with each deck against the Easy AI. All ten decks improved, and every gain is outside the noise. Red Deck Wins went from 13 percent to 69. Azorius Control, which it never trained on, from 43 to 88. Pooled, it went from winning one game in three to two in three: 33.6 to 65.2 percent, a gain of 31.5 points. One of the smallest gains is Mono-Green Landfall, the other held-out deck, which shares almost no cards with training. So what it learns does transfer, but how much depends on how close the new deck is.

## 11. Thinking ahead without peeking (9:15–9:50)

The biggest single gain came from search, the AlphaZero idea adapted for hidden cards. Scry deals the opponent a random hand they could be holding and plays the future forward. The policy picks which moves to look at, and the value head scores where they lead. It never looks at the real hidden cards. On the same deals that added about nine points, while changing only five to seven percent of the moves. The cost is time: up to two minutes a turn instead of two seconds. That is the Think button from the demo.

## 12. Five things that failed, and why (9:50–10:30)

Several things did not work, and they taught me the most. Pairing random decks against each other taught it nothing, because the result mostly showed which deck was favored; mirror matches fixed that. Training the value head on the final result made it memorize. Training on all the decks at once gave each one about seven games an iteration, too few. The curriculum fixed that, but decks out of focus fade: Izzet dropped nine points. Teaching it the built-in AI’s combat by imitation cost fifteen points on one deck, because by then its own attacks were better than its teacher’s. And a bigger network was no better.

## 13. Four lessons from 979 iterations (10:30–11:00)

What I learned. Measure in pairs: with this much luck, only the same deals for both models showed what was real. The environment is most of the work: bindings, crashes, endless loops and memory took more time than the network. A value you can trust comes first, for PPO and for search. And imitation is a good start and a bad finish: copying got Scry going, and copying later made it worse.

## 14. It is still climbing (11:00–11:45)

With more training and time: it is still climbing. This is the win rate against the Hard AI on every deck not in focus. It started at 31 percent and rose at every stage, to 57 at the end, and it had not flattened when I stopped.

Three next steps. One, learn from its own search: train the fast network on what the slow search finds, as AlphaZero does. That code is built and tested but not yet run. Two, more decks: data is the limit, and 16 of the 27 have not reached 70 percent against Hard. Three, better opponents: self-play and human games, so its odds hold up against people.

## 15. Thanks for watching (11:45–12:00)

To wrap up: 224 thousand games, 979 iterations of PPO and more than 900 CPU-hours on one desktop took Scry from winning one game in three to two in three. The code and README are in the post below. Thanks for watching.
