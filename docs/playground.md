# Playground: rules, policies and evidence

## Running it

Open `site/index.html` offline. From source, `python -m playground.browser.export --out site` rebuilds the same single file using versioned CSS, JavaScript and numeric assets. A static host should publish only `site/`. The optional Python server in `playground/server.py` is an earlier original-rules research interface, not the current browser application. It requires its own locally generated checkpoint to demonstrate PPO (probability-only mode needs core dependencies).

## Rules and policies

- Classic: the two-player, five-six-sided-dice reset-face bidding variant consistent with the tested OpenSpiel adapter (highest face in its numeric representation maps to displayed 1; 1 is wild except when bidding 1).
- Hong Kong style: the original `env.py` rules, including wild/exact modes, minimum opening count 3 and half/double switching. Regional terms denote rule families, not one universal rulebook. The 200-action cap reports unfinished rounds.
- The probability policy evaluates a binomial tail using the acting player's visible hand and independent unseen dice. It uses fixed thresholds. The tuned policy changes three parameters via bounded grid search.
- Learned PPO: a real, masked actor exported from the imitation-initialized 16,384-step checkpoint. Classic uses the legal-action intersection with the Hong Kong actor; it is not trained on Classic. Inference chooses the highest-probability legal action.
- The browser excludes the earlier experimental one-die CFR table. The optional Python Classic/CFR research adapter remains available.

The dataset of dice and game state is generated in the browser; opposite hands and traces are not shown until a round settles. Because the client computes all state, the browser is not an anti-cheat security boundary. Only the most recent replay is kept in memory; export JSON to retain it.

The replay is actor-specific: it displays only that actor's hand and the bid previously faced until the user chooses to show the outcome. Dice-only estimates ignore inferences from bid history. PPO probabilities are action-selection probabilities, not win confidence or generated reasoning.

## Evaluation

The versioned [browser assets](../playground/browser/assets.json) include exact numeric policy parameters, source checkpoint SHA-256, counts/seeds, fitted parameters and five-dice evaluation data. The values displayed in Agent Gallery are direct projections of these data, not live win-rate predictions.

Classic: 400 paired-deal and seat-swapped rounds per matchup. Hong Kong: 400 attempted rounds per matchup, separate held-out sets for rule tuning and PPO comparison. Counts are retained for wins, losses and unfinished games. An unfinished round counts in the denominator, not as a win. Models have limited training seeds and no human-subject evaluation. The displayed PPO does substantially worse than tuned probability rules on the available matchups.

The original policy evaluation used an imitation warm start (16,000 actual probability-teacher decisions, 12 supervised epochs), followed by 16,384 CPU PPO steps, without reward shaping. Rollout cap: 100 learner decisions. Earlier cold PPO used 32,768 steps. Original rule comparisons used independent test seeds. See the exported evidence for exact seed and protocol metadata.

## Reproduction

The static browser source requires no Python ML stack. For an optional locally trained Python policy, install `requirements-rl.txt` (see the CPU instructions in [experiments.md](experiments.md)); add `requirements-classic.txt` for OpenSpiel checks.

```sh
python -m playground.train --out runs/playground-m1 --steps 32768 --games 200
python -m playground.train --out runs/playground-m1-warm --steps 16384 --games 200 --imitation
python -m playground.compare --checkpoint "PPO (32,768 steps)" runs/playground-m1/ppo-32768.zip \
  --checkpoint "PPO (16,384 + imitation)" runs/playground-m1-warm/ppo-16384.zip \
  --out runs/playground-m1/heldout.json --games 400
python -m playground.tune_rule --out runs/playground-m1/rule-fit.json
```

These commands reproduce the training approach, not a promise of byte-identical weights across platforms. The original trusted Python checkpoint, raw run directories and continuation files are not distributed. The browser actor parameters and evidence are sufficient for exact current browser inference.

For optional reference parity, supply a trusted Python checkpoint matching the export's SHA-256:

```sh
python -m playground.browser.verify_browser --assets playground/browser/assets.json --checkpoint /path/to/trusted/ppo-16384.zip
```

The main browser verification is independent of Python ML packages:

```sh
node playground/browser/verify_bid_selection.cjs
node playground/browser/verify_hand_hint.cjs
node playground/browser/verify_gallery.cjs playground/browser/assets.json
node playground/browser/verify_replay_view.cjs playground/browser/assets.json
node playground/browser/verify_release.cjs playground/browser/assets.json
```

References: [OpenSpiel](https://github.com/google-deepmind/open_spiel) for the Classic adapter; [RNK Gaming rules](https://rnkgaming.com/wp-content/uploads/2021/03/Liars-Dice-Rules.pdf) and the [Fong Fo competition announcement](https://www.heichimagazine.org/zh/articles/839/fong-fo-competition-announcement) for related rule families. They are not exact specifications of every local variant.
