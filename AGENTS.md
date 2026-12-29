# Liar-Dice

Read [README.md](README.md), [playground guide](docs/playground.md) and [experiment guide](docs/experiments.md) first.

- `env.py` is the game-rule authority. Preserve wild/exact mode, private hands, public history, challenge resolution and terminal rewards. The half/double mode transition can form legal cycles; bounded evaluators must distinguish unfinished from wins/losses.
- The raw AEC environment uses rich dictionary observations and `Guess` / `Challenge` objects. Convert legal discrete IDs via `action_to_object`; PPO uses its own player-specific mapping and Gymnasium wrappers. Do not silently change action IDs or feature dimensions (checkpoint compatibility).
- Keep rule policies, training, and checkpoint evaluation distinct. Compare raw game outcomes, not shaped training returns; preserve seed, seats, opponent, budget and unfinished counts when reporting results.
- Core: `python -m pip install -r requirements.txt`; `python -m unittest discover -s tests -v`; `python offline_eval.py --games 200 --seed 42`. Optional training setup and short-run recipes are in the experiment guide.
- Do not commit raw model checkpoints, run directories, credentials or API output. The already exported numeric browser actor is the intentional, separately reviewed release asset. Rebuild it with documented provenance, not arbitrary replacement weights. External model calls are opt-in. Use only trusted checkpoints; do not infer a license from repository visibility.

- Browser build: `python -m playground.browser.export --out site`; no extra dependencies. Keep both five-dice rule variants, source/derived HTML, real gallery data and replay perspective consistent. Run the browser checks listed in the playground guide.
