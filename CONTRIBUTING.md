# Contributing

Thanks for the interest. This repo is small; PRs welcome for bugfixes,
docs, and additional Hermes/PG integrations.

## Dev setup

```bash
git clone https://github.com/elhenro/hermes-pg.git
cd hermes-pg
pip install -e ".[dev]"
pip install -r hermes-pg-memory/requirements.txt
cp infra/.env.example infra/.env
./infra/up.sh
```

## Running tests

```bash
python tests/test_integration.py
```

Requires PG and Ollama running locally. CI mirrors this via a PG service
container; see `.github/workflows/test.yml`.

## PR checklist

- [ ] Integration tests pass against a fresh DB
- [ ] Schema changes mirrored in both `infra/init.sql` and
      `hermes-pg-memory/schema.py` (`DDL_STATEMENTS`)
- [ ] README + `hermes-pg-memory/README.md` updated for new tools / config
- [ ] `CHANGELOG.md` entry added under a new version heading
- [ ] No personal paths, secrets, or `.env` files committed

## Style

- Files <200 lines, modular
- Self-explanatory code; comment only non-obvious decisions
- Existing patterns over new abstractions

## Reporting issues

https://github.com/elhenro/hermes-pg/issues — include PG/Ollama versions,
Docker setup, and the failing command/stack trace.
