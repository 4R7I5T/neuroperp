# NEUROPERP — wetware-in-the-loop perpetuals

Biological neurons on a microelectrode array (MEA) steer a Solana **SOL‑PERP** position on
[Phoenix](https://docs.phoenix.trade/api), and the winning electrode cluster is rewarded with
a gentle stimulation pulse. Read → decide → order → stim, in a closed loop.

Two safety rails, both **on by default**:

- **Culture = simulator** — uses the `cl-sdk` Poisson simulator; no hardware needed.
- **Execution = paper** — fills are simulated against the *real* Phoenix mark price; nothing
  is signed or sent on‑chain.

## The loop

```
READ    cl.open() → neurons.read()            spikes from LONG vs SHORT clusters
DECIDE  net = (long_hz − short_hz)/(…)         conviction in [−1, 1]
MARK    GET /v1/market/SOL/mark-price          current perp price
ORDER   POST /v1/ix/place-isolated-market-order   build the Solana instructions
SETTLE  mark-to-market PnL, liquidation check
STIM    neurons.stim(ChannelSet, StimDesign)  reward the winning cluster
```

## Pieces

- **`neuroperp.py`** — the reference closed loop (CLI). Paper + simulator by default.
- **`neuroperp_bridge.py`** — runs the loop on a real MEA device: reads live spikes via the
  `cl` API, trades SOL‑PERP (paper), delivers reward stim, and streams full telemetry over a
  localhost WebSocket.
- **`neuroperp_hud.html`** — a live HUD. Connects to the bridge WebSocket and renders real
  spikes on the electrode grid, conviction, the SOL price chart, position / PnL / liquidation,
  and stim events. Falls back to a self‑contained simulation if there's no feed, so it looks
  alive standalone.
- **`neuroperp_demo.html`** — a fully in‑browser demo; everything is simulated locally.

## Quick start (paper + simulator — runs anywhere)

```bash
pip install -r requirements.txt
python neuroperp.py --steps 60 --interval 1 --max-leverage 3
```

Paper mode reads the real Phoenix mark price when reachable and simulates fills. If the `cl`
package isn't installed it falls back to an internal Poisson stub, so it runs anywhere.

## Live HUD off a real culture

On a device where the on‑device `cl` API is available:

```bash
python neuroperp_bridge.py                 # serves ws://127.0.0.1:8765, reads real neurons
python -m http.server 8799                 # serve this folder
# open http://127.0.0.1:8799/neuroperp_hud.html?ws=ws://127.0.0.1:8765
```

Useful flags: `--simulator` (force the sim), `--no-stim`, `--stim-uA 0.25`, `--max-leverage`,
`--bin-ms`. Stimulation is charge‑balanced biphasic, **|I| ≤ 0.25 µA** by default, delivered to
a handful of the winning cluster's channels at most a few times per second.

## Going live (real money — gated, off by default)

`neuroperp_bridge.py` implements the on‑chain hooks and keeps them behind explicit flags:
`--live` **and** `--authority <trader_pubkey>` **and** `--wallet <keypair.json>`. It builds a
Phoenix isolated‑market‑order, signs it with `solders`, and submits via RPC — and the **RPC
defaults to devnet**, so the first real submissions are harmless.

Before real fills:

- **Collateral is USDC, not SOL.** You only need a little SOL for network fees.
- Access to live perps may be gated (waitlist / whitelist), and real markets are on mainnet.
  Devnet is useful only to validate the signing pipeline end‑to‑end.
- Put the signing libs in an isolated venv and fund the smallest amount you're willing to lose:
  ```bash
  python -m venv --system-site-packages .venv
  .venv/bin/pip install solders solana base58
  ```

## Please read

This is a toy for intuition and fun. Perpetual futures are leveraged and can lose more than you
deposit, and driving them from neural activity is essentially noise with a heartbeat — closer to
a slot machine wired to brain cells than a strategy. Not financial advice.
