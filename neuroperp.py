#!/usr/bin/env python3
"""
neuroperp.py — a wetware-in-the-loop perpetuals demo.

Closed loop:
    READ    biological spikes from an MEA neuron culture (or the cl-sdk simulator)
    DECIDE  net firing differential between a LONG cluster and a SHORT cluster
    ORDER   build an isolated market order on Phoenix (Solana perps)
    SETTLE  mark-to-market PnL
    STIM    reward the winning cluster / apply noisy stim to the loser

Two safety rails, both ON by default:
  * CULTURE = simulator  -> uses the cl-sdk Poisson simulator, no hardware needed.
  * EXECUTION = paper     -> fills are simulated against the real Phoenix mark
                            price; nothing is signed or sent on-chain.

Flip to real hardware with the on-device `cl` package. Flip to live
trading with `--live` — but read the WARNING in place_order() first: live
trading needs a funded, onboarded Phoenix trader account and a Solana wallet,
and perpetual futures are leveraged and can lose more than you deposit. This is
a fun/educational demo, not a strategy and not financial advice.

Docs:  Phoenix -> https://docs.phoenix.trade/api
"""
from __future__ import annotations
import argparse, os, sys, time, random, math, statistics
from dataclasses import dataclass, field

import requests

PHOENIX_REST = "https://perp-api.phoenix.trade"


# --------------------------------------------------------------------------- #
#  NEURAL SIGNAL SOURCE  (real cl-sdk / on-device API surface)                 #
# --------------------------------------------------------------------------- #
class Culture:
    """Reads spikes from neurons and turns two electrode clusters into a
    trading conviction in [-1, 1]. Uses the real `cl` API, which is a drop-in
    across the simulator and physical hardware (`cl.is_simulator()` tells them
    apart)."""

    def __init__(self, n_channels: int = 32, window_ms: int = 200):
        try:
            import cl                                    # noqa: F401
            from cl import ChannelSet                    # noqa: F401
            self._cl = cl
            self._ChannelSet = ChannelSet
        except Exception as e:                           # cl-sdk not installed
            print(f"[culture] cl-sdk unavailable ({e}); using internal Poisson stub.")
            self._cl = None

        self.window_ms = max(20, window_ms)
        half = n_channels // 2
        self.long_ch = list(range(0, half))              # buy-pressure cluster
        self.short_ch = list(range(half, n_channels))    # sell-pressure cluster
        self._ctx = None
        self._neurons = None
        # tiny plasticity trace so reward can bias a cluster over time
        self._bias = {"long": 1.0, "short": 1.0}
        self._mood_phase = random.uniform(0, 6.283)

    def __enter__(self):
        if self._cl is not None:
            # cl.open() is a context manager returning the Neurons interface.
            self._ctx = self._cl.open()
            self._neurons = self._ctx.__enter__()
            where = "simulator" if self._cl.is_simulator() else "MEA hardware"
            print(f"[culture] neurons online via cl.open() — {where}")
        else:
            print("[culture] neurons online (Poisson stub)")
        return self

    def __exit__(self, *a):
        if self._ctx is not None:
            self._ctx.__exit__(*a)

    # -- read one decision window and return (long_hz, short_hz, net) -------- #
    def sense(self) -> tuple[float, float, float]:
        long_spikes, short_spikes = self._read_cluster_spikes()
        # convert to rough spikes/sec over the window
        secs = self.window_ms / 1000.0
        long_hz = long_spikes / (len(self.long_ch) * secs)
        short_hz = short_spikes / (len(self.short_ch) * secs)
        net = (long_spikes - short_spikes) / (long_spikes + short_spikes + 8)
        return long_hz, short_hz, max(-1.0, min(1.0, net))

    def _read_cluster_spikes(self) -> tuple[float, float]:
        if self._neurons is not None:
            # ---- REAL PATH -------------------------------------------------
            # Read a block of samples and count threshold crossings per channel.
            # NOTE: confirm read()'s exact return shape against your cl-sdk
            # version; here we treat it as an iterable of per-channel samples.
            n = max(64, int(self.window_ms * 30))        # ~30 kS/s heuristic
            samples = self._neurons.read(n)              # cl.Neurons.read(...)
            counts = self._count_spikes(samples)
            long_c = sum(counts.get(c, 0) for c in self.long_ch)
            short_c = sum(counts.get(c, 0) for c in self.short_ch)
            return long_c, short_c
        # ---- STUB PATH (no cl-sdk): Poisson, mirrors CL_SDK_SAMPLE_MEAN ---- #
        # A drifting network-excitability term (population up/down states) makes
        # the two clusters diverge, so conviction actually swings on real hardware
        # the dynamics come from the cells; here we approximate them.
        mean = float(os.getenv("CL_SDK_SAMPLE_MEAN", "170")) / 40.0
        self._mood_phase += 0.28
        mood = max(-1.2, min(1.2, math.sin(self._mood_phase) * 0.85
                             + random.uniform(-0.25, 0.25)))
        drive_l, drive_s = 1 + mood * 0.55, 1 - mood * 0.55
        long_c = sum(_poisson(mean * self._bias["long"] * max(0.05, drive_l))
                     for _ in self.long_ch)
        short_c = sum(_poisson(mean * self._bias["short"] * max(0.05, drive_s))
                      for _ in self.short_ch)
        return long_c, short_c

    @staticmethod
    def _count_spikes(samples) -> dict[int, int]:
        """Very simple per-channel threshold detector. Replace with your own
        spike sorting (e.g. PyWaveClus) for real experiments."""
        counts: dict[int, int] = {}
        try:
            for ch, series in enumerate(samples):
                arr = list(series)
                if not arr:
                    continue
                thr = statistics.mean(arr) + 3 * (statistics.pstdev(arr) or 1.0)
                counts[ch] = sum(1 for v in arr if v > thr)
        except TypeError:
            pass  # unexpected shape; leave counts empty and fall through
        return counts

    # -- deliver feedback as stimulation ------------------------------------ #
    def reward(self, cluster: str, noisy: bool = False):
        """Stimulate a cluster. A predictable biphasic pulse rewards; a noisy
        burst is the 'unpredictable stimulation' used as negative feedback in
        DishBrain-style closed loops."""
        chans = self.long_ch if cluster == "long" else self.short_ch
        # gentle plasticity bookkeeping for the stub path
        self._bias[cluster] = min(2.2, self._bias[cluster] + (0.02 if not noisy else -0.01))
        if self._neurons is None:
            return
        from cl import ChannelSet, StimDesign
        cs = ChannelSet(chans)
        if noisy:
            # scatter short random pulses — unpredictable feedback
            for _ in range(4):
                self._neurons.stim(cs, StimDesign(160, -random.uniform(0.4, 1.2)))
        else:
            # charge-balanced biphasic reward pulse (neg leading edge)
            self._neurons.stim(cs, StimDesign(160, -1.0, 160, 1.0))


def _poisson(lam: float) -> int:
    lam = max(0.0, lam)
    L, k, p = math.exp(-lam), 0, 1.0
    while p > L:
        k += 1
        p *= random.random()
    return k - 1


# --------------------------------------------------------------------------- #
#  PHOENIX PERPS CLIENT  (real REST endpoints)                                 #
# --------------------------------------------------------------------------- #
class Phoenix:
    def __init__(self, base: str = PHOENIX_REST, timeout: float = 6.0):
        self.base, self.timeout = base.rstrip("/"), timeout
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": "neuroperp-demo/1.0", "Accept": "application/json"})

    def mark_price(self, symbol: str) -> float | None:
        """GET /v1/market/{symbol}/mark-price — public, read-only."""
        try:
            r = self.s.get(f"{self.base}/v1/market/{symbol}/mark-price", timeout=self.timeout)
            r.raise_for_status()
            d = r.json()
            for k in ("markPrice", "mark_price", "price", "mark"):
                if isinstance(d, dict) and k in d:
                    return float(d[k])
            if isinstance(d, (int, float, str)):
                return float(d)
        except Exception as e:
            print(f"[phoenix] mark price unavailable ({e})")
        return None

    def build_isolated_market_order(self, authority: str, symbol: str,
                                    side: str, quantity: float) -> list:
        """POST /v1/ix/place-isolated-market-order.

        Returns a list of Solana instructions (ApiInstructionResponse:
        {data, keys, programId}). You assemble these into a transaction, sign
        with the trader authority, and submit — the endpoint itself never
        touches funds. `side` is a string ('Bid'/'Ask'); confirm the exact
        enum in the OpenAPI spec for your account's markets."""
        body = {"authority": authority, "symbol": symbol,
                "side": side, "quantity": quantity}
        r = self.s.post(f"{self.base}/v1/ix/place-isolated-market-order",
                        json=body, timeout=self.timeout)
        r.raise_for_status()
        return r.json()


# --------------------------------------------------------------------------- #
#  ACCOUNT / PAPER FILLS                                                       #
# --------------------------------------------------------------------------- #
@dataclass
class Book:
    cash: float
    size: float = 0.0          # SOL, + long / - short
    entry: float = 0.0
    realized: float = 0.0
    fees: float = 0.0
    trades: int = 0
    liqs: int = 0
    TAKER: float = 0.0006
    MAINT: float = 0.05

    def equity(self, mark: float) -> float:
        return self.cash + self.size * (mark - self.entry)

    def apply_fill(self, delta: float, price: float):
        self.trades += 1
        self.fees += abs(delta * price) * self.TAKER
        self.cash -= abs(delta * price) * self.TAKER
        if self.size and (delta > 0) != (self.size > 0):          # reducing/flipping
            closed = min(abs(delta), abs(self.size)) * (1 if self.size > 0 else -1)
            self.realized += closed * (price - self.entry)
            self.cash += closed * (price - self.entry)
        new = self.size + delta
        if self.size == 0 or (new > 0) != (self.size > 0):        # opening or flipping
            self.entry = price
        elif abs(new) > abs(self.size):                           # adding to same side
            self.entry = (self.entry * abs(self.size) + price * abs(delta)) / abs(new)
        # else: reducing a same-side position — entry price is unchanged
        self.size = 0.0 if abs(new) < 1e-9 else new

    def check_liquidation(self, mark: float) -> bool:
        if self.size and self.equity(mark) < abs(self.size * mark) * self.MAINT:
            self.realized += self.size * (mark - self.entry)
            self.cash += self.size * (mark - self.entry)
            self.size, self.entry = 0.0, 0.0
            self.liqs += 1
            return True
        return False


# --------------------------------------------------------------------------- #
#  THE LOOP                                                                    #
# --------------------------------------------------------------------------- #
def place_order(px: "Phoenix", book: Book, cfg, mark: float, delta: float) -> float:
    """Return the fill price. Paper mode simulates; live mode builds, signs,
    and submits a real transaction."""
    side = "Bid" if delta > 0 else "Ask"
    if not cfg.live:
        slip = 1 + (0.0005 if delta > 0 else -0.0005) * random.uniform(0.5, 1.5)
        return mark * slip

    # ---------------------------- LIVE ------------------------------------- #
    #  WARNING: real money on Solana. Requires:
    #    * an onboarded Phoenix trader account (see docs: register-trader /
    #      invite / referral activation) with USDC collateral, and
    #    * a Solana keypair to sign the returned instructions.
    #  Perps are leveraged and can be fully liquidated. You have been warned.
    ixs = px.build_isolated_market_order(cfg.authority, cfg.symbol, side, abs(delta))
    sig = sign_and_submit(ixs, cfg)     # implement with solders + your RPC
    print(f"[phoenix] submitted {side} {abs(delta):.3f} {cfg.symbol}  tx={sig}")
    return mark  # replace with the actual fill price from the confirmed trade


def sign_and_submit(instructions: list, cfg) -> str:
    """Assemble Phoenix instructions into a Solana transaction, sign with the
    trader authority keypair, and send via RPC. Left as an explicit, opt-in
    step so nobody signs anything by accident. Sketch:

        from solders.keypair import Keypair
        from solders.instruction import Instruction, AccountMeta
        from solders.pubkey import Pubkey
        from solders.transaction import VersionedTransaction
        from solders.message import MessageV0
        from solana.rpc.api import Client

        kp = Keypair.from_json(open(cfg.wallet).read())
        client = Client(cfg.rpc)
        blockhash = client.get_latest_blockhash().value.blockhash
        ix_objs = [Instruction(
            Pubkey.from_string(i["programId"]),
            bytes(i["data"]),
            [AccountMeta(Pubkey.from_string(k["pubkey"]), k["isSigner"], k["isWritable"])
             for k in i["keys"]],
        ) for i in instructions]
        msg = MessageV0.try_compile(kp.pubkey(), ix_objs, [], blockhash)
        tx = VersionedTransaction(msg, [kp])
        return str(client.send_transaction(tx).value)
    """
    raise NotImplementedError(
        "Live submission is intentionally not wired up. Implement sign_and_submit() "
        "with your wallet + RPC once you've read Phoenix onboarding, and remove this guard."
    )


def run(cfg):
    px = Phoenix()
    book = Book(cash=cfg.collateral)
    sim_mark = 150.0                      # fallback if the live feed is unreachable
    print(f"\n  NEUROPERP  ·  culture={'sim' if not cfg.hardware else 'MEA'}  "
          f"·  execution={'LIVE' if cfg.live else 'paper'}  ·  {cfg.symbol}-PERP\n"
          + "-" * 66)

    with Culture(window_ms=int(cfg.interval * 1000 * 0.25)) as culture:
        step = 0
        while cfg.steps == 0 or step < cfg.steps:
            step += 1
            # --- MARK ------------------------------------------------------ #
            mark = px.mark_price(cfg.symbol)
            if mark is None:
                sim_mark *= 1 + random.gauss(0, 0.004)
                mark = sim_mark

            # --- READ + DECIDE -------------------------------------------- #
            long_hz, short_hz, net = culture.sense()
            equity = book.equity(mark)
            target = (net * cfg.max_leverage * equity / mark) if abs(net) > 0.05 else 0.0
            delta = target - book.size
            min_trade = 0.06 * equity / mark

            line = (f"[{step:03d}] mark {mark:8.2f} | long {long_hz:5.1f}Hz "
                    f"short {short_hz:5.1f}Hz | net {net:+.2f} | eq {equity:8.2f}")

            # --- ORDER + FILL --------------------------------------------- #
            if abs(delta) > min_trade and equity > 1:
                fill = place_order(px, book, cfg, mark, delta)
                book.apply_fill(delta, fill)
                line += f" | {'BUY ' if delta>0 else 'SELL'} {abs(delta):.2f}@{fill:.2f}"
            else:
                line += " | hold"
            print(line)

            # --- SETTLE + STIM -------------------------------------------- #
            if book.check_liquidation(mark):
                print(f"      *** LIQUIDATED — realized {book.realized:+.2f} USDC ***")
                culture.reward("long", noisy=True); culture.reward("short", noisy=True)
                if book.equity(mark) < 1:
                    print("      collateral exhausted — stopping."); break
            elif book.size:
                winning = "long" if book.size > 0 else "short"
                in_profit = (mark > book.entry) if book.size > 0 else (mark < book.entry)
                culture.reward(winning, noisy=not in_profit)

            time.sleep(cfg.interval)

    print("-" * 66)
    print(f"  done · equity {book.equity(mark):.2f} · realized {book.realized:+.2f} "
          f"· fees {book.fees:.2f} · trades {book.trades} · liquidations {book.liqs}\n")


def main():
    p = argparse.ArgumentParser(description="Neurons trading Solana perps on Phoenix (demo).")
    p.add_argument("--symbol", default="SOL")
    p.add_argument("--collateral", type=float, default=1000.0, help="paper USDC collateral")
    p.add_argument("--max-leverage", type=float, default=3.0)
    p.add_argument("--interval", type=float, default=1.0, help="seconds per decision bin")
    p.add_argument("--steps", type=int, default=60, help="0 = run forever")
    p.add_argument("--hardware", action="store_true", help="expect real hardware (else simulator)")
    p.add_argument("--live", action="store_true", help="DANGER: build+sign+submit real orders")
    p.add_argument("--authority", default="", help="Phoenix trader authority pubkey (live)")
    p.add_argument("--wallet", default="", help="path to Solana keypair json (live)")
    p.add_argument("--rpc", default="https://api.mainnet-beta.solana.com")
    cfg = p.parse_args()

    if cfg.live and not (cfg.authority and cfg.wallet):
        sys.exit("--live requires --authority and --wallet. Aborting for safety.")
    if cfg.live:
        print("\n  !! LIVE MODE: this can place real, leveraged, losable orders.\n")
    run(cfg)


if __name__ == "__main__":
    main()
