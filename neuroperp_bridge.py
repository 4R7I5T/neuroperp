#!/usr/bin/env python3
"""
neuroperp_bridge.py — wetware-in-the-loop SOL-PERP, wired to the HUD.

REAL neurons on an MEA neuron culture steer a Phoenix **SOL-PERP** paper position and
get rewarded with gentle stimulation; full telemetry streams to neuroperp_hud.html
over a localhost WebSocket.

  READ    cl.open() -> neurons.read(frames)      real 25 kHz, 64-channel samples
  DETECT  per-channel threshold crossings        LONG cluster vs SHORT cluster
  DECIDE  net = (long-short)/(long+short+k)       conviction in [-1, 1]
  MARK    GET /v1/market/SOL/mark-price           real Phoenix SOL-PERP price
  ORDER   paper fills vs the real mark (default)  live hooks gated behind --live
  STIM    neurons.stim(ChannelSet, StimDesign)    charge-balanced reward, <= 0.25 uA
  STREAM  websockets -> ws://127.0.0.1:8765       drives the HUD

Culture source
  * default : the on-device `cl` package (real MEA hardware).
  * --simulator / auto-fallback: the pip `cl-sdk` Poisson simulator — a drop-in for
    the same API. If `cl` can't be imported
    at all, an internal Poisson stub keeps the HUD alive anywhere.

Execution
  * paper (default): simulated fills against the real mark; nothing is signed or sent.
  * --live: build Phoenix instructions, sign with a Solana keypair, submit via RPC.
            RPC DEFAULTS TO DEVNET. Requires --authority + --wallet and an onboarded
            (whitelisted) Phoenix trader account. Deliberately an explicit, opt-in hook.

Safety: stim is charge-balanced biphasic, |current| <= 0.25 uA by default (the device's
own conservative envelope), only a handful of the winning cluster's channels, at most a few
times per second. Control is taken on start and released on exit; the device is never
stopped.
"""
from __future__ import annotations
import argparse, asyncio, json, math, os, random, signal, threading, time
from collections import deque

import requests
try:
    import numpy as np
except Exception:            # numpy is present on-device; keep a guard for laptops
    np = None

PHOENIX_REST = os.getenv("PHOENIX_REST", "https://perp-api.phoenix.trade")


# --------------------------------------------------------------------------- #
#  small helpers                                                              #
# --------------------------------------------------------------------------- #
def _gauss(): return random.gauss(0.0, 1.0)
def _rand(a, b): return random.uniform(a, b)
def _poisson(lam):
    lam = max(0.0, lam); L = math.exp(-lam); k = 0; p = 1.0
    while p > L:
        k += 1; p *= random.random()
    return k - 1


# --------------------------------------------------------------------------- #
#  CULTURE — real cl / cl-sdk simulator / internal stub                       #
# --------------------------------------------------------------------------- #
def load_cl(force_sim: bool):
    if force_sim:
        os.environ.setdefault("CL_SDK_SAMPLE_MEAN", "170")
    try:
        import cl
        return cl
    except Exception as e:
        print(f"[culture] `cl` unavailable ({e}); using internal Poisson stub.")
        return None


class Culture:
    """Turns 64 electrodes into a LONG cluster and a SHORT cluster and reads a
    trading conviction from their firing differential. Rewards a cluster with a
    gentle, charge-balanced biphasic pulse."""

    def __init__(self, cl, n_channels, force_sim, stim_uA, stim_enabled):
        self.cl = cl
        self.n = n_channels
        self.stim_uA = max(0.0, min(1.0, stim_uA))     # hard clamp well under the 3 uA cap
        self.stim_enabled = stim_enabled
        is_sim_attr = getattr(cl, "is_simulator", None)
        self.sim = bool(force_sim or (callable(is_sim_attr) and is_sim_attr()) or cl is None)
        self.hardware = (cl is not None) and not (callable(is_sim_attr) and is_sim_attr())
        self.grid = 8
        self.role = []
        for i in range(n_channels):                     # mirror the HUD's 8x8 layout
            c = i % self.grid
            self.role.append("long" if c <= 2 else "short" if c >= 5 else "assoc")
        self.long_ch = [i for i in range(n_channels) if self.role[i] == "long"]
        self.short_ch = [i for i in range(n_channels) if self.role[i] == "short"]
        self._ctx = None; self.neurons = None
        self.fps = 25000
        self._bias = {"long": 1.0, "short": 1.0}
        self._phase = 1.234
        self._last_stim = 0.0
        self._stim_rot = 0

    # -- lifecycle ---------------------------------------------------------- #
    def __enter__(self):
        if self.cl is not None:
            # Take control (required to stim). Never stops the device on exit.
            self._ctx = self.cl.open(take_control=True, wait_until_recordable=True)
            self.neurons = self._ctx.__enter__()
            try: self.fps = int(self.neurons.get_frames_per_second())
            except Exception: pass
            try:
                cc = int(self.neurons.get_channel_count())
                if cc and cc != self.n:
                    self.__init__(self.cl, cc, self.sim and not self.hardware, self.stim_uA, self.stim_enabled)
                    self._ctx = self.cl.open(take_control=True, wait_until_recordable=True)
                    self.neurons = self._ctx.__enter__()
            except Exception: pass
            where = "cl-sdk simulator" if self.sim else "MEA hardware"
            print(f"[culture] online via cl.open() — {where}, {self.n} ch @ {self.fps} Hz")
        else:
            print(f"[culture] online — internal Poisson stub, {self.n} ch")
        return self

    def __exit__(self, *a):
        if self._ctx is not None:
            try: self._ctx.__exit__(*a)
            except Exception: pass
            print("[culture] control released.")

    # -- read one window and return per-channel spike counts ---------------- #
    def read_counts(self, window_ms):
        if self.neurons is not None:
            frames = max(1, int(self.fps * window_ms / 1000.0))
            arr = self.neurons.read(frames)              # (frames, n_channels)
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            mu = a.mean(axis=0); sd = a.std(axis=0) + 1e-3
            hot = np.abs(a - mu) > 4.0 * sd              # threshold crossings
            if a.shape[0] > 1:
                counts = (hot[1:] & ~hot[:-1]).sum(axis=0)   # count rising edges only
            else:
                counts = hot.sum(axis=0)
            counts = np.asarray(counts).ravel().astype(float)
            if counts.shape[0] < self.n:
                counts = np.pad(counts, (0, self.n - counts.shape[0]))
            return counts[:self.n]
        return self._stub_counts(window_ms)

    def _stub_counts(self, window_ms):
        mean = float(os.getenv("CL_SDK_SAMPLE_MEAN", "170")) / 40.0
        self._phase += 0.28
        mood = max(-1.2, min(1.2, math.sin(self._phase) * 0.85 + _rand(-0.25, 0.25)))
        dl, ds = 1 + mood * 0.55, 1 - mood * 0.55
        out = []
        for i in range(self.n):
            drive = dl if self.role[i] == "long" else ds if self.role[i] == "short" else 1.0
            lam = mean * self._bias.get(self.role[i], 1.0) * max(0.05, drive) * (window_ms / 200.0)
            out.append(float(_poisson(lam)))
        return np.asarray(out) if np is not None else out

    def metrics(self, counts, window_ms):
        secs = max(1e-3, window_ms / 1000.0)
        lc = float(sum(counts[i] for i in self.long_ch))
        sc = float(sum(counts[i] for i in self.short_ch))
        long_hz = lc / (len(self.long_ch) * secs) if self.long_ch else 0.0
        short_hz = sc / (len(self.short_ch) * secs) if self.short_ch else 0.0
        net = (lc - sc) / (lc + sc + 8.0)
        sps = float(sum(counts)) / secs
        return long_hz, short_hz, max(-1.0, min(1.0, net)), sps

    # -- deliver feedback as stimulation ------------------------------------ #
    def reward(self, cluster, noisy=False):
        # plasticity bookkeeping (drives the stub; harmless on hardware)
        self._bias[cluster] = min(2.2, self._bias[cluster] + (0.02 if not noisy else -0.01))
        if not self.stim_enabled or self.neurons is None or self.stim_uA <= 0:
            return None
        now = time.time()
        if now - self._last_stim < 0.3:                  # rate-limit stimulation
            return None
        self._last_stim = now
        try:
            from cl import ChannelSet, StimDesign
            pool = self.long_ch if cluster == "long" else self.short_ch
            if not pool:
                return None
            # rotate through a small handful of the cluster's channels — gentle
            k = min(6, len(pool))
            self._stim_rot = (self._stim_rot + k) % max(1, len(pool))
            chans = [pool[(self._stim_rot + j) % len(pool)] for j in range(k)]
            cs = ChannelSet(*chans)
            if noisy:
                a = max(0.05, min(self.stim_uA, _rand(0.10, self.stim_uA)))
            else:
                a = self.stim_uA
            self.neurons.stim(cs, StimDesign(160, -a, 160, a))   # charge-balanced biphasic
            return {"cluster": cluster, "noisy": bool(noisy), "uA": round(a, 3), "n": k}
        except Exception as e:
            return {"cluster": cluster, "noisy": bool(noisy), "uA": 0.0, "err": str(e)[:70]}


# --------------------------------------------------------------------------- #
#  PAPER BOOK  (identical maths to neuroperp.py)                              #
# --------------------------------------------------------------------------- #
class Book:
    TAKER = 0.0006; MAINT = 0.05

    def __init__(self, cash):
        self.cash = cash; self.size = 0.0; self.entry = 0.0
        self.realized = 0.0; self.fees = 0.0; self.trades = 0; self.liqs = 0

    def equity(self, mark): return self.cash + self.size * (mark - self.entry)

    def apply_fill(self, delta, price):
        self.trades += 1
        fee = abs(delta * price) * self.TAKER
        self.fees += fee; self.cash -= fee
        if self.size and (delta > 0) != (self.size > 0):
            closed = min(abs(delta), abs(self.size)) * (1 if self.size > 0 else -1)
            self.realized += closed * (price - self.entry)
            self.cash += closed * (price - self.entry)
        new = self.size + delta
        if self.size == 0 or (new > 0) != (self.size > 0):
            self.entry = price
        elif abs(new) > abs(self.size):
            self.entry = (self.entry * abs(self.size) + price * abs(delta)) / abs(new)
        self.size = 0.0 if abs(new) < 1e-9 else new

    def check_liquidation(self, mark):
        if self.size and self.equity(mark) < abs(self.size * mark) * self.MAINT:
            self.realized += self.size * (mark - self.entry)
            self.cash += self.size * (mark - self.entry)
            self.size, self.entry = 0.0, 0.0
            self.liqs += 1
            return True
        return False


# --------------------------------------------------------------------------- #
#  PHOENIX market data (public, read-only) + gated live hooks                 #
# --------------------------------------------------------------------------- #
_session = requests.Session()
_session.headers.update({"User-Agent": "neuroperp-bridge/1.0", "Accept": "application/json"})

def mark_price(base, symbol, timeout=5.0):
    try:
        r = _session.get(f"{base.rstrip('/')}/v1/market/{symbol}/mark-price", timeout=timeout)
        r.raise_for_status()
        d = r.json()
        for k in ("markPrice", "mark_price", "price", "mark"):
            if isinstance(d, dict) and k in d:
                return float(d[k])
        if isinstance(d, (int, float, str)):
            return float(d)
    except Exception:
        return None
    return None


def build_isolated_market_order(base, authority, symbol, side, quantity, timeout=6.0):
    """POST /v1/ix/place-isolated-market-order -> list of Solana instructions."""
    body = {"authority": authority, "symbol": symbol, "side": side, "quantity": quantity}
    r = _session.post(f"{base.rstrip('/')}/v1/ix/place-isolated-market-order", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


def sign_and_submit(instructions, cfg):
    """LIVE hook — build a Solana tx from Phoenix instructions, sign, submit via RPC.
    Requires `solders` + `solana` (pip install into a venv) and a funded, onboarded
    trader wallet. RPC defaults to devnet. Never reached in paper mode."""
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
        [AccountMeta(Pubkey.from_string(k["pubkey"]), k["isSigner"], k["isWritable"]) for k in i["keys"]],
    ) for i in instructions]
    msg = MessageV0.try_compile(kp.pubkey(), ix_objs, [], blockhash)
    tx = VersionedTransaction(msg, [kp])
    return str(client.send_transaction(tx).value)


# --------------------------------------------------------------------------- #
#  WORKER — the closed loop, on a background thread                           #
# --------------------------------------------------------------------------- #
def worker(cfg, culture, book, state, stop):
    win_ms, bin_ms = cfg.window_ms, cfg.bin_ms
    hist = deque(maxlen=240)
    m0 = mark_price(cfg.rest, cfg.symbol) or 150.0
    for _ in range(80):
        hist.append(m0)
    sim_mark = m0
    intens = [0.0] * culture.n
    acc = [0.0] * culture.n
    last_bin = time.time(); last_fetch = 0.0
    log_seq = 0; stim_seq = 0

    def set_log(stage, cls, msg):
        nonlocal log_seq
        log_seq += 1
        with state["lock"]:
            state["log"] = {"seq": log_seq, "stage": stage, "cls": cls, "msg": msg}

    print(f"[loop] streaming telemetry; decision bin every {bin_ms} ms")
    while not stop.is_set():
        counts = culture.read_counts(win_ms)             # blocks ~win_ms
        cn = list(counts)
        mx = max(1.0, max(cn) if cn else 1.0)
        for i in range(culture.n):
            intens[i] = max(intens[i] * 0.55, min(1.0, cn[i] / mx))
            acc[i] += cn[i]
        long_hz, short_hz, net, sps = culture.metrics(counts, win_ms)

        now = time.time()
        if now - last_fetch >= 1.0:                      # throttle price polling to ~1 Hz
            m = mark_price(cfg.rest, cfg.symbol)
            last_fetch = now
            if m is None:
                sim_mark *= (1 + _gauss() * 0.0008); m = sim_mark
            else:
                sim_mark = m
            hist.append(m)
        else:
            m = hist[-1]

        state["bias"] += (net - state["bias"]) * 0.2

        stim_evt = None
        if (now - last_bin) * 1000.0 >= bin_ms:
            last_bin = now
            bl = sum(acc[i] for i in culture.long_ch)
            bs = sum(acc[i] for i in culture.short_ch)
            bnet = (bl - bs) / (bl + bs + 8.0)
            eq = book.equity(m)
            target = (bnet * cfg.max_leverage * eq / m) if abs(bnet) > 0.05 else 0.0
            delta = target - book.size
            min_trade = 0.06 * eq / m
            set_log("READ", "", f"L {long_hz:.0f}Hz  S {short_hz:.0f}Hz  net {bnet:+.2f}")
            if abs(delta) > min_trade and eq > 1:
                side = "Bid" if delta > 0 else "Ask"
                if cfg.live:
                    try:
                        ixs = build_isolated_market_order(cfg.rest, cfg.authority, cfg.symbol, side, abs(delta))
                        sig = sign_and_submit(ixs, cfg)
                        fill = m
                        set_log("LIVE", "c-warn", f"submitted {side} {abs(delta):.3f} tx={sig[:10]}…")
                    except Exception as e:
                        fill = None
                        set_log("LIVE", "c-crit", f"live submit failed: {str(e)[:60]}")
                else:
                    slip = 1 + (0.0005 if delta > 0 else -0.0005) * _rand(0.5, 1.5)
                    fill = m * slip
                if fill is not None:
                    book.apply_fill(delta, fill)
                    set_log("ORDER", "c-long" if delta > 0 else "c-short",
                            f"{'BUY ' if delta > 0 else 'SELL'} {abs(delta):.2f} SOL @ {fill:.2f}")
            else:
                set_log("DECIDE", "c-dim", f"net {bnet:+.2f} — hold")

            if book.check_liquidation(m):
                set_log("LIQ", "c-crit", f"LIQUIDATED  realized {book.realized:+.2f} USDC")
                culture.reward("long", noisy=True); culture.reward("short", noisy=True)
            elif book.size:
                winning = "long" if book.size > 0 else "short"
                in_profit = (m > book.entry) if book.size > 0 else (m < book.entry)
                stim_evt = culture.reward(winning, noisy=not in_profit)
                if stim_evt and not stim_evt.get("err"):
                    set_log("STIM", "c-long" if winning == "long" else "c-short",
                            f"{'reward' if not stim_evt['noisy'] else 'noisy stim'} → {winning.upper()} "
                            f"×{stim_evt.get('n','?')}ch @ {stim_evt['uA']}µA")
            acc = [0.0] * culture.n

        eq = book.equity(m); notl = abs(book.size * m)
        lev = (notl / eq) if eq > 0 else 0.0
        upnl = book.size * (m - book.entry)
        health = min(1.0, max(0.0, (eq / (notl * Book.MAINT) - 1) / (1 / Book.MAINT - 1))) if notl > 0 else 1.0
        liq = None
        if book.size and lev > 0:
            mm = (1 - Book.MAINT) / lev
            liq = book.entry * (1 - mm) if book.size > 0 else book.entry * (1 + mm)

        snap = {
            "t": int(now * 1000),
            "mode": {"culture": "SIM" if culture.sim else "HW", "hardware": culture.hardware,
                     "device": cfg.device_id, "chip": cfg.chip, "batch": cfg.batch,
                     "exec": "LIVE" if cfg.live else "PAPER", "net": "devnet" if cfg.live else "—",
                     "stim": culture.stim_enabled, "stim_uA": culture.stim_uA},
            "symbol": cfg.symbol, "n": culture.n, "roles": culture.role,
            "intens": [round(x, 3) for x in intens],
            "long_hz": round(long_hz, 1), "short_hz": round(short_hz, 1),
            "net": round(state["bias"], 3), "sps": round(sps),
            "mark": round(m, 3), "hist": [round(h, 3) for h in hist],
            "pos": {"side": "LONG" if book.size > 1e-9 else "SHORT" if book.size < -1e-9 else "FLAT",
                    "size": round(abs(book.size), 3), "entry": round(book.entry, 3), "lev": round(lev, 2)},
            "acct": {"equity": round(eq, 2), "upnl": round(upnl, 2), "cash": round(book.cash, 2),
                     "realized": round(book.realized, 2), "fees": round(book.fees, 2),
                     "trades": book.trades, "liqs": book.liqs},
            "health": round(health, 3), "liq": (round(liq, 3) if liq else None),
        }
        with state["lock"]:
            state["snap"] = snap
            if stim_evt is not None and not stim_evt.get("err"):
                stim_seq += 1
                state["stim"] = {**stim_evt, "seq": stim_seq}


# --------------------------------------------------------------------------- #
#  WEBSOCKET server + broadcaster                                             #
# --------------------------------------------------------------------------- #
async def serve(cfg, state, stop):
    import websockets
    clients = set()

    async def handler(ws):
        clients.add(ws)
        peer = getattr(ws, "remote_address", None)
        print(f"[ws] client connected ({peer}); {len(clients)} total")
        try:
            async for _ in ws:
                pass
        except Exception:
            pass
        finally:
            clients.discard(ws)
            print(f"[ws] client gone; {len(clients)} total")

    async with websockets.serve(handler, cfg.host, cfg.port, ping_interval=20):
        print(f"[ws] serving ws://{cfg.host}:{cfg.port}")
        while not stop.is_set():
            await asyncio.sleep(0.1)
            with state["lock"]:
                snap = state.get("snap")
                msg = None
                if snap is not None:
                    msg = dict(snap)
                    msg["log"] = state.get("log")
                    msg["stim"] = state.get("stim")
            if msg and clients:
                data = json.dumps(msg)
                await asyncio.gather(*[c.send(data) for c in list(clients)], return_exceptions=True)


# --------------------------------------------------------------------------- #
#  main                                                                        #
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="NeuroPerp bridge — real MEA culture -> SOL-PERP -> HUD")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--symbol", default="SOL")
    p.add_argument("--rest", default=PHOENIX_REST)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--window-ms", type=int, default=100, dest="window_ms")
    p.add_argument("--bin-ms", type=int, default=1000, dest="bin_ms")
    p.add_argument("--max-leverage", type=float, default=3.0, dest="max_leverage")
    p.add_argument("--collateral", type=float, default=1000.0, help="paper USDC collateral")
    p.add_argument("--simulator", action="store_true", help="force the cl-sdk simulator / stub")
    p.add_argument("--no-stim", action="store_true", dest="no_stim", help="disable stimulation")
    p.add_argument("--stim-uA", type=float, default=0.25, dest="stim_uA", help="reward amplitude (<=1.0)")
    # gated live hooks
    p.add_argument("--live", action="store_true", help="DANGER: build+sign+submit real orders")
    p.add_argument("--authority", default="", help="Phoenix trader authority pubkey (live)")
    p.add_argument("--wallet", default="", help="path to Solana keypair json (live)")
    p.add_argument("--rpc", default="https://api.devnet.solana.com", help="Solana RPC (defaults to devnet)")
    cfg = p.parse_args()

    if cfg.live and not (cfg.authority and cfg.wallet):
        raise SystemExit("--live requires --authority and --wallet. Aborting for safety.")

    cl = load_cl(cfg.simulator)
    # device identity (nice for the HUD); harmless if unavailable
    cfg.device_id = cfg.chip = cfg.batch = ""
    try:
        attrs = cl.get_system_attributes() if cl and hasattr(cl, "get_system_attributes") else {}
        cfg.device_id = attrs.get("system_id", ""); cfg.chip = str(attrs.get("chip_id", ""))
        cfg.batch = attrs.get("cell_batch_id", "")
    except Exception:
        pass

    culture = Culture(cl, cfg.channels, cfg.simulator, cfg.stim_uA, not cfg.no_stim)
    book = Book(cfg.collateral)
    state = {"lock": threading.Lock(), "snap": None, "log": None, "stim": None, "bias": 0.0}
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try: signal.signal(sig, lambda *a: stop.set())
        except Exception: pass

    print("\n  NEUROPERP BRIDGE")
    print(f"  culture={'SIM' if culture.sim else 'MEA hardware'}  exec={'LIVE/devnet' if cfg.live else 'PAPER'}"
          f"  stim={'off' if cfg.no_stim else f'{culture.stim_uA}uA'}  market={cfg.symbol}-PERP")
    if cfg.device_id:
        print(f"  device={cfg.device_id} chip={cfg.chip} batch={cfg.batch}")
    print("  " + "-" * 60)

    with culture:
        t = threading.Thread(target=worker, args=(cfg, culture, book, state, stop), daemon=True)
        t.start()
        try:
            asyncio.run(serve(cfg, state, stop))
        except KeyboardInterrupt:
            pass
        finally:
            stop.set(); t.join(timeout=2.0)
    print("  bye.\n")


if __name__ == "__main__":
    main()
