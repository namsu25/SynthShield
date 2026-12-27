"""Synthetic Nigerian fintech data: accounts, logins, transactions, and labels.

The world contains fraud (mule rings, synthetic identities) and, just as importantly, honest
users who look suspicious: agent-onboarded customers sharing one phone, families, whole
offices opening accounts the same week, P2P crypto traders, and people whose email carries a
spouse's name. Without them, any model scores near-perfectly and proves nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (DEVICE_RULE_DAY, NEW_DEVICE_CAP_NGN, NIBSS_2025_CASES, NIBSS_2025_LOSS_NGN, NIBSS_LAGOS_SHARE,
                     WATCHLIST_DAY, GenConfig)
from .identity import ENGLISH_FIRST, FIRST, LAST, VARIANTS

GROUPS = ["north", "yoruba", "igbo", "southsouth"]
HOME_STATES = {
    "north": ["Kano", "Kaduna", "Katsina", "Borno", "Sokoto", "Bauchi", "FCT"],
    "yoruba": ["Lagos", "Oyo", "Ogun", "Osun", "Ondo", "Ekiti"],
    "igbo": ["Anambra", "Enugu", "Imo", "Abia", "Ebonyi"],
    "southsouth": ["Rivers", "Delta", "Akwa Ibom", "Edo", "Cross River"],
}
TIER_CAP = np.array([0, 50_000, 200_000, 5_000_000])  # approximate per-transaction ceiling by KYC tier
ACTIVE_DAYS = 60

#           share, inflows/day, median ₦, spend delay (days), crypto share, own-name funding
SEGMENTS = {
    "salary":     (0.29, 0.13, 65_000, 5.0, 0.01, 0.30),
    "student":    (0.19, 0.18, 9_000, 1.5, 0.03, 0.25),
    "merchant":   (0.17, 0.60, 14_000, 1.2, 0.01, 0.06),
    "informal":   (0.27, 0.20, 12_000, 2.0, 0.00, 0.35),
    "crypto":     (0.03, 0.25, 40_000, 0.8, 0.45, 0.45),
    "p2p_trader": (0.012, 0.90, 95_000, 0.04, 0.70, 0.10),  # honest, but behaves much like a mule
    "ajo":        (0.013, 0.50, 20_000, 0.6, 0.00, 0.05),   # savings-group collectors
    "forwarder":  (0.025, 0.10, 140_000, 0.12, 0.04, 0.10),  # receives one lump sum and passes it on
}
OUT_CHANNELS = ["transfer", "pos", "airtime", "bills", "ussd"]
OUT_P = [0.42, 0.28, 0.14, 0.09, 0.07]


class Generator:
    def __init__(self, cfg: GenConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.accounts: list[pd.DataFrame] = []
        self.logins: list[pd.DataFrame] = []
        self.tx: list[pd.DataFrame] = []
        self.labels: list[pd.DataFrame] = []
        self.watch: list[pd.DataFrame] = []
        self.next_id = 0
        self.uid = 0

    # ---------- helpers ----------
    def _ids(self, n: int) -> np.ndarray:
        ids = np.array([f"NG{i:06d}" for i in range(self.next_id, self.next_id + n)], dtype=object)
        self.next_id += n
        return ids

    def _new(self, prefix: str, n: int) -> np.ndarray:
        out = np.array([f"{prefix}{i:07d}" for i in range(self.uid, self.uid + n)], dtype=object)
        self.uid += n
        return out

    def _carrier_ip(self, n: int) -> np.ndarray:
        """Mobile carriers put thousands of users behind one address, so sharing one means nothing."""
        return np.array([f"ip_cgnat_{i}" for i in self.rng.integers(0, 150, n)], dtype=object)

    def _vary(self, name: str, p: float) -> str:
        vs = VARIANTS.get(name.lower())
        return self.rng.choice(vs).title() if vs and self.rng.random() < p else name

    def _name(self, group: str) -> tuple[str, str]:
        r = self.rng
        english = group != "north" and r.random() < 0.35
        first = r.choice(ENGLISH_FIRST) if english else r.choice(FIRST[group])
        return str(first), str(r.choice(LAST[group]))

    def _email(self, first: str, last: str) -> str:
        r = self.rng
        n = str(r.integers(1, 9999)) if r.random() < 0.65 else ""
        style = r.integers(0, 4)
        local = [f"{first}.{last}", f"{first}{last}", f"{last}{first[0]}", f"{first}_{n}"][style]
        return f"{local}{n if style != 3 else ''}@{r.choice(['gmail.com', 'yahoo.com', 'outlook.com'], p=[.8, .15, .05])}".lower()

    def _nickname_email(self) -> str:
        r = self.rng
        word = r.choice(["bigboss", "realone", "sweetie", "goldenchild", "kingsize", "starboy", "prettygirl", "hustler",
                         "blessedone", "techguy", "mamab", "coolguy"])
        return f"{word}{r.integers(1, 99999)}@gmail.com"

    def _person(self, group: str, email_mode: str, bvn_mode: str, surname: str | None = None) -> dict:
        r = self.rng
        first, last = self._name(group)
        last = surname or last
        bvn_first, bvn_last = self._vary(first, 0.35), self._vary(last, 0.25)
        if bvn_mode == "ok":
            u = r.random()
            if u < 0.03:                                    # married name on one record only
                bvn_last = self._name(group)[1]
            elif u < 0.30:                                  # extra middle name on the BVN record
                bvn_first = f"{bvn_first} {self._name(group)[0]}"
        elif bvn_mode == "partial":                         # fabricated: one name real, one not
            bvn_last = self._name(str(r.choice(GROUPS)))[1]
        elif bvn_mode == "bad":
            bvn_first, bvn_last = self._name(str(r.choice(GROUPS)))
        bvn = f"{bvn_last} {bvn_first}" if r.random() < 0.5 else f"{bvn_first} {bvn_last}"
        if email_mode == "own":
            email = self._email(self._vary(first, 0.3), last)
        elif email_mode == "nickname":
            email = self._nickname_email()
        else:                                               # someone else's name, from group `email_mode`
            email = self._email(*self._name(email_mode))
        return {"full_name": f"{first} {last}", "bvn_name": bvn, "email": email, "name_group": group}

    def _clock(self, day, opened, night: float = 0.0):
        """Move events to waking hours, leaving a share `night` at any hour. Never before opening."""
        r, day = self.rng, np.asarray(day, float)
        waking = np.floor(day) + np.clip(r.normal(0.58, 0.17, len(day)), 0.01, 0.99)
        return np.maximum(np.where(r.random(len(day)) < night, day, waking), np.asarray(opened) + 0.01)

    def _watchlist(self, ids, opened, p):
        """BVNs reported by other institutions. Honest people land here by mistake too."""
        r, n = self.rng, len(ids)
        day = opened + r.exponential(12, n)
        hit = (r.random(n) < p) & (day >= WATCHLIST_DAY) & (day < self.cfg.days)
        self.watch.append(pd.DataFrame({"account_id": np.asarray(ids)[hit], "day": day[hit]}))

    # ---------- transactions ----------
    def _flows(self, acct, in_day, in_amt, payer, own, in_channel, delay, crypto_p, benef_fn, spend=(6, 2), fan=1.2,
               end=None):
        """Record inflows, then spend each one through one or more later outflows."""
        r = self.rng
        n = len(acct)
        if n == 0:
            return
        self.tx.append(pd.DataFrame({"account_id": acct, "day": in_day, "direction": "in", "amount": in_amt,
                                     "channel": in_channel, "counterparty": payer, "own_name": own}))
        k = 1 + r.poisson(fan, n)
        idx = np.repeat(np.arange(n), k)
        w = r.exponential(1, len(idx))
        w /= np.bincount(idx, w)[idx]
        amt = in_amt[idx] * r.beta(*spend, n)[idx] * w
        day = in_day[idx] + r.exponential(1, len(idx)) * np.broadcast_to(delay, n)[idx] + 1 / 1440
        crypto = r.random(len(idx)) < np.broadcast_to(crypto_p, n)[idx]
        chan = np.where(crypto, "crypto", r.choice(OUT_CHANNELS, len(idx), p=OUT_P))
        benef = benef_fn(np.asarray(acct)[idx], chan)
        keep = (day < (self.cfg.days if end is None else end)) & (amt > 50)
        self.tx.append(pd.DataFrame({"account_id": np.asarray(acct)[idx], "day": day, "direction": "out", "amount": amt,
                                     "channel": chan, "counterparty": benef, "own_name": False})[keep])

    def _legit_beneficiary(self, acct, chan):
        r = self.rng
        n = len(acct)
        contact = pd.Series(acct).to_numpy() + np.array([f"_c{j}" for j in r.integers(0, 6, n)], dtype=object)
        on_us = np.array([f"NG{i:06d}" for i in r.integers(0, self.cfg.n_legit, n)], dtype=object)
        out = np.where(r.random(n) < 0.06, on_us, contact)
        shop = np.array([f"shop_{i}" for i in (r.pareto(0.9, n) * 20).astype(int) % 4000], dtype=object)
        biller = np.array([f"biller_{i}" for i in r.integers(0, 40, n)], dtype=object)
        vendor = np.array([f"vendor_{i}" for i in (r.pareto(0.8, n) * 8).astype(int) % 600], dtype=object)
        own_wallet = pd.Series(acct).to_numpy() + "_w"
        out = np.where(chan == "pos", shop, out)
        out = np.where(np.isin(chan, ["airtime", "bills"]), biller, out)
        return np.where(chan == "crypto", np.where(r.random(n) < 0.5, own_wallet, vendor), out)

    # ---------- honest users ----------
    def legit(self):
        r, cfg, n = self.rng, self.cfg, self.cfg.n_legit
        ids = self._ids(n)
        opened = np.sort(r.uniform(0, cfg.days, n))
        seg_names = list(SEGMENTS)
        share = np.array([SEGMENTS[s][0] for s in seg_names])
        seg = r.choice(len(seg_names), n, p=share / share.sum())
        group = r.choice(GROUPS, n, p=[0.36, 0.27, 0.22, 0.15])

        # Offices that onboard staff together: same week, same network, same payer.
        employer = np.array([f"employer_{i}" for i in r.integers(0, 900, n)], dtype=object)
        office_ip = np.full(n, None, dtype=object)
        for b in range(int(n / 450)):
            size = int(r.integers(5, 22))
            start = int(r.integers(0, n - 200))
            members = r.choice(np.arange(start, start + 120), size, replace=False)
            seg[members] = seg_names.index("salary")
            employer[members] = f"batch_employer_{b}"
            office_ip[members] = f"ip_office_{b}"

        # Families: two to four accounts, usually (not always) with one surname between them.
        family = np.full(n, -1)
        surname = np.full(n, None, dtype=object)
        i, order = 0, r.permutation(n)[: int(n * 0.11)]
        while i < len(order):
            m = order[i:i + int(r.integers(2, 5))]
            family[m] = i
            group[m[r.random(len(m)) < 0.85]] = group[m[0]]
            surname[m[r.random(len(m)) < 0.72]] = self._name(str(group[m[0]]))[1]
            i += len(m)

        people = []
        for g, last in zip(group, surname):
            u = r.random()
            if u < 0.71:
                mode = "own"
            elif u < 0.89:
                mode = "nickname"
            else:  # spouse, sibling or friend opened the mailbox; often from another part of the country
                mode = g if r.random() < 0.45 else str(r.choice(GROUPS))
            people.append(self._person(g, mode, "ok", last))
        acc = pd.DataFrame(people)
        acc.insert(0, "account_id", ids)
        acc["opened_day"] = opened
        home = np.array([r.choice(HOME_STATES[g]) for g in group], dtype=object)
        migrant = r.random(n) < 0.35
        acc["home_state"] = home
        acc["login_state"] = np.where(migrant, r.choice(["Lagos", "FCT", "Rivers", "Oyo", "Kano"], n, p=[.55, .2, .1, .1, .05]), home)
        acc["age"] = np.clip(r.gamma(4, 4.2, n) + 17, 18, 85).astype(int)
        acc["kyc_tier"] = r.choice([1, 2, 3], n, p=[0.42, 0.33, 0.25])
        acc.loc[np.isin(seg, [seg_names.index("p2p_trader"), seg_names.index("forwarder")]), "kyc_tier"] = 3
        acc["sim_age_days"] = np.where(r.random(n) < 0.14, r.exponential(25, n), r.gamma(2, 600, n)).astype(int)
        acc["bvn_age_days"] = np.where(r.random(n) < 0.12, r.exponential(40, n), r.gamma(3, 600, n)).astype(int)
        acc["liveness_score"] = np.clip(r.beta(14, 1.8, n) - (r.random(n) < 0.08) * r.uniform(0.1, 0.4, n), 0.05, 1)
        acc["dob_match"] = r.random(n) > 0.025
        acc["onboarding"] = "app"

        # Devices: own phone, a family phone, or an agent's phone at signup.
        device = np.array([f"dev_{i}" for i in ids], dtype=object)
        # Contact details are normally personal, but hostels, compounds and families share them.
        address = np.array([f"addr_{i}" for i in ids], dtype=object)
        phone = np.array([f"tel_{i}" for i in ids], dtype=object)
        kin = np.array([f"kin_{i}" for i in ids], dtype=object)
        hostel = (seg == seg_names.index("student")) & (r.random(n) < 0.35)
        address[hostel] = [f"addr_hostel_{h}" for h in r.integers(0, max(1, n // 750), hostel.sum())]
        compound = ~hostel & (r.random(n) < 0.08)
        address[compound] = [f"addr_compound_{h}" for h in r.integers(0, max(1, n // 150), compound.sum())]
        in_family = family >= 0
        for arr, prefix, p in ((device, "dev", 1.0), (address, "addr", 0.75), (phone, "tel", 0.10), (kin, "kin", 0.50)):
            m = in_family & (r.random(n) < p)
            arr[m] = [f"{prefix}_family_{f}" for f in family[m]]
        agent = np.where(r.random(n) < 0.10)[0]
        acc.loc[agent, "onboarding"] = "agent"
        agent_no = r.integers(0, max(1, n // 350), len(agent))
        borrowed = r.random(len(agent)) < 0.12               # agent registers their own number
        phone[agent[borrowed]] = [f"tel_agent_{a}" for a in agent_no[borrowed]]
        acc["address"], acc["phone"], acc["next_of_kin"] = address, phone, kin
        self._watchlist(ids, opened, 0.003)
        # Ordinary phone upgrades, so a second device is not suspicious in itself.
        upgrade = np.where(r.random(n) < 0.10, opened + r.uniform(1, ACTIVE_DAYS, n), np.inf)
        new_phone = np.array([f"dev_new_{i}" for i in ids], dtype=object)
        tablet = np.array([f"dev_tab_{i}" for i in ids], dtype=object)
        two_devices = r.random(n) < 0.12                    # only possible until the one-device rule
        rows = [pd.DataFrame({"account_id": ids[agent], "day": opened[agent],
                              "device": [f"dev_agent_{a}" for a in agent_no], "ip": [f"ip_agent_{a}" for a in agent_no]})]
        no_phone = np.zeros(n, bool)
        no_phone[agent] = r.random(len(agent)) < 0.4        # USSD-only customers never log in on a device
        for j in range(3):
            sel = ~no_phone & (r.random(n) < [1, 0.8, 0.5][j])
            day = opened + (0.001 if j == 0 else r.exponential(9, n))
            wifi = np.array([f"ip_home_{d}" for d in device], dtype=object)
            ip = np.where(r.random(n) < 0.4, wifi, self._carrier_ip(n))
            if j == 0:
                ip = np.where(office_ip != None, office_ip, ip)  # noqa: E711 (elementwise)
            rows.append(pd.DataFrame({"account_id": ids, "day": day, "ip": ip, "device": np.where(
                day >= upgrade, new_phone, np.where(two_devices & (day < DEVICE_RULE_DAY) & (r.random(n) < 0.5), tablet, device))})[sel])
        self.logins += rows
        self.accounts.append(acc)
        self.labels.append(pd.DataFrame({"account_id": ids, "is_fraud": 0, "fraud_type": "none", "ring_id": None,
                                         "role": "customer", "archetype": None,
                                         "segment": np.array(seg_names, dtype=object)[seg]}))

        # Money in.
        P = np.array([SEGMENTS[s][1:] for s in seg_names])[seg]
        window = np.minimum(ACTIVE_DAYS, cfg.days - opened)
        busy = r.gamma(2, 0.5, n)                           # some users are far more active than others
        count = r.poisson(P[:, 0] * window * busy)
        idx = np.repeat(np.arange(n), count)
        day = opened[idx] + r.random(len(idx)) * window[idx]
        day = self._clock(day, opened[idx], 0.05)
        amt = np.minimum(P[idx, 1] * r.lognormal(0, 0.9, len(idx)), TIER_CAP[acc["kyc_tier"].to_numpy()[idx]])
        own = r.random(len(idx)) < P[idx, 4]
        contact = ids[idx] + np.array([f"_p{j}" for j in (r.exponential(4, len(idx))).astype(int)], dtype=object)
        cust = ids[idx] + np.array([f"_k{j}" for j in r.integers(0, 60, len(idx))], dtype=object)
        many = np.isin(seg[idx], [seg_names.index(s) for s in ("merchant", "p2p_trader", "ajo")])
        payer = np.where(many, cust, contact)
        payer = np.where((seg[idx] == seg_names.index("salary")) & (r.random(len(idx)) < 0.5), employer[idx], payer)
        payer = np.where(own, ids[idx] + "_self", payer)
        keep = day < cfg.days
        self._flows(ids[idx][keep], day[keep], amt[keep], payer[keep], own[keep], "transfer", P[idx, 2][keep],
                    P[idx, 3][keep], self._legit_beneficiary)

    # ---------- fraud ----------
    def _reused(self, prefix, ids, p):
        """A contact detail that each account shares with its ring or group with probability p."""
        own = np.array([f"{prefix}_{i}" for i in ids], dtype=object)
        return np.where(self.rng.random(len(ids)) < p, self._new(f"{prefix}_x", 1)[0], own)

    def _fraud_accounts(self, n, opened, people, ring_id, roles, archetype, kind, login_state):
        r = self.rng
        ids = self._ids(n)
        acc = pd.DataFrame(people)
        acc.insert(0, "account_id", ids)
        acc["opened_day"] = opened
        # Many sold identities belong to people already living where the ring operates.
        home = np.array([r.choice(HOME_STATES[p["name_group"]]) for p in people], dtype=object)
        acc["home_state"] = np.where(r.random(n) < 0.35, login_state, home)
        acc["login_state"] = login_state
        synth = kind == "synthetic"
        acc["age"] = np.clip(np.where(r.random(n) < 0.08, r.integers(62, 84, n), r.gamma(4, 4.2, n) + 17), 18, 85).astype(int)
        acc["kyc_tier"] = r.choice([1, 2, 3], n, p=[0.12, 0.43, 0.45])
        new_sim = r.random(n) < (0.55 if synth else 0.50)
        acc["sim_age_days"] = np.where(new_sim, r.exponential(25, n), r.gamma(2, 600, n)).astype(int)
        new_bvn = r.random(n) < (0.50 if synth else 0.22)
        acc["bvn_age_days"] = np.where(new_bvn, r.exponential(40, n), r.gamma(3, 600, n)).astype(int)
        weak = r.random(n) < (0.45 if synth else 0.22)
        acc["liveness_score"] = np.clip(r.beta(14, 1.8, n) - weak * r.uniform(0.1, 0.45, n), 0.05, 1)
        acc["dob_match"] = r.random(n) > (0.28 if synth else 0.05)
        acc["onboarding"] = np.where(r.random(n) < 0.05, "agent", "app")
        # Bought identities keep their owners' real details. Fabricated ones need an address to
        # receive cards and a contact who will vouch for them, so those tend to be reused.
        acc["address"] = self._reused("addr", ids, 0.55 if synth else 0.12)
        acc["phone"] = self._reused("tel", ids, 0.20 if synth else 0.08)
        acc["next_of_kin"] = self._reused("kin", ids, 0.40 if synth else 0.10)
        self._watchlist(ids, opened, 0.10 if synth else 0.18)
        self.accounts.append(acc)
        self.labels.append(pd.DataFrame({"account_id": ids, "is_fraud": 1, "fraud_type": kind, "ring_id": ring_id,
                                         "role": roles, "archetype": archetype, "segment": "fraud"}))
        return ids, acc["kyc_tier"].to_numpy()

    def ring(self, no: int):
        r, days = self.rng, self.cfg.days
        launch = r.uniform(0, days - 6)
        # Rings adapt: crude phone farms give way to distributed and patient ones over time.
        t = launch / days
        p = (1 - t) * np.array([0.55, 0.30, 0.15]) + t * np.array([0.25, 0.40, 0.35])
        # Under the one-device rule, passing accounts around a phone farm stops paying off.
        adapted = launch >= DEVICE_RULE_DAY
        if adapted:
            p = p * np.array([0.5, 1.0, 1.0])
            p /= p.sum()
        kind = str(r.choice(["device_farm", "distributed", "low_and_slow"], p=p))
        probe_fails = r.random() < 0.15
        n = int(r.integers(2, 4)) if probe_fails else int(np.clip(r.lognormal(2.1, 0.5), 4, 28))

        # One probe account first; the rest follow in a burst once it has cashed out safely.
        gap = r.uniform(3, 11)
        spread = {"device_farm": 3, "distributed": 5, "low_and_slow": 11}[kind]
        opened = np.concatenate([[launch], launch + gap + r.exponential(spread, n - 1)])
        opened = opened[opened < days - 0.5]
        n = len(opened)
        roles = np.array(["probe"] + ["mule"] * (n - 1), dtype=object)
        if n >= 6:
            roles[1] = "collector"

        operator = str(r.choice(["yoruba", "igbo", "southsouth", "north"], p=[.38, .38, .14, .10]))
        careful = {"device_farm": 0.30, "distributed": 0.45, "low_and_slow": 0.62}[kind]
        people = []
        for _ in range(n):
            g = str(r.choice(GROUPS, p=[0.55, 0.17, 0.15, 0.13]))   # identities bought where people are poorest
            u = r.random()
            mode = "own" if u < careful else ("nickname" if u < careful + 0.15 else operator)
            people.append(self._person(g, mode, "partial" if r.random() < 0.05 else "ok"))
        state = "Lagos" if r.random() < NIBSS_LAGOS_SHARE else str(r.choice(["FCT", "Rivers", "Oyo", "Edo", "Ogun"]))
        ids, tier = self._fraud_accounts(n, opened, people, f"R{no:03d}", roles, kind, "mule", state)

        # Shared infrastructure.
        own_dev = np.array([f"dev_{i}" for i in ids], dtype=object)
        farm = self._new("dev_x", max(1, int(np.ceil(n / 4))))
        ring_ip = self._new("ip_x", 2)
        p_farm = {"device_farm": 0.92, "distributed": 0.22, "low_and_slow": 0.10}[kind]
        p_ip = {"device_farm": 0.60, "distributed": 0.22, "low_and_slow": 0.10}[kind]
        pinned = np.where(r.random(n) < p_farm, r.choice(farm, n), own_dev)
        for j in range(3):
            dev = pinned if adapted else np.where(r.random(n) < p_farm, r.choice(farm, n), own_dev)
            ip = np.where(r.random(n) < p_ip, r.choice(ring_ip, n), self._carrier_ip(n))
            self.logins.append(pd.DataFrame({"account_id": ids, "day": opened + (0.001 if j == 0 else r.exponential(5, n)),
                                             "device": dev, "ip": ip}))

        # Victim payments, sized so the mean loss per case tracks the NIBSS 2025 average.
        n_benef = {"device_farm": 2, "distributed": 3, "low_and_slow": 6}[kind]
        wallets = self._new("wallet_x", n_benef)
        vendors = np.array([f"vendor_{i}" for i in r.integers(0, 600, 3)], dtype=object)
        p_shared = {"device_farm": 0.75, "distributed": 0.60, "low_and_slow": 0.38}[kind]
        collector = ids[1] if n >= 6 else None

        def benef(acct, chan):
            m = len(acct)
            private = pd.Series(acct).to_numpy() + np.array([f"_c{j}" for j in r.integers(0, 4, m)], dtype=object)
            private = np.where(chan == "crypto", np.where(r.random(m) < 0.5, r.choice(vendors, m), pd.Series(acct).to_numpy() + "_w"), private)
            out = np.where((chan == "crypto") & (r.random(m) < p_shared), r.choice(wallets, m), private)
            if collector is not None:
                to_c = (chan == "transfer") & (r.random(m) < p_shared) & (acct != collector)
                out = np.where(to_c, collector, out)
            return out

        med_delay = {"device_farm": 0.012, "distributed": 0.03, "low_and_slow": 0.35}[kind]
        crypto_p = {"device_farm": 0.65, "distributed": 0.55, "low_and_slow": 0.33}[kind]
        rate = {"device_farm": 1.4, "distributed": 0.9, "low_and_slow": 0.40}[kind]
        A, D, V, PAY = [], [], [], []
        mean_loss = NIBSS_2025_LOSS_NGN / NIBSS_2025_CASES
        sigma = 1.25
        for i in range(n):
            start = opened[i] + r.exponential(1.5 if kind != "low_and_slow" else 5) + (1.0 if adapted else 0.0)  # wait out the cap
            life = r.uniform(6, 25) if kind != "low_and_slow" else r.uniform(20, 50)
            if i == 0:  # probe: a few tiny deposits, then real volume
                for d in np.sort(r.uniform(opened[0], opened[0] + gap, 3)):
                    A.append(ids[0]); D.append(d); V.append(r.uniform(1_000, 15_000)); PAY.append(self._new("p_x", 1)[0])
                start = opened[0] + gap
            for d in start + r.uniform(0, life, r.poisson(rate * life * r.gamma(3, 1 / 3))):
                d = self._clock([d], opened[i], 0.20)[0]
                case = mean_loss * r.lognormal(-sigma**2 / 2, sigma)
                victim = self._new("p_x", 1)[0]
                live = np.where(opened < d)[0]
                # Losses above the KYC ceiling are split, sometimes across sibling accounts.
                left, part, who = case, 0, i
                while left > 500 and part < 4:
                    a = min(left, TIER_CAP[tier[who]] * r.uniform(0.6, 1))
                    A.append(ids[who]); D.append(d + part * r.uniform(0.002, 0.03)); V.append(a); PAY.append(victim)
                    left -= a; part += 1
                    who = int(r.choice(live)) if len(live) and r.random() < 0.5 else i
        D = np.array(D); ok = D < days
        A = np.array(A, dtype=object)[ok]
        delay = med_delay * r.lognormal(0, 0.8, ok.sum())
        self._flows(A, D[ok], np.array(V)[ok], np.array(PAY, dtype=object)[ok], np.zeros(ok.sum(), bool), "transfer", delay,
                    crypto_p, benef, spend=(20, 1.2), fan=0.8)
        self._cover(ids, opened, {"device_farm": 0.05, "distributed": 0.12, "low_and_slow": 0.25}[kind])

    def _cover(self, ids, opened, rate):
        """Ordinary-looking activity: recruited owners using the account, or deliberate camouflage."""
        r, days = self.rng, self.cfg.days
        idx = np.repeat(np.arange(len(ids)), r.poisson(rate * np.minimum(ACTIVE_DAYS, days - opened)))
        day = opened[idx] + r.random(len(idx)) * np.minimum(ACTIVE_DAYS, days - opened[idx])
        day = self._clock(day, opened[idx], 0.05)
        own = r.random(len(idx)) < 0.3
        payer = ids[idx] + np.array([f"_p{j}" for j in r.integers(0, 6, len(idx))], dtype=object)
        self._flows(ids[idx], day, 10_000 * r.lognormal(0, 0.8, len(idx)), np.where(own, ids[idx] + "_self", payer), own,
                    "transfer", np.full(len(idx), 2.0), 0.02, self._legit_beneficiary)

    def synthetic_group(self, no: int):
        """Fabricated identities: patient, ordinary spending, then a loan that is cashed out."""
        r, days = self.rng, self.cfg.days
        n = int(r.choice([1, 2, 3, 4], p=[0.5, 0.25, 0.15, 0.10]))
        opened = r.uniform(0, days - 3) + np.concatenate([[0], r.exponential(4, n - 1)])
        opened = opened[opened < days - 0.5]
        n = len(opened)
        people = []
        for _ in range(n):
            g = str(r.choice(GROUPS))
            u = r.random()
            mode = "own" if u < 0.62 else ("nickname" if u < 0.82 else str(r.choice(GROUPS)))
            people.append(self._person(g, mode, str(r.choice(["ok", "partial", "bad"], p=[0.50, 0.38, 0.12]))))
        state = "Lagos" if r.random() < NIBSS_LAGOS_SHARE else str(r.choice(["FCT", "Rivers", "Oyo", "Kano"]))
        ids, tier = self._fraud_accounts(n, opened, people, f"S{no:03d}", "synthetic", "bust_out", "synthetic", state)
        shared, own = self._new("dev_x", 1)[0], np.array([f"dev_{i}" for i in ids], dtype=object)
        pinned = np.where(r.random(n) < 0.45, shared, own)
        for j in range(3):
            dev = pinned if opened[0] >= DEVICE_RULE_DAY else np.where(r.random(n) < 0.45, shared, own)
            self.logins.append(pd.DataFrame({"account_id": ids, "day": opened + (0.001 if j == 0 else r.exponential(8, n)),
                                             "device": dev, "ip": self._carrier_ip(n)}))
        self._cover(ids, opened, 0.22)
        bust = self._clock(opened + r.uniform(8, 35, n), opened, 0.10)
        ok = bust < days
        if ok.any():
            amt = np.minimum(r.lognormal(np.log(120_000), 0.6, n), TIER_CAP[tier])[ok]
            lender = np.array([f"lender_{i}" for i in r.integers(0, 12, ok.sum())], dtype=object)
            wallet = self._new("wallet_x", 1)[0]
            self._flows(ids[ok], bust[ok], amt, lender, np.zeros(ok.sum(), bool), "loan", 0.08, 0.45,
                        lambda a, c: np.where(c == "crypto", wallet, self._legit_beneficiary(a, c)), spend=(20, 1.2))

    def legit_loans(self):
        """Honest borrowers, so a loan alone is not a giveaway."""
        r = self.rng
        acc = self.accounts[0]
        pick = acc.sample(frac=0.10, random_state=self.cfg.seed)
        day = self._clock(pick["opened_day"] + r.uniform(5, 50, len(pick)), pick["opened_day"], 0.05)
        ok = day < self.cfg.days
        pick, day = pick[ok], day[ok]
        amt = np.minimum(r.lognormal(np.log(60_000), 0.7, len(pick)), TIER_CAP[pick["kyc_tier"].to_numpy()])
        lender = np.array([f"lender_{i}" for i in r.integers(0, 12, len(pick))], dtype=object)
        self._flows(pick["account_id"].to_numpy(), day, amt, lender, np.zeros(len(pick), bool), "loan",
                    r.exponential(2, len(pick)), 0.02, self._legit_beneficiary)

    @staticmethod
    def _apply_device_cap(tx, logins):
        """From July, transfers in the first 24 hours on a new device are capped for everyone."""
        first = logins.drop_duplicates(["account_id", "device"])[["account_id", "day"]].assign(active=lambda d: d.day)
        last = pd.merge_asof(tx[["account_id", "day"]], first, on="day", by="account_id")["active"].to_numpy()
        capped = (tx.direction == "out").to_numpy() & (tx.day.to_numpy() >= DEVICE_RULE_DAY) & (tx.day.to_numpy() - last < 1)
        tx.loc[capped, "amount"] = tx.loc[capped, "amount"].clip(upper=NEW_DEVICE_CAP_NGN)
        return tx

    def run(self) -> dict[str, pd.DataFrame]:
        self.legit()
        self.legit_loans()
        for i in range(self.cfg.n_rings):
            self.ring(i)
        for i in range(self.cfg.n_synthetic_groups):
            self.synthetic_group(i)
        tx = pd.concat(self.tx, ignore_index=True)
        tx = tx[tx["day"] < self.cfg.days].sort_values("day", kind="stable", ignore_index=True)
        tx["amount"] = tx["amount"].round(2)
        tx["own_name"] = tx["own_name"].astype(bool)
        logins = pd.concat(self.logins, ignore_index=True)
        logins = logins[logins["day"] < self.cfg.days].sort_values("day", kind="stable", ignore_index=True)
        tx = self._apply_device_cap(tx, logins)
        watch = pd.concat(self.watch, ignore_index=True).sort_values("day", kind="stable", ignore_index=True)
        # Shuffle public IDs so that an account's number says nothing about its label.
        accounts = pd.concat(self.accounts, ignore_index=True)
        labels = pd.concat(self.labels, ignore_index=True)
        perm = self.rng.permutation(len(accounts))
        remap = dict(zip(accounts["account_id"], [f"NG{i:06d}" for i in perm]))
        for df in (accounts, labels, logins, tx, watch):
            df["account_id"] = df["account_id"].map(remap)
        cp = tx["counterparty"]
        tx["counterparty"] = cp.map(remap).fillna(cp)
        return {"accounts": accounts.sort_values("opened_day", ignore_index=True), "logins": logins,
                "transactions": tx, "labels": labels, "watchlist": watch}


def generate(cfg: GenConfig = GenConfig()) -> dict[str, pd.DataFrame]:
    return Generator(cfg).run()


def calibration_summary(data: dict[str, pd.DataFrame]) -> dict:
    """How the generated world compares with the public anchors."""
    lab, tx = data["labels"], data["transactions"]
    fraud = lab.loc[lab.is_fraud == 1, "account_id"]
    victim = tx[tx.account_id.isin(lab.loc[lab.fraud_type == "mule", "account_id"]) & tx.counterparty.str.startswith("p_x")]
    cases = victim.groupby("counterparty")["amount"].sum()
    states = data["accounts"].set_index("account_id").loc[fraud, "login_state"]
    return {
        "accounts": int(len(lab)), "transactions": int(len(tx)), "fraud_accounts": int(len(fraud)),
        "mule_accounts": int((lab.fraud_type == "mule").sum()), "synthetic_accounts": int((lab.fraud_type == "synthetic").sum()),
        "rings": int(lab.loc[lab.fraud_type == "mule", "ring_id"].nunique()), "fraud_prevalence": float(lab.is_fraud.mean()),
        "mean_loss_per_case_ngn": float(cases[cases > 15_000].mean()), "nibss_2025_mean_loss_ngn": NIBSS_2025_LOSS_NGN / NIBSS_2025_CASES,
        "lagos_share_of_fraud": float((states == "Lagos").mean()), "nibss_2025_lagos_share": NIBSS_LAGOS_SHARE,
    }
