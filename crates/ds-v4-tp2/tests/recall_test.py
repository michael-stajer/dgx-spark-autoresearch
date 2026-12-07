#!/usr/bin/env python3
"""Long-prompt recall test for the DeepSeek-V4 engine (stdlib only).

Hides 5 access codes at 10/30/50/70/90% depth in filler text and asks for all of them.
Usage: recall_test.py URL [approx_tokens ...]   (set RECALL_KEY to send a Bearer key)
"""
import json, os, random, sys, time, urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8010"
SIZES = [int(x) for x in sys.argv[2:]] or [1200, 2900, 6000, 11000, 28000, 58000]

SENTENCES = [
    "The harbor town woke slowly as fishing boats returned with the morning catch.",
    "Engineers measured the bridge deflection twice a day during the cold season.",
    "A small bakery on the corner sold rye bread, almond cakes and strong coffee.",
    "The committee postponed its vote because two members were travelling abroad.",
    "Rainfall in the valley was lower than average for the third year running.",
    "Students in the evening class practised chemistry problems on old slate boards.",
    "The museum moved its collection of maps into a room with better humidity control.",
    "Farmers rotated barley and clover to keep the soil rich without extra fertilizer.",
    "A freight train passed the station at noon, carrying timber and steel coils.",
    "The library extended its opening hours during the examination period.",
    "Volunteers repaired the hiking trail after a storm brought down several pines.",
    "The orchestra rehearsed a new symphony that mixed folk melodies with brass fanfares.",
    "Market prices for copper rose after a strike closed two large mines.",
    "The old lighthouse keeper wrote daily notes about wind, tide and passing ships.",
    "A software team rewrote the billing module to remove a rounding error.",
    "Cyclists gathered at dawn for a long ride along the coastal road.",
    "The village council approved a plan to plant oak trees along the main street.",
    "Researchers counted migrating birds from a hide near the salt marsh.",
    "The ferry schedule changed in winter, with fewer crossings after dark.",
    "A potter fired a batch of blue glazed bowls in the wood-burning kiln.",
]
NAMES = ["Amber", "Basalt", "Cobalt", "Dune", "Ember"]


def build(n_tokens, seed):
    rnd = random.Random(seed)
    codes = {nm: f"{rnd.randint(1000, 9999)}-{rnd.choice('KLMNPQRSTV')}{rnd.randint(10, 99)}" for nm in NAMES}
    n_chars = int(n_tokens * 4.6)
    filler = []
    total = 0
    while total < n_chars:
        s = rnd.choice(SENTENCES)
        filler.append(s)
        total += len(s) + 1
    for i, nm in enumerate(NAMES):
        at = int(len(filler) * (0.1 + 0.2 * i))
        filler.insert(at, f"Note for the record: the access code for the {nm} vault is {codes[nm]}.")
    doc = " ".join(filler)
    q = ("Read the document below. It contains exactly five access codes for vaults named "
         "Amber, Basalt, Cobalt, Dune and Ember.\n\n<document>\n" + doc + "\n</document>\n\n"
         "List the access code of each of the five vaults, one per line, as 'Name: code'. Give only the list.")
    return q, codes


def ask(prompt, max_tokens=200):
    body = {"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": {"thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": "Bearer " + os.environ["RECALL_KEY"]} if os.environ.get("RECALL_KEY") else {})})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    return out, time.time() - t0


def main():
    results = []
    for n in SIZES:
        prompt, codes = build(n, seed=n)
        try:
            out, dt = ask(prompt)
        except Exception as e:  # noqa: BLE001
            print(f"[recall] ~{n} tok: ERROR {e}", flush=True)
            results.append((n, -1))
            continue
        text = out["choices"][0]["message"].get("content") or ""
        ptoks = out.get("usage", {}).get("prompt_tokens")
        found = sum(1 for nm, c in codes.items() if c in text)
        results.append((n, found))
        print(f"[recall] prompt_tokens={ptoks} found={found}/5 time={dt:.1f}s answer={text.strip()[:160]!r}", flush=True)
    print("[recall] SUMMARY " + " ".join(f"{n}:{f}/5" for n, f in results), flush=True)


if __name__ == "__main__":
    main()
