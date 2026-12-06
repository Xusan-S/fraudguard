"""Demo presentation: the browser plays the demo in the REAL app (uvicorn + the trained models), step by step.

Every action is shown first: the field it touches is highlighted and the rest of the page is darkened,
a caption says what will happen. Nothing happens until you click "Next" (or press Space / Right arrow /
PageDown, so a presenter remote works too). Then the script does the action in the real interface.
The list of scenarios on the left: click any scenario to jump to it (the demo is reset first).
Every result is checked like an autotest: PASS / FAIL in the list and in the terminal.

    pip install -r requirements-demo.txt && python -m playwright install chromium   # once
    python -m simulator.generate                                      # data/v2, if not there yet
    python -m tests.demo_presentation                                 # starts the app if it is not running

Options: --auto (no waiting, a quick check before the rehearsal), --headless, --url, --start N (scenario).
Not a pytest file: it needs data/v2, all model files and a browser. The app's code is not changed:
the panels are added to the page by the browser only.
"""
import argparse
import asyncio
import re
import socket
import subprocess
import sys
import time

from playwright.async_api import async_playwright

URL = "http://127.0.0.1:8000"
STUDENT, PENSIONER = "u01180", "u02311"

PRESENTER_JS = r"""
(() => {
 const install = () => {
  if (window.__presenter) return;
  const css = `
    body { padding-left:276px !important; padding-bottom:190px !important; }
    #__spot { position:fixed; z-index:99990; pointer-events:none; border-radius:12px; display:none;
              box-shadow:0 0 0 4px #f79009, 0 0 0 9999px rgba(16,24,40,.62); transition:all .25s ease; }
    #__side { position:fixed; left:0; top:0; bottom:0; width:262px; z-index:99999; overflow:auto;
              background:#101828; color:#e4e7ec; font:14px/1.35 system-ui,sans-serif; padding:16px 12px; }
    #__side h3 { margin:0 0 10px 6px; font-size:13px; letter-spacing:.06em; color:#98a2b3; text-transform:uppercase; }
    #__side .it { display:flex; gap:8px; align-items:flex-start; padding:8px 8px; border-radius:8px; cursor:pointer; margin:2px 0; }
    #__side .it:hover { background:#1d2939; }
    #__side .it.cur { background:#1849a9; color:#fff; }
    #__side .n { min-width:20px; color:#98a2b3; font-weight:600; }
    #__side .it.cur .n { color:#fff; }
    #__side .st { margin-left:auto; font-weight:700; }
    #__side .st.pass { color:#47cd89; } #__side .st.fail { color:#f97066; }
    #__pp { position:fixed; left:calc(50% + 131px); bottom:18px; transform:translateX(-50%); z-index:99999;
            width:min(820px, calc(100vw - 300px)); background:#101828; color:#fff; border-radius:14px;
            box-shadow:0 10px 30px rgba(0,0,0,.4); font:15px/1.45 system-ui,sans-serif; padding:14px 18px; }
    #__pp .s { color:#98a2b3; font-size:12px; margin-bottom:4px; }
    #__pp .t { font-weight:700; font-size:17px; margin-bottom:4px; }
    #__pp .x { color:#e4e7ec; }
    #__pp .row { display:flex; justify-content:space-between; align-items:center; margin-top:10px; gap:12px; }
    #__pp button { background:#2e90fa; color:#fff; border:0; border-radius:10px; padding:9px 22px;
                   font:600 15px system-ui,sans-serif; cursor:pointer; }
    #__pp button[disabled] { background:#475467; cursor:default; }
    #__pp .k { color:#98a2b3; font-size:12px; }
    #__pp .ok { color:#47cd89; font-weight:700; } #__pp .bad { color:#f97066; font-weight:700; }
    #__pp .btns { display:flex; gap:8px; }
    #__pp button.back { background:#344054; }
    #__pp .more { color:#84caff; cursor:pointer; margin-left:8px; font-size:14px; white-space:nowrap; }
    #__pp .moretext { display:none; margin-top:8px; padding-top:8px; border-top:1px solid #344054; color:#d0d5dd; font-size:14px; }
    #__pp.open .moretext { display:block; }`;
  const style = document.createElement("style"); style.textContent = css; document.head.appendChild(style);
  const spot = document.createElement("div"); spot.id = "__spot"; document.body.appendChild(spot);
  const side = document.createElement("div"); side.id = "__side"; side.innerHTML = "<h3>Demo scenarios</h3><div id='__list'></div>";
  document.body.appendChild(side);
  const box = document.createElement("div"); box.id = "__pp";
  box.innerHTML = `<div class="s"></div><div class="t"></div><div class="x"></div>
    <div class="moretext"></div>
    <div class="row"><span class="k">Next: click · Space · → &nbsp; Back: ← &nbsp; more: i &nbsp;·&nbsp; or pick a scenario on the left</span>
      <span class="btns"><button class="back">◀ Back</button><button class="next">Next ▶</button></span></div>`;
  document.body.appendChild(box);
  const btn = box.querySelector("button.next"), back = box.querySelector("button.back");
  let resolve = null, pending = null, target = null;

  const answer = a => { if (resolve) { const r = resolve; resolve = null; btn.disabled = back.disabled = true; btn.textContent = "running…"; r(a); } else if (a.type === "goto") pending = a; };
  btn.addEventListener("click", () => answer({type: "next"}));
  back.addEventListener("click", () => answer({type: "back"}));
  const toggleMore = () => box.classList.toggle("open");
  window.addEventListener("keydown", e => {
    if (!resolve) return;
    if ([" ", "ArrowRight", "PageDown", "Enter"].includes(e.key)) { e.preventDefault(); e.stopPropagation(); answer({type: "next"}); }
    else if (["ArrowLeft", "PageUp"].includes(e.key) && !back.disabled) { e.preventDefault(); e.stopPropagation(); answer({type: "back"}); }
    else if (e.key === "i" && box.querySelector(".more")) { e.preventDefault(); toggleMore(); }
  }, true);

  // the highlight follows its element (scrolling, layout changes)
  const place = () => {
    if (target) {
      const el = document.querySelector(target);
      if (el) {
        const r = el.getBoundingClientRect(), p = 6;
        Object.assign(spot.style, {display: "block", left: (r.left - p) + "px", top: (r.top - p) + "px",
                                   width: (r.width + 2 * p) + "px", height: (r.height + 2 * p) + "px"});
      }
    } else spot.style.display = "none";
    requestAnimationFrame(place);
  };
  requestAnimationFrame(place);

  window.__presenter = {
    setList(items) {
      document.getElementById("__list").innerHTML = items.map((t, i) =>
        `<div class="it" data-k="${i}"><span class="n">${i}</span><span>${t}</span><span class="st" id="__st${i}"></span></div>`).join("");
      document.querySelectorAll("#__side .it").forEach(el => el.onclick = () => answer({type: "goto", k: +el.dataset.k}));
    },
    current(k) { document.querySelectorAll("#__side .it").forEach(el => el.classList.toggle("cur", +el.dataset.k === k)); },
    status(k, ok, tip) { const s = document.getElementById("__st" + k); if (s) { s.textContent = ok ? "✓" : "✗"; s.className = "st " + (ok ? "pass" : "fail"); s.title = tip || ""; } },
    show(where, title, text, sel, more, canBack, busy) {
      box.querySelector(".s").textContent = where;
      box.querySelector(".t").textContent = title;
      box.querySelector(".x").innerHTML = text + (more ? ` <span class="more">ⓘ more</span>` : "");
      box.querySelector(".moretext").innerHTML = more || "";
      box.classList.remove("open");
      const m = box.querySelector(".more"); if (m) m.onclick = toggleMore;
      btn.disabled = !!busy; btn.textContent = busy ? busy : "Next ▶"; back.disabled = !!busy || !canBack;
      target = sel || null;
      if (sel) { const el = document.querySelector(sel); if (el) el.scrollIntoView({behavior: "smooth", block: "center"}); }
    },
    wait() {
      if (pending) { const a = pending; pending = null; return Promise.resolve(a); }
      return new Promise(r => { resolve = r; });
    },
  };
 };
 if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", install); else install();
})();
"""


class Jump(Exception):
    """Go to scenario k; `at` = the step inside it to stop at (the steps before it are replayed fast)."""
    def __init__(self, k, at=0):
        self.k, self.at = k, at


class Demo:
    def __init__(self, page, auto, titles):
        self.page, self.auto, self.titles = page, auto, titles
        self.k = 0               # current scenario
        self.i = 0               # current step inside the scenario
        self.fast_until = 0      # steps before this one are replayed without waiting ("Back")
        self.steps = {}          # scenario -> number of steps (known after it was played once)
        self.ok = {}             # scenario -> list of check results

    # ---------- presenter
    @property
    def fast(self):
        return self.auto or self.i < self.fast_until

    async def pause(self, ms):
        await self.page.wait_for_timeout(min(ms, 250) if self.fast else ms)

    async def beat(self, title, text, sel=None, more=None):
        """Highlight `sel`, show the caption, wait for Next, Back or a jump to another scenario."""
        i, self.i = self.i, self.i + 1
        where = f"Scenario {self.k} of {len(self.titles) - 1}: {self.titles[self.k]} · step {i + 1}"
        can_back = self.k > 0 or i > 0
        busy = ("running…" if self.auto else "replaying…") if (self.auto or i < self.fast_until) else None
        await self.page.evaluate("([w, t, x, s, m, b, z]) => window.__presenter.show(w, t, x, s, m, b, z)",
                                 [where, title, text, sel, more, can_back, busy])
        if self.auto or i < self.fast_until:
            await self.page.wait_for_timeout(60 if i < self.fast_until else 150)
            return
        await self.page.wait_for_timeout(350)
        a = await self.page.evaluate("window.__presenter.wait()")
        if a["type"] == "goto":
            raise Jump(a["k"])
        if a["type"] == "back":
            if i > 0:
                raise Jump(self.k, i - 1)
            prev = self.k - 1  # first step of a scenario: back to the last step of the previous one
            raise Jump(prev, max(self.steps.get(prev, 1) - 1, 0))

    def check(self, name, text, expected):
        ok = expected in text  # case-sensitive: "Caught at step" must not match "Not caught"
        self.ok.setdefault(self.k, []).append(ok)
        if not (self.i < self.fast_until and not self.auto):  # not printed again when replayed by "Back"
            first = " ".join(text.split("\n")[1:3])[:100]
            print(f"{'PASS' if ok else 'FAIL'}  [{self.k}] {name:<46} expected '{expected}' | {first}", flush=True)
        return ok

    async def result(self, name, expected, explain, more=None):
        """Send is done: highlight the decision and check it. `more`: details shown on «ⓘ more»."""
        await self.pause(900)
        text = await self.page.inner_text("#result")
        ok = self.check(name, text, expected)
        mark = "<span class='ok'>PASS</span>" if ok else "<span class='bad'>FAIL</span>"
        await self.beat(f"Result: {text.splitlines()[1] if len(text.splitlines()) > 1 else ''}",
                        f"{explain} &nbsp;·&nbsp; check «{expected}»: {mark}", "#result", more)

    # ---------- actions in the real interface, each one shown first
    async def reset(self):
        await self.beat("Reset demo", "Every scenario starts from the same state: balances and histories as at the start.", "#reset")
        await self.page.click("#reset")
        await self.pause(700)

    async def model(self, name, label):
        await self.beat(f"Model: {label}", "Every operation is scored by this model before it goes through.", "#model")
        await self.page.select_option("#model", name)
        await self.pause(500)

    async def client(self, uid, label, text=""):
        await self.beat(f"Client: {label}", text or "The demo clients are real honest clients from the test data.", "#client")
        await self.page.select_option("#client", uid)
        await self.pause(700)

    async def select(self, sel, value, title, text=""):
        await self.beat(title, text, sel)
        await self.page.select_option(sel, value)
        await self.pause(300)

    async def click(self, sel, title, text=""):
        await self.beat(title, text, sel)
        await self.page.click(sel)
        await self.pause(400)

    async def type_amount(self, value, title=None, text=""):
        await self.beat(title or f"Amount: {value:,} UZS".replace(",", " "), text, "#amount")
        await self.page.fill("#amount", "")
        await self.page.locator("#amount").press_sequentially(str(value), delay=0 if self.fast else 55)

    async def new_merchant(self, on, title):
        await self.beat(title, "", "#newmerchant")
        if await self.page.is_checked("#newmerchant") != on:
            await self.page.click("#newmerchant")

    async def send(self):
        await self.click("#send", "Send", "The model scores the operation now.")

    async def balance(self):
        return float(re.sub(r"[^\d.]", "", await self.page.inner_text("#balance")))

    async def known_recipient(self, kind):
        return await self.page.evaluate(
            "k => [...document.querySelectorAll('#recipient option')].find(o => o.textContent.includes(k)).value", kind)


# ======================================================================== scenarios
TITLES = ["Start", "A normal day", "Stolen account", "Loan in the client's name", "Card testing",
          "The price of caution", "A scheme never seen in training", "Rules still matter",
          "Limitation: the 1-sum check", "Pensioner: why GRU asks first", "Summary"]


async def s0_start(d):
    await d.beat("FraudGuard — mini bank demo",
                 "This is the real app: a FastAPI server with our trained models. Every operation is scored "
                 "<b>before</b> it goes through. The final model is <b>GRU</b> (chosen on validation).", "#models")
    await d.beat("Demo conditions",
                 "Here we play the fraudster's conditions: a new device, a VPN, another city, night time.", "#device")


async def s1_normal(d):
    await d.reset()
    await d.model("gru", "GRU")
    await d.client(STUDENT, "Student")
    await d.select("#type", "card_payment", "Type: card payment")
    await d.select("#category", "cafe", "Merchant: cafe")
    await d.type_amount(30000)
    await d.send()
    await d.result("normal cafe payment", "Approved", "Nothing unusual: the payment goes through.",
                   more="The score comes from the client's own history: amount vs the usual, merchant, device, time, city. Nothing stands out. Usual payments: no false alarms by any model in our tests.")


async def s2_theft(d):
    await d.reset()
    await d.model("gru", "GRU")
    await d.client(STUDENT, "Student")
    await d.select("#device", "new", "Device: a new device", "The fraudster logs in from his own phone.")
    await d.select("#network", "vpn", "Network: VPN", "…through a VPN…")
    await d.click("[data-hour='3']", "Time: 03:00", "…at night.")
    await d.select("#type", "p2p_transfer", "Type: transfer to a person")
    await d.select("#recipient", "new", "Recipient: a new person", "Somebody the client never paid.")
    await d.click("[data-share='0.95']", "Amount: 95% of the balance")
    await d.send()
    await d.result("stolen account blocked", "Blocked", "Blocked with the reasons. Outgoing operations are frozen.",
                   more="Signals: a device never seen before, VPN, 03:00, 95% of the balance, a new recipient. All five models block this on all four demo clients; on the test data GRU stops 100% of known attacks.")
    await d.click("#notme", "The bank calls: «It was NOT me»",
                  "The client says it was not them: the operation is cancelled and the fraudster's device is blocked.")
    await d.result("'not me' blocks the device", "is blocked", "The money stayed; the device can do nothing any more.",
                   more="Why the freeze matters: blocked attempts are not in the history, so without it the fraudster could simply retry ~30 minutes later and pass. The client's own phone is never blocked.")


async def s3_loan(d):
    await d.reset()
    await d.model("gru", "GRU")
    await d.client(STUDENT, "Student")
    await d.select("#incomekind", "microloan", "Incoming money: a micro-loan",
                   "A fraudster takes a loan with the client's stolen data.")
    await d.beat("Amount: 5 000 000 UZS", "", "#incomeamount")
    await d.page.fill("#incomeamount", "")
    await d.page.locator("#incomeamount").press_sequentially("5000000", delay=0 if d.fast else 40)
    await d.click("#receive", "Receive", "Incoming money is not scored, but the model sees it in the history.")
    await d.select("#type", "p2p_transfer", "Type: transfer to a person", "Minutes later…")
    await d.select("#recipient", "new", "Recipient: a new person")
    await d.type_amount(4500000)
    await d.send()
    await d.result("loan in your name blocked", "Blocked", "A fresh loan sent straight to a stranger looks like this scheme.",
                   more="Incoming money is not scored but stays in the history. In our data 13.7% of operations within an hour after incoming money are fraud (loan_in_your_name). Logistic regression misses this from the client's own phone (1 of 4 demo clients).")


async def s4_card_testing(d):
    await d.reset()
    await d.model("gru", "GRU")
    await d.client(STUDENT, "Student")
    await d.select("#device", "new", "Device: a new device")
    await d.select("#network", "vpn", "Network: VPN")
    await d.select("#type", "card_payment", "Type: card payment")
    await d.select("#category", "online_shop", "Merchant: online shop")
    await d.new_merchant(True, "A shop the client never paid before")
    await d.type_amount(3000, None, "A small payment to check that the stolen card works.")
    await d.send()
    await d.result("card testing: first check blocked", "Blocked", "Stopped at the very first check, before the big purchase.",
                   more="Card testing in our data: small online payments from the attacker's device and network, then a big purchase. Stopped before any real money was spent.")
    await d.click("#notme", "«It was NOT me»", "The device is blocked.")


async def s5_price(d):
    await d.reset()
    await d.model("gru", "GRU")
    await d.client(STUDENT, "Student")
    await d.select("#type", "p2p_transfer", "Type: transfer to a person", "This time it is the honest client.")
    await d.select("#recipient", "new", "Recipient: a new person")
    await d.click("[data-share='0.5']", "Amount: half of the balance")
    await d.send()
    await d.result("honest 50% blocked by GRU", "Blocked",
                   "GRU is cautious: big transfers to new people are how social engineering looks.",
                   more="The price of caution: on the test data GRU blocks 86% of honest large transfers to new recipients (MLP 80%, logistic regression 16%). In exchange it stops 98–100% of fraud to new people. On average only 1% of honest operations are blocked.")
    await d.click("#confirm", "The bank calls: «It was me»", "The client confirms, and the blocked transfer is made.")
    await d.result("'it was me' makes the transfer", "Made after confirmation", "The client loses time, not money.",
                   more="In a bank the confirmation goes through a separate channel: a call to the client's number. The blocked operation is made once; the next ones are checked by the model again.")
    await d.reset()
    await d.model("logreg", "Logistic regression", )
    await d.client(STUDENT, "Student")
    await d.select("#type", "p2p_transfer", "Same transfer, other model")
    await d.select("#recipient", "new", "Recipient: a new person")
    await d.click("[data-share='0.5']", "Amount: half of the balance")
    await d.send()
    await d.result("same transfer approved by logreg", "Approved",
                   "Logistic regression lets it through — and misses most social engineering.",
                   more="Logistic regression learned «fraud = a foreign device»: its strongest weight is the device age (−2.19), the amount weight is even negative. From the client's own phone it lets almost anything through: it stops only 24% of social engineering attacks.")


async def s6_new_scheme(d):
    await d.model("logreg", "Logistic regression")
    await d.select("#scenario", "social_engineering", "Play an attack: social engineering",
                   "A real attack from the test data. This scheme was <b>hidden from training</b>.")
    await d.select("#victim", "0", "Victim 1")
    await d.click("#play", "Play it through the selected model")
    await d.result("social engineering: logreg misses", "Not caught", "Logistic regression does not stop it.",
                   more="Social engineering was hidden from training: the victim is talked into sending the money from their own phone. Logistic regression stops 24% of these attacks on the test data.")
    await d.model("gru", "GRU")
    await d.click("#play", "Same attack through GRU")
    await d.result("social engineering: GRU catches", "Caught at step", "GRU stops it at the first step.",
                   more="GRU looks at the sequence of the last 20 operations. On the test data it stops 95% of social engineering attacks and 66% of all attacks of new schemes (PR-AUC is low, 0.12, but most attacks are stopped). This victim is a typical case.")


async def s7_rules(d):
    await d.reset()
    await d.model("rules", "Rules")
    await d.client(STUDENT, "Student")
    await d.select("#type", "card_payment", "Card payment in a cafe in Tashkent")
    await d.select("#category", "cafe", "Merchant: cafe")
    await d.type_amount(30000)
    await d.send()
    await d.select("#city", "Istanbul", "City: Istanbul — two minutes later", "Impossible travel.")
    await d.select("#type", "p2p_transfer", "Type: transfer to a person")
    await d.select("#recipient", "new", "Recipient: a new person")
    await d.type_amount(int(await d.balance() * 0.6), "Amount: 60% of the balance")
    await d.send()
    await d.result("rules block impossible travel", "Blocked",
                   "Rules react to impossible travel. The trained models learned to ignore it: VPN users «teleport» all the time.",
                   more="Rules add 0.3–0.6 to the score for impossible travel. The trained models barely react: in our data honest «teleports» (a VPN switched on and off) outnumber fraud 65 to 1, so the signal looks honest. Fix (future work): measure speed only between trusted locations.")


async def s8_penny(d):
    await d.reset()
    await d.model("gru", "GRU")
    await d.client(STUDENT, "Student")
    await d.select("#type", "p2p_transfer", "Type: transfer to a person",
                   "The fraudster asks the victim to «check the card number» first.")
    await d.select("#recipient", "new", "Recipient: a new person")
    await d.type_amount(1, "Amount: 1 UZS")
    await d.send()
    await d.result("1 sum to a new person approved", "Approved", "One sum goes through — now the person is «known».",
                   more="The 1-sum transfer creates the recipient in the client's history. From now on every model treats him as somebody the client already pays.")
    newest = await d.known_recipient("new today")
    await d.select("#recipient", newest, "Recipient: the same person, now «known»")
    await d.type_amount(int(await d.balance() * 0.9), "Amount: 90% of the balance")
    await d.send()
    await d.result("then 90% to him approved (limitation)", "Approved",
                   "This is a real limitation: the feature «new recipient» does not look at the amount. In our Challenges.",
                   more="The feature «new recipient» ignores the amount. Fix (future work): compare with the largest amount ever sent to this person — it needs retraining all models, so we show it as a limitation. On MLP the same trick works with 1 000 sum.")


async def s9_pensioner(d):
    await d.reset()
    await d.model("gru", "GRU")
    await d.client(PENSIONER, "Pensioner",
                   "Yesterday he already sent money to two strangers within minutes.")
    await d.select("#type", "p2p_transfer", "Type: transfer to a person")
    await d.select("#recipient", "new", "Recipient: a new person")
    await d.click("[data-share='0.5']", "Amount: half of the balance")
    await d.send()
    await d.result("pensioner 50% blocked by GRU", "Blocked", "GRU sees a series of transfers to new people and asks first.",
                   more="This client usually pays people once a month, but on 28 November sent money to two strangers within 6 minutes. A third new recipient in two days looks like a series. On the test data GRU blocks pensioners' 1st transfer to a new person in 9% of cases, the 3rd and later in 28%.")
    await d.click("#confirm", "«It was me»", "The client confirms.")
    await d.result("pensioner confirms, transfer made", "Made after confirmation", "The money goes.",
                   more="The honest client loses time, not money. Small transfers to new people pass for 91% of pensioners on the test data; big ones need a confirmation about half of the time.")


async def s10_summary(d):
    await d.beat("That's the demo",
                 "Known schemes: GRU 0.98 PR-AUC, every known attack stopped. New schemes: PR-AUC 0.12, but GRU still "
                 "stops 2 of 3 attacks. Limits: split payments, the 1-sum check, card-present fraud. "
                 "Pick any scenario on the left to show it again.", "#models")


SCENARIOS = [s0_start, s1_normal, s2_theft, s3_loan, s4_card_testing, s5_price, s6_new_scheme,
             s7_rules, s8_penny, s9_pensioner, s10_summary]


async def run(page, auto, start):
    d = Demo(page, auto, TITLES)
    await page.evaluate("t => window.__presenter.setList(t)", TITLES)
    k, at = start, 0
    while k < len(SCENARIOS):
        d.k, d.i, d.fast_until = k, 0, at
        await page.evaluate("k => window.__presenter.current(k)", k)
        d.ok[k] = []
        try:
            await SCENARIOS[k](d)
            d.steps[k] = d.i
            if d.ok[k]:
                await page.evaluate("([k, ok]) => window.__presenter.status(k, ok)", [k, all(d.ok[k])])
            k, at = k + 1, 0
            if k == len(SCENARIOS) and not auto:  # the end: wait, a click on the list starts any scenario again
                d.k, d.i, d.fast_until = len(SCENARIOS) - 1, d.i, 0
                try:
                    await d.beat("Finished", "Pick a scenario on the left to show it again, or close the browser.")
                    break
                except Jump as j:
                    k, at = j.k, j.at
        except Jump as j:
            k, at = j.k, j.at
    checks = [ok for v in d.ok.values() for ok in v]
    print(f"\n{sum(checks)} passed, {len(checks) - sum(checks)} failed")
    return 0 if all(checks) else 1


def port_open(url):
    host, port = re.match(r"https?://([^:/]+):?(\d+)?", url).groups()
    try:
        with socket.create_connection((host, int(port or 80)), timeout=0.5):
            return True
    except OSError:
        return False


async def main():
    p = argparse.ArgumentParser(description="FraudGuard demo, step by step on click")
    p.add_argument("--auto", action="store_true", help="do not wait for clicks (quick check)")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--url", default=URL)
    p.add_argument("--start", type=int, default=0, help="scenario to start from")
    a = p.parse_args()

    server = None
    if not port_open(a.url):
        print("Starting the app: uvicorn app.main:app", flush=True)
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", a.url.rsplit(":", 1)[-1]])
        for _ in range(60):
            if port_open(a.url):
                break
            time.sleep(0.5)
    try:
        async with async_playwright() as pw:
            # Windows/Linux: a maximized window. macOS ignores --start-maximized, so give the window a size there
            # (fits a 13" MacBook; the page fills the window).
            window = ["--window-size=1440,880"] if sys.platform == "darwin" else ["--start-maximized"]
            browser = await pw.chromium.launch(headless=a.headless, args=window,
                                               slow_mo=0 if a.auto else 80)
            context = await browser.new_context(no_viewport=not a.headless,
                                                viewport={"width": 1600, "height": 900} if a.headless else None)
            await context.add_init_script(PRESENTER_JS)
            page = await context.new_page()
            page.on("dialog", lambda dlg: asyncio.ensure_future(dlg.dismiss()))
            await page.goto(a.url)
            await page.wait_for_selector("#models")
            await page.evaluate(PRESENTER_JS)  # in case the page was already loaded
            await page.wait_for_timeout(800)
            code = await run(page, a.auto, a.start)
            await browser.close()
            return code
    finally:
        if server:
            server.terminate()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
