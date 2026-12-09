/* IPL Match Intelligence web app: a dependency-free client for the hosted model API.
 * Override the backend for local work with ?api=http://localhost:8000 */
(() => {
  "use strict";
  const DEFAULT_API = "https://simply-mihir-ipl-analytics-api.hf.space";
  const API = (new URLSearchParams(location.search).get("api") || DEFAULT_API).replace(/\/$/, "");

  const TEAMS = {
    "Chennai Super Kings": ["CSK", "#f9cd05"], "Mumbai Indians": ["MI", "#2563eb"],
    "Royal Challengers Bengaluru": ["RCB", "#dc2626"], "Kolkata Knight Riders": ["KKR", "#7c3aed"],
    "Delhi Capitals": ["DC", "#1d4ed8"], "Punjab Kings": ["PBKS", "#e11d48"],
    "Rajasthan Royals": ["RR", "#ec4899"], "Sunrisers Hyderabad": ["SRH", "#f97316"],
    "Gujarat Titans": ["GT", "#38bdf8"], "Lucknow Super Giants": ["LSG", "#06b6d4"],
  };

  /* ---- team themes: [name, bg, bg2, ar, lr, l2r, g1, g2, h1, h2, b1, b2, a, mid, deep, l, l2, l3, l4] ---- */
  const K = ["bg","bg2","ar","lr","l2r","g1","g2","h1","h2","b1","b2","a","mid","deep","l","l2","l3","l4"];
  const THEMES = {
    "Chennai Super Kings": ["#1a1300","#4a3a00","234,179,8","250,204,21","253,224,71","#eab308","#0ea5e9","#fde047","#f59e0b","#a16207","#713f12","#a16207","#713f12","#422006","#facc15","#fde047","#fef08a","#fef9c3"],
    "Mumbai Indians": ["#030b1f","#0f2a6b","37,99,235","96,165,250","147,197,253","#1d4ed8","#fbbf24","#fcd34d","#f59e0b","#1d4ed8","#1e3a8a","#1d4ed8","#1e3a8a","#0a1650","#60a5fa","#93c5fd","#bfdbfe","#dbeafe"],
    "Royal Challengers Bengaluru": ["#150407","#5b0f14","220,38,38","248,113,113","252,165,165","#dc2626","#fbbf24","#fcd34d","#fbbf24","#b91c1c","#7f1d1d","#b91c1c","#7f1d1d","#450a0a","#f87171","#fca5a5","#fecaca","#fee2e2"],
    "Kolkata Knight Riders": ["#0d0618","#34186b","124,58,237","167,139,250","196,181,253","#7c3aed","#fbbf24","#fcd34d","#f59e0b","#6d28d9","#4c1d95","#6d28d9","#4c1d95","#2e1065","#a78bfa","#c4b5fd","#ddd6fe","#ede9fe"],
    "Delhi Capitals": ["#040f2b","#12408f","59,130,246","96,165,250","147,197,253","#3b82f6","#ef4444","#fca5a5","#f87171","#1d4ed8","#1e3a8a","#1d4ed8","#1e3a8a","#0a1650","#60a5fa","#93c5fd","#bfdbfe","#dbeafe"],
    "Rajasthan Royals": ["#18051a","#6b1250","219,39,119","244,114,182","249,168,212","#db2777","#3b82f6","#f9a8d4","#f472b6","#be185d","#831843","#be185d","#831843","#500724","#f472b6","#f9a8d4","#fbcfe8","#fce7f3"],
    "Punjab Kings": ["#170506","#5e0d12","239,68,68","248,113,113","252,165,165","#ef4444","#e5e7eb","#fecaca","#f87171","#b91c1c","#7f1d1d","#b91c1c","#7f1d1d","#450a0a","#f87171","#fca5a5","#fecaca","#fee2e2"],
    "Sunrisers Hyderabad": ["#1a0a02","#6b2a06","249,115,22","251,146,60","253,186,116","#f97316","#fbbf24","#fdba74","#fb923c","#c2410c","#7c2d12","#c2410c","#7c2d12","#431407","#fb923c","#fdba74","#fed7aa","#ffedd5"],
    "Gujarat Titans": ["#050a1a","#122a5e","14,165,233","56,189,248","125,211,252","#0ea5e9","#d4a017","#fcd34d","#f59e0b","#0369a1","#0c4a6e","#0369a1","#0c4a6e","#082f49","#38bdf8","#7dd3fc","#bae6fd","#e0f2fe"],
    "Lucknow Super Giants": ["#04141a","#0c4a5c","6,182,212","34,211,238","103,232,249","#06b6d4","#f97316","#fdba74","#fb923c","#0e7490","#164e63","#0e7490","#164e63","#083344","#22d3ee","#67e8f9","#a5f3fc","#cffafe"],
  };
  let myTeam = "Mumbai Indians";
  function applyTheme(team) {
    const t = THEMES[team]; if (!t) return;
    myTeam = team;
    const bk = document.getElementById("backing"); if (bk) bk.textContent = team;
    K.forEach((k, i) => document.documentElement.style.setProperty("--" + k, t[i]));
    document.querySelectorAll("#teampick button").forEach((b) => b.classList.toggle("on", b.dataset.team === team));
    try { localStorage.setItem("ipl-team", team); } catch (_) {}
  }
  const ACTIVE = Object.keys(TEAMS);
  const PRIORITY_VENUES = [
    "Wankhede Stadium", "M Chinnaswamy Stadium", "MA Chidambaram Stadium", "Eden Gardens", "Arun Jaitley Stadium",
    "Narendra Modi Stadium", "Rajiv Gandhi International Stadium", "Sawai Mansingh Stadium",
  ];
  const PRESETS = [
    { name: "Last-over thriller (18 off 6)", chase: "Royal Challengers Bengaluru", bowl: "Chennai Super Kings", venue: "M Chinnaswamy Stadium", target: 204, over: 19, ball: 0, score: 186, wkts: 5 },
    { name: "Wankhede cruise (134/3 after 14 overs)", chase: "Mumbai Indians", bowl: "Chennai Super Kings", venue: "Wankhede Stadium", target: 186, over: 14, ball: 0, score: 134, wkts: 3 },
    { name: "Chepauk collapse (94/6 chasing 172)", chase: "Kolkata Knight Riders", bowl: "Chennai Super Kings", venue: "MA Chidambaram Stadium", target: 172, over: 13, ball: 2, score: 94, wkts: 6 },
  ];
  const NB_CLASSES = [
    ["dot", "Dot", "#64748b"], ["1", "1 run", "#94a3b8"], ["2", "2 runs", "#38bdf8"], ["3+", "3+ runs", "#a78bfa"],
    ["four", "Four", "#10b981"], ["six", "Six", "#f9cd05"], ["wicket", "Wicket", "#ef4444"],
  ];

  let apiUp; const whenReady = new Promise((r) => { apiUp = r; });
  const $ = (id) => document.getElementById(id);
  const el = {
    status: $("status"), statusText: $("status-text"), chase: $("chase"), bowl: $("bowl"), venue: $("venue"),
    target: $("target"), over: $("over"), ball: $("ball"), score: $("score"), wkts: $("wkts"),
  };
  const pct = (v, d = 1) => (100 * v).toFixed(d) + "%";
  const abbr = (t) => (TEAMS[t] ? TEAMS[t][0] : t);
  const color = (t, fb = "#f9cd05") => (TEAMS[t] ? TEAMS[t][1] : fb);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function setStatus(kind, text, detail) {
    el.status.className = "pl big status " + kind;
    el.statusText.textContent = text;
    el.status.title = detail || text;
  }

  async function call(path, body, signal) {
    const res = await fetch(API + path, {
      method: body ? "POST" : "GET", signal,
      headers: body ? { "content-type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
    });
    if (!res.ok) {
      let detail = res.statusText;
      try { const j = await res.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail).slice(0, 160); } catch (_) {}
      throw new Error(`${res.status}: ${detail}`);
    }
    return res.json();
  }

  /* Free Hugging Face Spaces sleep when idle: poll /health until the model API answers. */
  async function waitForApi() {
    const t0 = Date.now();
    for (let attempt = 0; attempt < 40; attempt++) {
      try {
        const ctl = new AbortController();
        const timer = setTimeout(() => ctl.abort(), 12000);
        const h = await call("/health", null, ctl.signal);
        clearTimeout(timer);
        if (h.status === "ok") return h;
      } catch (_) { /* still waking */ }
      const s = Math.round((Date.now() - t0) / 1000);
      setStatus("wake", `Waking API… ${s}s`, "The free model server sleeps when idle; waking it can take up to a minute.");
      await sleep(3000);
    }
    throw new Error("The model API did not respond.");
  }

  function fillSelect(sel, values, selected) {
    sel.innerHTML = values.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join("");
    if (selected && values.includes(selected)) sel.value = selected;
  }

  function readState() {
    const target = +el.target.value;
    const over = +el.over.value, ball = +el.ball.value;
    return {
      chase: el.chase.value, bowl: el.bowl.value, venue: el.venue.value,
      target, over, ball: over >= 20 ? 0 : ball, balls: Math.min(120, over * 6 + ball), score: Math.min(+el.score.value, target + 6), wkts: +el.wkts.value,
    };
  }

  function syncOutputs() {
    const target = +el.target.value;
    el.score.max = target + 6;
    if (+el.score.value > target + 6) el.score.value = target + 6;
    $("o-target").textContent = target;
    el.ball.max = +el.over.value >= 20 ? 0 : 5;
    if (+el.ball.value > +el.ball.max) el.ball.value = el.ball.max;
    $("o-over").textContent = el.over.value;
    $("o-ball").textContent = el.ball.value;
    $("o-score").textContent = el.score.value;
    $("o-wkts").textContent = el.wkts.value;
  }

  /* ---- rendering ---- */
  function barRow(label, value, text, max, colorHex, diverging) {
    const w = Math.max(0, Math.min(100, (Math.abs(value) / max) * (diverging ? 50 : 100)));
    const style = diverging
      ? (value >= 0 ? `left:50%;width:${w}%;background:#10b981` : `right:50%;width:${w}%;background:#ef4444`)
      : `left:0;width:${w}%;background:${colorHex}`;
    return `<div class="row"><span class="lbl" title="${esc(label)}">${esc(label)}</span>` +
      `<div class="track${diverging ? " div" : ""}"><div class="fill" style="${style}"></div></div><span class="val">${esc(text)}</span></div>`;
  }

  const kcard = (t, v, pillText, cls, arrow) => `<div class="kc rv in"><div class="t"><span>${t}</span>${arrow ? '<span class="arr" aria-hidden="true">&#8599;</span>' : ""}</div><b>${v}</b><span class="pl ${cls || ""}">${pillText}</span></div>`;
  /* A chase is over once the target is passed, all ten wickets are down, or 20 overs are bowled. */
  const isFinished = (s) => s.score >= s.target || s.wkts >= 10 || s.balls >= 120;
  function outcome(s) {
    if (s.score >= s.target) { const w = 10 - s.wkts, left = 120 - s.balls; return { win: 1, text: `${abbr(s.chase)} won by ${w} wicket${w === 1 ? "" : "s"}${left ? ` with ${left} ball${left === 1 ? "" : "s"} to spare` : ""}` }; }
    const margin = s.target - 1 - s.score;
    if (margin === 0) return { win: 0.5, text: "Scores level: tie, decided by a Super Over" };
    return { win: 0, text: `${abbr(s.bowl)} won by ${margin} run${margin === 1 ? "" : "s"}${s.wkts >= 10 ? " (all out)" : ""}` };
  }
  function renderLive(s, r) {
    const c = color(s.chase), done = isFinished(s), res = done ? outcome(s) : null;
    const left = done ? res.win : r.p_chasing_win, right = done ? 1 - res.win : r.p_bowling_win, cs = r.chase_state;
    $("scoreline").innerHTML =
      `<span class="tag" style="background:${c}">${esc(abbr(s.chase))}</span>` +
      `<span class="big">${s.score}/${s.wkts}</span>` +
      `<span class="meta">(${s.over}.${s.ball} overs · target ${s.target})</span>` +
      `<span class="need">${done ? esc(res.text) : `${esc(abbr(s.chase))} need ${cs.runs_to_win} off ${cs.balls_remaining}`}</span>`;
    $("pl-left").textContent = `${abbr(s.chase)} ${pct(left)}`;
    $("pl-right").textContent = `${pct(right)} ${abbr(s.bowl)}`;
    const fill = $("pb-fill");
    fill.style.width = (left * 100).toFixed(1) + "%";
    fill.style.background = c;
    fill.parentElement.style.background = color(s.bowl, "#334155");
    $("kcards").innerHTML =
      kcard(done ? "Result" : `${esc(abbr(s.chase))} win probability`, done ? (res.win === 1 ? "Won" : res.win === 0.5 ? "Tie" : "Lost") : pct(left, 0), done ? esc(res.text) : left >= 0.5 ? "&#9650; favoured" : "&#9660; behind", done ? "nu" : left >= 0.5 ? "up" : "dn", true) +
      kcard("Runs to win", cs.runs_to_win, done ? (s.score >= s.target ? "target reached" : `off ${cs.balls_remaining} balls`) : `off ${cs.balls_remaining} balls`, "nu", true) +
      kcard("Required run rate", done ? "—" : cs.required_run_rate.toFixed(2), `current ${cs.current_run_rate.toFixed(2)}`, !done && cs.required_run_rate > cs.current_run_rate ? "dn" : "up", true) +
      kcard("Wickets in hand", cs.wickets_in_hand, `${s.wkts} lost`, "nu", true);
    if (done) { $("drivers").innerHTML = '<p class="note">The innings is over, so there is nothing left to explain.</p>'; $("ins-title").textContent = res.text + "."; return; }
    const d = ((r.drivers && r.drivers.drivers) || []).slice().sort((x, y) => Math.abs(y.contribution) - Math.abs(x.contribution));
    const top = d.slice(0, 3), mx = Math.max(0.01, ...top.map((x) => Math.abs(x.contribution)));
    $("drivers").innerHTML = top.map((x) => {
      const n = Math.max(1, Math.round((Math.abs(x.contribution) / mx) * 4));
      return `<div><div class="sh"><span>${esc(fname(x.feature))}</span><span>${x.contribution >= 0 ? "+" : ""}${(x.contribution * 100).toFixed(1)} percentage points</span></div><div class="sb">${[0, 1, 2, 3].map((i) => `<i class="${i < n ? "on" : ""} ${x.contribution < 0 ? "neg" : ""}"></i>`).join("")}</div></div>`;
    }).join("");
    if (top.length) {
      const lead = top[0];
      $("ins-title").textContent = `${fname(lead.feature)} moves ${abbr(s.chase)}'s chance the most (${lead.contribution >= 0 ? "+" : ""}${(lead.contribution * 100).toFixed(0)} percentage points vs a par chase).`;
    }
  }

  function renderNextDone() {
    $("donut").innerHTML = ""; $("donut-legend").innerHTML = ""; $("nb-kpis").innerHTML = "";
    $("nb-note").textContent = "The innings is over (target reached, all out, or 20 overs bowled), so there is no next ball.";
  }
  function renderNext(r, s) {
    const p = r.probabilities;
    let off = 0; const C = 251.3;
    $("donut").innerHTML = `<g transform="rotate(-90 50 50)" fill="none" stroke-width="13">` + NB_CLASSES.map(([k, , col]) => {
      const len = p[k] * C, seg = `<circle cx="50" cy="50" r="40" stroke="${col}" stroke-dasharray="${len.toFixed(2)} ${C}" stroke-dashoffset="${(-off).toFixed(2)}"/>`; off += len; return seg;
    }).join("") + `</g><text x="50" y="55" text-anchor="middle" font-size="14" font-weight="800" fill="#fff">7 outcomes</text>`;
    $("donut-legend").innerHTML = NB_CLASSES.map(([k, label, col]) => `<span><i style="background:${col}"></i>${label}<b>${pct(p[k], 0)}</b></span>`).join("");
    const o = r.next_over;
    const who = [s.batter && r.batter_known ? s.batter : null, s.bowler && r.bowler_known ? s.bowler : null].filter(Boolean);
    $("nb-kpis").innerHTML = o ? [
      ["Expected runs", o.expected_runs.toFixed(1)], ["Runs p10–p90", `${o.runs_p10}–${o.runs_p90}`], ["P(wicket)", pct(o.p_wicket, 0)], ["P(15+ runs)", pct(o.p_15_plus, 0)],
    ].map(([k, v]) => `<div class="s"><span class="k">${k}</span><b>${v}</b></div>`).join("") : "";
    $("nb-note").textContent = o
      ? `Next ball: ${r.expected_runs.toFixed(2)} expected runs, ${pct(r.p_wicket)} wicket, ${pct(r.p_boundary)} boundary.` +
        (who.length ? ` Using ratings for ${who.join(" and ")}.` : " Using league-average batter and bowler.")
      : "";
  }

  /* ---- one shared fetch of the model card: headline numbers on every tab come from here, never hard-coded ---- */
  let cardP = null;
  const getCard = () => (cardP = cardP || whenReady.then(() => call("/v1/model-card")).catch((e) => { cardP = null; throw e; }));
  const nf = (n) => Number(n).toLocaleString("en-US");
  function fillMeta(m) {
    const mt = m.meta || {};
    const span = `${Math.max(2008, mt.first_season || 2008)}–${mt.last_season || 2026}`;
    if (mt.n_matches) $("meta-pill").textContent = `${nf(mt.n_matches)} matches · ${span}`;
    if (mt.last_season && $("ft-seasons")) $("ft-seasons").textContent = span;
    if (mt.n_deliveries) $("meta-deliv").textContent = nf(mt.n_deliveries);
    if (m.live && m.live.n_test_balls) $("hold-n").textContent = nf(m.live.n_test_balls);
    if (m.live && m.live.n_test_matches && $("ft-hold")) $("ft-hold").textContent = nf(m.live.n_test_matches);
    const pg = ((m.nextball || {}).paired_vs_phase || {}).mean_log_loss_diff;
    if (typeof pg === "number" && $("nb-gain")) $("nb-gain").textContent = Math.abs(pg).toFixed(3);
  }

  /* ---- model-backed extras on the Live and Next Ball tabs ---- */
  const baseBar = (label, val, frac, col) => `<div class="bb"><div class="bh"><span>${label}</span><b>${val}</b></div><div class="bt"><div class="bf" style="width:${(frac * 100).toFixed(0)}%;background:${col}"></div></div></div>`;
  async function loadLiveExtras() {
    try {
      const m = await getCard(), L = m.live; fillMeta(m);
      const stages = Object.entries(m.stages);
      const bw = 50, gap = 16, ids = stages.map(([k]) => k);
      $("stage-chart").innerHTML = `<defs><pattern id="ht" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="8" height="8" fill="rgba(var(--lr),.18)"/><line x1="0" y1="0" x2="0" y2="8" stroke="var(--l)" stroke-width="3"/></pattern></defs>` +
        stages.map(([k, v], i) => { const h = Math.max(20, ((v.accuracy - 0.5) / 0.5) * 170 + 20), x = 10 + i * (bw + gap), y = 190 - h;
          return `<rect x="${x}" y="${y}" width="${bw}" height="${h}" rx="8" fill="url(#ht)" stroke="var(--l)"/><text x="${x + bw / 2}" y="${y + 18}" text-anchor="middle" font-size="12" font-weight="700" fill="#fff">${(v.accuracy * 100).toFixed(0)}%</text><text x="${x + bw / 2}" y="208" text-anchor="middle" font-size="11" fill="#9ea4b8">${esc(ids[i])}</text>`; }).join("");
      let g = ""; const filled = Math.round(L.accuracy * 30);
      for (let i = 0; i < 30; i++) { const a = Math.PI * (1 - i / 29), cx = Math.cos(a), sy = Math.sin(a);
        g += `<line x1="${(100 + cx * 62).toFixed(1)}" y1="${(100 - sy * 62).toFixed(1)}" x2="${(100 + cx * 84).toFixed(1)}" y2="${(100 - sy * 84).toFixed(1)}" stroke="${i < filled ? (i < 10 ? "var(--l2)" : "var(--a)") : "rgba(255,255,255,.14)"}" stroke-width="7" stroke-linecap="round"/>`; }
      const ci = L.ci95 && L.ci95.accuracy ? `95% confidence interval ${(L.ci95.accuracy[0] * 100).toFixed(1)}–${(L.ci95.accuracy[1] * 100).toFixed(1)}` : "";
      $("gauge").innerHTML = g + `<text x="100" y="96" text-anchor="middle" font-size="30" font-weight="800" fill="#fff">${(L.accuracy * 100).toFixed(1)}</text><text x="100" y="114" text-anchor="middle" font-size="11" fill="#9ea4b8">${ci}</text>`;
      $("gauge-sub").textContent = `Hold-out accuracy ${(L.accuracy * 100).toFixed(1)}%`;
      $("gauge-pills").innerHTML = `<span class="pl nu">Brier ${L.brier_score.toFixed(3)}</span><span class="pl up">Calibration error ${L.ece.toFixed(3)}</span>`;
      const base = Object.entries(L.baselines || {}).find(([k]) => k.startsWith("Logistic"));
      if (base) $("base-bars").innerHTML = baseBar("Chase-state logistic (shipped)", L.log_loss.toFixed(3), 0.9, "linear-gradient(90deg,var(--a),var(--l2))") + baseBar("4-variable logistic", base[1].log_loss.toFixed(3), 0.95, "rgba(255,255,255,.35)");
      const nt = (m.nextball || {}).test || {}, best = nt["Boosted: state + batter/bowler ratings"] || nt["Boosted: match state only"], byOver = nt["Frequencies by innings and over"], lg = nt["League frequencies"];
      if (best && byOver && lg) { const mx = lg.log_loss; $("nb-base").innerHTML = baseBar("Next-ball model", best.log_loss.toFixed(3), best.log_loss / mx, "var(--a)") + baseBar("Frequencies by over", byOver.log_loss.toFixed(3), byOver.log_loss / mx, "rgba(255,255,255,.4)") + baseBar("League average", lg.log_loss.toFixed(3), 1, "rgba(255,255,255,.4)"); }
    } catch (e) { $("base-bars").innerHTML = `<p class="err-msg">Could not load model metrics (${esc(e.message)}).</p>`; }
  }
  /* Win probability over the remaining overs under three illustrative scoring paths, from the user's own state. */
  const PROJ_STYLE = [["var(--l2)", "", 3], ["#fff", "", 3], ["#ef4444", "6 5", 2.5]];
  function drawProjection(d, s) {
    const svg = $("live-chart"), W = 640, H = 250, px = 42, x0 = s.balls / 6, span = Math.max(1 / 6, 20 - x0), X = (o) => px + ((o - x0) / span) * (W - px - 8), Y = (p) => 30 + (1 - p) * 160;
    const sc = d.scenarios, ovStart = s.ball ? `${s.over}.${s.ball}` : `${s.over}`;
    $("chase-range").textContent = `Overs ${ovStart}–20`;
    $("chase-sub").textContent = `${abbr(s.chase)} from ${s.score}/${s.wkts} after ${s.over}.${s.ball} overs · three what-if scoring paths`;
    const path = (pts) => pts.map((p) => `${X(p.over).toFixed(1)},${Y(p.p_chasing_win).toFixed(1)}`).join(" L");
    const mid = sc[1].points;
    svg.innerHTML = `<defs><linearGradient id="ar" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="var(--l)" stop-opacity=".45"/><stop offset="1" stop-color="var(--l)" stop-opacity="0"/></linearGradient></defs>` +
      `<g stroke="rgba(255,255,255,.1)"><line x1="${px}" y1="30" x2="${W}" y2="30"/><line x1="${px}" y1="110" x2="${W}" y2="110" stroke-dasharray="4 5"/><line x1="${px}" y1="190" x2="${W}" y2="190"/></g>` +
      `<g fill="#9ea4b8" font-size="12"><text x="0" y="34">100%</text><text x="8" y="114">50%</text><text x="14" y="194">0%</text><text x="${px}" y="212">over ${ovStart}</text><text x="${W - 40}" y="212">over 20</text></g>` +
      `<path d="M${X(mid[0].over)},190 L${path(mid)} L${X(mid[mid.length - 1].over)},190Z" fill="url(#ar)"/>` +
      sc.map((x, i) => `<path d="M${path(x.points)}" fill="none" stroke="${PROJ_STYLE[i][0]}" stroke-width="${PROJ_STYLE[i][2]}" ${PROJ_STYLE[i][1] ? `stroke-dasharray="${PROJ_STYLE[i][1]}"` : ""} stroke-linejoin="round" stroke-linecap="round"/>`).join("") +
      `<line id="lc-v" x1="0" y1="30" x2="0" y2="190" stroke="#fff" stroke-opacity=".35" stroke-dasharray="3 4" visibility="hidden"/>`;
    $("live-legend").innerHTML = sc.map((x, i) => `<span><i style="background:${PROJ_STYLE[i][0]}"></i>${esc(x.name)}</span>`).join("");
    const tip = $("live-tip"), wrap = svg.parentElement, n = mid.length;
    const fmtOv = (balls) => (balls % 6 ? `${Math.floor(balls / 6)}.${balls % 6}` : `${Math.floor(balls / 6)}`);
    const show = (i) => { const pt = mid[i], x = X(pt.over), k = wrap.clientWidth / W, ov = fmtOv(pt.balls ?? Math.round(pt.over * 6));
      $("lc-v").setAttribute("x1", x); $("lc-v").setAttribute("x2", x); $("lc-v").setAttribute("visibility", "visible");
      tip.hidden = false; tip.style.left = `${x * k}px`; tip.style.top = `${Y(pt.p_chasing_win) * k * (svg.clientHeight / (H * k))}px`;
      tip.textContent = `Over ${ov}: ` + sc.map((z) => pct(z.points[i].p_chasing_win, 0)).join(" · "); };
    show(Math.min(n - 1, Math.max(1, Math.round(n / 2))));
    svg.onmousemove = (e) => { const b = svg.getBoundingClientRect(), xx = ((e.clientX - b.left) / b.width) * W; show(Math.max(0, Math.min(n - 1, Math.round(((xx - px) / (W - px - 8)) * (n - 1))))); };
  }
  function renderProjectionDone(s) {
    $("live-chart").innerHTML = `<text x="320" y="125" text-anchor="middle" fill="#9ea4b8" font-size="15">Nothing left to project: the innings is over.</text>`;
    $("live-legend").innerHTML = ""; $("live-tip").hidden = true; $("chase-range").textContent = "Final"; $("chase-sub").textContent = outcome(s).text;
  }

  /* ---- data flow ---- */
  let ctl = null, timer = null, seq = 0;
  function schedule() { clearTimeout(timer); timer = setTimeout(compute, 220); }

  async function compute() {
    syncOutputs();
    const s = readState();
    if (s.chase === s.bowl) {
      $("drivers").innerHTML = '<p class="err-msg">Pick two different franchises.</p>';
      return;
    }
    s.batter = $("batter").value.trim(); s.bowler = $("bowler").value.trim();
    if (ctl) ctl.abort();
    ctl = new AbortController();
    const mine = ++seq, done = isFinished(s);
    document.querySelector(".result").classList.add("skel");
    try {
      const body = {
        chasing_team: s.chase, bowling_team: s.bowl, venue: s.venue, target: s.target,
        current_score: s.score, wickets_lost: s.wkts, legal_balls_done: s.balls, include_drivers: !done,
      };
      if (done) { // finished innings: no next ball or projection to ask for
        const lr = await call("/v1/predict/live", body, ctl.signal);
        if (mine !== seq) return;
        renderLive(s, lr); renderNextDone(); renderProjectionDone(s);
        return;
      }
      const live = call("/v1/predict/live", body, ctl.signal);
      const proj = call("/v1/predict/live/projection", body, ctl.signal);
      const nb = call("/v1/predict/next-ball", {
        batting_team: s.chase, bowling_team: s.bowl, venue: s.venue, innings: 2, target: s.target,
        legal_balls_done: s.balls, current_score: s.score, wickets_lost: s.wkts,
        batter: s.batter || null, bowler: s.bowler || null, simulate_over: true,
      }, ctl.signal);
      const [lr, nr, pr] = await Promise.all([live, nb, proj]);
      if (mine !== seq) return;
      renderLive(s, lr);
      renderNext(nr, s);
      drawProjection(pr, s);
    } catch (e) {
      if (e.name === "AbortError") return;
      $("drivers").innerHTML = `<p class="err-msg">Could not reach the model API (${esc(e.message)}). Try again in a moment.</p>`;
    } finally {
      if (mine === seq) document.querySelector(".result").classList.remove("skel");
    }
  }

  async function loadPlayers() {
    const held = document.querySelector("#pi-controls [data-held].on").dataset.held === "true";
    for (const role of ["bat", "bowl"]) {
      const box = $("pi-" + role); box.classList.add("skel");
      try {
        const r = await call(`/v1/players/impact?role=${role}&heldout_only=${held}&min_balls=${held ? 300 : 600}&limit=8`);
        box.innerHTML = r.players.map((p, i) => `<div class="pr"><span class="rk">${i + 1}</span><div class="nm">${esc(p.player)}<span class="k">${esc(p.team)} · ${p.balls} balls</span></div><span class="pl ${p.total_wpa >= 0 ? "up" : "dn"}">${p.total_wpa >= 0 ? "+" : "−"}${Math.abs(p.total_wpa).toFixed(2)} WPA</span></div>`).join("");
      } catch (e) { box.innerHTML = `<p class="err-msg">Could not load leaderboard (${esc(e.message)}).</p>`; }
      finally { box.classList.remove("skel"); }
    }
  }

  function applyPreset(p) {
    el.chase.value = p.chase; el.bowl.value = p.bowl; el.venue.value = p.venue;
    el.target.value = p.target; el.over.value = p.over; el.ball.value = p.ball; el.wkts.value = p.wkts;
    syncOutputs(); el.score.value = p.score; syncOutputs();
    document.querySelectorAll("#presets button").forEach((b) => b.classList.toggle("on", b.dataset.name === p.name));
    compute();
  }


  /* ---- legend: one glossary drives the legend card and the hover/tap definitions ---- */
  const GLOSSARY = [
    ["Cricket", [
      ["IPL", "Indian Premier League, the T20 cricket league this data comes from (2008 to 2026)."],
      ["Chase", "The second innings: the chasing side needs to beat the target the first side set."],
      ["Target", "Runs the chasing side must reach to win."],
      ["ov", "Overs. 14.3 ov means 14 overs and 3 balls bowled. One over is 6 legal balls; a T20 innings is 20 overs."],
      ["RR", "Run rate: runs per over. Required RR is what the chasing side must score per over to win; current RR is what it has scored so far. (In team lists, RR is Rajasthan Royals.)"],
      ["SR", "Strike rate: runs scored per 100 balls faced."],
      ["Wickets in hand", "Batters still to be dismissed. 10 minus wickets lost."],
      ["Powerplay / Middle / Death", "The three phases of an innings: overs 1–6 (fielding limits), 7–15, and 16–20 (the final push)."],
      ["Boundary", "A four or a six."],
      ["Dot ball", "A delivery on which no runs are scored."],
      ["H2H", "Head-to-head: the record between two teams."],
      ["Impact Player", "A 2023 rule letting teams swap in a substitute mid-match. Scoring jumped afterwards, so the project tracks the change."],
    ]],
    ["Model and accuracy", [
      ["Win probability", "The model's chance, as a percentage, that the chasing side wins from the current situation."],
      ["WPA", "Win Probability Added: how much a delivery (or a player across a match) moved the chasing side's win chance. Positive helps the chasing side."],
      ["pp", "Percentage points. Going from 50% to 60% is +10 pp."],
      ["Shapley", "A fair way to split a prediction among its causes. The 'What moves the number' card uses it to show how much each factor pushed the probability up or down."],
      ["Accuracy", "Share of predictions that picked the right winner."],
      ["Log-loss", "Scores the probabilities themselves, punishing confident wrong answers. Lower is better."],
      ["Brier", "Brier score: the average squared gap between the predicted probability and what happened. Lower is better."],
      ["ECE", "Expected Calibration Error: when the model says 70%, does it come true about 70% of the time? Lower is better."],
      ["AUC", "ROC-AUC: how well the model ranks winners above losers. 0.5 is a coin flip, 1.0 is perfect."],
      ["CI", "95% confidence interval: the range the true value very likely sits in. Wider means less certain."],
      ["RMSE", "Root mean squared error: the typical size of a score prediction miss, in runs. Lower is better."],
      ["R²", "Share of the variation in scores the model explains. 0 is none, 1 is all."],
      ["Baseline", "A simple method the model must beat to count, such as a four-variable logistic regression or league averages."],
      ["Hold-out", "Matches from 2023 onward that the model never saw while training, used only for honest scoring."],
      ["PSI", "Population Stability Index: how far scoring has shifted between eras. Below 0.10 is stable, 0.10–0.25 moderate, above 0.25 significant."],
      ["p10–p90", "The middle 80% of simulated outcomes: 10% of overs scored below the first number and 10% above the second."],
      ["P(15+ runs)", "Probability of 15 or more runs in the next over."],
      ["Sample replay", "A real held-out chase drawn as an example curve, not your match situation."],
    ]],
    ["Teams", [
      ["CSK", "Chennai Super Kings"], ["MI", "Mumbai Indians"], ["RCB", "Royal Challengers Bengaluru"], ["KKR", "Kolkata Knight Riders"],
      ["DC", "Delhi Capitals"], ["PBKS", "Punjab Kings"], ["RR (team)", "Rajasthan Royals"], ["SRH", "Sunrisers Hyderabad"],
      ["GT", "Gujarat Titans"], ["LSG", "Lucknow Super Giants"],
    ]],
  ];
  const TIPS = {};
  GLOSSARY.forEach(([, items]) => items.forEach(([t, d]) => { TIPS[t] = d; }));
  const TIP_TERMS = ["WPA", "PSI", "ECE", "AUC", "CI", "RMSE", "Brier", "log-loss", "Log-loss", "Shapley", "pp", "SR", "H2H", "p10–p90", "Impact Player", "Powerplay", "Hold-out", "hold-out", "Baseline", "baseline", "Win probability", "ov",
    "CSK", "MI", "RCB", "KKR", "DC", "PBKS", "SRH", "GT", "LSG"];
  const TIP_KEY = { "log-loss": "Log-loss", "hold-out": "Hold-out", baseline: "Baseline", Powerplay: "Powerplay / Middle / Death" };
  const TIP_RE = new RegExp("(?<![\\w-])(" + TIP_TERMS.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")(?![\\w-])", "g");
  const SKIP = new Set(["SCRIPT", "STYLE", "SELECT", "OPTION", "INPUT", "TEXTAREA", "ABBR", "BUTTON", "TEXT", "TITLE", "H1", "A", "OUTPUT", "LABEL"]);
  function annotate(root) {
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, { acceptNode: (n) => {
      if (!n.nodeValue.trim()) return NodeFilter.FILTER_REJECT;
      for (let p = n.parentNode; p && p !== root.parentNode; p = p.parentNode) if (p.nodeType === 1 && (SKIP.has(p.tagName) || p.id === "legend" || p.closest && p.closest("#legend,svg"))) return NodeFilter.FILTER_REJECT;
      TIP_RE.lastIndex = 0; return TIP_RE.test(n.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT; } });
    const nodes = []; while (w.nextNode()) nodes.push(w.currentNode);
    const seen = new Map();
    const seenFor = (n) => { const c = (n.parentNode.closest && n.parentNode.closest(".kc,.card,.hero,.hint")) || root; if (!seen.has(c)) seen.set(c, new Set([...c.querySelectorAll("abbr")].map((x) => x.textContent))); return seen.get(c); };
    nodes.forEach((n) => {
      const used = seenFor(n);
      const frag = document.createDocumentFragment(); let last = 0; const t = n.nodeValue; TIP_RE.lastIndex = 0; let m;
      while ((m = TIP_RE.exec(t))) {
        const key = TIP_KEY[m[1]] || m[1], tip = TIPS[key];
        if (!tip || used.has(m[1])) continue;
        used.add(m[1]);
        frag.appendChild(document.createTextNode(t.slice(last, m.index)));
        const a = document.createElement("abbr"); a.textContent = m[1]; a.dataset.tip = tip; frag.appendChild(a); last = m.index + m[1].length;
      }
      frag.appendChild(document.createTextNode(t.slice(last))); n.parentNode.replaceChild(frag, n);
    });
  }
  function buildLegend() {
    const side = (e) => { const t = e.target.closest && e.target.closest("abbr[data-tip]"); if (t) t.classList.toggle("r", t.getBoundingClientRect().left > window.innerWidth / 2); };
    document.addEventListener("mouseover", side); document.addEventListener("focusin", side);
    $("legend-grid").innerHTML = GLOSSARY.map(([group, items]) => `<div class="lg-g"><h3>${esc(group)}</h3><dl>` + items.map(([t, d]) => `<dt>${esc(t)}</dt><dd>${esc(d)}</dd>`).join("") + `</dl></div>`).join("");
    // tap / click toggles a definition (touch screens have no hover); a click elsewhere closes it
    document.addEventListener("click", (e) => { const t = e.target.closest && e.target.closest("abbr[data-tip]"); document.querySelectorAll("abbr.open").forEach((x) => x !== t && x.classList.remove("open")); if (t) t.classList.toggle("open"); });
    // re-annotate only the parts of the page that changed, and never the per-frame replay ticker
    let pend = null; const dirty = new Set();
    const run = () => {
      pend = null; mo.disconnect();
      const roots = [...dirty]; dirty.clear();
      (roots.length ? roots : [document.querySelector(".page")]).forEach((r) => { if (r.isConnected) annotate(r); });
      mo.observe(document.querySelector("main"), { childList: true, subtree: true, characterData: true });
    };
    const mo = new MutationObserver((recs) => {
      recs.forEach((r) => { const t = r.target.nodeType === 1 ? r.target : r.target.parentElement; if (t && !t.closest("#rp-event,#rp-ball,#legend,abbr")) dirty.add(t); });
      if (dirty.size && !pend) pend = setTimeout(run, 150);
    });
    run();
  }

  /* ---- tabs, team picker, phases, share, scroll effects ---- */
  /* Share link = current tab + team + match situation, so the recipient lands on the same view. */
  const Q = new URLSearchParams(location.search);
  function shareUrl() {
    const p = new URLSearchParams();
    const api = Q.get("api"); if (api) p.set("api", api);
    p.set("team", myTeam);
    if (el.chase.options.length) {
      const s = readState();
      Object.entries({ c: s.chase, b: s.bowl, v: s.venue, tg: s.target, ov: s.over, bl: s.ball, sc: s.score, wk: s.wkts }).forEach(([k, v]) => p.set(k, v));
    }
    const bt = $("batter").value.trim(), bw = $("bowler").value.trim();
    if (bt) p.set("bat", bt); if (bw) p.set("bowl", bw);
    const tab = (document.querySelector("#tabs button.on") || {}).dataset, id = tab ? tab.go : "live";
    // each tab adds its own selections, so the link reopens exactly what the sender was looking at
    if (id === "replay" && $("rp-match").value) { p.set("rs", $("rp-season").value); p.set("rm", $("rp-match").value); p.set("rb", rp.idx); }
    if (id === "match") { p.set("mb", $("m-bat").value.trim()); p.set("mw", $("m-bowl").value.trim()); p.set("ha", $("h-a").value); p.set("hb", $("h-b").value); p.set("hv", $("h-v").value); }
    if (id === "pre") { p.set("pb", $("p-bat").value); p.set("pw", $("p-bowl").value); p.set("pv", $("p-venue").value); }
    if (id === "players") p.set("ph", (document.querySelector("#pi-controls [data-held].on") || {}).dataset.held);
    if (id === "phases") p.set("pe", phaseEra);
    return `${location.origin}${location.pathname}?${p.toString()}#${tab ? tab.go : "live"}`;
  }
  function sharedState() {
    if (!Q.get("tg")) return null;
    return { chase: Q.get("c"), bowl: Q.get("b"), venue: Q.get("v"), target: +Q.get("tg"), over: +Q.get("ov") || 0, ball: +Q.get("bl") || 0, score: +Q.get("sc") || 0, wkts: +Q.get("wk") || 0 };
  }
  const fname = (f) => String(f).replace(/\b(\d+(?:\.\d+)?) ov\b/g, "$1 overs").replace(/(\d)\s?pp\b/g, "$1 percentage points").replace(/\bpp\b/g, "percentage points");
  function showTab(id) {
    document.querySelectorAll("[data-tab]").forEach((p) => { p.hidden = p.dataset.tab !== id; });
    document.querySelectorAll("#tabs button").forEach((b) => { const on = b.dataset.go === id; b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); });
    const onBtn = document.querySelector("#tabs button.on"); if (onBtn && onBtn.scrollIntoView) onBtn.scrollIntoView({ inline: "center", block: "nearest" });
    document.querySelectorAll("[data-tab]:not([hidden]) .rv").forEach(observe);
    if (id === "phases") loadPhases();
    if (id === "replay") initReplay();
    if (id === "match") initMatch();
    if (id === "pre") loadPre();
    if (id === "card") loadCard();
    try { history.replaceState(null, "", "#" + id); } catch (_) {}
  }
  let io = null;
  function observe(n) {
    if (!("IntersectionObserver" in window)) { n.classList.add("in"); return; }
    if (!io) io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0, rootMargin: "0px 0px -6% 0px" });
    io.observe(n);
  }
  let phasesLoaded = false, phaseData = null, phaseEra = "new";
  function renderPhases() {
    if (!phaseData) return;
    const era = phaseEra === "new" ? ">= 2023" : "< 2023";
    const rows = phaseData.by_phase.filter((r) => r.era === era);
    $("ph-cards").innerHTML = rows.map((r) =>
      `<div class="kc"><div class="t"><span>${esc(r.phase)}</span></div><b>${r.runs_per_over.toFixed(1)}</b><span class="pl">runs/over</span> <span class="pl">${r.boundary_pct.toFixed(1)}% boundaries</span> <span class="pl dn">${(r.wickets_per_over).toFixed(2)} wkts/over</span></div>`).join("");
    const d = phaseData.drift || [];
    const num = (x) => x.psi;
    const key = (x) => String(x.phase || "phase");
    const max = Math.max(0.3, ...d.map((x) => num(x) || 0));
    $("ph-drift").innerHTML = d.map((x) => `<div class="tile ${x.status === "significant" ? "" : x.status === "moderate" ? "mod" : "ok"}"><span class="k">${esc(key(x))} · ${esc(x.status)}</span><b>${(num(x) || 0).toFixed(3)}</b></div>`).join("");
    $("ph-note").textContent = "Scoring shifted sharply after the 2023 Impact Player rule, which is why the project monitors drift instead of assuming old data still applies.";
  }
  async function loadPhases() {
    if (phasesLoaded) return;
    try { await whenReady; phaseData = await call("/v1/analytics/phases"); phasesLoaded = true; renderPhases(); }
    catch (e) { $("ph-cards").innerHTML = `<p class="err-msg">Could not load phase analytics (${esc(e.message)}).</p>`; }
  }
  function setupChrome() {
    buildLegend();
    const pick = $("teampick");
    ACTIVE.forEach((t) => {
      const b = document.createElement("button");
      b.type = "button"; b.dataset.team = t; b.textContent = abbr(t); b.title = t; b.style.background = THEMES[t][9];
      b.addEventListener("click", () => {
        applyTheme(t);
        if (el.chase.options.length) {
          if (el.bowl.value === t) el.bowl.value = el.chase.value;
          el.chase.value = t; document.querySelectorAll("#presets button").forEach((x) => x.classList.remove("on")); schedule();
        }
        const curTab = (document.querySelector("#tabs button.on") || {}).dataset;
        if (curTab && curTab.go === "pre" && $("p-bat").options.length) {
          if ($("p-bowl").value === t) $("p-bowl").value = $("p-bat").value;
          $("p-bat").value = t; loadPre();
        }
        if (curTab && curTab.go === "match" && $("h-a").options.length) {
          if ($("h-b").value === t) $("h-b").value = $("h-a").value;
          $("h-a").value = t; loadH2H();
        }
      });
      pick.appendChild(b);
    });
    let saved = null; try { saved = localStorage.getItem("ipl-team"); } catch (_) {}
    const qt = Q.get("team");
    applyTheme(THEMES[qt] ? qt : THEMES[saved] ? saved : "Mumbai Indians");
    document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.go)));
    const h = location.hash.slice(1);
    showTab(document.querySelector(`#tabs [data-go="${h}"]`) ? h : "live");
    document.querySelectorAll("#ph-era button").forEach((b) => b.addEventListener("click", () => {
      phaseEra = b.dataset.era; document.querySelectorAll("#ph-era button").forEach((x) => x.classList.toggle("on", x === b)); renderPhases();
    }));
    document.querySelectorAll(".heat").forEach((h2) => { h2.innerHTML = Array.from({ length: 48 }, (_, i) => `<i style="--o:${[.12,.25,.45,.7,.9][(i * 7 + Math.floor(i / 8) * 3) % 5]}"></i>`).join(""); });
    document.querySelectorAll("[data-legend]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); $("legend").scrollIntoView({ behavior: "smooth", block: "start" }); }));
    $("share").addEventListener("click", async () => {
      const b = $("share"), url = shareUrl();
      try { await navigator.clipboard.writeText(url); b.textContent = "Link copied"; } catch (_) { b.textContent = "Copy the address bar"; try { history.replaceState(null, "", url); } catch (__) {} }
      setTimeout(() => { b.textContent = "Share report"; }, 2000);
    });
    const hero = document.querySelector(".hero"), blobs = document.querySelectorAll(".blob");
    let ticking = false;
    const frame = () => {
      ticking = false;
      const y = window.scrollY, p = Math.min(1, y / 420);
      if (hero) { hero.style.transform = `translateY(${(-40 * p).toFixed(1)}px) scale(${(1 - 0.12 * p).toFixed(3)})`; hero.style.opacity = (1 - 1.2 * p).toFixed(3); }
      blobs.forEach((b, i) => { b.style.transform = `translate3d(0,${(-y * (0.25 + i * 0.15)).toFixed(1)}px,0)`; });
    };
    window.addEventListener("scroll", () => { if (!ticking) { ticking = true; requestAnimationFrame(frame); } }, { passive: true }); frame();
    document.querySelectorAll("#deeper,.rv").forEach((n) => { if (!n.closest("[hidden]")) observe(n); });
  }

  /* ---- replay ---- */
  const rp = { inited: false, data: null, idx: 0, timer: null };
  const fmtPP = (v) => (v >= 0 ? "+" : "") + (v * 100).toFixed(1) + " percentage points";
  async function initReplay() {
    if (rp.inited) return; rp.inited = true;
    try {
      await whenReady;
      const demo = (await call("/v1/matches/demo")).matches;
      $("rp-demo").innerHTML = demo.map((m) => `<button type="button" data-id="${m.match_id}" data-season="${m.season}">${esc(fname(m.label))}</button>`).join("");
      $("rp-demo").addEventListener("click", async (e) => {
        const b = e.target.closest("button"); if (!b) return;
        await loadSeason(+b.dataset.season, +b.dataset.id); loadReplay(+b.dataset.id);
      });
      $("rp-season").addEventListener("change", () => loadSeason(+$("rp-season").value));
      $("rp-match").addEventListener("change", () => loadReplay(+$("rp-match").value));
      $("rp-slider").addEventListener("input", () => { stopPlay(); rp.idx = +$("rp-slider").value; drawReplay(); });
      $("rp-play").addEventListener("click", togglePlay);
      const first = demo[0], sharedId = +Q.get("rm") || null, sharedBall = Q.has("rb") ? +Q.get("rb") : null;
      await loadSeason(sharedId ? +Q.get("rs") || 2025 : first ? first.season : 2025, sharedId || (first ? first.match_id : null));
      if (sharedId || first) loadReplay(sharedId || first.match_id, sharedId ? sharedBall : null);
    } catch (e) { $("rp-event").textContent = `Could not load replay data (${e.message}).`; rp.inited = false; }
  }
  async function loadSeason(season, pickId) {
    const r = await call(`/v1/matches?season=${season}`);
    $("rp-season").innerHTML = r.seasons.map((x) => `<option value="${x}"${x === season ? " selected" : ""}>${x}</option>`).join("");
    $("rp-match").innerHTML = r.matches.map((m) => `<option value="${m.match_id}">${esc(m.date)} · ${esc(abbr(m.team1))} vs ${esc(abbr(m.team2))} (${esc(m.venue)})</option>`).join("");
    if (pickId) $("rp-match").value = String(pickId);
    else if (r.matches.length) loadReplay(r.matches[0].match_id);
  }
  function stopPlay() { clearInterval(rp.timer); rp.timer = null; $("rp-play").innerHTML = "&#9654; Play"; }
  function togglePlay() {
    if (rp.timer) return stopPlay();
    if (!rp.data) return;
    const n = rp.data.timeline.length;
    if (rp.idx >= n - 1) rp.idx = 0;
    $("rp-play").innerHTML = "&#10074;&#10074; Pause";
    rp.timer = setInterval(() => { rp.idx++; if (rp.idx >= n - 1) { rp.idx = n - 1; stopPlay(); } drawReplay(); }, 140);
  }
  async function loadReplay(id, pickBall) {
    stopPlay(); const box = $("tab-replay"); box.classList.add("skel");
    try {
      const d = await call(`/v1/matches/${id}/replay?top_n=5`);
      rp.data = d;
      rp.idx = typeof pickBall === "number" && Number.isFinite(pickBall) ? Math.max(0, Math.min(d.timeline.length - 1, Math.trunc(pickBall))) : 0;
      const s = d.summary, c = color(s.chasing_team);
      $("rp-summary").innerHTML = `<span class="tag" style="background:${c}">${esc(abbr(s.chasing_team))}</span><span class="big">${s.final_score}/${s.final_wickets}</span><span class="meta">chasing ${s.target} vs ${esc(abbr(s.bowling_team))} · ${esc(s.venue)} · ${esc(s.date.slice(0, 10))}</span><span class="need">${s.chasing_won ? esc(abbr(s.chasing_team)) + " won" : esc(abbr(s.bowling_team)) + " won"} · max swing ${(s.max_swing * 100).toFixed(0)} pp</span>`;
      $("rp-slider").max = d.timeline.length - 1; $("rp-slider").value = 0;
      $("rp-turns").innerHTML = d.turning_points.map((t) => `<div class="tp"><b>${esc(t.over_label)} overs</b><span class="d">${esc(t.event)}<br><small>${t.cum_runs}/${t.cum_wkts}</small></span><span class="w ${t.wpa >= 0 ? "up" : "dn"}">${fmtPP(t.wpa)}</span></div>`).join("");
      const top = (rows, key) => { const mx = Math.max(0.01, ...rows.map((r) => Math.abs(r.total_wpa))); return rows.map((r) => barRow(r[key], r.total_wpa, fmtPP(r.total_wpa), mx, "", true)).join(""); };
      $("rp-bat").innerHTML = top(d.top_batters_wpa, "batsman"); $("rp-bowl").innerHTML = top(d.top_bowlers_wpa, "bowler");
      drawReplay();
    } catch (e) { $("rp-event").textContent = `Could not replay this match (${e.message}).`; }
    finally { box.classList.remove("skel"); }
  }
  function drawReplay() {
    const d = rp.data; if (!d) return;
    const t = d.timeline, n = t.length, W = 700, H = 240, px = 36, py = 14;
    const X = (i) => px + (i / Math.max(1, n - 1)) * (W - px - 8), Y = (p) => py + (1 - p) * (H - py * 2);
    const pts = t.map((r, i) => `${X(i).toFixed(1)},${Y(r.p_chase).toFixed(1)}`);
    const cur = t[rp.idx], cx = X(rp.idx), cy = Y(cur.p_chase);
    $("rp-chart").innerHTML =
      `<defs><linearGradient id="rpg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="var(--l)" stop-opacity=".5"/><stop offset="1" stop-color="var(--l)" stop-opacity="0"/></linearGradient></defs>` +
      `<g stroke="rgba(255,255,255,.12)"><line x1="${px}" y1="${Y(1)}" x2="${W - 8}" y2="${Y(1)}"/><line x1="${px}" y1="${Y(0.5)}" x2="${W - 8}" y2="${Y(0.5)}" stroke-dasharray="4 5"/><line x1="${px}" y1="${Y(0)}" x2="${W - 8}" y2="${Y(0)}"/></g>` +
      `<g fill="#9ea4b8" font-size="11"><text x="0" y="${Y(1) + 4}">100%</text><text x="6" y="${Y(0.5) + 4}">50%</text><text x="12" y="${Y(0) + 4}">0%</text></g>` +
      `<polygon points="${X(0)},${Y(0)} ${pts.join(" ")} ${X(n - 1)},${Y(0)}" fill="url(#rpg)"/><polyline points="${pts.join(" ")}" fill="none" stroke="var(--l2)" stroke-width="2.5" stroke-linejoin="round"/>` +
      `<line x1="${cx}" y1="${py}" x2="${cx}" y2="${H - py}" stroke="#fff" stroke-opacity=".4" stroke-dasharray="3 4"/><circle cx="${cx}" cy="${cy}" r="6" fill="#fff" stroke="var(--a)" stroke-width="3"/>`;
    $("rp-slider").value = rp.idx;
    $("rp-ball").textContent = `${cur.over_label} overs`;
    $("rp-event").innerHTML = `<b>${esc(cur.over_label)} overs · ${cur.cum_runs}/${cur.cum_wkts} · ${(cur.p_chase * 100).toFixed(1)}% to ${esc(abbr(d.summary.chasing_team))}</b>${esc(cur.event)} (${fmtPP(cur.wpa)})`;
  }

  /* ---- matchups ---- */
  let matchInited = false, mTimer = null;
  async function initMatch() {
    if (matchInited) return; matchInited = true;
    await whenReady;
    ["h-a", "h-b", "h-v"].forEach((k) => $(k).addEventListener("change", loadH2H));
    $("m-presets").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; $("m-bat").value = b.dataset.b; $("m-bowl").value = b.dataset.w; loadMatchup(); });
    ["m-bat", "m-bowl"].forEach((k) => $(k).addEventListener("change", loadMatchup));
    loadH2H(); loadMatchup();
  }
  async function loadH2H() {
    const a = $("h-a").value, b = $("h-b").value, v = $("h-v").value;
    if (!a || a === b) { $("h-cards").innerHTML = '<p class="err-msg">Pick two different franchises.</p>'; return; }
    const kc = (t, val, pill, cls) => `<div class="kc"><div class="t"><span>${t}</span></div><b>${val}</b><span class="pl ${cls || ""}">${pill}</span></div>`;
    try {
      const r = await call(`/v1/analytics/h2h?team_a=${encodeURIComponent(a)}&team_b=${encodeURIComponent(b)}&venue=${encodeURIComponent(v)}`);
      const rate = (w) => (r.matches ? (100 * w / r.matches).toFixed(0) + "% win rate" : "no games");
      $("h-cards").innerHTML = kc("Matches", r.matches, "completed") + kc(esc(abbr(a)) + " wins", r.wins_a, rate(r.wins_a), "up") + kc(esc(abbr(b)) + " wins", r.wins_b, rate(r.wins_b), "dn") +
        kc("Avg 1st innings here", r.venue.mean ?? "-", `std ${r.venue.std ?? "-"} · ${r.venue.matches} matches`);
      const h = r.venue.histogram || [], mx = Math.max(1, ...h.map((x) => x.n)), W = 700, H = 200, bw = (W - 40) / Math.max(1, h.length);
      const mean = r.venue.mean, lo = h.length ? h[0].lo : 0, hi = h.length ? h[h.length - 1].hi : 1;
      $("h-hist").innerHTML = h.map((x, i) => { const bh = (x.n / mx) * (H - 40); return `<rect x="${30 + i * bw}" y="${H - 24 - bh}" width="${bw - 4}" height="${bh}" rx="5" fill="var(--l)" fill-opacity=".75"><title>${x.lo}-${x.hi} runs: ${x.n} matches</title></rect><text x="${30 + i * bw + (bw - 4) / 2}" y="${H - 8}" text-anchor="middle" font-size="10" fill="#9ea4b8">${Math.round(x.lo)}</text>`; }).join("") +
        (mean && hi > lo ? `<line x1="${30 + ((mean - lo) / (hi - lo)) * (h.length * bw)}" x2="${30 + ((mean - lo) / (hi - lo)) * (h.length * bw)}" y1="6" y2="${H - 24}" stroke="#fff" stroke-dasharray="4 4"/>` : "");
    } catch (e) { $("h-cards").innerHTML = `<p class="err-msg">Could not load head-to-head (${esc(e.message)}).</p>`; }
  }
  async function loadMatchup() {
    const bat = $("m-bat").value.trim(), bowl = $("m-bowl").value.trim();
    if (!bat || !bowl) return;
    const kc = (t, val, pill, cls) => `<div class="kc"><div class="t"><span>${t}</span></div><b>${val}</b><span class="pl ${cls || ""}">${pill}</span></div>`;
    try {
      const r = await call(`/v1/analytics/matchup?batter=${encodeURIComponent(bat)}&bowler=${encodeURIComponent(bowl)}`);
      $("m-cards").innerHTML = kc("Runs (balls)", `${r.runs} (${r.balls})`, `${r.boundaries} boundaries`) + kc("Strike rate", r.strike_rate, "runs per 100 balls", r.strike_rate >= 130 ? "up" : "") +
        kc("Dismissals", r.dismissals, r.dismissals ? (r.runs / r.dismissals).toFixed(1) + " runs per dismissal" : "never out", r.dismissals >= 3 ? "dn" : "") + kc("Dot balls", r.dot_pct + "%", "scoring 0 runs");
      const mx = Math.max(150, ...r.phases.map((p) => p.sr));
      $("m-phase").innerHTML = r.phases.map((p) => barRow(p.phase, p.sr, `Strike rate ${p.sr} (${p.runs} runs, ${p.balls} balls, ${p.wkts} wickets)`, mx, "var(--l)", false)).join("");
    } catch (e) { $("m-cards").innerHTML = `<p class="err-msg">${esc(e.message.startsWith("404") ? `No IPL deliveries between ${bat} and ${bowl}. Check the spelling (e.g. "V Kohli").` : e.message)}</p>`; $("m-phase").innerHTML = ""; }
  }

  /* ---- pre-match ---- */
  let preInited = false;
  async function loadPre() {
    await whenReady;
    if (!preInited) { preInited = true; ["p-bat", "p-bowl", "p-venue"].forEach((k) => $(k).addEventListener("change", loadPre)); }
    const a = $("p-bat").value, b = $("p-bowl").value, v = $("p-venue").value;
    if (!a || !v) return;
    if (a === b) { $("p-out").innerHTML = '<p class="err-msg">Pick two different franchises.</p>'; return; }
    const kc = (t, val, pill, cls) => `<div class="kc"><div class="t"><span>${t}</span></div><b>${val}</b><span class="pl ${cls || ""}">${pill}</span></div>`;
    try {
      const q = (x) => encodeURIComponent(x);
      const [r, h] = await Promise.all([call("/v1/predict/prematch", { batting_team: a, bowling_team: b, venue: v }), call(`/v1/analytics/h2h?team_a=${q(a)}&team_b=${q(b)}&venue=${q(v)}`)]);
      // The shipped score model is the league-wide rolling par: no learned model beat it on validation, so it is the same for every
      // team pair and venue. Say so once, and show the numbers that do change with the picks (venue record, head-to-head).
      const vn = h.venue || {};
      $("p-out").innerHTML =
        kc("League par, 1st innings", r.projected_innings_1, `80% range ${r.innings_1_pi_80[0]}–${r.innings_1_pi_80[1]} · same for every team and venue`, "nu") +
        kc(`Average 1st innings at this venue`, vn.mean ?? "—", vn.matches ? `${vn.matches} matches · spread ±${vn.std ?? "—"}` : "no matches here yet", "up") +
        kc(`${esc(abbr(a))} v ${esc(abbr(b))} head-to-head`, `${h.wins_a}–${h.wins_b}`, `${h.matches} completed matches`, h.wins_a >= h.wins_b ? "up" : "dn") +
        kc(`${esc(abbr(a))} win`, pct(r.p_batting_team_win, 1), "weak prior", "nu") + kc(`${esc(abbr(b))} win`, pct(r.p_bowling_team_win, 1), "weak prior", "nu");
    } catch (e) { $("p-out").innerHTML = `<p class="err-msg">Could not load the pre-match prediction (${esc(e.message)}).</p>`; }
    renderPreMetrics();
  }
  let preMetricsDone = false;
  async function renderPreMetrics() {
    if (preMetricsDone) return;
    try {
      const m = await getCard(); preMetricsDone = true;
      const w = m.pre_match.win, sc = m.pre_match.score, fi = m.first_innings, ci = (x) => `${x[0].toFixed(1)}–${x[1].toFixed(1)}`;
      $("mc-pre").innerHTML =
        `<div class="g card rv in f1"><div class="k">Pre-match win probability</div><div class="bigno">${pct(w.accuracy)}</div><span class="pl dn">no signal</span><p class="k para">95% confidence interval ${(w.accuracy_ci95[0] * 100).toFixed(1)}–${(w.accuracy_ci95[1] * 100).toFixed(1)} against a ${pct(w.base_rate)} base rate. Franchise and venue alone do not predict winners.</p></div>` +
        `<div class="g card rv in f1"><div class="k">Pre-match 1st-innings score</div><div class="bigno">Average error ${sc.rmse.toFixed(1)} runs</div><span class="pl nu">${esc(sc.baseline_name)}</span><p class="k para">No learned model beat the par benchmark on validation, so none ships.</p></div>` +
        `<div class="g card rv in f1"><div class="k">Live 1st-innings projection</div><div class="bigno">Average error ${fi.rmse.toFixed(1)} runs</div><span class="pl up">vs ${fi.baseline_rmse.toFixed(1)} run-rate</span><p class="k para">R² ${fi.r2.toFixed(2)}, 95% confidence interval ${ci(fi.rmse_ci95)} runs.</p></div>`;
    } catch (e) { $("mc-pre").innerHTML = `<p class="err-msg">Could not load the model metrics (${esc(e.message)}).</p>`; }
  }

  /* ---- model card ---- */
  let cardLoaded = false;
  async function loadCard() {
    if (cardLoaded) return;
    try {
      await whenReady;
      const m = await getCard(); cardLoaded = true; fillMeta(m);
      const L = m.live, base = Object.entries(L.baselines || {}).find(([k]) => k.startsWith("Logistic"));
      const kc = (t, val, pill, cls) => `<div class="kc"><div class="t"><span>${t}</span></div><b>${val}</b><span class="pl ${cls || ""}">${pill}</span></div>`;
      const ci = L.ci95 && L.ci95.accuracy ? `95% confidence interval ${(L.ci95.accuracy[0] * 100).toFixed(1)}–${(L.ci95.accuracy[1] * 100).toFixed(1)}` : "";
      $("mc-cards").innerHTML = kc("Live accuracy", pct(L.accuracy), ci || `${L.n_test_matches} matches`, "up") + kc("Log-loss", L.log_loss.toFixed(3), base ? `baseline ${base[1].log_loss.toFixed(3)}` : "", "up") +
        kc("Brier score / calibration", `${L.brier_score.toFixed(3)}`, `Calibration error ${L.ece.toFixed(3)}`) + kc("ROC-AUC (ranking quality)", L.roc_auc.toFixed(3), `${L.n_test_matches} hold-out matches`) +
        kc("1st-innings average error", m.first_innings.rmse.toFixed(1), `vs ${m.first_innings.baseline_rmse.toFixed(1)} run-rate baseline`, "up");
      const pv = ((m.player_aware_live || {}).paired_vs_shipped || {})["Logistic + batter/bowler ratings"];
      if (pv) $("neg-p").textContent = `Paired log-loss (prediction error) difference ${pv.mean_diff.toFixed(3)} (95% confidence interval ${pv.ci95[0].toFixed(3)} to ${pv.ci95[1].toFixed(3)}), so the simpler chase-state model stays.`;
      else $("neg-p").textContent = m.player_aware_live.verdict || "";
      $("mc-stages").innerHTML = Object.entries(m.stages).map(([k, v]) => barRow(`Overs ${k}`, v.accuracy, `${pct(v.accuracy, 1)} (n=${v.n_balls})`, 1, "var(--l)", false)).join("");
    } catch (e) { $("mc-cards").innerHTML = `<p class="err-msg">Could not load the model card (${esc(e.message)}).</p>`; }
  }

  async function init() {
    setupChrome();
    syncOutputs();
    try {
      const health = await waitForApi();
      const meta = await call("/v1/metadata");
      const teams = [...ACTIVE.filter((t) => meta.teams.includes(t)), ...meta.teams.filter((t) => !ACTIVE.includes(t))];
      const venues = [...PRIORITY_VENUES.filter((v) => meta.venues.includes(v)), ...meta.venues.filter((v) => !PRIORITY_VENUES.includes(v))];
      fillSelect(el.chase, teams, "Mumbai Indians"); fillSelect(el.bowl, teams, "Chennai Super Kings"); fillSelect(el.venue, venues, "Wankhede Stadium");
      ["h-a", "p-bat"].forEach((k) => fillSelect($(k), teams, k === "h-a" ? "Mumbai Indians" : "Mumbai Indians"));
      ["h-b", "p-bowl"].forEach((k) => fillSelect($(k), teams, "Chennai Super Kings"));
      ["h-v", "p-venue"].forEach((k) => fillSelect($(k), venues, "Wankhede Stadium"));
      apiUp();
      loadLiveExtras();
      setStatus("ok", "API online", `Model API v${health.version} · live-model log-loss ${health.live_log_loss} · data through ${health.data_through}`);

      $("presets").innerHTML = PRESETS.map((p) => `<button type="button" data-name="${esc(p.name)}">${esc(p.name)}</button>`).join("");
      $("presets").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) applyPreset(PRESETS.find((p) => p.name === b.dataset.name)); });
      ["chase", "bowl", "venue", "target", "over", "ball", "score", "wkts"].forEach((k) => el[k].addEventListener("input", () => {
        document.querySelectorAll("#presets button").forEach((b) => b.classList.remove("on")); schedule();
      }));
      ["batter", "bowler"].forEach((k) => $(k).addEventListener("change", schedule));

      document.querySelectorAll("#pi-controls button").forEach((b) => b.addEventListener("click", () => {
        const attr = b.dataset.role ? "data-role" : "data-held";
        document.querySelectorAll(`#pi-controls [${attr}]`).forEach((x) => x.classList.toggle("on", x === b));
        loadPlayers();
      }));

      // restore the other tabs' selections from a shared link (before anything loads, so each tab opens once)
      const setSel = (id, v, list) => { if (v && (!list || list.includes(v))) $(id).value = v; };
      setSel("m-bat", Q.get("mb")); setSel("m-bowl", Q.get("mw"));
      setSel("h-a", Q.get("ha"), teams); setSel("h-b", Q.get("hb"), teams); setSel("h-v", Q.get("hv"), venues);
      setSel("p-bat", Q.get("pb"), teams); setSel("p-bowl", Q.get("pw"), teams); setSel("p-venue", Q.get("pv"), venues);
      if (Q.get("ph")) document.querySelectorAll("#pi-controls [data-held]").forEach((b) => b.classList.toggle("on", b.dataset.held === Q.get("ph")));
      if (Q.get("pe") === "old" || Q.get("pe") === "new") { phaseEra = Q.get("pe"); document.querySelectorAll("#ph-era button").forEach((b) => b.classList.toggle("on", b.dataset.era === phaseEra)); }

      const shared = sharedState();
      if (shared && teams.includes(shared.chase) && teams.includes(shared.bowl) && venues.includes(shared.venue)) {
        // set batter and bowler first so the single request applyPreset makes already includes them
        if (Q.get("bat")) $("batter").value = Q.get("bat");
        if (Q.get("bowl")) $("bowler").value = Q.get("bowl");
        applyPreset({ name: "", ...shared });
      } else {
        const start = { ...PRESETS[1] };
        if (start.chase !== myTeam && teams.includes(myTeam)) {
          if (start.bowl === myTeam) start.bowl = start.chase;
          start.chase = myTeam;
          start.name = "";
        }
        applyPreset(start);
      }
      loadPlayers();
      if (Array.isArray(meta.top_batters) && meta.top_batters.length) {
        $("players-bat").innerHTML = meta.top_batters.map((n) => `<option value="${esc(n)}">`).join("");
      } else {
        call("/v1/players/impact?role=bat&min_balls=300&limit=100").then((r) => {
          $("players-bat").innerHTML = r.players.map((p) => `<option value="${esc(p.player)}">`).join("");
        }).catch(() => {});
      }
      if (Array.isArray(meta.top_bowlers) && meta.top_bowlers.length) {
        $("players-bowl").innerHTML = meta.top_bowlers.map((n) => `<option value="${esc(n)}">`).join("");
      } else {
        call("/v1/players/impact?role=bowl&min_balls=300&limit=100").then((r) => {
          $("players-bowl").innerHTML = r.players.map((p) => `<option value="${esc(p.player)}">`).join("");
        }).catch(() => {});
      }
    } catch (e) {
      setStatus("err", "API offline", "Could not reach the model API. Refresh to retry, or open the Streamlit dashboard instead.");
    }
  }
  init();
})();
