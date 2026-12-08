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
  const ACTIVE = Object.keys(TEAMS);
  const PRIORITY_VENUES = [
    "Wankhede Stadium", "M Chinnaswamy Stadium", "MA Chidambaram Stadium", "Eden Gardens", "Arun Jaitley Stadium",
    "Narendra Modi Stadium", "Rajiv Gandhi International Stadium", "Sawai Mansingh Stadium",
  ];
  const PRESETS = [
    { name: "Last-over thriller (18 off 6)", chase: "Royal Challengers Bengaluru", bowl: "Chennai Super Kings", venue: "M Chinnaswamy Stadium", target: 204, over: 19, ball: 0, score: 186, wkts: 5 },
    { name: "Wankhede cruise (134/3 in 14 ov)", chase: "Mumbai Indians", bowl: "Chennai Super Kings", venue: "Wankhede Stadium", target: 186, over: 14, ball: 0, score: 134, wkts: 3 },
    { name: "Chepauk collapse (94/6 chasing 172)", chase: "Kolkata Knight Riders", bowl: "Chennai Super Kings", venue: "MA Chidambaram Stadium", target: 172, over: 13, ball: 2, score: 94, wkts: 6 },
  ];
  const NB_CLASSES = [
    ["dot", "Dot", "#64748b"], ["1", "1 run", "#94a3b8"], ["2", "2 runs", "#38bdf8"], ["3+", "3+ runs", "#a78bfa"],
    ["four", "Four", "#10b981"], ["six", "Six", "#f9cd05"], ["wicket", "Wicket", "#ef4444"],
  ];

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

  function setStatus(kind, text) {
    el.status.className = "status " + kind;
    el.statusText.textContent = text;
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
      setStatus("wake", `Waking the free model server, this can take up to a minute (${s}s)...`);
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
      target, over, ball, balls: over * 6 + ball, score: Math.min(+el.score.value, target + 6), wkts: +el.wkts.value,
    };
  }

  function syncOutputs() {
    const target = +el.target.value;
    el.score.max = target + 6;
    if (+el.score.value > target + 6) el.score.value = target + 6;
    $("o-target").textContent = target;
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

  function renderLive(s, r) {
    const c = color(s.chase);
    const left = r.p_chasing_win, right = r.p_bowling_win;
    $("scoreline").innerHTML =
      `<span class="tag" style="background:${c}">${esc(abbr(s.chase))}</span>` +
      `<span class="big">${s.score}/${s.wkts}</span>` +
      `<span class="meta">(${s.over}.${s.ball} ov · target ${s.target})</span>` +
      `<span class="need">${esc(abbr(s.chase))} need ${r.chase_state.runs_to_win} off ${r.chase_state.balls_remaining}</span>`;
    $("pl-left").textContent = `${abbr(s.chase)} ${pct(left)}`;
    $("pl-right").textContent = `${pct(right)} ${abbr(s.bowl)}`;
    const fill = $("pb-fill");
    fill.style.width = (left * 100).toFixed(1) + "%";
    fill.style.background = `linear-gradient(90deg, ${c}, ${c})`;
    $("pb-fill").parentElement.style.background = color(s.bowl, "#334155");
    const cs = r.chase_state;
    $("chips").innerHTML = [
      ["Required RR", cs.required_run_rate.toFixed(2)], ["Current RR", cs.current_run_rate.toFixed(2)],
      ["Wickets in hand", `${cs.wickets_in_hand}/10`], ["Balls left", cs.balls_remaining],
    ].map(([k, v]) => `<div class="chip"><b>${v}</b><span>${k}</span></div>`).join("");
    const d = (r.drivers && r.drivers.drivers) || [];
    const max = Math.max(0.05, ...d.map((x) => Math.abs(x.contribution)));
    $("drivers").innerHTML = d
      .slice().sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
      .map((x) => barRow(x.feature, x.contribution, `${x.contribution >= 0 ? "+" : ""}${(x.contribution * 100).toFixed(1)} pp`, max, "", true)).join("");
  }

  function renderNext(r, s) {
    const p = r.probabilities;
    $("nb-bars").innerHTML = NB_CLASSES.map(([k, label, col]) => barRow(label, p[k], pct(p[k]), 0.55, col, false)).join("");
    const o = r.next_over;
    const who = [s.batter && r.batter_known ? s.batter : null, s.bowler && r.bowler_known ? s.bowler : null].filter(Boolean);
    $("nb-kpis").innerHTML = o ? [
      ["Expected runs", o.expected_runs.toFixed(1)], ["Wicket in over", pct(o.p_wicket, 0)], ["15+ runs", pct(o.p_15_plus, 0)],
    ].map(([k, v]) => `<div class="kpi"><b>${v}</b><span>${k}</span></div>`).join("") : "";
    $("nb-note").textContent = o
      ? `80% of simulated overs score ${o.runs_p10}–${o.runs_p90} runs. Next ball: ${r.expected_runs.toFixed(2)} expected runs, ${pct(r.p_wicket)} wicket, ${pct(r.p_boundary)} boundary.` +
        (who.length ? ` Using ratings for ${who.join(" and ")}.` : " Using league-average batter and bowler.")
      : "";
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
    const mine = ++seq;
    document.querySelector(".result").classList.add("skel");
    try {
      const live = call("/v1/predict/live", {
        chasing_team: s.chase, bowling_team: s.bowl, venue: s.venue, target: s.target,
        current_score: s.score, wickets_lost: s.wkts, legal_balls_done: s.balls, include_drivers: true,
      }, ctl.signal);
      const nb = call("/v1/predict/next-ball", {
        batting_team: s.chase, bowling_team: s.bowl, venue: s.venue, innings: 2, target: s.target,
        legal_balls_done: s.balls, current_score: s.score, wickets_lost: s.wkts,
        batter: s.batter || null, bowler: s.bowler || null, simulate_over: true,
      }, ctl.signal);
      const [lr, nr] = await Promise.all([live, nb]);
      if (mine !== seq) return;
      renderLive(s, lr);
      renderNext(nr, s);
    } catch (e) {
      if (e.name === "AbortError") return;
      $("drivers").innerHTML = `<p class="err-msg">Could not reach the model API (${esc(e.message)}). Try again in a moment.</p>`;
    } finally {
      if (mine === seq) document.querySelector(".result").classList.remove("skel");
    }
  }

  async function loadPlayers() {
    const box = $("pi-bars");
    const role = document.querySelector("#pi-controls [data-role].on").dataset.role;
    const held = document.querySelector("#pi-controls [data-held].on").dataset.held === "true";
    box.classList.add("skel");
    try {
      const r = await call(`/v1/players/impact?role=${role}&heldout_only=${held}&min_balls=120&limit=12`);
      const max = Math.max(...r.players.map((p) => p.total_wpa));
      box.innerHTML = r.players.map((p) =>
        barRow(`${p.player} (${abbr(p.team)})`, p.total_wpa, `+${(p.total_wpa * 100).toFixed(0)} pp`, max * 1.05, color(p.team), false)).join("");
    } catch (e) {
      box.innerHTML = `<p class="err-msg">Could not load leaderboard (${esc(e.message)}).</p>`;
    } finally { box.classList.remove("skel"); }
  }

  function applyPreset(p) {
    el.chase.value = p.chase; el.bowl.value = p.bowl; el.venue.value = p.venue;
    el.target.value = p.target; el.over.value = p.over; el.ball.value = p.ball; el.wkts.value = p.wkts;
    syncOutputs(); el.score.value = p.score; syncOutputs();
    document.querySelectorAll("#presets button").forEach((b) => b.classList.toggle("on", b.dataset.name === p.name));
    compute();
  }

  async function init() {
    syncOutputs();
    try {
      const health = await waitForApi();
      const meta = await call("/v1/metadata");
      const teams = [...ACTIVE.filter((t) => meta.teams.includes(t)), ...meta.teams.filter((t) => !ACTIVE.includes(t))];
      const venues = [...PRIORITY_VENUES.filter((v) => meta.venues.includes(v)), ...meta.venues.filter((v) => !PRIORITY_VENUES.includes(v))];
      fillSelect(el.chase, teams, "Mumbai Indians"); fillSelect(el.bowl, teams, "Chennai Super Kings"); fillSelect(el.venue, venues, "Wankhede Stadium");
      setStatus("ok", `Model API online · v${health.version} · live-model log-loss ${health.live_log_loss} · data through ${health.data_through}`);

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

      applyPreset(PRESETS[1]);
      loadPlayers();
      call("/v1/players/impact?role=bat&min_balls=300&limit=100").then((r) => {
        $("players-bat").innerHTML = r.players.map((p) => `<option value="${esc(p.player)}">`).join("");
      }).catch(() => {});
      call("/v1/players/impact?role=bowl&min_balls=300&limit=100").then((r) => {
        $("players-bowl").innerHTML = r.players.map((p) => `<option value="${esc(p.player)}">`).join("");
      }).catch(() => {});
    } catch (e) {
      setStatus("err", "Could not reach the model API. Refresh to retry, or open the full dashboard instead.");
    }
  }
  init();
})();
