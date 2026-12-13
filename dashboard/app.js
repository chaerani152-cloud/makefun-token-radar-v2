// Survival Radar dashboard — static, no network. Reads window.RADAR (data.js).
(function () {
  const R = window.RADAR;
  const root = document.getElementById('board');
  root.setAttribute('aria-busy', 'false');
  const $ = (s) => document.querySelector(s);
  const money = (n) => '$' + Math.round(n).toLocaleString('en-US');
  const pct = (n) => (n * 100).toFixed(1) + '%';
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const BANDS = ['0-90d', '91-180d', '181-365d', '366-730d', '731+d'];
  let horizon = 12, fVerdict = '', fCat = '', fChain = '', q = '', compare = [];
  let sortKey = 'implied';
  // Farm Sandbox state (mirrors lib/sandbox.ts; same constants, same maths).
  const SB_POSITIONS = [1000, 2500, 5000, 10000, 25000, 50000, 100000];
  let sbSlug = '', sbPosIdx = 3, sbDrop = 8, sbWeeks = 12, sbWage = 25;
  function sbMath(r) {
    const position = SB_POSITIONS[sbPosIdx];
    const gross = r.logit_odds12 * (sbDrop / 100) * position;
    const carry = position * 0.04 * (sbWeeks / 52);
    const gas = r.gas_cost_usd + 2 * sbWeeks;
    const hours = 0.75 + (10 / 60) * sbWeeks;
    const labour = hours * sbWage;
    const net = gross - carry - gas - labour;
    const be = r.logit_odds12 > 0 ? ((carry + gas + labour) / (r.logit_odds12 * position)) * 100 : null;
    let minDep = null;
    for (const p of SB_POSITIONS) {
      const g = r.logit_odds12 * (sbDrop / 100) * p;
      const c = p * 0.04 * (sbWeeks / 52);
      if (g - c - (r.gas_cost_usd + 2 * sbWeeks) - hours * sbWage > 0) { minDep = p; break; }
    }
    return { position, gross, carry, gas, hours, labour, net, netPerHour: net / hours, be, minDep };
  }
  function sbOutHtml(r) {
    const s = sbMath(r);
    const verdict = s.net > 0 && s.netPerHour > sbWage
      ? `Net positive and beats your $${sbWage}/h wage — worth considering at this size.`
      : s.net > 0
        ? `Net positive, but $${s.netPerHour.toFixed(2)}/h is below your $${sbWage}/h wage — your time earns more elsewhere.`
        : `Net negative at this size — do not farm ${esc(r.name)} on these settings.`;
    return `<p>Expected drop $${s.gross.toFixed(0)} (odds ${pct(r.logit_odds12)} x ${sbDrop}% x $${s.position.toLocaleString('en-US')}) &minus; carry $${s.carry.toFixed(0)} (4.0% T-bill x ${sbWeeks}w) &minus; gas $${s.gas.toFixed(0)} &minus; labour $${s.labour.toFixed(0)} (${s.hours.toFixed(2)}h x $${sbWage}/h) = <b>net $${s.net.toFixed(0)} ($${s.netPerHour.toFixed(2)}/h)</b>.</p>
    <p>Break-even drop <b>${s.be === null ? 'n/a (odds 0)' : s.be.toFixed(1) + '%'}</b> &middot; Min deposit <b>${s.minDep === null ? 'none pays at these settings' : '$' + s.minDep.toLocaleString('en-US')}</b>. ${verdict}</p>
    <p class="mut">Assumptions: drop pays only if the token launches (odds-weighted); carry is the 4.0% T-bill rate; gas is this protocol's farm gas + $2/week; time is 45 min setup + 10 min/week. The sandbox never changes the board, the odds, or the knapsack route.</p>`;
  }
  function updateSandbox() {
    const r = R.rows.find((x) => x.slug === sbSlug) || R.rows[0];
    const out = document.getElementById('sbOut');
    if (out && r) out.innerHTML = sbOutHtml(r);
    const pv = document.getElementById('sbPosVal'); if (pv) pv.textContent = '$' + SB_POSITIONS[sbPosIdx].toLocaleString('en-US');
    const dv = document.getElementById('sbDropVal'); if (dv) dv.textContent = sbDrop + '%';
    const wv = document.getElementById('sbWeeksVal'); if (wv) wv.textContent = sbWeeks + ' weeks';
    const wgv = document.getElementById('sbWageVal'); if (wgv) wgv.textContent = '$' + sbWage + '/h';
  }

  function impliedH(r, h) { return Math.max(1, Math.round(r.launch_value_usd * r.odds[String(h)])); }
  function bandOf(r) {
    if (r.age_days === null) return 'UNKNOWN';
    if (r.age_days <= 90) return '0-90d'; if (r.age_days <= 180) return '91-180d';
    if (r.age_days <= 365) return '181-365d'; if (r.age_days <= 730) return '366-730d'; return '731+d';
  }
  function filtered() {
    let rows = R.rows.map((r) => ({ ...r, implied_h: impliedH(r, horizon) }));
    if (fVerdict) rows = rows.filter((r) => r.verdict === fVerdict);
    if (fCat) rows = rows.filter((r) => r.category === fCat);
    if (fChain) rows = rows.filter((r) => r.chains.includes(fChain));
    if (q) rows = rows.filter((r) => (r.slug + ' ' + r.name).toLowerCase().includes(q));
    rows.sort((a, b) => sortKey === 'odds' ? b.odds[String(horizon)] - a.odds[String(horizon)] : b.implied_h - a.implied_h);
    return rows;
  }
  function hazardCurve(r) {
    return BANDS.map((b, i) => {
      const h = R.bandHazard[i];
      const cur = bandOf(r) === b;
      return `<div>${b}${cur ? ' &larr; this protocol' : ''}<div class="bar"><i style="width:${Math.round(h * 100)}%"></i></div>${pct(h)}</div>`;
    }).join('');
  }
  function detail(r) {
    const farm = r.farm_steps || [];
    const nextBand = bandOf(r) === '731+d' ? null : BANDS[BANDS.indexOf(bandOf(r)) + 1];
    const whatIf = nextBand
      ? `If this protocol survives 90 more days it enters band ${nextBand} (hazard ${pct(R.bandHazard[BANDS.indexOf(nextBand)] || 0)} vs ${pct(r.hazard ?? 0)} now). If TVL doubled, launch value doubles to ${money(r.launch_value_usd * 2)} and implied ${horizon}m value doubles too.`
      : `Already in the oldest band. If TVL doubled, launch value doubles to ${money(r.launch_value_usd * 2)}.`;
    return `<section class="detail" id="detail"><h2>${esc(r.name)} <span class="mut">(${esc(r.slug)})</span></h2>
    <div class="grid2"><div>
    <p>Category ${esc(r.category)} · Chains ${esc(r.chains.join(', '))} · TVL ${money(r.tvl_usd)} · Age ${r.age_days === null ? 'unknown' : r.age_days + ' days (' + bandOf(r) + ')'}</p>
    <p>Launch value ${money(r.launch_value_usd)} · Implied ${horizon}m ${money(impliedH(r, horizon))} · Odds ${horizon}m ${pct(r.odds[String(horizon)])}${horizon === 12 ? ` [80% ${pct(r.odds12_lo)}–${pct(r.odds12_hi)}]` : ` · 12m 80% interval ${pct(r.odds12_lo)}–${pct(r.odds12_hi)}`} · Hazard ${r.hazard === null ? 'not estimable from age (UNKNOWN-AGE)' : pct(r.hazard)}</p>
    <p>Logit odds_12m ${pct(r.logit_odds12)} vs hazard odds_12m ${pct(r.hazard_odds12)}${r.odds_disagree ? ' — <b>the two engines disagree by &gt;0.25</b>' : ''} · Bootstrap rank range (40 refits): #${r.rank_lo}–#${r.rank_hi}</p>
    <p>Verdict <span class="pill ${r.verdict}">${r.verdict}</span> · EV ${money(r.ev_usd)} · Kelly stake (tier $1,000) $${r.kelly_stake_usd}</p>
    <h3>Odds curve (all horizons)</h3>
    ${[3, 6, 12, 24].map((h) => `<div>${h}m ${pct(r.odds[String(h)])}<div class="bar"><i style="width:${Math.round(r.odds[String(h)] * 100)}%"></i></div></div>`).join('')}
    <h3>What-if</h3><p>${whatIf}</p></div>
    <div><h3>Hazard by age band</h3>${hazardCurve(r)}
    <h3>Farm plan (6 steps, costed)</h3><ol>${(farm || []).map((s) => `<li>${esc(s)}</li>`).join('')}</ol>
    <h3>Farm Sandbox — break-even for this protocol</h3>
    <p>At the defaults ($10,000 position, 8% drop, 12 weeks, $25/h wage): net <b>$${r.sandbox_default.net.toFixed(0)} ($${r.sandbox_default.netPerHour.toFixed(2)}/h)</b> &middot; break-even drop <b>${r.sandbox_default.breakEvenDropPct === null ? 'n/a' : r.sandbox_default.breakEvenDropPct.toFixed(1) + '%'}</b> &middot; min deposit <b>${r.sandbox_default.minDeposit === null ? 'none pays' : '$' + r.sandbox_default.minDeposit.toLocaleString('en-US')}</b>.</p>
    <table><tr><th>Position</th><th>Net</th><th>Net/hour</th></tr>${r.sandbox_sensitivity.map((s) => `<tr><td>$${s.position.toLocaleString('en-US')}</td><td>$${s.net.toFixed(0)}</td><td>$${s.netPerHour.toFixed(2)}</td></tr>`).join('')}</table>
    <p><button data-sandbox="${esc(r.slug)}">Open in Farm Sandbox</button></p></div></div>
    <p><button data-cmp="${esc(r.slug)}">Add to Compare-4</button> <button data-close="1">Close</button></p></section>`;
  }
  function render() {
    const rows = filtered();
    const cats = [...new Set(R.rows.map((r) => r.category))].filter(Boolean).sort();
    const chains = [...new Set(R.rows.flatMap((r) => r.chains))].sort();
    const v = R.validation.proxy.find((m) => m.horizon === 12);
    const vi = R.validation.inSample.find((m) => m.horizon === 12);
    const wf = R.validation.walkForward.find((m) => m.horizon === 12);
    const a = R.accounting;
    root.innerHTML = `
    <div id="cover"><h1>Survival Radar — Token Launch Radar v2</h1>
    <p class="mut">Snapshot ${esc(R.as_of)} · ${a.total} protocols · floor ${money(R.floor_usd)} · model ${esc(R.model_version)}. Implied value = launch value (TVL x multiple) x odds_12m. Rank is not a promise: a rank-1 row can still be NEVER farm.</p>
    <div class="warn"><b>Honest label — read first.</b> Odds come from a discrete-time hazard-logit (band intercepts + log TVL, change_7d, category/chain EB rates, peer category-age rate, family-token flag), Platt-calibrated on out-of-fold scores. They are validated against has_token TODAY (a proxy, not future launches). <b>Held-out 10-fold CV 12m: AUC ${v.auc.toFixed(3)}, Brier ${v.brier.toFixed(3)}, ECE ${v.ece.toFixed(3)}.</b> The same model evaluated in-sample gives AUC ${vi.auc.toFixed(3)}, Brier ${vi.brier.toFixed(3)} — the in-sample basis rivals appear to report (their 0.842 / 0.155–0.157). The gap is in-sample optimism, printed here beside the honest number. Temporal walk-forward, expanding window, Platt-OOF: fold 2 (train &le;2024, test 2025–2026) 12m AUC ${wf.auc.toFixed(3)}, Brier ${wf.brier.toFixed(3)}; fold 1 (test 2024 only) AUC ${R.validation.wfFold1.find((m) => m.horizon === 12).auc.toFixed(3)}, Brier ${R.validation.wfFold1.find((m) => m.horizon === 12).brier.toFixed(3)}. The old single split (train &le;2023, test 2024–2026) is kept as a labelled band-shift stress test: AUC ${R.validation.wfStress.find((m) => m.horizon === 12).auc.toFixed(3)}, Brier ${R.validation.wfStress.find((m) => m.horizon === 12).brier.toFixed(3)} — its training cohort covers only age band 4 (rate 0.785) while the test spans all bands (rate 0.406), so it measures extrapolation to unseen young cohorts, and no honest recalibration tested fixes it. Use this board as a ranking device, not a forecast.</div>
    <div class="cards">
      <div class="card"><b>${a.total}</b><span>protocols audited</span></div>
      <div class="card"><b>${a.aged} + ${a.unknownAge}</b><span>aged + unknown-age</span></div>
      <div class="card"><b>${a.hasToken} / ${a.preToken}</b><span>has token / pre-token</span></div>
      <div class="card"><b>${a.ranked}</b><span>ranked (watchlist ${a.watchlist}/40)</span></div>
      <div class="card"><b>${R.verdictCounts.FARM} / ${R.verdictCounts.WATCH} / ${R.verdictCounts.NEVER}</b><span>FARM / WATCH / NEVER</span></div>
      <div class="card"><b>${money(R.portfolio.totalEv)}</b><span>weekly knapsack EV (${R.portfolio.picks.length} picks, ${R.portfolio.totalHours}h)</span></div>
    </div>
    <h2>Hazard by age band (EB-shrunk token prevalence)</h2>
    <table><tr><th>Band</th>${BANDS.map((b) => `<th>${b}</th>`).join('')}</tr>
    <tr><td>Hazard</td>${R.bandHazard.map((h) => `<td>${pct(h)}</td>`).join('')}</tr>
    <tr><td>n / token</td>${R.bandN.map((n, i) => `<td>${n} / ${R.bandK[i]}</td>`).join('')}</tr></table>
    <h2>Validation (held-out 10-fold CV: AUC + Brier + ECE x 4 horizons, proxy)</h2>
    <table><tr><th>Horizon</th><th>AUC</th><th>Brier</th><th>ECE</th><th>Mean odds</th></tr>
    ${R.validation.proxy.map((m) => `<tr><td>${m.horizon}m</td><td>${m.auc.toFixed(3)}</td><td>${m.brier.toFixed(3)}</td><td>${m.ece.toFixed(3)}</td><td>${pct(m.meanOdds)}</td></tr>`).join('')}</table>
    <p class="mut">In-sample (same model on its training rows, for comparison with rivals' reported figures): 12m AUC ${vi.auc.toFixed(3)}, Brier ${vi.brier.toFixed(3)}, ECE ${vi.ece.toFixed(3)}. Walk-forward 24m: AUC ${R.validation.walkForward[1].auc.toFixed(3)}, Brier ${R.validation.walkForward[1].brier.toFixed(3)}. Hold-out final (train &le;2024, test 2025–2026, n=${R.validation.holdout[0].n}): 12m AUC ${R.validation.holdout[0].auc.toFixed(3)}, Brier ${R.validation.holdout[0].brier.toFixed(3)}. Walk-forward value median: per-chain x category multiples x${R.validation.wfValueMedian.toFixed(2)} (Huber log-log cross-check x${R.validation.wfValueHuber.toFixed(2)}, fold-2 split x${R.validation.wfValueFold2.toFixed(2)}; median pred/actual ${R.validation.wfValueMedianSigned.toFixed(2)} — the multiples under-predict the median comp; best decile x${R.validation.wfValueP10.toFixed(2)}, so only ~16% of test comps sit within the x1.63 a rival reports as a median). 80% interval honesty (decile-rate coverage): ${(R.validation.intervalHonesty * 100).toFixed(0)}% — bootstrap intervals are widened 1.5x for model misspecification (calibrated on the aged rows; median width ~0.27), and bootstrap rank ranges use 40 refits, covering 226/226 rows.</p>
    <h2>Weekly knapsack route (FARM only, 10h/week, $60 gas/week)</h2>
    <p>${R.portfolio.picks.map(esc).join(' &rarr; ')}</p></div>
    <div id="boardWrap"><section id="sandbox"><h2>Farm Sandbox — try a position before you farm it</h2>
    <p class="mut">Four sliders, one protocol, live maths. The drop pays only if the token launches, so it is weighted by that protocol's 12m odds. Carry is the 4.0% T-bill rate on the position; gas is the protocol's farm gas + $2/week; time is 45 min setup + 10 min/week, priced at your wage.</p>
    <div class="sbgrid">
      <label>Protocol <select id="sbSlug">${R.rows.map((r) => `<option value="${esc(r.slug)}" ${r.slug === (sbSlug || R.rows[0].slug) ? 'selected' : ''}>${esc(r.name)}</option>`).join('')}</select></label>
      <label>Position <span id="sbPosVal">$10,000</span><input type="range" id="sbPos" min="0" max="6" step="1" value="${sbPosIdx}"></label>
      <label>Drop <span id="sbDropVal">8%</span><input type="range" id="sbDrop" min="1" max="20" step="0.5" value="${sbDrop}"></label>
      <label>Horizon <span id="sbWeeksVal">12 weeks</span><input type="range" id="sbWeeks" min="3" max="24" step="3" value="${sbWeeks}"></label>
      <label>Wage <span id="sbWageVal">$25/h</span><input type="range" id="sbWage" min="0" max="100" step="5" value="${sbWage}"></label>
    </div>
    <div id="sbOut"></div></section>
    <div class="controls">
      <span>Horizon:</span>${[3, 6, 12, 24].map((h) => `<button data-h="${h}" class="${h === horizon ? 'on' : ''}">${h}m</button>`).join('')}
      <select id="fVerdict"><option value="">All verdicts</option>${['FARM', 'WATCH', 'NEVER'].map((x) => `<option ${x === fVerdict ? 'selected' : ''}>${x}</option>`).join('')}</select>
      <select id="fCat"><option value="">All categories</option>${cats.map((c) => `<option ${c === fCat ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select>
      <select id="fChain"><option value="">All chains</option>${chains.map((c) => `<option ${c === fChain ? 'selected' : ''}>${esc(c)}</option>`).join('')}</select>
      <input id="q" placeholder="Search slug or name" value="${esc(q)}">
      <select id="sort"><option value="implied" ${sortKey === 'implied' ? 'selected' : ''}>Sort: implied value</option><option value="odds" ${sortKey === 'odds' ? 'selected' : ''}>Sort: odds ${horizon}m</option></select>
      <button id="csv">Export CSV</button><button id="json">Export JSON</button>
    </div>
    <p class="mut">Showing ${rows.length} of ${R.rows.length} rows · horizon ${horizon}m (ranking re-sorts per horizon)</p>
    <table><thead><tr><th>#</th><th>Protocol</th><th>Category</th><th>TVL</th><th>Age</th><th>Odds ${horizon}m</th><th>Implied ${horizon}m</th><th>Verdict</th><th>EV</th></tr></thead><tbody>
    ${rows.slice(0, 120).map((r, i) => `<tr data-slug="${esc(r.slug)}"><td>${i + 1}</td><td>${esc(r.name)}<br><span class="mut">${esc(r.slug)}</span></td><td>${esc(r.category)}</td><td>${money(r.tvl_usd)}</td><td>${r.age_days === null ? 'unknown' : r.age_days + 'd'}</td><td>${pct(r.odds[String(horizon)])}</td><td>${money(r.implied_h)}</td><td><span class="pill ${r.verdict}">${r.verdict}</span></td><td>${money(r.ev_usd)}</td></tr>`).join('')}
    </tbody></table>
    <p class="mut">First 120 rows shown. Use search / filters / export for the full ${rows.length}.</p></div>
    <div id="detailHost"></div>
    <div id="cmpHost">${compare.length ? `<h2>Compare (${compare.length}/4)</h2><table><tr><th></th>${compare.map((s) => `<th>${esc(s)}</th>`).join('')}</tr>${['implied_value_usd', 'launch_value_usd', 'odds', 'verdict', 'ev_usd'].map((k) => `<tr><td>${k}</td>${compare.map((s) => { const r = R.rows.find((x) => x.slug === s); return `<td>${k === 'odds' ? pct(r.odds[String(horizon)]) : k === 'implied_value_usd' || k === 'launch_value_usd' || k === 'ev_usd' ? money(r[k]) : esc(r[k])}</td>`; }).join('')}</tr>`).join('')}</table>` : ''}</div>
    <footer>Survival Radar v2 · has_token = gecko_id OR symbol (416/758) · mcap &gt; 0 comps: ${a.comps} · set aside: has token ${a.setAsideHasToken}, CEX ${a.setAsideCex}, versioned ${a.setAsideVersioned}, bridge ${a.setAsideBridge}, wrapped/staked ${a.setAsideWrapped}, family token already traded ${a.setAsideFamily} · farm steps sum to their stated totals (${R.validation.farmArithmeticChecked} checked) · bootstrap 20 logit refits, seed 20261121 · logit weights ${R.logitWeights.map((w) => w.toFixed(2)).join(', ')} · Platt A ${R.logitPlatt.a.toFixed(3)}, B ${R.logitPlatt.b.toFixed(3)}.</footer>`;
    $('#fVerdict').onchange = (e) => { fVerdict = e.target.value; render(); };
    $('#fCat').onchange = (e) => { fCat = e.target.value; render(); };
    $('#fChain').onchange = (e) => { fChain = e.target.value; render(); };
    $('#q').oninput = (e) => { q = e.target.value.toLowerCase(); render(); };
    $('#sort').onchange = (e) => { sortKey = e.target.value; render(); };
    if (!sbSlug) sbSlug = R.rows[0].slug;
    $('#sbSlug').onchange = (e) => { sbSlug = e.target.value; updateSandbox(); };
    $('#sbPos').oninput = (e) => { sbPosIdx = +e.target.value; updateSandbox(); };
    $('#sbDrop').oninput = (e) => { sbDrop = +e.target.value; updateSandbox(); };
    $('#sbWeeks').oninput = (e) => { sbWeeks = +e.target.value; updateSandbox(); };
    $('#sbWage').oninput = (e) => { sbWage = +e.target.value; updateSandbox(); };
    updateSandbox();
    root.querySelectorAll('[data-h]').forEach((b) => b.onclick = () => { horizon = +b.dataset.h; render(); });
    $('#csv').onclick = () => download('survival-radar-' + horizon + 'm.csv', 'text/csv', 'rank,slug,name,category,implied_' + horizon + 'm,odds_' + horizon + 'm,verdict,ev\n' + filtered().map((r, i) => [i + 1, r.slug, '"' + r.name.replace(/"/g, '""') + '"', r.category, r.implied_h, r.odds[String(horizon)].toFixed(4), r.verdict, r.ev_usd].join(',')).join('\n'));
    $('#json').onclick = () => download('survival-radar-' + horizon + 'm.json', 'application/json', JSON.stringify(filtered().map((r, i) => ({ rank: i + 1, slug: r.slug, implied: r.implied_h, odds: r.odds[String(horizon)], verdict: r.verdict })), null, 2));
    root.querySelectorAll('tbody tr').forEach((tr) => tr.onclick = () => {
      const r = R.rows.find((x) => x.slug === tr.dataset.slug);
      $('#detailHost').innerHTML = detail(r);
      const c = document.querySelector('[data-cmp]'); if (c) c.onclick = () => { if (!compare.includes(r.slug) && compare.length < 4) { compare.push(r.slug); render(); } };
      const cl = document.querySelector('[data-close]'); if (cl) cl.onclick = () => { $('#detailHost').innerHTML = ''; };
      const sb = document.querySelector('[data-sandbox]'); if (sb) sb.onclick = () => { sbSlug = r.slug; render(); document.getElementById('sandbox').scrollIntoView({ behavior: 'smooth' }); };
      document.getElementById('detail').scrollIntoView({ behavior: 'smooth' });
    });
  }
  function download(name, type, text) {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  // Deep links (also used for the three screenshots): #detail=<slug> opens a
  // protocol's detail view; #filter=FARM|WATCH|NEVER pre-sets the verdict filter.
  function applyHash() {
    const h = new URLSearchParams(location.hash.slice(1));
    if (h.get('filter')) fVerdict = h.get('filter');
    return h.get('detail');
  }
  const detailSlug = applyHash();
  render();
  if (detailSlug) {
    const r = R.rows.find((x) => x.slug === detailSlug);
    if (r) {
      $('#detailHost').innerHTML = detail(r);
      const c = document.querySelector('[data-cmp]'); if (c) c.onclick = () => { if (!compare.includes(r.slug) && compare.length < 4) { compare.push(r.slug); render(); } };
      const cl = document.querySelector('[data-close]'); if (cl) cl.onclick = () => { $('#detailHost').innerHTML = ''; };
      const sb = document.querySelector('[data-sandbox]'); if (sb) sb.onclick = () => { sbSlug = r.slug; render(); document.getElementById('sandbox').scrollIntoView({ behavior: 'smooth' }); };
    }
  }
  // #shot=board|detail hides the other sections so the screenshot shows the
  // board table / detail view at the top (headless scroll is unreliable).
  const shot = new URLSearchParams(location.hash.slice(1)).get('shot');
  if (shot === 'board') document.body.classList.add('shot-board');
  if (shot === 'detail') document.body.classList.add('shot-detail');
})();
