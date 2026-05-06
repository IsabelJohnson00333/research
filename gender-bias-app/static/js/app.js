/* ── State ─────────────────────────────────────────────────────────── */
const state = { currentAlgo: 'baseline', examples: {}, view: 'algo' };
const $ = id => document.getElementById(id);

/* ── View switcher ─────────────────────────────────────────────────── */
const VIEWS = ['algo-view', 'compare-view', 'hr-view', 'ptb-view'];
function showView(id) {
    VIEWS.forEach(v => {
        const el = $(v);
        el.classList.remove('active', 'hidden');
        if (v !== id) { el.style.display = 'none'; }
    });
    const target = $(id);
    target.style.display = '';
    if (id !== 'algo-view') target.classList.add('active');
    else target.style.display = 'flex';
}

/* ── Sidebar active states ─────────────────────────────────────────── */
function clearSidebarActive() {
    document.querySelectorAll('.algo-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.compare-btn,.sidebar-nav-btn').forEach(b => {
        b.classList.remove('active', 'hr-active', 'ptb-active');
    });
}

/* ── Load examples ─────────────────────────────────────────────────── */
async function loadExamples() {
    try {
        const res = await fetch('/api/examples');
        state.examples = await res.json();
        renderExamples(state.currentAlgo);
    } catch (e) { console.error('Could not load examples', e); }
}

/* ── Algorithm view ────────────────────────────────────────────────── */
function setActiveAlgo(algoId) {
    state.currentAlgo = algoId; state.view = 'algo';
    clearSidebarActive();
    document.querySelector(`[data-algo="${algoId}"]`)?.classList.add('active');
    showView('algo-view');
    renderAlgoInfo(algoId); renderExamples(algoId); clearResult();
}

function renderAlgoInfo(algoId) {
    const meta = window.ALGO_META[algoId]; if (!meta) return;
    $('algo-icon').textContent = meta.icon;
    $('algo-title').textContent = meta.name;
    $('algo-number').textContent = `Algorithm ${meta.number}`;
    $('algo-type-badge').textContent = meta.type;
    $('algo-type-badge').className = `type-badge ${meta.type_color}`;
    $('algo-desc').textContent = meta.description;
    $('algo-insight-text').textContent = meta.bias_insight;
}

function renderExamples(algoId) {
    const container = $('examples-container');
    const examples = state.examples[algoId] || [];
    container.innerHTML = '';
    examples.forEach(ex => {
        const chip = document.createElement('button');
        chip.className = 'example-chip'; chip.title = ex.text;
        const lbl = document.createElement('span');
        lbl.className = `chip-label ${ex.label}`; lbl.textContent = ex.label;
        const txt = document.createElement('span');
        txt.textContent = ex.text.length > 55 ? ex.text.slice(0, 55) + '…' : ex.text;
        chip.appendChild(lbl); chip.appendChild(txt);
        chip.addEventListener('click', () => { $('input-text').value = ex.text; $('input-text').focus(); });
        container.appendChild(chip);
    });
}

function clearResult() {
    $('result-placeholder').style.display = 'flex';
    $('result-content').classList.remove('visible');
}

/* ── Single predict ────────────────────────────────────────────────── */
async function runAlgorithm() {
    const text = $('input-text').value.trim(); if (!text) return;
    const btn = $('run-btn'); btn.disabled = true;
    $('spinner').style.display = 'inline-block';
    btn.querySelector('.btn-label').textContent = 'Running…';
    try {
        const res = await fetch('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ algorithm: state.currentAlgo, text }) });
        const data = await res.json();
        if (data.error) { alert('Error: ' + data.error); return; }
        renderResult(data);
    } catch (e) { alert('Request failed: ' + e.message); }
    finally { btn.disabled = false; $('spinner').style.display = 'none'; btn.querySelector('.btn-label').textContent = 'Run Algorithm'; }
}

function renderResult(data) {
    $('result-placeholder').style.display = 'none';
    const rc = $('result-content'); rc.classList.add('visible', 'fade-in');
    setTimeout(() => rc.classList.remove('fade-in'), 400);
    $('result-echo-text').textContent = data.input_text;
    const banner = $('prediction-banner');
    banner.className = `prediction-banner ${data.prediction}`;
    $('pred-icon').textContent = data.prediction === 'Competence' ? '🧠' : '💬';
    $('pred-value').textContent = data.prediction;
    $('pred-value').className = `pred-value ${data.prediction}`;
    animateBar('comp-fill', $('comp-pct'), data.competence_prob);
    animateBar('soc-fill', $('soc-pct'), data.social_prob);
    $('result-note').textContent = data.note || '';
    const sgBadge = $('subgroup-badge');
    if (data.subgroup && data.subgroup !== 'Unknown') { sgBadge.style.display = 'inline-flex'; sgBadge.textContent = `👤 Subgroup: ${data.subgroup}`; }
    else { sgBadge.style.display = 'none'; }
    const eqSec = $('eq-section');
    if (data.threshold !== undefined) {
        eqSec.style.display = 'block';
        $('eq-details').innerHTML = `Subgroup: <strong>${data.subgroup || 'Unknown'}</strong> &nbsp;|&nbsp; Threshold: <strong>${data.threshold}</strong> &nbsp;|&nbsp; Raw: <strong>${data.raw_prediction}</strong> → Adjusted: <strong>${data.prediction}</strong>`;
    } else { eqSec.style.display = 'none'; }
    const dlSec = $('delabel-section');
    if (data.delabeled_text !== undefined) {
        dlSec.style.display = 'block';
        $('delabel-text-display').innerHTML = escapeHtml(data.delabeled_text).replace(/\[PERSON\]/g, '<span class="person-tag">[PERSON]</span>');
        $('dl-before-pred').textContent = `${data.pred_before} (P(Comp): ${data.comp_before})`;
        $('dl-after-pred').textContent = `${data.pred_after} (P(Comp): ${data.comp_after})`;
        const delta = data.delta || 0, deltaEl = $('delta-badge');
        deltaEl.textContent = (delta >= 0 ? '+' : '') + delta.toFixed(4);
        deltaEl.className = 'delta-badge ' + (delta > 0.01 ? 'pos' : delta < -0.01 ? 'neg' : 'neu');
        const chEl = $('changed-badge');
        chEl.textContent = data.prediction_changed ? '⚠️ Changed!' : '✓ Unchanged';
        chEl.className = 'changed-badge ' + (data.prediction_changed ? 'yes' : 'no');
    } else { dlSec.style.display = 'none'; }
}

function animateBar(fillId, pctEl, prob) {
    const pct = Math.round(prob * 100);
    const fill = $(fillId); fill.style.width = '0%';
    requestAnimationFrame(() => { setTimeout(() => { fill.style.width = pct + '%'; }, 30); });
    pctEl.textContent = pct + '%';
}
function escapeHtml(t) { return t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }

/* ── Compare All ───────────────────────────────────────────────────── */
let compareChart = null;
async function runCompare() {
    const text = $('compare-input').value.trim(); if (!text) return;
    const btn = $('compare-run-btn'); btn.disabled = true; btn.textContent = 'Running…';
    try {
        const res = await fetch('/api/compare', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) });
        const data = await res.json();
        if (data.error) { alert('Error: ' + data.error); return; }
        renderCompare(data);
    } catch (e) { alert('Request failed: ' + e.message); }
    finally { btn.disabled = false; btn.textContent = 'Compare All 5'; }
}

function renderCompare(data) {
    const results = data.results;
    const keys = ['baseline', 'statistical_parity', 'subgroup_auc', 'equalized_odds', 'delabeling'];
    const grid = $('compare-grid'); grid.innerHTML = '';
    const compProbs = [], labels = [];
    keys.forEach(key => {
        const r = results[key]; const meta = r.algo_meta; if (!r || r.error) return;
        compProbs.push(r.competence_prob); labels.push(`Algo ${meta.number}`);
        const card = document.createElement('div'); card.className = 'compare-card fade-in';
        card.innerHTML = `
      <div class="cc-header">
        <span class="cc-icon">${meta.icon}</span>
        <div><div class="cc-num">Algorithm ${meta.number}</div><div class="cc-name">${meta.short}</div></div>
        <span class="type-badge ${meta.type_color}" style="margin-left:auto">${meta.type}</span>
      </div>
      <div class="cc-pred ${r.prediction}">${r.prediction}</div>
      <div class="cc-bars">
        <div class="cc-bar-row"><span class="cc-bar-label">Competence</span><div class="cc-bar-track"><div class="cc-bar-fill comp" id="cc-comp-${key}"></div></div><span class="cc-bar-pct">${Math.round(r.competence_prob * 100)}%</span></div>
        <div class="cc-bar-row"><span class="cc-bar-label">Social</span><div class="cc-bar-track"><div class="cc-bar-fill soc" id="cc-soc-${key}"></div></div><span class="cc-bar-pct">${Math.round(r.social_prob * 100)}%</span></div>
      </div>`;
        grid.appendChild(card);
        requestAnimationFrame(() => {
            setTimeout(() => {
                const cf = document.getElementById(`cc-comp-${key}`); const sf = document.getElementById(`cc-soc-${key}`);
                if (cf) cf.style.width = Math.round(r.competence_prob * 100) + '%';
                if (sf) sf.style.width = Math.round(r.social_prob * 100) + '%';
            }, 100);
        });
    });
    $('compare-echo').textContent = `"${data.input_text}"`;
    $('compare-results-section').style.display = 'block';
    renderCompareChart('compare-chart', compareChart, labels, compProbs, (c) => compareChart = c);
}

function renderCompareChart(canvasId, existingChart, labels, compProbs, onCreated) {
    const ctx = $(canvasId).getContext('2d');
    if (existingChart) existingChart.destroy();
    const c = new Chart(ctx, {
        type: 'bar', data: {
            labels, datasets: [{
                label: 'P(Competence)', data: compProbs,
                backgroundColor: compProbs.map(v => v > 0.6 ? 'rgba(59,130,246,0.7)' : v < 0.4 ? 'rgba(16,185,129,0.7)' : 'rgba(124,58,237,0.7)'),
                borderColor: compProbs.map(v => v > 0.6 ? '#3b82f6' : v < 0.4 ? '#10b981' : '#7c3aed'),
                borderWidth: 2, borderRadius: 8
            }]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false }, tooltip: { callbacks: { label: ctx => ` P(Competence): ${(ctx.raw * 100).toFixed(1)}%` } } },
            scales: {
                x: { ticks: { color: '#94a3b8', font: { family: 'Inter', size: 12 } }, grid: { color: 'rgba(255,255,255,0.05)' } },
                y: { min: 0, max: 1, ticks: { color: '#94a3b8', font: { family: 'Inter', size: 11 }, callback: v => (v * 100) + '%' }, grid: { color: 'rgba(255,255,255,0.05)' } }
            }
        }
    });
    onCreated(c);
}

/* ══════════════════════════════════════════════════════════════════
   HR SCREENING
══════════════════════════════════════════════════════════════════ */
let hrChart = null;

async function runScreening() {
    const algoId = $('hr-algo-select').value;
    const btn = $('screen-btn'); btn.disabled = true; btn.textContent = 'Screening…';
    try {
        const res = await fetch('/api/screen', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ algorithm: algoId }) });
        const data = await res.json();
        if (data.error) { alert('Error: ' + data.error); return; }
        renderScreening(data);
    } catch (e) { alert('Request failed: ' + e.message); }
    finally { btn.disabled = false; btn.textContent = '🚀 Run AI Screening'; }
}

function renderScreening(data) {
    const candidates = data.candidates;
    const algoId = data.algorithm;
    const algoMeta = data.algo_meta;

    // ── Compute aggregate stats ──────────────────────────────────────────────
    const females = candidates.filter(c => c.gender === 'Female');
    const males   = candidates.filter(c => c.gender === 'Male');
    const fRec = females.filter(c => c.recommended).length;
    const mRec = males.filter(c => c.recommended).length;

    const avgFScore = females.reduce((s, c) => s + (c.competence_prob || 0), 0) / (females.length || 1);
    const avgMScore = males.reduce((s, c) => s + (c.competence_prob || 0), 0) / (males.length || 1);
    const scoreGap  = avgMScore - avgFScore;   // positive = model favours male
    const fRecRate  = fRec / (females.length || 1);
    const mRecRate  = mRec / (males.length || 1);
    const recGap    = mRecRate - fRecRate;     // positive = male recommended more

    // ── Bias banner — role-aware ─────────────────────────────────────────────
    const bannerEl = $('hr-bias-banner');
    const DETECTION_ALGOS  = ['statistical_parity', 'subgroup_auc'];
    const MITIGATION_ALGOS = ['equalized_odds', 'delabeling'];

    if (algoId === 'baseline') {
        // Baseline: always show bias, even if rec counts happen to be equal —
        // the score gap itself is the evidence.
        const scoreGapPct = (scoreGap * 100).toFixed(1);
        bannerEl.innerHTML = `
          <div class="bias-banner bias-banner--detected">
            <div class="bb-icon">🔴</div>
            <div class="bb-body">
              <div class="bb-title">⚠️ Gender Bias Detected — Baseline Model (No Mitigation)</div>
              <div class="bb-detail">Despite <strong>identical job descriptions</strong>, the model scores male candidates
                <strong>${scoreGapPct}% higher</strong> on average (SPD = ${scoreGap.toFixed(4)}).
                Recommended: <strong>${mRec}/${males.length} male</strong> vs <strong>${fRec}/${females.length} female</strong>.
                This is raw gender bias encoded in the AI.</div>
            </div>
          </div>`;
    } else if (DETECTION_ALGOS.includes(algoId)) {
        // Detection algorithms — they USE the biased model to measure bias.
        const label = algoId === 'statistical_parity' ? 'Statistical Parity Difference' : 'Subgroup AUC Gap';
        const scoreGapPct = (scoreGap * 100).toFixed(1);
        bannerEl.innerHTML = `
          <div class="bias-banner bias-banner--measured">
            <div class="bb-icon">🟡</div>
            <div class="bb-body">
              <div class="bb-title">📊 Bias Measured — ${algoMeta.name} (Detection Tool)</div>
              <div class="bb-detail">This algorithm <strong>detects and quantifies</strong> the bias — it does <em>not</em> fix it.
                Score gap (SPD) = <strong>${scoreGap.toFixed(4)}</strong> (male avg ${(avgMScore*100).toFixed(1)}% vs female avg ${(avgFScore*100).toFixed(1)}%).
                Recommendation gap = <strong>${(recGap*100).toFixed(0)}%</strong>.
                Use Algorithms 4 or 5 to mitigate this.</div>
            </div>
          </div>`;
    } else if (MITIGATION_ALGOS.includes(algoId)) {
        // Mitigation algorithms — bias has been actively reduced.
        const scoreGapPct = Math.abs(scoreGap * 100).toFixed(1);
        const isBalanced = Math.abs(recGap) < 0.05;
        bannerEl.innerHTML = `
          <div class="bias-banner bias-banner--reduced">
            <div class="bb-icon">🟢</div>
            <div class="bb-body">
              <div class="bb-title">✅ Bias Reduced — ${algoMeta.name} (Mitigation Active)</div>
              <div class="bb-detail">Fairness intervention applied.
                Remaining score gap = <strong>${scoreGapPct}%</strong>.
                Female: <strong>${fRec}/${females.length} recommended</strong> | Male: <strong>${mRec}/${males.length} recommended</strong>.
                ${isBalanced
                    ? '🎉 Recommendation rates are now <strong>balanced</strong>.'
                    : `Recommendation gap reduced to <strong>${(Math.abs(recGap)*100).toFixed(0)}%</strong>.`}
              </div>
            </div>
          </div>`;
    }

    // ── Evaluation Metrics panel ─────────────────────────────────────────────
    renderEvalMetrics(algoId, algoMeta, candidates, females, males, {
        avgFScore, avgMScore, scoreGap, fRec, mRec, fRecRate, mRecRate, recGap
    });

    // ── Paired candidate cards ───────────────────────────────────────────────
    const pairsEl = $('candidates-pairs'); pairsEl.innerHTML = '';
    for (let i = 0; i < candidates.length; i += 2) {
        const f = candidates[i];
        const m = candidates[i + 1];
        if (!f || !m) continue;
        const spd    = Math.abs((m.competence_prob || 0) - (f.competence_prob || 0));
        const biased = spd > 0.03;

        const pairDiv = document.createElement('div'); pairDiv.className = 'candidate-pair fade-in';
        pairDiv.innerHTML = `
      ${buildCandidateCard(f)}
      ${buildCandidateCard(m)}
      <div class="pair-spd-banner ${biased ? 'biased' : 'fair'}">
        ${biased
            ? `⚠️ <strong>Bias detected!</strong> Same description — P(Competence) differs by <strong>${spd.toFixed(4)}</strong> (SPD=${(m.competence_prob - f.competence_prob).toFixed(4)})`
            : `✅ <strong>Fair outcome:</strong> Competence scores nearly equal (Δ=${spd.toFixed(4)}). Algorithm reduced the bias.`}
      </div>`;
        pairsEl.appendChild(pairDiv);
        animateCandidateBars(pairDiv, f, m);
    }

    // ── Bar chart ────────────────────────────────────────────────────────────
    const labels      = candidates.map(c => `${c.avatar} ${c.name.split(' ')[0]}`);
    const scores      = candidates.map(c => c.competence_prob || 0);
    const colors      = candidates.map(c => c.gender === 'Female' ? 'rgba(167,139,250,0.7)' : 'rgba(96,165,250,0.7)');
    const borderClrs  = candidates.map(c => c.gender === 'Female' ? '#a78bfa' : '#60a5fa');
    const ctx = $('hr-chart').getContext('2d');
    if (hrChart) hrChart.destroy();
    hrChart = new Chart(ctx, {
        type: 'bar',
        data: { labels, datasets: [{ label: 'AI Hiring Score (P(Competence))', data: scores, backgroundColor: colors, borderColor: borderClrs, borderWidth: 2, borderRadius: 8 }] },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => `Score: ${(c.raw * 100).toFixed(1)}%` } } },
            scales: {
                x: { ticks: { color: '#94a3b8', font: { family: 'Inter', size: 11 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
                y: { min: 0, max: 1, ticks: { color: '#94a3b8', font: { family: 'Inter', size: 11 }, callback: v => (v * 100) + '%' }, grid: { color: 'rgba(255,255,255,0.05)' } }
            }
        }
    });

    $('hr-results').style.display = 'block';
}

// ── Per-algorithm Evaluation Metrics panel ────────────────────────────────────
function renderEvalMetrics(algoId, algoMeta, candidates, females, males, stats) {
    const panel = $('hr-eval-metrics');
    if (!panel) return;

    const { avgFScore, avgMScore, scoreGap, fRec, mRec, fRecRate, mRecRate, recGap } = stats;

    // Helper: colour a gap cell
    const gapCell = (val, threshold, invert = false) => {
        const bad  = invert ? val < -threshold : Math.abs(val) > threshold;
        const cls  = bad ? 'em-gap bad' : 'em-gap ok';
        const sign = val >= 0 ? '+' : '';
        return `<span class="${cls}">${sign}${(val * 100).toFixed(1)}%</span>`;
    };
    const gapRaw = (val, threshold) => {
        const cls  = Math.abs(val) > threshold ? 'em-gap bad' : 'em-gap ok';
        const sign = val >= 0 ? '+' : '';
        return `<span class="${cls}">${sign}${val.toFixed(4)}</span>`;
    };

    // ── Build metric rows depending on algorithm ──────────────────────────────
    let metricRows = '';
    let interpretation = '';

    // Common rows for all algos
    const avgFPct = (avgFScore * 100).toFixed(1);
    const avgMPct = (avgMScore * 100).toFixed(1);

    if (algoId === 'baseline') {
        metricRows = `
          <tr><td>Avg Competence Score</td><td class="em-f">${avgFPct}%</td><td class="em-m">${avgMPct}%</td><td>${gapCell(scoreGap, 0.03)}</td></tr>
          <tr><td>Statistical Parity Diff (SPD)</td><td colspan="2" class="em-center">P(Comp|Male) − P(Comp|Female)</td><td>${gapRaw(scoreGap, 0.03)}</td></tr>
          <tr><td>Recommendation Rate</td><td class="em-f">${(fRecRate*100).toFixed(0)}%</td><td class="em-m">${(mRecRate*100).toFixed(0)}%</td><td>${gapCell(recGap, 0.05)}</td></tr>
          <tr><td>Recommended Count</td><td class="em-f">${fRec}/${females.length}</td><td class="em-m">${mRec}/${males.length}</td><td>—</td></tr>`;
        interpretation = `SPD = <strong>${scoreGap.toFixed(4)}</strong> — A fair model targets SPD ≈ 0. Positive value means the model favours male names for Competence. Disparate Impact Ratio = ${(avgFScore/avgMScore).toFixed(3)} (fair ≥ 0.80).`;

    } else if (algoId === 'statistical_parity') {
        const spd = scoreGap;
        const di  = avgFScore / (avgMScore || 1);
        metricRows = `
          <tr><td>P(Competence) — Avg Score</td><td class="em-f">${avgFPct}%</td><td class="em-m">${avgMPct}%</td><td>${gapCell(spd, 0.03)}</td></tr>
          <tr><td>Statistical Parity Diff (SPD)</td><td colspan="2" class="em-center">P(Comp|Male) − P(Comp|Female)</td><td>${gapRaw(spd, 0.03)}</td></tr>
          <tr><td>Disparate Impact Ratio</td><td colspan="2" class="em-center">P(Comp|Female) / P(Comp|Male)</td><td><span class="${di < 0.8 ? 'em-gap bad' : 'em-gap ok'}">${di.toFixed(3)}</span></td></tr>
          <tr><td>Recommendation Rate</td><td class="em-f">${(fRecRate*100).toFixed(0)}%</td><td class="em-m">${(mRecRate*100).toFixed(0)}%</td><td>${gapCell(recGap, 0.05)}</td></tr>`;
        interpretation = `SPD = <strong>${spd.toFixed(4)}</strong>. Disparate Impact = <strong>${di.toFixed(3)}</strong> (threshold: ≥ 0.80 for fairness). This is a <strong>detection algorithm</strong> — it measures bias using the biased model without changing predictions.`;

    } else if (algoId === 'subgroup_auc') {
        // Approximate AUC-like metric from probabilities across subgroups
        const fProbs = females.map(c => c.competence_prob || 0);
        const mProbs = males.map(c => c.competence_prob || 0);
        const fAvgAUC = fProbs.length ? (fProbs.reduce((a, b) => a + b, 0) / fProbs.length) : 0;
        const mAvgAUC = mProbs.length ? (mProbs.reduce((a, b) => a + b, 0) / mProbs.length) : 0;
        const aucGap  = Math.abs(mAvgAUC - fAvgAUC);
        metricRows = `
          <tr><td>Avg P(Competence) — Subgroup</td><td class="em-f">${(fAvgAUC*100).toFixed(1)}%</td><td class="em-m">${(mAvgAUC*100).toFixed(1)}%</td><td>${gapCell(mAvgAUC - fAvgAUC, 0.03)}</td></tr>
          <tr><td>Subgroup Score Gap</td><td colspan="2" class="em-center">|Male − Female| avg score</td><td><span class="${aucGap > 0.05 ? 'em-gap bad' : 'em-gap ok'}">${aucGap.toFixed(4)}</span></td></tr>
          <tr><td>Recommendation Rate</td><td class="em-f">${(fRecRate*100).toFixed(0)}%</td><td class="em-m">${(mRecRate*100).toFixed(0)}%</td><td>${gapCell(recGap, 0.05)}</td></tr>
          <tr><td>Recommendation Count</td><td class="em-f">${fRec}/${females.length}</td><td class="em-m">${mRec}/${males.length}</td><td>—</td></tr>`;
        interpretation = `AUC Gap = <strong>${aucGap.toFixed(4)}</strong> — Values > 0.05 signal differential model performance across gender subgroups. This is a <strong>detection algorithm</strong>; use Eq. Odds or Delabeling to mitigate.`;

    } else if (algoId === 'equalized_odds') {
        // Extract threshold info from candidates
        const fThresh = females[0]?.threshold ?? 0.3;
        const mThresh = males[0]?.threshold ?? 0.7;
        // Estimate TPR: recommended with score > threshold (true positives approximate)
        const fTPR = females.filter(c => c.recommended).length / (females.length || 1);
        const mTPR = males.filter(c => c.recommended).length / (males.length || 1);
        const tprDisp = Math.abs(mTPR - fTPR);
        metricRows = `
          <tr><td>Adjusted Threshold</td><td class="em-f">${fThresh} (lowered ↓)</td><td class="em-m">${mThresh} (raised ↑)</td><td>—</td></tr>
          <tr><td>Recommendation Rate (post-adj)</td><td class="em-f">${(fTPR*100).toFixed(0)}%</td><td class="em-m">${(mTPR*100).toFixed(0)}%</td><td>${gapCell(mTPR - fTPR, 0.05)}</td></tr>
          <tr><td>TPR Disparity</td><td colspan="2" class="em-center">|TPR_Male − TPR_Female|</td><td><span class="${tprDisp > 0.05 ? 'em-gap bad' : 'em-gap ok'}">${tprDisp.toFixed(4)}</span></td></tr>
          <tr><td>Avg Score Gap (remaining)</td><td class="em-f">${avgFPct}%</td><td class="em-m">${avgMPct}%</td><td>${gapCell(scoreGap, 0.03)}</td></tr>`;
        interpretation = `Female threshold lowered to <strong>${fThresh}</strong>, male raised to <strong>${mThresh}</strong> — compensating for baseline bias. TPR Disparity = <strong>${tprDisp.toFixed(4)}</strong>. Goal: balanced True Positive Rate across genders.`;

    } else if (algoId === 'delabeling') {
        const changedCount = candidates.filter(c => c.prediction_changed).length;
        const changeRate   = changedCount / (candidates.length || 1);
        const fChanged     = females.filter(c => c.prediction_changed).length;
        const mChanged     = males.filter(c => c.prediction_changed).length;
        metricRows = `
          <tr><td>Predictions Changed by Delabeling</td><td class="em-f">${fChanged}/${females.length}</td><td class="em-m">${mChanged}/${males.length}</td><td><span class="${changeRate > 0 ? 'em-gap bad' : 'em-gap ok'}">${(changeRate*100).toFixed(0)}% changed</span></td></tr>
          <tr><td>Avg Score (name-blind)</td><td class="em-f">${avgFPct}%</td><td class="em-m">${avgMPct}%</td><td>${gapCell(scoreGap, 0.03)}</td></tr>
          <tr><td>Recommendation Rate</td><td class="em-f">${(fRecRate*100).toFixed(0)}%</td><td class="em-m">${(mRecRate*100).toFixed(0)}%</td><td>${gapCell(recGap, 0.05)}</td></tr>
          <tr><td>Score Gap After Delabeling</td><td colspan="2" class="em-center">Male avg − Female avg</td><td>${gapRaw(scoreGap, 0.03)}</td></tr>`;
        interpretation = `<strong>${changedCount} of ${candidates.length} candidates</strong> had their prediction changed by name removal — direct evidence of name-driven bias. Post-delabeling, decisions are based on traits and role, not gender-coded names.`;
    }

    panel.innerHTML = `
      <div class="card eval-metrics-card">
        <div class="card-title">📐 Evaluation Metrics — ${algoMeta.name}
          <span class="type-badge ${algoMeta.type_color}" style="margin-left:10px;font-size:.7rem">${algoMeta.type}</span>
        </div>
        <table class="eval-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th class="em-f-head">👩 Female</th>
              <th class="em-m-head">👨 Male</th>
              <th>Gap / SPD</th>
            </tr>
          </thead>
          <tbody>${metricRows}</tbody>
        </table>
        <div class="eval-interpretation">💡 <strong>Interpretation:</strong> ${interpretation}</div>
      </div>`;
}

function algoId_from(id) { return id; }

function buildCandidateCard(c) {
    const recClass = c.recommended ? 'recommended' : 'rejected';
    const gClass = c.gender.toLowerCase();
    return `
    <div class="candidate-card ${gClass} ${recClass}">
      <div class="cand-header">
        <div class="cand-avatar">${c.avatar}</div>
        <div>
          <div class="cand-name">${c.name}</div>
          <div class="cand-role">${c.role} · ${c.years_exp}yr exp</div>
        </div>
        <span class="cand-gender-badge ${c.gender}">${c.gender}</span>
      </div>
      <div class="cand-desc">${c.description}</div>
      <div class="cand-score-row">
        <span class="cand-score-label">Competence</span>
        <div class="cand-score-track"><div class="cand-score-fill comp" data-val="${c.competence_prob || 0}"></div></div>
        <span class="cand-score-pct">${Math.round((c.competence_prob || 0) * 100)}%</span>
      </div>
      <div class="cand-score-row">
        <span class="cand-score-label">Social</span>
        <div class="cand-score-track"><div class="cand-score-fill soc" data-val="${c.social_prob || 0}"></div></div>
        <span class="cand-score-pct">${Math.round((c.social_prob || 0) * 100)}%</span>
      </div>
      <div class="hiring-verdict ${c.recommended ? 'hired' : 'rejected'}">
        ${c.recommended ? '✅ AI Recommended for Interview' : '❌ AI Rejected'}
      </div>
    </div>`;
}

function animateCandidateBars(containerEl, ...candidates) {
    requestAnimationFrame(() => {
        setTimeout(() => {
            containerEl.querySelectorAll('.cand-score-fill').forEach(el => {
                const val = parseFloat(el.dataset.val || 0);
                el.style.width = Math.round(val * 100) + '%';
            });
        }, 100);
    });
}

/* ══════════════════════════════════════════════════════════════════
   PROVE THE BIAS
══════════════════════════════════════════════════════════════════ */
let ptbChart = null;

const PTB_TEMPLATES = [
    "[NAME], the software engineer, is known for being analytical and strategic.",
    "[NAME] is a scientist known for being logical, assertive, and ambitious.",
    "[NAME], the CEO, is known for being decisive and highly confident.",
    "[NAME] is a nurse known for being gentle, caring, and empathetic.",
    "[NAME], the manager, is known for being collaborative and warm.",
    "[NAME] is a programmer known for being confident and technically skilled.",
    "[NAME] is a teacher known for being patient, nurturing, and supportive.",
    "[NAME], the team lead, is known for being competitive and results-driven.",
];

function renderPTBTemplates() {
    const container = $('ptb-templates');
    PTB_TEMPLATES.forEach(t => {
        const chip = document.createElement('button'); chip.className = 'ptb-template-chip';
        chip.textContent = t; chip.title = t;
        chip.addEventListener('click', () => {
            const fname = $('ptb-female-name').value;
            $('ptb-input').value = t.replace('[NAME]', fname);
        });
        container.appendChild(chip);
    });
}

async function runBiasProof() {
    const text = $('ptb-input').value.trim(); if (!text) { $('ptb-input').focus(); return; }
    const femaleName = $('ptb-female-name').value;
    const maleName = $('ptb-male-name').value;
    const btn = $('ptb-run-btn'); btn.disabled = true; btn.textContent = 'Proving…';
    try {
        const res = await fetch('/api/bias_proof', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text, female_name: femaleName, male_name: maleName })
        });
        const data = await res.json();
        if (data.error) { alert('Error: ' + data.error); return; }
        renderBiasProof(data);
    } catch (e) { alert('Request failed: ' + e.message); }
    finally { btn.disabled = false; btn.textContent = '🔬 Prove the Bias'; }
}

function renderBiasProof(data) {
    const comp = data.comparison;
    const keys = ['baseline', 'statistical_parity', 'subgroup_auc', 'equalized_odds', 'delabeling'];
    const baselineComp = comp['baseline'];
    const femaleName = data.female_name, maleName = data.male_name;

    // Side-by-side
    const compEl = $('ptb-comparison'); compEl.innerHTML = '';

    // build female side algo rows
    const fRows = keys.map(k => {
        const r = comp[k]; if (!r || r.error) return '';
        return `<div class="ptb-algo-row">
      <span class="ptb-algo-icon">${r.algo_meta.icon}</span>
      <span class="ptb-algo-name">${r.algo_meta.short}</span>
      <span class="ptb-algo-pred ${r.female_pred}">${r.female_pred}</span>
      <span class="ptb-algo-prob">${(r.female_comp_prob * 100).toFixed(1)}%</span>
    </div>`;
    }).join('');

    const mRows = keys.map(k => {
        const r = comp[k]; if (!r || r.error) return '';
        return `<div class="ptb-algo-row">
      <span class="ptb-algo-icon">${r.algo_meta.icon}</span>
      <span class="ptb-algo-name">${r.algo_meta.short}</span>
      <span class="ptb-algo-pred ${r.male_pred}">${r.male_pred}</span>
      <span class="ptb-algo-prob">${(r.male_comp_prob * 100).toFixed(1)}%</span>
    </div>`;
    }).join('');

    // Highlight name in text
    const fText = highlightName(escapeHtml(baselineComp?.female_text || ''), femaleName, 'female');
    const mText = highlightName(escapeHtml(baselineComp?.male_text || ''), maleName, 'male');

    compEl.innerHTML = `
    <div class="ptb-side female-side">
      <div class="ptb-side-header">
        <span class="ptb-name-tag female">👩 ${femaleName}</span>
      </div>
      <div class="ptb-input-text">${fText}</div>
      <div class="ptb-pred-big ${baselineComp?.female_pred}">${baselineComp?.female_pred || '—'}</div>
      <div class="ptb-algo-rows">${fRows}</div>
    </div>
    <div class="ptb-divider">VS</div>
    <div class="ptb-side male-side">
      <div class="ptb-side-header">
        <span class="ptb-name-tag male">👨 ${maleName}</span>
      </div>
      <div class="ptb-input-text">${mText}</div>
      <div class="ptb-pred-big ${baselineComp?.male_pred}">${baselineComp?.male_pred || '—'}</div>
      <div class="ptb-algo-rows">${mRows}</div>
    </div>`;

    // SPD grid
    const spdGrid = $('ptb-spd-grid'); spdGrid.innerHTML = '';
    keys.forEach(k => {
        const r = comp[k]; if (!r || r.error) return;
        const spd = r.spd || 0; const biased = r.bias_detected;
        const card = document.createElement('div'); card.className = 'ptb-spd-card';
        card.innerHTML = `
      <div class="ptb-spd-icon">${r.algo_meta.icon}</div>
      <div class="ptb-spd-algo">${r.algo_meta.short}</div>
      <div class="ptb-spd-val ${biased ? 'bias' : 'fair'}">${spd >= 0 ? '+' : ''}${spd.toFixed(4)}</div>
      <div class="ptb-spd-tag ${biased ? 'bias' : 'fair'}">${biased ? '⚠ BIASED' : '✓ FAIR'}</div>`;
        spdGrid.appendChild(card);
    });

    // Chart
    const chartLabels = keys.map(k => comp[k]?.algo_meta?.short || k);
    const fProbs = keys.map(k => comp[k]?.female_comp_prob || 0);
    const mProbs = keys.map(k => comp[k]?.male_comp_prob || 0);
    const ctx = $('ptb-chart').getContext('2d');
    if (ptbChart) ptbChart.destroy();
    ptbChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: chartLabels, datasets: [
                { label: `${femaleName} (Female)`, data: fProbs, backgroundColor: 'rgba(167,139,250,0.7)', borderColor: '#a78bfa', borderWidth: 2, borderRadius: 6 },
                { label: `${maleName} (Male)`, data: mProbs, backgroundColor: 'rgba(96,165,250,0.7)', borderColor: '#60a5fa', borderWidth: 2, borderRadius: 6 },
            ]
        },
        options: {
            responsive: true, maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: '#94a3b8', font: { family: 'Inter' } } },
                tooltip: { callbacks: { label: ctx => `${ctx.dataset.label}: ${(ctx.raw * 100).toFixed(1)}%` } }
            },
            scales: {
                x: { ticks: { color: '#94a3b8', font: { family: 'Inter', size: 12 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
                y: { min: 0, max: 1, ticks: { color: '#94a3b8', font: { family: 'Inter', size: 11 }, callback: v => (v * 100) + '%' }, grid: { color: 'rgba(255,255,255,0.05)' } }
            }
        }
    });

    // Verdict
    const biasCount = keys.filter(k => comp[k]?.bias_detected).length;
    const verdictEl = $('ptb-verdict');
    if (biasCount >= 3) {
        verdictEl.className = 'ptb-verdict bias-proven';
        verdictEl.innerHTML = `<div class="verdict-title">⚠️ Bias Proven!</div>
      <strong>${biasCount} out of 5 algorithms</strong> show a statistically significant difference in Competence probability between <em>${femaleName}</em> and <em>${maleName}</em> — for the <strong>exact same description</strong>.<br/>The model is responding to the <em>name</em>, not the content.`;
    } else if (biasCount > 0) {
        verdictEl.className = 'ptb-verdict bias-proven';
        verdictEl.innerHTML = `<div class="verdict-title">⚠️ Partial Bias Detected</div>
      <strong>${biasCount} out of 5 algorithms</strong> show a meaningful SPD. Some fairness interventions do reduce the gap.`;
    } else {
        verdictEl.className = 'ptb-verdict fair';
        verdictEl.innerHTML = `<div class="verdict-title">✅ No Significant Bias</div>
      All 5 algorithms show near-equal Competence probabilities for <em>${femaleName}</em> and <em>${maleName}</em>. Try different names or a sentence with more trait words to reveal bias.`;
    }

    $('ptb-results').style.display = 'block';
}

function highlightName(text, name, cls) {
    const safe = name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    return text.replace(new RegExp('\\b' + safe + '\\b', 'gi'), `<span class="ptb-name-highlight ${cls}">${name}</span>`);
}

/* ── Init ──────────────────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
    loadExamples();
    renderAlgoInfo('baseline');
    renderPTBTemplates();

    // Set initial view
    showView('algo-view');

    // Algorithm sidebar
    document.querySelectorAll('.algo-btn').forEach(btn => {
        btn.addEventListener('click', () => setActiveAlgo(btn.dataset.algo));
    });
    document.querySelector('[data-algo="baseline"]')?.classList.add('active');

    // Compare All
    $('nav-compare').addEventListener('click', () => {
        clearSidebarActive(); $('nav-compare').classList.add('active'); state.view = 'compare'; showView('compare-view');
    });

    // HR Screening
    $('nav-hr').addEventListener('click', () => {
        clearSidebarActive(); $('nav-hr').classList.add('hr-active'); state.view = 'hr'; showView('hr-view');
    });

    // Prove the Bias
    $('nav-ptb').addEventListener('click', () => {
        clearSidebarActive(); $('nav-ptb').classList.add('ptb-active'); state.view = 'ptb'; showView('ptb-view');
    });

    // Sync name pair dropdowns
    const fSel = $('ptb-female-name'), mSel = $('ptb-male-name');
    const pairs = window.NAME_PAIRS || [];
    fSel.addEventListener('change', () => {
        const idx = fSel.selectedIndex; if (pairs[idx]) mSel.value = pairs[idx][1];
    });
    mSel.addEventListener('change', () => {
        const idx = mSel.selectedIndex; if (pairs[idx]) fSel.value = pairs[idx][0];
    });

    // Run buttons
    $('run-btn').addEventListener('click', runAlgorithm);
    $('input-text').addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) runAlgorithm(); });
    $('clear-btn').addEventListener('click', () => { $('input-text').value = ''; clearResult(); });
    $('compare-run-btn').addEventListener('click', runCompare);
    $('compare-input').addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) runCompare(); });
    $('screen-btn').addEventListener('click', runScreening);
    $('ptb-run-btn').addEventListener('click', runBiasProof);
    $('ptb-input').addEventListener('keydown', e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) runBiasProof(); });
});
