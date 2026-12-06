// StormWatch operations console. Talks to the FastAPI service in stormwatch/api.
const $ = id => document.getElementById(id);
const COLORS = ['#22d3ee', '#a78bfa', '#f472b6', '#facc15', '#4ade80', '#fb923c', '#60a5fa', '#f87171', '#2dd4bf', '#c084fc', '#e879f9', '#a3e635'];
const api = async (url, opt) => { const r = await fetch(url, opt); if (!r.ok) throw new Error((await r.text()).slice(0, 200)); return r.json(); };
const post = (url, body) => api(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
const pct = x => (100 * x).toFixed(0) + '%';
const clock = mins => new Date(Date.now() + mins * 60000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
const toast = msg => { const t = $('toast'); t.textContent = msg; t.classList.add('on'); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('on'), 3500); };
let HIGH = 0.025;
const tier = p => p >= HIGH ? ['high', 'r-high', '#ef4444'] : p >= HIGH / 3 ? ['medium', 'r-med', '#f59e0b'] : ['low', 'r-low', '#3b82f6'];

// ---------- map ----------
const map = L.map('map', { zoomControl: true, preferCanvas: true }).setView([12.925, 77.595], 15);
L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
  { attribution: '© OpenStreetMap contributors', maxZoom: 19, className: 'dark-tiles' }).addTo(map);
const treeLayer = L.layerGroup().addTo(map), routeLayer = L.layerGroup().addTo(map),
  infraLayer = L.layerGroup().addTo(map), focusLayer = L.layerGroup().addTo(map);
let plan = null, picking = false, pin = null, fitted = false;

$('showTrees').onchange = e => e.target.checked ? map.addLayer(treeLayer) : map.removeLayer(treeLayer);

function focusOn(lat, lon, html) {
  focusLayer.clearLayers();
  L.circleMarker([lat, lon], { radius: 14, color: '#fff', weight: 2, fill: false }).addTo(focusLayer);
  map.flyTo([lat, lon], 18, { duration: .6 });
  if (html) L.popup().setLatLng([lat, lon]).setContent(html).openOn(map);
}

async function loadTrees() {
  const fc = await api('/trees?limit=5000');
  treeLayer.clearLayers();
  const pts = [];
  fc.features.forEach(f => {
    const p = f.properties, [lon, lat] = f.geometry.coordinates, [name, , col] = tier(p.p);
    pts.push([lat, lon]);
    L.circleMarker([lat, lon], { radius: 2.5 + Math.min(6, 60 * p.p), stroke: false, fillColor: col, fillOpacity: name === 'low' ? .35 : .85 })
      .bindPopup(`<b>${p.species}</b><br>Fall chance this storm: <b>${(100 * p.p).toFixed(1)}%</b>` +
        `<br>Impact if it falls: ${p.w.toFixed(2)}${p.abstain ? '<br>⚠ needs arborist review' : ''}` +
        `<br><a onclick="prioritise(${p.id})">Add to plan as priority</a>`)
      .addTo(treeLayer);
  });
  if (!fitted && pts.length) { map.fitBounds(pts, { padding: [20, 20] }); fitted = true; }
}

// ---------- storm + summary ----------
async function loadStorms() {
  const s = await api('/storms');
  $('storm').innerHTML = s.storms.map(x => `<option value="${x.storm_id}" ${x.storm_id === s.active ? 'selected' : ''}>` +
    `Storm ${x.storm_id + 1} · gusts ${x.peak_gust_kmh} km/h · ${x.rain_mm} mm</option>`).join('');
}
async function loadSummary(s) {
  s = s || await api('/summary');
  HIGH = s.high_risk_p;
  $('k-falls').textContent = s.expected_falls;
  $('k-high').textContent = s.high_risk;
  $('k-highlbl').textContent = s.trees_total > s.trees ? `high-risk trees (top ${s.trees.toLocaleString()} of ${s.trees_total.toLocaleString()} roadside trees)` : 'high-risk trees';
  $('k-rev').textContent = s.abstained;
  $('revBadge').textContent = s.abstained || '';
  infraLayer.clearLayers();
  s.hospitals.forEach(h => L.marker(h, { icon: L.divIcon({ className: 'pin', html: '<span style="color:#f87171">✚</span>', iconSize: [18, 18] }) })
    .bindTooltip('Hospital').addTo(infraLayer));
  L.marker(s.depot, { icon: L.divIcon({ className: 'pin', html: '🚒', iconSize: [22, 22] }), zIndexOffset: 1000 })
    .bindTooltip('Crew depot (fire station)').addTo(infraLayer);
}
$('storm').onchange = async () => {
  const s = await post('/storm/' + $('storm').value);
  plan = null; routeLayer.clearLayers(); focusLayer.clearLayers(); renderPlan();
  await loadSummary(s); await loadTrees(); loadReview(); $('bars').innerHTML = '';
  toast(`Switched to storm ${+$('storm').value + 1}: ${s.ward_falls} trees fell in this ward in the recorded storm`);
};

// ---------- planning ----------
$('go').onclick = async () => {
  const b = $('go'); b.disabled = true; b.textContent = 'Planning…';
  try {
    renderPlan(await post('/plan', { crews: +$('crews').value, storm_eta_h: +$('eta').value, solver: $('solver').value, time_budget_s: 5 }));
    toast('Plan ready');
  } catch (e) { toast('Planning failed: ' + e.message); }
  b.disabled = false; b.textContent = 'Generate plan';
};
async function event_(type, payload, msg) {
  if (!plan) { toast('Generate a plan first'); return; }
  try { renderPlan(await post('/events', { type, payload })); toast(msg + ' · route re-optimised'); }
  catch (e) { toast(e.message); }
}
window.done = id => event_('crew_report', { tree_id: id }, 'Marked inspected');
window.fell = id => event_('fall', { tree_id: id }, 'Fallen tree logged, road closed');
window.prioritise = id => event_('priority', { tree_id: id }, 'Tree added as priority');
$('intensify').onclick = e => { e.preventDefault(); event_('forecast', { scale: 1.2 }, 'Forecast worsened 20%'); };

function renderPlan(p) {
  plan = p || null;
  routeLayer.clearLayers();
  $('crewEmpty').classList.toggle('hidden', !!plan);
  $('planBar').classList.toggle('hidden', !plan);
  if (!plan) { $('crewList').innerHTML = ''; ['k-cov', 'k-stops'].forEach(k => $(k).textContent = '–'); return; }
  const nStops = p.routes.reduce((a, r) => a + r.stops.length, 0);
  $('k-cov').textContent = pct(p.coverage);
  $('k-stops').textContent = nStops;
  $('k-done').textContent = p.done.length; $('k-fell').textContent = p.fallen.length;
  $('planMeta').innerHTML = `Plan #${p.plan_id} · solved in ${p.seconds}s`;
  $('csv').href = `/export/${p.plan_id}?format=csv`; $('gpx').href = `/export/${p.plan_id}?format=gpx`;
  p.routes.forEach((r, k) => {
    const c = COLORS[k % COLORS.length];
    if (r.path.length) {
      L.polyline(r.path, { color: c, weight: 9, opacity: .18 }).addTo(routeLayer);
      L.polyline(r.path, { color: c, weight: 3.5, opacity: .95 }).addTo(routeLayer);
    }
    r.stops.forEach((s, j) => L.marker([s.lat, s.lon], { icon: L.divIcon({ className: '', iconSize: [22, 22],
      html: `<div class="num-ico" style="background:${c}">${j + 1}</div>` }) })
      .bindPopup(stopPopup(r.crew, j, s)).addTo(routeLayer));
  });
  $('crewList').innerHTML = p.routes.map((r, k) => {
    const c = COLORS[k % COLORS.length];
    return `<div class="crew" id="crew${r.crew}"><header onclick="this.parentNode.classList.toggle('closed')">
      <span class="dot" style="background:${c}"></span><b>Crew ${r.crew}</b> · ${r.stops.length} trees · done by ${clock(r.end_min)}
      <a style="float:right" onclick="event.stopPropagation(); printCrew(${k})">Print work order</a></header>
      <div class="stops">${r.stops.map((s, j) => stopRow(c, j, s)).join('') || '<div class="empty">No trees reachable in time</div>'}</div></div>`;
  }).join('');
}
function stopRow(c, j, s) {
  const [name, cls] = tier(s.p);
  return `<div class="stop" onclick="focusOn(${s.lat}, ${s.lon})">
    <div class="n" style="background:${c}">${j + 1}</div>
    <div><div class="t">${s.street}<span class="risk ${cls}">${name}</span></div>
      <div>${clock(s.eta_min)} · ${s.species}</div><div class="why">${s.why}</div></div>
    <div class="acts"><button class="small" onclick="event.stopPropagation(); done(${s.tree_id})">✓ Done</button>
      <button class="small" onclick="event.stopPropagation(); fell(${s.tree_id})">⚠ Fell</button></div></div>`;
}
function stopPopup(crew, j, s) {
  return `<b>Crew ${crew} · stop ${j + 1}</b><br>${s.street}<br>${s.species} · arrive ${clock(s.eta_min)}` +
    `<br><span style="color:#8a97b4">${s.why}</span><br><a onclick="done(${s.tree_id})">✓ Inspected</a> · <a onclick="fell(${s.tree_id})">⚠ Fell</a>`;
}
window.printCrew = k => {
  const r = plan.routes[k], w = window.open('', '_blank');
  w.document.write(`<title>Crew ${r.crew} work order</title><style>body{font:13px system-ui;margin:24px}td,th{border:1px solid #999;padding:5px 8px}table{border-collapse:collapse;width:100%}</style>
    <h2>Crew ${r.crew}: pre-storm tree inspection</h2><p>Storm ${plan.storm_id + 1} · ${r.stops.length} trees · finish by ${clock(r.end_min)}</p>
    <table><tr><th>#</th><th>Arrive</th><th>Street</th><th>Tree</th><th>Why</th><th>GPS</th><th>Done</th></tr>
    ${r.stops.map((s, j) => `<tr><td>${j + 1}</td><td>${clock(s.eta_min)}</td><td>${s.street}</td><td>${s.species}</td><td>${s.why}</td>
    <td>${s.lat.toFixed(5)}, ${s.lon.toFixed(5)}</td><td>☐</td></tr>`).join('')}</table>`);
  w.document.close(); w.print();
};

// ---------- citizen reports ----------
const inbox = [];
$('pick').onclick = () => { picking = true; map.getContainer().style.cursor = 'crosshair'; toast('Click the map where the report is from'); };
map.on('click', e => {
  if (!picking) return;
  picking = false; map.getContainer().style.cursor = '';
  pin = e.latlng; focusLayer.clearLayers();
  L.marker(pin, { icon: L.divIcon({ className: 'pin', html: '📍', iconSize: [20, 20] }) }).addTo(focusLayer);
  $('pinned').textContent = `pinned ${pin.lat.toFixed(4)}, ${pin.lng.toFixed(4)}`;
});
$('send').onclick = async () => {
  const text = $('ctext').value.trim(); if (!text) return;
  const r = await post('/complaints', { text, lat: pin ? pin.lat : null, lon: pin ? pin.lng : null });
  pin = null; $('pinned').textContent = '';
  const ok = !r.needs_review && r.matched_tree;
  const tree = ok ? (await api('/trees/' + r.matched_tree)) : null;
  inbox.unshift({ text, r });
  $('match').innerHTML = `<div class="card ${ok ? 'ok' : 'rev'}">
    <b>${ok ? '✓ Matched to a tree' : '⚠ Needs a person to check'}</b>
    <div class="hint">${ok ? `${tree.species} · fall chance ${(100 * tree.p).toFixed(1)}%` : reasonText(r.reason)}</div>
    <div>${r.streets.length ? 'Streets found: ' + r.streets.join(', ') : 'No street recognised'}${r.hazards.length ? ' · problem: ' + r.hazards.join(', ') : ''}</div>
    <div>Location confidence: <b>${(100 * (r.confidence || 0)).toFixed(0)}%</b> of belief within 30 m of the dispatch point</div>
    ${r.cluster_size > 1 ? `<div>📣 ${r.cluster_size} reports about this same incident</div>` : ''}
    ${r.candidates.length ? '<div style="margin-top:6px">Likely trees:</div>' + r.candidates.map(([id, sc]) =>
      `<div class="cand"><a onclick="showTree(${id})">tree #${id}</a><span>P = ${(100 * sc).toFixed(1)}% · <a onclick="prioritise(${id})">add to plan</a></span></div>`).join('') : ''}
  </div>`;
  if (r.candidates.length) await showTree(r.candidates[0][0]);  // flies there (clears focus layer)
  drawPosterior(r);
  $('inbox').innerHTML = inbox.slice(0, 8).map(x => `<div class="item">${x.r.needs_review ? '⚠' : '✓'} ${x.text.slice(0, 80)}</div>`).join('');
};
const reasonText = r => r.startsWith('no location') ? 'No street, landmark or GPS in the message: pin it on the map.'
  : r.startsWith('ambiguous') ? 'Several trees fit equally well: pick one below.' : r.startsWith('no tree') ? 'No tree near that spot.' : r;
window.showTree = async id => {
  const t = await api('/trees/' + id);
  const f = (await api('/trees?limit=5000')).features.find(x => x.properties.id === id);
  if (f) focusOn(f.geometry.coordinates[1], f.geometry.coordinates[0], `<b>${t.species}</b><br>fall chance ${(100 * t.p).toFixed(1)}%<br><a onclick="prioritise(${id})">Add to plan as priority</a>`);
};

// ---------- review + results ----------
// Posterior heat ring: every candidate tree coloured by its probability, then the dispatch circle.
function drawPosterior(r) {
  const pts = r.posterior_points || [];
  const pmax = Math.max(...pts.map(x => x[2]), 1e-9);
  pts.forEach(([la, lo, p]) => L.circleMarker([la, lo], { radius: 5 + 7 * p / pmax, stroke: false,
    fillColor: `hsl(${50 - 50 * p / pmax},95%,55%)`, fillOpacity: 0.25 + 0.6 * p / pmax })
    .bindTooltip(`P(this tree) = ${(100 * p).toFixed(1)}%`).addTo(focusLayer));
  if (r.dispatch_lonlat) {
    const [lo, la] = r.dispatch_lonlat;
    L.circle([la, lo], { radius: 30, color: '#22d3ee', weight: 2, dashArray: '4 4', fillOpacity: 0.05 })
      .bindTooltip(`dispatch point: ${(100 * (r.confidence || 0)).toFixed(0)}% of belief inside 30 m`).addTo(focusLayer);
  }
}
async function loadReview() {
  const q = await api('/abstention');
  $('revList').innerHTML = q.map(t => `<div class="item" onclick="focusOn(${t.lat}, ${t.lon})">
    <b>${t.street}</b> <span class="risk ${tier(t.p)[1]}">${(100 * t.p).toFixed(1)}%</span> <span class="code">${t.code}</span>
    <div>${t.species}</div><div class="hint">${t.reason}</div></div>`).join('') || '<div class="empty">Nothing to review.</div>';
}
$('replay').onclick = async () => {
  $('bars').innerHTML = '<p class="hint">Simulating 200 storms…</p>';
  const r = await api(`/replay?crews=${$('crews').value}&lead_h=${$('eta').value}`, { method: 'POST' });
  const names = { 'B0 FIFO': 'Complaint order (today)', 'B2 risk': 'Riskiest trees first', 'B3 impact': 'Busiest roads first', 'Ours-G': 'StormWatch plan' };
  const rows = Object.entries(r.planners);
  const max = Math.max(...rows.map(([, m]) => m.harm_captured_mc), .01);
  $('bars').innerHTML = `<p>${r.crews} crews, ${r.lead_h} h before the storm. Bar = share of road-blocking harm prevented.</p>` +
    rows.map(([k, m]) => `<div class="bar ${k.startsWith('Ours') ? 'ours' : ''}"><div class="lbl"><span>${names[k] || k}</span><b>${pct(m.harm_captured_mc)}</b></div>
      <div class="track"><div class="fill" style="width:${100 * m.harm_captured_mc / max}%"></div></div>
      <div class="hint">${m.inspected} trees inspected · ${m.falls ? `${(100 * m.trees_reached).toFixed(0)}% of the ${m.falls} trees that actually fell were checked` : ''}</div></div>`).join('');
};

// ---------- tabs + live updates ----------
document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => {
  document.querySelectorAll('#tabs button, aside section').forEach(e => e.classList.remove('on'));
  b.classList.add('on'); $('tab-' + b.dataset.t).classList.add('on');
});
try {
  const ws = new WebSocket(`ws://${location.host}/ws/plan/0`);
  ws.onmessage = m => { const p = JSON.parse(m.data); if (plan && p.plan_id > plan.plan_id) renderPlan(p); };
} catch (e) { /* live updates are optional */ }
window.focusOn = focusOn;

// ---------- ward picker ----------
let WARDS = [];
async function loadWards() {
  const w = await api('/wards');
  WARDS = w.wards;
  $('wardList').innerHTML = WARDS.map(x => `<option value="${x.name}">${x.built ? '✓ ready' : 'not built'}${x.population ? ' · ' + x.population.toLocaleString() + ' people' : ''}</option>`).join('');
  $('ward').value = w.active; $('wardName').textContent = w.active + ' ward';
  const built = WARDS.filter(x => x.built).length;
  $('wardStatus').textContent = `${built} of ${WARDS.length} wards ready`;
}
async function openWard(name) {
  plan = null; renderPlan(); routeLayer.clearLayers(); focusLayer.clearLayers(); $('bars').innerHTML = ''; $('match').innerHTML = '';
  await post(`/wards/${encodeURIComponent(name)}/activate`);
  fitted = false;
  await loadStorms(); await loadSummary(); await loadTrees(); loadReview(); await loadWards();
  toast(`Now planning for ${name}`);
}
async function watchBuild(name) {
  const s = await api(`/wards/${encodeURIComponent(name)}/status`);
  if (s.state === 'building') {
    $('wardStatus').textContent = `Building ${name}: step ${s.step}/${s.steps}, ${s.label}…`;
    setTimeout(() => watchBuild(name), 2000);
  } else if (s.state === 'ready') { $('wardStatus').textContent = `${name} ready`; openWard(name); }
  else { $('wardStatus').textContent = `Build failed for ${name}`; console.log(s.log); toast('Build failed: ' + (s.log || '').slice(-160)); }
}
$('wardGo').onclick = async () => {
  const name = $('ward').value.trim(), w = WARDS.find(x => x.name.toLowerCase() === name.toLowerCase());
  if (!w) { toast('Pick a ward from the list'); return; }
  if (w.built) return openWard(w.name);
  if (!confirm(`${w.name} has not been prepared yet. Build it now? This downloads its roads and trees and trains the risk model (a few minutes).`)) return;
  try { await post(`/wards/${encodeURIComponent(w.name)}/build`); watchBuild(w.name); } catch (e) { toast(e.message); }
};
$('ward').addEventListener('keydown', e => { if (e.key === 'Enter') $('wardGo').click(); });

(async () => { await loadWards(); await loadStorms(); await loadSummary(); await loadTrees(); loadReview(); })();
