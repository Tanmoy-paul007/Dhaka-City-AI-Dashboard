/* SmartCity v2 — Shared Utilities */
window.SC = window.SC || {};

// ── AREAS (Dhaka city areas)
SC.AREAS = [
  'Uttara','Gulshan','Banani','Dhanmondi','Mirpur','Motijheel',
  'Farmgate','Mohammadpur','Rampura','Bashundhara','Tejgaon',
  'Wari','Lalbagh','Khilgaon','Shyamoli','Agargaon'
];

// ── COLOR PALETTE (warm industrial)
SC.C = {
  gold:    '#c8962a', goldL: '#e8b84b', goldP: '#f5d98a',
  copper:  '#b87c45', ivory: '#f0e6d3', dim: '#7a6a58',
  sage:    '#6b9e7a', sageL: '#8ec49e',
  rose:    '#c45a4a', roseL: '#e07060',
  sky:     '#5a8fb5', skyL:  '#7ab5d8',
  amber:   '#d4882a',
  safe:    '#8ec49e', moderate: '#e8b84b',
  high:    '#e8904a', danger: '#e07060',
};

SC.levelColor = function(level) {
  if (!level) return SC.C.gold;
  const l = level.toLowerCase();
  if (l.includes('low') || l.includes('safe') || l.includes('good') || l.includes('excellent') || l.includes('very safe')) return SC.C.sageL;
  if (l.includes('med') || l.includes('moderate') || l.includes('fair')) return SC.C.moderate;
  if (l.includes('high') || l.includes('risky') || l.includes('unhealthy') || l.includes('poor')) return SC.C.high;
  if (l.includes('danger') || l.includes('critical') || l.includes('hazard') || l.includes('overflow')) return SC.C.danger;
  return SC.C.gold;
};

// ── CHART.JS DEFAULTS
Chart.defaults.color = '#7a6a58';
Chart.defaults.font.family = "'DM Mono', monospace";
Chart.defaults.font.size = 11;
Chart.defaults.plugins.legend.labels.boxWidth = 10;
Chart.defaults.plugins.legend.labels.padding = 16;

SC.gridStyle = {
  color: 'rgba(180,130,70,0.1)',
  borderColor: 'transparent'
};

SC.tickStyle = {
  color: '#7a6a58',
  font: { family: "'DM Mono',monospace", size: 10 }
};

// ── DESTROY + CREATE helper
SC.chart = function(id, config) {
  const existing = Chart.getChart(id);
  if (existing) existing.destroy();
  const el = document.getElementById(id);
  if (!el) return null;
  return new Chart(el, config);
};

// ── BAR CHART (vertical)
SC.barChart = function(id, labels, datasets, opts) {
  return SC.chart(id, {
    type: 'bar',
    data: { labels, datasets: datasets.map(d => ({
      borderRadius: 5, borderWidth: 0, ...d
    }))},
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: datasets.length > 1 } },
      scales: {
        x: { ticks: SC.tickStyle, grid: { display: false }, border: { color: 'transparent' } },
        y: { ticks: SC.tickStyle, grid: SC.gridStyle, border: { color: 'transparent' }, ...(opts?.yAxis||{}) }
      },
      ...(opts||{})
    }
  });
};

// ── LINE CHART
SC.lineChart = function(id, labels, datasets, opts) {
  return SC.chart(id, {
    type: 'line',
    data: { labels, datasets: datasets.map(d => ({
      borderWidth: 2.5, pointRadius: 3, pointHoverRadius: 5, tension: 0.4,
      fill: d.fill !== undefined ? d.fill : false, ...d
    }))},
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: datasets.length > 1 } },
      scales: {
        x: { ticks: SC.tickStyle, grid: { color: 'rgba(180,130,70,0.06)' }, border: { color: 'transparent' } },
        y: { ticks: SC.tickStyle, grid: SC.gridStyle, border: { color: 'transparent' }, ...(opts?.yAxis||{}) }
      },
      ...(opts||{})
    }
  });
};

// ── RADAR
SC.radarChart = function(id, labels, datasets) {
  return SC.chart(id, {
    type: 'radar',
    data: { labels, datasets: datasets.map(d => ({
      borderWidth: 2, pointRadius: 3, ...d
    }))},
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: datasets.length > 1, labels: { color: '#7a6a58' } } },
      scales: { r: {
        ticks: { color: '#7a6a58', backdropColor: 'transparent', stepSize: 20 },
        grid: { color: 'rgba(180,130,70,0.15)' },
        angleLines: { color: 'rgba(180,130,70,0.15)' },
        pointLabels: { color: '#a89070', font: { size: 10, family: "'DM Mono',monospace" } },
        min: 0, max: 100
      }}
    }
  });
};

// ── DOUGHNUT GAUGE
SC.gaugeChart = function(id, value, max, color) {
  max = max || 100;
  return SC.chart(id, {
    type: 'doughnut',
    data: {
      datasets: [{
        data: [value, max - value],
        backgroundColor: [color||SC.C.gold, 'rgba(255,255,255,0.05)'],
        borderWidth: 0, circumference: 240, rotation: -120
      }]
    },
    options: {
      cutout: '78%', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { enabled: false } }
    }
  });
};

// ── HORIZONTAL BAR (feature importance)
SC.hbarChart = function(id, labels, values, color) {
  const max = Math.max(...values);
  return SC.chart(id, {
    type: 'bar',
    data: {
      labels: labels.map(l => l.replace(/_/g,' ')),
      datasets: [{
        data: values,
        backgroundColor: values.map((v,i) => `${color||SC.C.gold}${Math.max(40,Math.round(220-i*22)).toString(16)}`),
        borderRadius: 3, borderWidth: 0
      }]
    },
    options: {
      indexAxis: 'y', responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: SC.tickStyle, grid: SC.gridStyle, border: { color: 'transparent' } },
        y: { ticks: { ...SC.tickStyle, font: { size: 10 } }, grid: { display: false }, border: { color: 'transparent' } }
      }
    }
  });
};

// ── PREDICT (POST JSON)
SC.predict = async function(endpoint, data) {
  const r = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data)
  });
  return r.json();
};

// ── ANIMATE NUMBER
SC.animNum = function(el, from, to, dur, dec) {
  dec = dec ?? 1;
  const t0 = performance.now();
  const tick = (t) => {
    const p = Math.min((t-t0)/dur, 1);
    const ease = 1-Math.pow(1-p,3);
    el.textContent = (from+(to-from)*ease).toFixed(dec);
    if (p < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
};

// ── REVEAL element
SC.reveal = function(el) {
  el.style.opacity = '0'; el.style.transform = 'translateY(12px)';
  el.style.display = 'block';
  requestAnimationFrame(() => {
    el.style.transition = 'opacity 0.45s ease, transform 0.45s ease';
    el.style.opacity = '1'; el.style.transform = 'none';
  });
};

// ── FUTURE FORECAST: simple linear trend simulation
SC.linearForecast = function(currentValue, yearlyGrowthPct, years) {
  const out = [];
  for (let i = 0; i <= years; i++) {
    out.push(+(currentValue * Math.pow(1 + yearlyGrowthPct/100, i)).toFixed(2));
  }
  return out;
};

// ── AREA STATS (seed-based so consistent per area)
SC.areaStats = function(areaName, module) {
  const seed = areaName.split('').reduce((a,c)=>a+c.charCodeAt(0),0);
  const rand = (min,max) => min + ((seed * 9301 + 49297) % 233280) / 233280 * (max-min);
  const moduleSeeds = { traffic:1, air:2, flood:3, energy:4, waste:5, emergency:6, water:7, crime:8, comfort:9, risk:10 };
  const ms = moduleSeeds[module] || 1;
  return {
    current: rand(20*ms, 80*ms) % 100,
    growth: rand(-2, 8),
    seed
  };
};

// ── RENDER FEATURE IMPORTANCE BARS
SC.renderFI = function(containerId, importance, color) {
  const el = document.getElementById(containerId);
  if (!el || !importance) return;
  const entries = Object.entries(importance).sort((a,b)=>b[1]-a[1]).slice(0,8);
  const max = entries[0]?.[1] || 1;
  el.innerHTML = entries.map(([k,v]) => `
    <div class="risk-meter" style="margin-bottom:0.7rem;">
      <div style="display:flex;justify-content:space-between;margin-bottom:0.25rem;">
        <span style="font-family:'DM Mono',monospace;font-size:0.7rem;color:var(--text-dim);">${k.replace(/_/g,' ')}</span>
        <span style="font-family:'DM Mono',monospace;font-size:0.7rem;color:var(--text-dim);">${(v*100).toFixed(1)}%</span>
      </div>
      <div class="risk-bar-bg">
        <div class="risk-bar-fill" style="width:${(v/max*100).toFixed(1)}%;background:linear-gradient(90deg,${color||SC.C.gold}88,${color||SC.C.gold});"></div>
      </div>
    </div>`).join('');
};

// ── RENDER PROBABILITY BARS
SC.renderProbs = function(containerId, probs) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const entries = Object.entries(probs);
  const cols = [SC.C.sageL, SC.C.moderate, SC.C.danger];
  el.innerHTML = entries.map(([k,v],i) => `
    <div style="margin-bottom:0.7rem;">
      <div style="display:flex;justify-content:space-between;margin-bottom:0.3rem;">
        <span style="font-family:'DM Mono',monospace;font-size:0.78rem;color:var(--text-main);">${k}</span>
        <span style="font-family:'DM Mono',monospace;font-size:0.78rem;color:${cols[i]||SC.C.gold};font-weight:500;">${(v*100).toFixed(1)}%</span>
      </div>
      <div class="risk-bar-bg" style="height:10px;">
        <div class="risk-bar-fill" data-w="${(v*100).toFixed(1)}" style="width:0%;background:linear-gradient(90deg,${cols[i]||SC.C.gold}88,${cols[i]||SC.C.gold});height:100%;border-radius:3px;"></div>
      </div>
    </div>`).join('');
  setTimeout(() => {
    el.querySelectorAll('.risk-bar-fill').forEach(b => { b.style.width = b.dataset.w + '%'; });
  }, 50);
};

// ── AREA RANK TABLE
SC.renderAreaTable = function(containerId, areaData) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const sorted = [...areaData].sort((a,b) => b.value - a.value);
  el.innerHTML = sorted.map((d,i) => `
    <tr>
      <td class="rank-num">${i+1}</td>
      <td style="font-weight:500;color:var(--ivory);">${d.area}</td>
      <td>
        <div style="display:flex;align-items:center;gap:0.6rem;">
          <div class="risk-bar-bg" style="flex:1;">
            <div class="risk-bar-fill" style="width:${d.value}%;background:${SC.levelColor(d.level)};"></div>
          </div>
          <span style="font-family:'DM Mono',monospace;font-size:0.75rem;width:32px;text-align:right;color:${SC.levelColor(d.level)};">${d.value.toFixed(0)}</span>
        </div>
      </td>
      <td><span class="status-badge ${d.badgeClass||'warn'}" style="font-size:0.68rem;padding:0.2rem 0.5rem;">${d.level}</span></td>
    </tr>`).join('');
};

// Build chart color with transparency
SC.alpha = (hex, a) => {
  const r=parseInt(hex.slice(1,3),16), g=parseInt(hex.slice(3,5),16), b=parseInt(hex.slice(5,7),16);
  return `rgba(${r},${g},${b},${a})`;
};
