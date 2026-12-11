import { guideData } from './data';
import { COLORS, accuracy, elo, glance, hours } from './results';
import { useWidth } from './useWidth';

const { strength, goatSafety, tigerLesson, cost } = guideData;
const ALGOS = glance;
const AB4 = strength.anchors.find((a) => a.id === 'ab4')!.rating;
const AB6 = strength.anchors.find((a) => a.id === 'ab6')!.rating;

const GOAT_COLOR = '#16835c';
const TIGER_COLOR = '#b8510f';

/** Standard grouped vertical bar chart comparing published Goat and Tiger Elo across all four algorithms. */
function EloBarChart() {
  const [frame, measured] = useWidth(560);
  const W = Math.max(320, measured);
  const H = 260;
  const M = { left: 46, right: 64, top: 24, bottom: 38 };
  const YMAX = 1100;
  const y = (v: number) => M.top + ((YMAX - v) / YMAX) * (H - M.top - M.bottom);
  const plotW = W - M.left - M.right;
  const slot = plotW / ALGOS.length;
  const barW = Math.min(38, slot * 0.32);
  const gap = Math.min(10, slot * 0.08);
  const label = `Published Elo by algorithm and role. ${ALGOS.map((a) => `${a.algorithm}: goat ${a.roles.goat.elo}, tiger ${a.roles.tiger.elo}.`).join(' ')}`;

  return (
    <article className="train-part" id="analysis-elo" aria-labelledby="analysis-elo-title">
      <h3 id="analysis-elo-title">Strength (Elo) by role</h3>
      <figure className="chart-card">
      <ul className="ladder-key" aria-hidden="true">
        <li><i className="key key--swatch" style={{ background: GOAT_COLOR }} /> Published Goat Elo</li>
        <li><i className="key key--swatch" style={{ background: TIGER_COLOR }} /> Published Tiger Elo</li>
        <li><i className="key key--dash" /> Alpha-Beta d=6 ({elo(AB6)}) &amp; d=4 ({elo(AB4)})</li>
      </ul>
      <div ref={frame}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} className="simple-chart">
          {[0, 200, 400, 600, 800, 1000].map((t) => (
            <g key={t} className="weight-chart__grid">
              <line x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} />
              <text x={M.left - 6} y={y(t)}>{t}</text>
            </g>
          ))}
          {[
            { v: AB6, name: `ab6 (${elo(AB6)})` },
            { v: AB4, name: `ab4 (${elo(AB4)})` },
          ].map((ref) => (
            <g key={ref.name} className="ref-line">
              <line x1={M.left} x2={W - M.right} y1={y(ref.v)} y2={y(ref.v)} />
              <text x={W - M.right + 6} y={y(ref.v) + 3} textAnchor="start">{ref.name}</text>
            </g>
          ))}
          {ALGOS.map((a, i) => {
            const cx = M.left + (i + 0.5) * slot;
            const gx = cx - gap / 2 - barW;
            const tx = cx + gap / 2;
            const gy = y(a.roles.goat.elo);
            const ty = y(a.roles.tiger.elo);
            const base = y(0);
            return (
              <g key={a.id} data-algorithm={a.id}>
                <rect x={gx} y={gy} width={barW} height={base - gy} rx="4" fill={GOAT_COLOR} />
                <text className="bar-value" x={gx + barW / 2} y={gy - 5}>{a.roles.goat.elo}</text>
                <rect x={tx} y={ty} width={barW} height={base - ty} rx="4" fill={TIGER_COLOR} />
                <text className="bar-value" x={tx + barW / 2} y={ty - 5}>{a.roles.tiger.elo}</text>
                <text className="weight-chart__xtick bar-group-label" x={cx} y={H - 12}>{a.algorithm}</text>
              </g>
            );
          })}
        </svg>
      </div>
      <figcaption>All four published goats surpass Alpha-Beta depth 6 (894 Elo); AlphaZero leads both roles (1012 goat, 770 tiger).</figcaption>
      </figure>
    </article>
  );
}

/** Standard grouped vertical bar chart comparing exact-move accuracy (%) of published goats and tigers. */
function AccuracyBarChart() {
  const [frame, measured] = useWidth(560);
  const W = Math.max(320, measured);
  const H = 240;
  const M = { left: 46, right: 16, top: 24, bottom: 38 };
  const YMIN = 75;
  const YMAX = 100;
  const y = (v: number) => M.top + ((YMAX - v) / (YMAX - YMIN)) * (H - M.top - M.bottom);
  const plotW = W - M.left - M.right;
  const slot = plotW / goatSafety.algorithms.length;
  const barW = Math.min(38, slot * 0.32);
  const gap = Math.min(10, slot * 0.08);
  const rows = goatSafety.algorithms.map((g) => ({
    id: g.id,
    algorithm: g.algorithm,
    goat: accuracy(g.quality.goatAfter),
    tiger: accuracy(g.quality.tiger),
  }));
  const label = `Exact move accuracy on fixed position sets. ${rows.map((r) => `${r.algorithm}: goat ${r.goat.toFixed(1)}%, tiger ${r.tiger.toFixed(1)}%.`).join(' ')}`;

  return (
    <article className="train-part" id="analysis-accuracy" aria-labelledby="analysis-accuracy-title">
      <h3 id="analysis-accuracy-title">Exact-move accuracy</h3>
      <figure className="chart-card">
      <ul className="ladder-key" aria-hidden="true">
        <li><i className="key key--swatch" style={{ background: GOAT_COLOR }} /> Goat move accuracy</li>
        <li><i className="key key--swatch" style={{ background: TIGER_COLOR }} /> Tiger move accuracy</li>
      </ul>
      <div ref={frame}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} className="simple-chart">
          {[75, 80, 85, 90, 95, 100].map((t) => (
            <g key={t} className="weight-chart__grid">
              <line x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} />
              <text x={M.left - 6} y={y(t)}>{t}%</text>
            </g>
          ))}
          {rows.map((r, i) => {
            const cx = M.left + (i + 0.5) * slot;
            const gx = cx - gap / 2 - barW;
            const tx = cx + gap / 2;
            const gy = y(r.goat);
            const ty = y(r.tiger);
            const base = y(YMIN);
            return (
              <g key={r.id} data-algorithm={r.id}>
                <rect x={gx} y={gy} width={barW} height={base - gy} rx="4" fill={GOAT_COLOR} />
                <text className="bar-value" x={gx + barW / 2} y={gy - 5}>{r.goat.toFixed(1)}%</text>
                <rect x={tx} y={ty} width={barW} height={base - ty} rx="4" fill={TIGER_COLOR} />
                <text className="bar-value" x={tx + barW / 2} y={ty - 5}>{r.tiger.toFixed(1)}%</text>
                <text className="weight-chart__xtick bar-group-label" x={cx} y={H - 12}>{r.algorithm}</text>
              </g>
            );
          })}
        </svg>
      </div>
      <figcaption>Share of moves on fixed benchmark position sets that preserve the solved game’s best result (win, draw or loss). All four published networks keep 84.9%–92.5%.</figcaption>
      </figure>
    </article>
  );
}

/** Standard 2D scatter plot: Total training CPU hours (log scale) vs published Elo, one panel per role. */
function CostScatterPanel({ role }: { role: 'goat' | 'tiger' }) {
  const [frame, measured] = useWidth(320);
  const W = Math.max(260, measured);
  const H = 220;
  const M = { left: 42, right: 20, top: 20, bottom: 38 };
  const pts = ALGOS.map((a) => ({
    id: a.id,
    algorithm: a.algorithm,
    hours: a.roles[role].trainingHours + a.roles[role].lessonHours,
    elo: a.roles[role].elo,
  }));
  const XMIN = Math.log2(1);
  const XMAX = Math.log2(32);
  const YMIN = role === 'goat' ? 900 : 650;
  const YMAX = role === 'goat' ? 1050 : 800;
  const x = (h: number) => M.left + ((Math.log2(h) - XMIN) / (XMAX - XMIN)) * (W - M.left - M.right);
  const y = (e: number) => M.top + ((YMAX - e) / (YMAX - YMIN)) * (H - M.top - M.bottom);
  const yTicks = role === 'goat' ? [900, 950, 1000, 1050] : [650, 700, 750, 800];
  const label = `${role === 'goat' ? 'Goat' : 'Tiger'} training cost versus published Elo. ${pts.map((p) => `${p.algorithm}: ${hours(p.hours)} CPU hours, ${p.elo} Elo.`).join(' ')}`;

  return (
    <div className="scatter-panel" ref={frame}>
      <h4>{role === 'goat' ? 'Goats' : 'Tigers'}</h4>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label} className="simple-chart">
        {yTicks.map((t) => (
          <g key={t} className="weight-chart__grid">
            <line x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} />
            <text x={M.left - 6} y={y(t)}>{t}</text>
          </g>
        ))}
        {[1, 2, 4, 8, 16, 32].map((h) => (
          <g key={h}>
            <line className="scatter-vgrid" x1={x(h)} x2={x(h)} y1={M.top} y2={H - M.bottom} />
            <text className="weight-chart__xtick" x={x(h)} y={H - 18}>{h}h</text>
          </g>
        ))}
        <text className="weight-chart__xlabel" x={(M.left + W - M.right) / 2} y={H - 3}>Total CPU hours (log scale)</text>
        {pts.map((p) => {
          const px = x(p.hours);
          const py = y(p.elo);
          const leftLabel = role === 'goat' || p.id === 'muzero';
          const dy =
            (p.id === 'ppo' && role === 'goat') ||
            (p.id === 'muzero' && role === 'goat') ||
            (p.id === 'a2c' && role === 'tiger')
              ? 15
              : -9;
          return (
            <g key={p.id}>
              <circle cx={px} cy={py} r="6" fill={COLORS[p.id]} stroke="#fffef9" strokeWidth="1.8" />
              <text className="chart-point-label" x={leftLabel ? px - 9 : px + 9} y={py + dy} textAnchor={leftLabel ? 'end' : 'start'} style={{ fill: COLORS[p.id], fontWeight: 650 }}>
                {p.algorithm} ({p.elo})
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function ComplexityTable() {
  const rows = ALGOS.map((a) => {
    const tCost = cost.training.find((r) => r.id === a.id)!;
    const play = cost.play.find((r) => r.id === a.id)!;
    const goatAcc = accuracy(goatSafety.algorithms.find((r) => r.id === a.id)!.quality.goatAfter);
    const tigerAcc = accuracy(tigerLesson.algorithms.find((r) => r.id === a.id)!.quality.after);
    const goatHrs = a.roles.goat.trainingHours + a.roles.goat.lessonHours;
    const tigerHrs = a.roles.tiger.trainingHours + a.roles.tiger.lessonHours;
    const latency = (play.roles.goat.publishedMs + play.roles.tiger.publishedMs) / 2;
    return {
      id: a.id,
      algorithm: a.algorithm,
      trainComplexity: tCost.work.simulations ? `O(${tCost.work.simulations}) MCTS sims` : 'O(1) single pass',
      playComplexity: `${Math.round(play.multiplyAdds / 1000)}k MACs (${latency.toFixed(3)} ms)`,
      params: `${Math.round(play.parameters / 1000)}k`,
      cpuHours: `${hours(goatHrs)} h / ${hours(tigerHrs)} h`,
      eloPair: `${a.roles.goat.elo} / ${a.roles.tiger.elo}`,
      accPair: `${goatAcc.toFixed(1)}% / ${tigerAcc.toFixed(1)}%`,
    };
  });

  return (
    <figure className="compare-figure">
      <table className="compare-table">
        <thead>
          <tr>
            <th scope="col">Algorithm</th>
            <th scope="col">Training / move</th>
            <th scope="col">Total CPU (Goat / Tiger)</th>
            <th scope="col">Parameters</th>
            <th scope="col">Browser move cost</th>
            <th scope="col">Elo (Goat / Tiger)</th>
            <th scope="col">Accuracy (Goat / Tiger)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id}>
              <th scope="row" style={{ color: COLORS[r.id] }}>{r.algorithm}</th>
              <td data-label="Training / move">{r.trainComplexity}</td>
              <td data-label="Total CPU (Goat / Tiger)">{r.cpuHours}</td>
              <td data-label="Parameters">{r.params}</td>
              <td data-label="Browser move cost">{r.playComplexity}</td>
              <td data-label="Elo (Goat / Tiger)">{r.eloPair}</td>
              <td data-label="Accuracy (Goat / Tiger)">{r.accPair}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <figcaption>Training complexity scales with search depth (40 MCTS simulations per move for AlphaZero and MuZero), whereas browser play is a single O(1) network pass under 0.02 ms for all four algorithms.</figcaption>
    </figure>
  );
}

export default function Analysis() {
  return (
    <section id="analysis" aria-labelledby="analysis-title">
      <h2 id="analysis-title">5. Algorithmic analysis: complexity vs accuracy</h2>
      <p className="takeaway">AlphaZero achieves the highest Elo and accuracy in both roles, while PPO and A2C reach over 94% of that strength using 3× to 6× less training compute.</p>
      <div className="analysis-stack">
        <EloBarChart />
        <AccuracyBarChart />
        <article className="train-part" id="analysis-cost" aria-labelledby="analysis-cost-title">
          <h3 id="analysis-cost-title">Training cost vs strength &amp; complexity</h3>
          <figure className="chart-card">
            <div className="scatter-pair">
              <CostScatterPanel role="goat" />
              <CostScatterPanel role="tiger" />
            </div>
            <figcaption>Up and left is better (higher Elo for fewer CPU hours). Hours include both base exact-guided training and the short role-specific lessons.</figcaption>
          </figure>
          <ComplexityTable />
        </article>
      </div>
    </section>
  );
}
