import { guideData } from './data';
import { elo } from './results';
import { useWidth } from './useWidth';

const { anchors, roleOffset } = guideData.strength;

/** Standard logistic S-curve illustrating how an Elo difference maps to expected score. */
function EloCurve() {
  const [frame, measured] = useWidth(420);
  const W = Math.max(280, measured);
  const H = 200;
  const M = { left: 42, right: 16, top: 24, bottom: 34 };
  const x = (diff: number) => M.left + ((diff + 400) / 800) * (W - M.left - M.right);
  const y = (prob: number) => M.top + (1 - prob) * (H - M.top - M.bottom);
  const expected = (diff: number) => 1 / (1 + 10 ** (-diff / 400));
  const points = Array.from({ length: 81 }, (_, i) => {
    const d = -400 + i * 10;
    return `${x(d).toFixed(1)},${y(expected(d)).toFixed(1)}`;
  }).join(' ');
  const highlights: Array<{ d: number; label: string; dx: number; dy: number; anchor: 'start' | 'end' }> = [
    { d: -200, label: '−200 → 24%', dx: 8, dy: 12, anchor: 'start' },
    { d: 0, label: '0 → 50%', dx: -8, dy: -6, anchor: 'end' },
    { d: 200, label: '+200 → 76%', dx: -8, dy: -7, anchor: 'end' },
    { d: 400, label: '+400 → 91%', dx: 0, dy: -10, anchor: 'end' },
  ];
  return (
    <figure className="chart-card">
      <h4>How Elo predicts score</h4>
      <div ref={frame}>
        <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Logistic Elo curve showing expected score versus rating difference: 0 gives 50%, +200 gives 76%, and +400 gives 91%." className="simple-chart">
          {[0, 0.25, 0.5, 0.75, 1].map((p) => (
            <g key={p} className="weight-chart__grid">
              <line x1={M.left} x2={W - M.right} y1={y(p)} y2={y(p)} />
              <text x={M.left - 6} y={y(p)}>{Math.round(p * 100)}%</text>
            </g>
          ))}
          {[-400, -200, 0, 200, 400].map((d) => (
            <text key={d} className="weight-chart__xtick" x={x(d)} y={H - 16}>{d > 0 ? `+${d}` : elo(d)}</text>
          ))}
          <text className="weight-chart__xlabel" x={(M.left + W - M.right) / 2} y={H - 2}>Rating difference (Elo)</text>
          <polyline fill="none" stroke="#16835c" strokeWidth="2.5" points={points} />
          {highlights.map((h) => {
            const px = x(h.d);
            const py = y(expected(h.d));
            return (
              <g key={h.d}>
                <circle cx={px} cy={py} r="4" fill="#16835c" stroke="#fffef9" strokeWidth="1.5" />
                <text className="chart-point-label" x={px + h.dx} y={py + h.dy} textAnchor={h.anchor}>{h.label}</text>
              </g>
            );
          })}
        </svg>
      </div>
      <figcaption>Every +200 Elo corresponds to roughly a 76% expected score (win = 1, draw = ½); +400 corresponds to 91%.</figcaption>
    </figure>
  );
}

/** Standard horizontal bar chart of the seven fixed anchor opponents that define our Elo scale. */
function AnchorBars() {
  const top = Math.ceil(Math.max(...anchors.map((a) => a.high)) / 100) * 100;
  const nameOf = (depth: number) => (depth === 0 ? 'Random' : `Alpha-Beta d=${depth}`);
  return (
    <figure className="chart-card">
      <h4>Our 7-anchor reference scale</h4>
      <div className="hbar-list" role="img" aria-label={`Seven fixed reference opponents setting the Elo scale: ${anchors.map((a) => `${nameOf(a.depth)} at ${elo(a.rating)}`).join(', ')}.`}>
        {anchors.map((a) => (
          <div key={a.id} className="hbar-row">
            <span className="hbar-row__name">{nameOf(a.depth)}</span>
            <div className="hbar-row__track" aria-hidden="true">
              <i style={{ width: `${Math.max(1.5, (a.rating / top) * 100)}%` }} />
            </div>
            <b className="hbar-row__val">{elo(a.rating)}</b>
          </div>
        ))}
      </div>
      <figcaption>Random play is pinned at 0 Elo; alpha-beta search at depths 1–6 spans 376 to 894 Elo. Anchors are never training opponents.</figcaption>
    </figure>
  );
}

export default function EloBriefing() {
  return (
    <section id="elo" aria-labelledby="elo-title">
      <h2 id="elo-title">4. Elo rating &amp; how it is calculated</h2>
      <p className="takeaway">Elo turns match results into a single strength scale calibrated separately for goats and tigers against seven fixed reference anchors.</p>
      <div className="chart-pair">
        <EloCurve />
        <AnchorBars />
      </div>
      <ul className="concept-grid">
        <li>
          <h3>Role-aware formula</h3>
          <p>We fit a Bradley–Terry model: <code>E_goat = 1 / (1 + 10^(−((R_goat − R_tiger) + δ) / 400))</code>. The offset <code>δ = {elo(roleOffset)}</code> captures Bagh-Chal’s natural tiger advantage against heuristic anchors, so goat and tiger Elos stay directly comparable.</p>
        </li>
        <li>
          <h3>Paired evaluation games</h3>
          <p>Each trained goat and tiger plays 200 seeded games against every anchor (1,400 games per role) using greedy play, 4 random opening plies so games never repeat, threefold-repetition draws, and a 600-ply cap.</p>
        </li>
        <li>
          <h3>Frozen ladder &amp; intervals</h3>
          <p>Anchor ratings are fitted once from round-robin anchor matches and then frozen. Every new network is rated by maximum likelihood against those frozen anchors, with 95% confidence intervals from bootstrap resampling.</p>
        </li>
      </ul>
    </section>
  );
}
