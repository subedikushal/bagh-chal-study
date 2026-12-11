import type { ReactNode } from 'react';
import { actionLabel, guideData, replay } from './data';
import PolicyHeat from './PolicyHeat';
import Position from './Position';
import SearchTree from './SearchTree';
import { COLORS } from './results';

const { config, muzero, cost, exactTeaching, exactTraining } = guideData;
const { schedule } = exactTraining;
const number = (value: number) => value.toLocaleString('en-US');

/* ---- a small diagram of how each algorithm learns: three boxes, the arrows between them and the arrow back ---- */

interface Flow { nodes: string[][]; back: string; searched?: number }

function FlowDiagram({ id, flow, label }: { id: string; flow: Flow; label: string }) {
  const W = 300;
  const box = { w: 84, h: 50, y: 10 };
  const gap = (W - 3 * box.w) / 2;
  const x = (i: number) => i * (box.w + gap);
  const mid = box.y + box.h / 2;
  const back = box.y + box.h + 26;
  return (
    <svg className="flow" viewBox={`0 0 ${W} 104`} role="img" aria-label={label} style={{ color: COLORS[id] }}>
      <defs>
        <marker id={`flow-arrow-${id}`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M 0 0 L 8 4 L 0 8 Z" fill="currentColor" /></marker>
      </defs>
      {flow.nodes.map((lines, i) => (
        <g key={i} className={i === 1 && flow.searched ? 'flow__node flow__node--search' : 'flow__node'}>
          <rect x={x(i) + 1} y={box.y} width={box.w - 2} height={box.h} rx="9" />
          {lines.map((line, j) => (
            <text key={j} x={x(i) + box.w / 2} y={mid + (j - (lines.length - 1) / 2) * 13}>{line}</text>
          ))}
          {i < flow.nodes.length - 1 && <line className="flow__edge" x1={x(i) + box.w + 2} x2={x(i + 1) - 3} y1={mid} y2={mid} markerEnd={`url(#flow-arrow-${id})`} />}
        </g>
      ))}
      <path className="flow__edge" d={`M ${x(2) + box.w / 2} ${box.y + box.h + 2} V ${back} H ${x(0) + box.w / 2} V ${box.y + box.h + 5}`} fill="none" markerEnd={`url(#flow-arrow-${id})`} />
      <text className="flow__back" x={W / 2} y={back + 14}>{flow.back}</text>
    </svg>
  );
}

/* ---- the four algorithms ---- */

const taught = new Set(exactTeaching.algorithms.taught);
const searching = new Set(cost.training.filter((t) => t.work.simulations !== null).map((t) => t.id));

interface Card { id: string; name: string; flow: Flow; picks: ReactNode; key: ReactNode; adapted: ReactNode; extra?: ReactNode }

function MuZeroPicture() {
  const positions = muzero.plies.map((_, i) => replay([...muzero.actions, ...muzero.plies.slice(0, i + 1).map((p) => p.action)]));
  const cells = Array.from({ length: 64 }, (_, i) => (Math.sin(i * 12.9898) * 43758.5453) % 1);
  return (
    <figure className="muzero-picture">
      <div className="code-pair">
        <Position state={replay(muzero.actions)} description="The running example on the real board." bare />
        <span aria-hidden="true">→</span>
        <div className="latent" role="img" aria-label={`Schematic of MuZero’s own picture of the board: ${config.hidden.search} numbers.`}>
          {cells.map((v, i) => <i key={i} style={{ opacity: 0.15 + 0.85 * Math.abs(v) }} />)}
        </div>
      </div>
      <ol className="stretch">
        {muzero.plies.map((ply, i) => (
          <li key={i}>
            <Position state={positions[i]} description={`${ply.mover === 'goat' ? 'Goat' : 'Tiger'} ${actionLabel(ply.action)}.`} bare />
            <b>{actionLabel(ply.action)}</b>
          </li>
        ))}
      </ol>
      <figcaption>Left: the board and MuZero’s own picture of it ({config.hidden.search} numbers, drawn as a schematic). Right: a {config.unroll}-move stretch of a real game whose positions it learns to predict.</figcaption>
    </figure>
  );
}

const CARDS: Card[] = [
  {
    id: 'ppo', name: 'PPO',
    flow: { nodes: [['Network'], ['Plays', 'games'], ['Moves +', 'rewards']], back: 'makes moves that paid off likelier' },
    picks: <>Picks each move by chance from its masked scores, learning after every {config.horizon} moves.</>,
    key: <>Reuses each batch {config.epochs} times while clipping updates so one batch cannot destabilize the policy.</>,
    adapted: <>Trains separate goat and tiger networks in alternating phases using exact-score shaping, exact-move teaching labels, 25% games against the exact-score player, 8-fold board symmetries, and short post-training tactical lessons.</>,
  },
  {
    id: 'a2c', name: 'A2C',
    flow: { nodes: [['Network'], ['Plays', 'games'], ['Moves +', 'rewards']], back: 'one step per batch' },
    picks: <>Picks by chance from masked scores and learns after every {config.horizon} moves, like PPO.</>,
    key: <>Uses each batch once in a single unclipped gradient step—the simplest and fastest update of the four.</>,
    adapted: <>Uses the same Bagh-Chal setup as PPO: separate goat and tiger networks, exact-score shaping, exact-move teaching labels, 25% exact-score opponents, 8-fold symmetries, and short role-specific lessons.</>,
  },
  {
    id: 'alphazero', name: 'AlphaZero',
    flow: { nodes: [['Real', 'board'], [`${config.sims} tries`, 'ahead'], ['Most-tried', 'move']], back: 'learns what the search chose', searched: config.sims },
    picks: <>Runs {config.sims} Monte Carlo Tree Search (MCTS) simulations on the real board before every training move, then imitates the search visit counts.</>,
    key: <>Improves through lookahead: search finds stronger tactics than the raw policy, and the network distills them into one forward pass.</>,
    adapted: <>Uses one shared network for both sides with legal-action masking, exact leaf values inside search, exact-move teaching labels, 25% games against a trap-setting exact opponent, 8-fold symmetries, and separate goat and tiger fine-tune lessons.</>,
    extra: <SearchTree />,
  },
  {
    id: 'muzero', name: 'MuZero',
    flow: { nodes: [['Real', 'board'], ['Its own', 'picture'], [`${config.sims} tries`, 'inside it']], back: 'learns the search and its picture', searched: config.sims },
    picks: <>Runs {config.sims} MCTS simulations like AlphaZero, but searches inside its own learned latent state rather than calling the rules simulator inside the tree.</>,
    key: <>Jointly learns policy, value, reward, and transition dynamics {config.unroll} moves ahead; only the root legal-move mask uses the real rules.</>,
    adapted: <>Uses one shared network with exact leaf values inside search and 8-fold board symmetries (no supervised teacher during base training, as it interfered with the shared representation), followed by separate goat and tiger fine-tune lessons.</>,
    extra: <MuZeroPicture />,
  },
];

function AlgorithmCard({ card }: { card: Card }) {
  return (
    <article className="algo-card" id={card.id} aria-labelledby={`${card.id}-title`}>
      <h3 id={`${card.id}-title`} style={{ color: COLORS[card.id] }}>{card.name}</h3>
      <div className="algo-card__body">
        <FlowDiagram id={card.id} flow={card.flow} label={`How ${card.name} learns: ${card.flow.nodes.map((n) => n.join(' ')).join(', then ')}; then it ${card.flow.back}.`} />
        <dl className="algo-facts">
          <div><dt>How it works</dt><dd>{card.picks}</dd></div>
          <div><dt>Key difference</dt><dd>{card.key}</dd></div>
          <div><dt>In our game</dt><dd>{card.adapted}</dd></div>
        </dl>
      </div>
      {card.extra}
    </article>
  );
}

/* ---- the comparison table, filled from the code ---- */

function learnsFrom(id: string, name: string) {
  const base = searching.has(id) ? (id === 'muzero' ? 'its search, game results and its own predictions' : 'its search and game results') : 'the rewards of its games';
  return taught.has(name) ? `${base}, plus the teacher` : base;
}

function Comparison() {
  const rows = cost.training.map((t) => {
    const play = cost.play.find((p) => p.id === t.id)!;
    const search = t.work.simulations !== null;
    return {
      id: t.id, name: t.algorithm,
      looks: search ? `${t.work.simulations} tries ahead` : 'one look',
      networks: search ? 'one for both sides' : 'one per side',
      size: `${Math.round(play.parameters / 1000)}k numbers, ${search ? config.hidden.search : config.hidden.modelFree} wide`,
      budget: search ? `${number(schedule.search.stepsPerRole)} searched moves` : `${number(schedule.modelFree.stepsPerRole)} moves`,
      learns: learnsFrom(t.id, t.algorithm),
    };
  });
  const columns = [['looks', 'Per training move'], ['networks', 'Networks'], ['size', 'Size of a published network'], ['budget', 'Training per side'], ['learns', 'Learns from']] as const;
  return (
    <figure className="compare-figure" id="algorithm-table" aria-labelledby="algorithm-table-title">
      <h3 id="algorithm-table-title">Side by side</h3>
      <table className="compare-table">
        <thead><tr><th scope="col">Algorithm</th>{columns.map(([key, title]) => <th key={key} scope="col">{title}</th>)}<th scope="col">In the browser</th></tr></thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.id}>
              <th scope="row" style={{ color: COLORS[row.id] }}>{row.name}</th>
              {columns.map(([key, title]) => <td key={key} data-label={title}>{row[key]}</td>)}
              <td data-label="In the browser">one look, no search</td>
            </tr>
          ))}
        </tbody>
      </table>
    </figure>
  );
}

export default function Algorithms() {
  return (
    <section id="algorithms" aria-labelledby="algorithms-title">
      <h2 id="algorithms-title">3. Algorithms &amp; adaptation for Bagh-Chal</h2>
      <p className="takeaway">PPO and A2C learn directly from played games; AlphaZero and MuZero look {config.sims} moves ahead with tree search during training, then distill that search into a fast single-pass browser network.</p>
      <div className="algo-list">{CARDS.map((card) => <AlgorithmCard key={card.id} card={card} />)}</div>
      <Comparison />
      <article className="algo-card algo-card--browser" id="policy" aria-labelledby="policy-title">
        <h3 id="policy-title">What each published goat plays here</h3>
        <PolicyHeat />
      </article>
    </section>
  );
}
