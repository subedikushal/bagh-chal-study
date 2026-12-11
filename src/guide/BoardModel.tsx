import { ACTION_COUNT, BOARD_CELLS, OBSERVATION_DIM, encodeState, getLegalActionIds } from '../game/encoding';
import { TIGER_CAPTURES_TO_WIN, TOTAL_GOATS } from '../game/rules';
import { guideData, label, replay } from './data';
import Position from './Position';

const { search } = guideData;
const running = replay(search.actions);
const legal = new Set(getLegalActionIds(running));
const threat = search.marks.jumps[0];

function Occupancy({ caption, cells }: { caption: string; cells: Float32Array }) {
  return (
    <div>
      <div className="occupancy" aria-hidden="true">
        {Array.from(cells, (value, i) => <i className={value ? 'occupied' : ''} key={i} />)}
      </div>
      <span>{caption}</span>
    </div>
  );
}

function Numbers() {
  const obs = encodeState(running);
  const values = [
    ['Tigers to move', obs[2 * BOARD_CELLS]],
    ['Movement phase', obs[2 * BOARD_CELLS + 1]],
    [`Goats placed (of ${TOTAL_GOATS})`, obs[2 * BOARD_CELLS + 2]],
    [`Goats captured (of ${TIGER_CAPTURES_TO_WIN})`, obs[2 * BOARD_CELLS + 3]],
  ] as const;
  return (
    <div className="observation" role="img" aria-label={`The board as ${OBSERVATION_DIM} numbers: ${BOARD_CELLS} for where the tigers are, ${BOARD_CELLS} for where the goats are, and four about the game so far.`}>
      <div className="occupancy-pair" aria-hidden="true">
        <Occupancy caption={`${BOARD_CELLS} tiger cells`} cells={obs.slice(0, BOARD_CELLS)} />
        <Occupancy caption={`${BOARD_CELLS} goat cells`} cells={obs.slice(BOARD_CELLS, BOARD_CELLS * 2)} />
      </div>
      <dl className="readout" aria-hidden="true">
        {values.map(([name, value]) => <div key={name}><dt>{name}</dt><dd>{Number(value.toFixed(2))}</dd></div>)}
      </dl>
    </div>
  );
}

function Moves() {
  return (
    <div className="action-grid" role="img" aria-label={`${ACTION_COUNT} move scores: ${BOARD_CELLS} for placing a goat and ${BOARD_CELLS * BOARD_CELLS} for moving a piece from one point to another. Only ${legal.size} are legal here.`}>
      <span className="action-grid__label" aria-hidden="true">{BOARD_CELLS} placements</span>
      <div className="action-grid__cells" aria-hidden="true">
        {Array.from({ length: BOARD_CELLS }, (_, a) => <i key={a} className={legal.has(a) ? 'legal' : 'masked'} />)}
      </div>
      <span className="action-grid__label" aria-hidden="true">{BOARD_CELLS * BOARD_CELLS} moves: from × to</span>
      <div className="action-grid__cells" aria-hidden="true">
        {Array.from({ length: BOARD_CELLS * BOARD_CELLS }, (_, i) => <i key={i} className={legal.has(BOARD_CELLS + i) ? 'legal' : 'masked'} />)}
      </div>
    </div>
  );
}

export default function BoardModel() {
  return (
    <section id="game-modeling" aria-labelledby="game-modeling-title">
      <h2 id="game-modeling-title">1. Game modeling for training</h2>
      <p className="takeaway">Every position becomes {OBSERVATION_DIM} numbers going in and {ACTION_COUNT} move scores coming out; the rules mask out illegal actions before every move.</p>
      <figure className="pipeline">
        <div className="pipeline__step">
          <b>1 · Board</b>
          <div className="pipeline__board">
            <Position state={running} description={`The running example: a goat on ${label(threat.goat)} that the tiger on ${label(threat.tiger)} can jump.`} marks={search.marks} layers={['jumps', 'threatened']} />
          </div>
        </div>
        <span className="pipeline__arrow" aria-hidden="true">→</span>
        <div className="pipeline__step">
          <b>2 · {OBSERVATION_DIM} numbers in</b>
          <Numbers />
        </div>
        <span className="pipeline__arrow" aria-hidden="true">→</span>
        <div className="pipeline__step">
          <b>3 · {ACTION_COUNT} scores out</b>
          <Moves />
          <span className="pipeline__key"><i className="legal" /> legal here ({legal.size}) <i className="masked" /> struck out</span>
        </div>
        <figcaption>The running example used throughout: goats to move, and the tiger can jump the goat on {label(threat.goat)}. Both sides share the same {ACTION_COUNT} action slots, and the engine revalidates every move.</figcaption>
      </figure>
      <ul className="concept-grid">
        <li>
          <h3>Board &amp; two phases</h3>
          <p>The 5×5 graph has 25 points, with diagonal lines only where row + column is even. First {TOTAL_GOATS} goats are placed one by one, then both sides move on the board.</p>
        </li>
        <li>
          <h3>Win &amp; draw rules</h3>
          <p>Tigers win by capturing {TIGER_CAPTURES_TO_WIN} goats; goats win by trapping all four tigers with no legal moves. Repeating a position three times or reaching 600 plies ends in a draw.</p>
        </li>
        <li>
          <h3>Masking &amp; symmetry</h3>
          <p>Illegal moves are set to −∞ before choosing an action, so networks never waste time learning basic rules. Rotating and mirroring the square board turns every training position into 8 equivalent examples.</p>
        </li>
      </ul>
    </section>
  );
}
